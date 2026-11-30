/**
 * @file cpu_api.cpp
 * @brief Host API: ISA dispatch, options, 2-D layouts, in-place, threads.
 */
#include <stdlib.h>
#include <string.h>
#include <mutex>
#include <atomic>
#include <algorithm>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif
#include "cpu_kernels.hpp"
#include "../core/omnicast_common.hpp"

namespace omnicast {
namespace cpu {

void fill_table_generic(Table &t);
#if defined(OMNICAST_HAVE_AVX2_TU)
void fill_table_avx2(Table &t);
#endif
#if defined(OMNICAST_HAVE_AVX512_TU)
void fill_table_avx512(Table &t);
#endif

namespace {

Table g_generic, g_avx2, g_avx512;
std::atomic<const Table *> g_active{nullptr};
std::once_flag g_once;

bool cpu_has_avx2() {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}
bool cpu_has_avx512() {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    __builtin_cpu_init();
    return cpu_has_avx2() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
#else
    return false;
#endif
}

const Table *pick(const char *name) {
    if (!name) return nullptr;
    if (!strcmp(name, "generic") || !strcmp(name, "neon") || !strcmp(name, "scalar")) return &g_generic;
#if defined(OMNICAST_HAVE_AVX2_TU)
    if (!strcmp(name, "avx2") && g_avx2.name && cpu_has_avx2()) return &g_avx2;
#endif
#if defined(OMNICAST_HAVE_AVX512_TU)
    if (!strcmp(name, "avx512") && g_avx512.name && cpu_has_avx512()) return &g_avx512;
#endif
    return nullptr;
}

void init_tables() {
    memset(&g_generic, 0, sizeof(Table));
    memset(&g_avx2, 0, sizeof(Table));
    memset(&g_avx512, 0, sizeof(Table));
    fill_table_generic(g_generic);
    const Table *best = &g_generic;
#if defined(OMNICAST_HAVE_AVX2_TU)
    fill_table_avx2(g_avx2);
    if (g_avx2.name && cpu_has_avx2()) best = &g_avx2;
#endif
#if defined(OMNICAST_HAVE_AVX512_TU)
    fill_table_avx512(g_avx512);
    if (g_avx512.name && cpu_has_avx512()) best = &g_avx512;
#endif
#if defined(OMNICAST_HAVE_AVX2_TU) && defined(OMNICAST_HAVE_AVX512_TU)
    /* float -> integer: the AVX2 kernels (clamp, truncating convert,
     * saturating packs) beat the generic AVX-512 loops (fp32 -> int8: 0.16
     * against 0.22 ns per element on Skylake-SP) */
    if (g_avx512.name && g_avx2.name)
        for (int s = OMNICAST_FP64; s <= OMNICAST_FP32; s++)
            for (int d : {OMNICAST_INT8, OMNICAST_INT16, OMNICAST_INT32}) g_avx512.cvt[s][d] = g_avx2.cvt[s][d];
#endif
    const Table *forced = pick(getenv("OMNICAST_CPU_ISA"));
    g_active.store(forced ? forced : best);
}

inline const Table &table() {
    const Table *t = g_active.load(std::memory_order_acquire);
    if (!t) {
        std::call_once(g_once, init_tables);
        t = g_active.load(std::memory_order_acquire);
    }
    return *t;
}

/* ------------------------------------------------------------------------ */

/** The host kernels assume the default floating-point environment: round to
 *  nearest even, subnormals neither flushed to zero (FTZ) nor read as zero
 *  (DAZ). Callers may run with other settings: the classic Intel compilers
 *  turn FTZ on by default when optimizing, and BLAS-heavy codes set FTZ/DAZ
 *  to avoid the cost of subnormals.
 *  Every host entry point, and every OpenMP thread working for one, runs
 *  under this guard, so results are the same bits whatever the caller's
 *  settings. It costs one read of the control register when they are the
 *  default. Status flags raised by the conversion are kept. */
class FpEnvGuard {
#if defined(__SSE2__)
    static constexpr unsigned int kStatus = 0x3Fu;     /* MXCSR exception flags */
    static constexpr unsigned int kDefault = 0x1F80u;  /* all masked, nearest, no FTZ/DAZ */
    unsigned int saved_;
    bool changed_;
public:
    FpEnvGuard() : saved_(_mm_getcsr()) {
        const unsigned int want = kDefault | (saved_ & kStatus);
        changed_ = saved_ != want;
        if (changed_) _mm_setcsr(want);
    }
    ~FpEnvGuard() { if (changed_) _mm_setcsr(saved_ | (_mm_getcsr() & kStatus)); }
#elif defined(__aarch64__)
    /* FPCR: AHP (26), DN (25), FZ (24), RMode (23:22), FZ16 (19), trap enables (15, 12:8) */
    static constexpr unsigned long kControl = (1ul << 26) | (1ul << 25) | (1ul << 24) | (3ul << 22) |
                                              (1ul << 19) | (1ul << 15) | (0x1Ful << 8);
    unsigned long saved_;
    bool changed_;
public:
    FpEnvGuard() {
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(saved_));
        changed_ = (saved_ & kControl) != 0;
        if (changed_) { const unsigned long want = saved_ & ~kControl; __asm__ __volatile__("msr fpcr, %0" : : "r"(want)); }
    }
    ~FpEnvGuard() { if (changed_) __asm__ __volatile__("msr fpcr, %0" : : "r"(saved_)); }
#endif
    FpEnvGuard(const FpEnvGuard &) = delete;
    FpEnvGuard &operator=(const FpEnvGuard &) = delete;
};

struct Plan {
    KFn fn;
    KParams p;
    bool memcpy_ok;      /* same type, nothing to do but copy */
    size_t si, so;
};

/** Validate options and pick the kernel. src/ld/m/n describe the source for
 *  OMNICAST_SCALE_DYNAMIC_POW2. Host calls read OMNICAST_SCALE_DEVICE's factor from
 *  host memory (scale_ptr[0]). */
omnicast_status_t make_plan(omnicast_dtype_t st, omnicast_dtype_t dt, const omnicast_options_t *o, Plan &pl,
                       const void *src, int64_t ld, int64_t m, int64_t n) {
    if ((unsigned)st >= OMNICAST_NUM_DTYPES || (unsigned)dt >= OMNICAST_NUM_DTYPES) return OMNICAST_ERROR_INVALID_VALUE;
    static const omnicast_options_t zero = {};
    if (!o) o = &zero;
    const Table &t = table();
    pl.si = omnicast_dtype_size(st);
    pl.so = omnicast_dtype_size(dt);
    pl.p = KParams{};
    pl.p.eo.sat = (o->flags & OMNICAST_FLAG_SATURATE) != 0;
    pl.p.eo.rne = (o->rounding == OMNICAST_ROUND_NEAREST_EVEN);
    pl.p.seed   = o->seed;
    pl.memcpy_ok = false;
    if ((unsigned)o->rounding > (unsigned)OMNICAST_ROUND_STOCHASTIC) return OMNICAST_ERROR_INVALID_VALUE;
    if (o->rounding == OMNICAST_ROUND_TOWARD_ZERO && omnicast_dtype_is_float(dt)) return OMNICAST_ERROR_NOT_SUPPORTED;
    const bool sr = (o->rounding == OMNICAST_ROUND_STOCHASTIC);
    if (sr && !t.sr[st][dt]) return OMNICAST_ERROR_NOT_SUPPORTED;
    bool scaled = true;
    switch (o->scale_mode) {
    case OMNICAST_SCALE_NONE:
        scaled = false;
        break;
    case OMNICAST_SCALE_HOST:
        pl.p.scale = o->scale;
        break;
    case OMNICAST_SCALE_DEVICE:
        if (!o->scale_ptr) return OMNICAST_ERROR_INVALID_VALUE;
        pl.p.scale = o->scale_ptr[0];
        break;
    case OMNICAST_SCALE_DYNAMIC_POW2: {
        if (!omnicast_dtype_is_float(st) || !o->scale_ptr) return OMNICAST_ERROR_INVALID_VALUE;
        double amax = 0.0;
        if (src) omnicast_amax_2d(st, src, ld, m, n, &amax);
        const float target = (o->scale_max > 0.0f) ? o->scale_max : max_finite_of(dt);
        const float af = (float)amax;
        const float s = pow2_scale(af, target);
        o->scale_ptr[0] = af;
        o->scale_ptr[1] = s;
        o->scale_ptr[2] = 1.0f / s;
        pl.p.scale = s;
        break;
    }
    default:
        return OMNICAST_ERROR_INVALID_VALUE;
    }
    if (sr) {
        pl.fn = scaled ? t.sr_scaled[st][dt] : t.sr[st][dt];
    } else if (scaled) {
        pl.fn = t.scaled[st][dt];
    } else {
        pl.fn = t.cvt[st][dt];
        pl.memcpy_ok = (st == dt) && !pl.p.eo.sat;
    }
    return pl.fn ? OMNICAST_SUCCESS : OMNICAST_ERROR_NOT_SUPPORTED;
}

inline int nthreads(const omnicast_options_t *o, size_t work) {
#if defined(_OPENMP)
    if (!o || o->num_threads <= 1) return 1;
    /* at least 32K elements per thread */
    size_t cap = work / 32768 + 1;
    return (int)std::min<size_t>((size_t)o->num_threads, cap);
#else
    (void)o; (void)work;
    return 1;
#endif
}

/* contiguous run of n elements whose first element is at position (i0, j) */
inline void run1d(const Plan &pl, const char *s, char *d, size_t n, uint32_t i0, uint32_t j) {
    if (pl.memcpy_ok) { memcpy(d, s, n * pl.si); return; }
    KParams p = pl.p;
    p.i0 = i0; p.j = j;
    pl.fn(s, d, n, p);
}

/* Large destinations: non-temporal stores. A plain store first reads the
 * destination line (read for ownership): 20 bytes of traffic per FP32 ->
 * FP64 element instead of 12. memcpy streams large copies; converting through
 * an L1 buffer that is then streamed to dst does the same for conversions.
 * Only above 16 MB of destination (data that large is not in the caches
 * anyway; smaller results are often read next and should stay there), and
 * not on Skylake-SP / Cascade Lake, where it is slower.
 * OMNICAST_STREAM_BYTES overrides the threshold (0: never). */
size_t stream_threshold() {
    static const size_t t = [] {
        const char *e = getenv("OMNICAST_STREAM_BYTES");
        if (e) return (size_t)strtoull(e, nullptr, 10);
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
        /* Skylake-SP / Cascade Lake: one core streams slowly (FP32 -> FP64
         * 10.5 -> 7.9 GB/s with non-temporal stores); off by default */
        __builtin_cpu_init();
        if (__builtin_cpu_is("skylake-avx512") || __builtin_cpu_is("cascadelake")) return (size_t)0;
#endif
        return (size_t)16 << 20;
    }();
    return t;
}

void run1d_stream(const Plan &pl, const char *s, char *d, size_t n, uint32_t i0, uint32_t j) {
#if defined(__SSE2__)
    constexpr size_t BB = 16384;                      /* bytes of dst per block (L1) */
    alignas(64) char tmp[BB];
    const size_t si = pl.si, so = pl.so;
    /* head up to a 16-byte boundary of dst, converted directly */
    size_t h = (size_t)((16 - ((uintptr_t)d & 15)) & 15);
    if (h % so) { run1d(pl, s, d, n, i0, j); return; } /* dst not element-aligned to 16 bytes: plain */
    h /= so;
    if (h > n) h = n;
    if (h) run1d(pl, s, d, h, i0, j);
    const size_t per = BB / so;
    size_t k = h;
    for (; k + per <= n; k += per) {
        run1d(pl, s + k * si, tmp, per, i0 + (uint32_t)k, j);
        __m128i *dst = reinterpret_cast<__m128i *>(d + k * so);
        const __m128i *src = reinterpret_cast<const __m128i *>(tmp);
        for (size_t q = 0; q < BB / 16; q += 4) {
            _mm_stream_si128(dst + q, _mm_load_si128(src + q));
            _mm_stream_si128(dst + q + 1, _mm_load_si128(src + q + 1));
            _mm_stream_si128(dst + q + 2, _mm_load_si128(src + q + 2));
            _mm_stream_si128(dst + q + 3, _mm_load_si128(src + q + 3));
        }
    }
    if (k < n) run1d(pl, s + k * si, d + k * so, n - k, i0 + (uint32_t)k, j);
    _mm_sfence();
#else
    run1d(pl, s, d, n, i0, j);
#endif
}

inline void run1d_auto(const Plan &pl, const char *s, char *d, size_t n, uint32_t i0, uint32_t j, bool stream) {
    if (stream && !pl.memcpy_ok) run1d_stream(pl, s, d, n, i0, j);
    else run1d(pl, s, d, n, i0, j);
}

void run1d_threads(const Plan &pl, const char *s, char *d, size_t n, int nt) {
    /* only where the destination dominates the traffic (the element keeps its
     * size or grows) and the kernel is not compute bound (1-byte sources
     * decode slowly on AVX2): measured 1.2-1.8x on Broadwell and Zen 2 for
     * those, 0.8-0.9x for FP8 -> FP32 and FP32 -> INT8 on Zen 2 */
    const size_t thr = stream_threshold();
    const bool stream = thr != 0 && n * pl.so >= thr && pl.so >= pl.si && pl.si >= 2;
    if (nt <= 1) { run1d_auto(pl, s, d, n, 0, 0, stream); return; }
#if defined(_OPENMP)
    const size_t chunk = ((n + nt - 1) / nt + 63) & ~(size_t)63;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int t = 0; t < nt; t++) {
        FpEnvGuard fpe;      /* each thread has its own floating-point environment */
        const size_t b = (size_t)t * chunk;
        if (b < n) {
            const size_t e = std::min(n, b + chunk);
            run1d_auto(pl, s + b * pl.si, d + b * pl.so, e - b, (uint32_t)b, 0, stream);
        }
    }
#endif
}

/* Zero dst outside the rows x cols block it received, up to dr x dc */
void pad_zero(char *d, int64_t ldd, size_t so, int64_t rows, int64_t cols, int64_t dr, int64_t dc) {
    if (dr > rows)
        for (int64_t j = 0; j < std::min(cols, dc); j++)
            memset(d + ((size_t)j * ldd + rows) * so, 0, (size_t)(dr - rows) * so);
    for (int64_t j = cols; j < dc; j++)
        memset(d + (size_t)j * ldd * so, 0, (size_t)dr * so);
}

/* Scatter a TB x TB tile (column-major, leading dimension TB) transposed */
template <class T>
void scatter_t(const char *tile, int tb, int rows, int cols, char *d, int64_t ldd) {
    const T *t = (const T *)tile;
    T *o = (T *)d;
    for (int r = 0; r < rows; r++)         /* source row r -> dst column r */
        for (int c = 0; c < cols; c++)     /* source column c -> dst row c */
            o[(size_t)r * ldd + c] = t[(size_t)c * tb + r];
}

constexpr int TB = 64;

void transpose_block(const Plan &pl, const char *s, int64_t lds, char *d, int64_t ldd,
                     int64_t i0, int64_t j0, int rows, int cols) {
    alignas(64) char tile[TB * TB * 8];
    for (int c = 0; c < cols; c++)
        run1d(pl, s + ((size_t)(j0 + c) * lds + i0) * pl.si, tile + (size_t)c * TB * pl.so,
              (size_t)rows, (uint32_t)i0, (uint32_t)(j0 + c));
    char *dd = d + ((size_t)i0 * ldd + j0) * pl.so;
    switch (pl.so) {
    case 1: scatter_t<uint8_t>(tile, TB, rows, cols, dd, ldd); break;
    case 2: scatter_t<uint16_t>(tile, TB, rows, cols, dd, ldd); break;
    case 4: scatter_t<uint32_t>(tile, TB, rows, cols, dd, ldd); break;
    default: scatter_t<uint64_t>(tile, TB, rows, cols, dd, ldd); break;
    }
}

/* In place, one contiguous run.
 *
 * When the elements shrink, chunk [a, b) can be converted directly (no copy)
 * as soon as its destination bytes [a so, b so) end before its source bytes
 * [a si, b si) begin, i.e. b <= a si / so: then the destination only covers
 * input already converted, and source and destination do not overlap. So the
 * first H elements go through an L1-sized buffer, and the rest in chunks that
 * grow geometrically ([H, H si/so), ...). When the elements grow, the same
 * from the back: chunks [a, b) with a >= b si / so, then the first H through
 * the buffer, back to front. Same-size conversions use the buffer. */
void inplace_run(const Plan &pl, char *buf_src, char *buf_dst, size_t n, uint32_t i0, uint32_t j) {
    constexpr size_t B = 1024;
    alignas(64) char tmp[B * 8];
    const size_t si = pl.si, so = pl.so;
    /* growing elements: the segments below write lines read long before
     * (higher source elements), so stream them as out of place does (the
     * source and destination of a segment do not overlap) */
    const size_t thr = stream_threshold();
    const bool stream = thr != 0 && n * so >= thr && so > si && si >= 2;
    auto via_buffer_forward = [&](size_t lo, size_t hi) {
        for (size_t k = lo; k < hi; k += B) {
            const size_t m = std::min(B, hi - k);
            run1d(pl, buf_src + k * si, tmp, m, i0 + (uint32_t)k, j);
            memcpy(buf_dst + k * so, tmp, m * so);
        }
    };
    if (so < si) {
        const size_t H = std::min(n, B);
        via_buffer_forward(0, H);
        size_t a = H;
        while (a < n) {
            const size_t b = std::min(n, a * si / so);
            run1d(pl, buf_src + a * si, buf_dst + a * so, b - a, i0 + (uint32_t)a, j);
            a = b;
        }
    } else if (so > si) {
        const size_t H = std::min(n, B);
        size_t b = n;
        while (b > H) {
            size_t a = (b * si + so - 1) / so;         /* ceil(b si / so) */
            if (a < H) a = H;
            run1d_auto(pl, buf_src + a * si, buf_dst + a * so, b - a, i0 + (uint32_t)a, j, stream);
            b = a;
        }
        size_t k = H;
        while (k > 0) {
            const size_t m = std::min(B, k);
            k -= m;
            run1d(pl, buf_src + k * si, tmp, m, i0 + (uint32_t)k, j);
            memcpy(buf_dst + k * so, tmp, m * so);
        }
    } else {
        via_buffer_forward(0, n);
    }
}

/** Destination geometry of a 2-D call */
struct Geom {
    bool tr;
    int64_t rows, cols, dr, dc;
};
inline omnicast_status_t geometry(const omnicast_options_t *o, int64_t m, int64_t n, Geom &g) {
    if (m < 0 || n < 0) return OMNICAST_ERROR_INVALID_VALUE;
    g.tr = o && (o->flags & OMNICAST_FLAG_TRANSPOSE);
    g.rows = g.tr ? n : m;
    g.cols = g.tr ? m : n;
    g.dr = (o && o->dst_rows > 0) ? o->dst_rows : g.rows;
    g.dc = (o && o->dst_cols > 0) ? o->dst_cols : g.cols;
    if (g.dr < g.rows || g.dc < g.cols) return OMNICAST_ERROR_INVALID_VALUE;
    return OMNICAST_SUCCESS;
}

/** In place, m-by-n: the source has leading dimension lds (src_type
 *  elements), the result ldd (dst_type elements). Without transposition or
 *  padding and with lds == ldd: a single pass (columns front to back when
 *  elements shrink, back to front when they grow). Otherwise the result goes
 *  through a temporary of dr x dc elements and is copied back. */
omnicast_status_t inplace_2d(omnicast_dtype_t st, omnicast_dtype_t dt, void *buf, int64_t lds, int64_t ldd,
                        int64_t m, int64_t n, const omnicast_options_t *opts) {
    Geom g;
    omnicast_status_t r = geometry(opts, m, n, g);
    if (r != OMNICAST_SUCCESS) return r;
    if (g.dr == 0 || g.dc == 0) return OMNICAST_SUCCESS;
    if (!buf || lds < std::max<int64_t>(1, m) || ldd < std::max<int64_t>(1, g.dr)) return OMNICAST_ERROR_INVALID_VALUE;
    const bool padded = (g.dr != g.rows) || (g.dc != g.cols);
    if (g.tr || padded || lds != ldd) {
        const size_t so = omnicast_dtype_size(dt);
        if (so == 0) return OMNICAST_ERROR_INVALID_VALUE;
        char *tmp = (char *)malloc((size_t)g.dr * (size_t)g.dc * so);
        if (!tmp) return OMNICAST_ERROR_ALLOCATION;
        r = omnicast_convert_2d(st, buf, lds, dt, tmp, g.dr, m, n, opts);
        if (r == OMNICAST_SUCCESS)
            for (int64_t j = 0; j < g.dc; j++)
                memcpy((char *)buf + (size_t)j * ldd * so, tmp + (size_t)j * g.dr * so, (size_t)g.dr * so);
        free(tmp);
        return r;
    }
    if (m == 0 || n == 0) return OMNICAST_SUCCESS;
    const int64_t ld = lds;
    Plan pl;
    r = make_plan(st, dt, opts, pl, buf, ld, m, n);
    if (r != OMNICAST_SUCCESS) return r;
    if (pl.memcpy_ok) return OMNICAST_SUCCESS;
    char *b = (char *)buf;
    const bool sr = opts && opts->rounding == OMNICAST_ROUND_STOCHASTIC;
    if (ld == m && !sr) {
        inplace_run(pl, b, b, (size_t)m * n, 0, 0);
    } else if (pl.so <= pl.si) {
        for (int64_t j = 0; j < n; j++)
            inplace_run(pl, b + (size_t)j * ld * pl.si, b + (size_t)j * ld * pl.so, (size_t)m, 0, (uint32_t)j);
    } else {
        for (int64_t j = n - 1; j >= 0; j--)
            inplace_run(pl, b + (size_t)j * ld * pl.si, b + (size_t)j * ld * pl.so, (size_t)m, 0, (uint32_t)j);
    }
    return OMNICAST_SUCCESS;
}
} /* namespace */

const char *active_isa() { return table().name; }

int set_isa(const char *name) {
    table();
    const Table *t = pick(name);
    if (!t) return -1;
    g_active.store(t);
    return 0;
}

KFn generic_cvt(omnicast_dtype_t s, omnicast_dtype_t d) { table(); return g_generic.cvt[s][d]; }

} /* namespace cpu */
} /* namespace omnicast */

using namespace omnicast;
using namespace omnicast::cpu;

extern "C" {

const char *omnicast_cpu_isa(void) { return omnicast::cpu::active_isa(); }
int omnicast_cpu_set_isa(const char *name) { return omnicast::cpu::set_isa(name); }

omnicast_status_t omnicast_convert(omnicast_dtype_t st, const void *src, omnicast_dtype_t dt, void *dst,
                         size_t count, const omnicast_options_t *opts) {
    if (count == 0) return OMNICAST_SUCCESS;
    if (!src || !dst) return OMNICAST_ERROR_INVALID_VALUE;
    FpEnvGuard fpe;
    if (opts && (opts->flags & OMNICAST_FLAG_TRANSPOSE)) return OMNICAST_ERROR_INVALID_VALUE;
    if (src == dst) return omnicast_convert_inplace(st, dt, dst, count, opts);
    Plan pl;
    omnicast_status_t r = make_plan(st, dt, opts, pl, src, (int64_t)count, (int64_t)count, 1);
    if (r != OMNICAST_SUCCESS) return r;
    run1d_threads(pl, (const char *)src, (char *)dst, count, nthreads(opts, count));
    return OMNICAST_SUCCESS;
}

omnicast_status_t omnicast_convert_2d(omnicast_dtype_t st, const void *src, int64_t lds,
                            omnicast_dtype_t dt, void *dst, int64_t ldd,
                            int64_t m, int64_t n, const omnicast_options_t *opts) {
    FpEnvGuard fpe;
    Geom g;
    omnicast_status_t r = geometry(opts, m, n, g);
    if (r != OMNICAST_SUCCESS) return r;
    if (g.dr == 0 || g.dc == 0) return OMNICAST_SUCCESS;
    if (!dst || (m > 0 && n > 0 && !src)) return OMNICAST_ERROR_INVALID_VALUE;
    if (lds < std::max<int64_t>(1, m) || ldd < std::max<int64_t>(1, g.dr)) return OMNICAST_ERROR_INVALID_VALUE;
    if (src == dst) return inplace_2d(st, dt, dst, lds, ldd, m, n, opts);
    Plan pl;
    r = make_plan(st, dt, opts, pl, src, lds, m, n);
    if (r != OMNICAST_SUCCESS) return r;
    const char *s = (const char *)src;
    char *d = (char *)dst;
    const bool sr = opts && opts->rounding == OMNICAST_ROUND_STOCHASTIC;
    if (m > 0 && n > 0) {
        if (!g.tr) {
            if (!sr && lds == m && ldd == m) {
                run1d_threads(pl, s, d, (size_t)m * n, nthreads(opts, (size_t)m * n));
            } else {
                const int nt = nthreads(opts, (size_t)m * n);
                #pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
                for (int64_t j = 0; j < n; j++) {
                    FpEnvGuard fpe;
                    run1d(pl, s + (size_t)j * lds * pl.si, d + (size_t)j * ldd * pl.so, (size_t)m, 0, (uint32_t)j);
                }
            }
        } else {
            const int64_t nbj = (n + TB - 1) / TB;
            const int64_t nbi = (m + TB - 1) / TB;
            const int nt = nthreads(opts, (size_t)m * n);
            #pragma omp parallel for num_threads(nt) schedule(static) collapse(2) if (nt > 1)
            for (int64_t bj = 0; bj < nbj; bj++)
                for (int64_t bi = 0; bi < nbi; bi++) {
                    FpEnvGuard fpe;
                    const int64_t i0 = bi * TB, j0 = bj * TB;
                    transpose_block(pl, s, lds, d, ldd, i0, j0,
                                    (int)std::min<int64_t>(TB, m - i0), (int)std::min<int64_t>(TB, n - j0));
                }
        }
    }
    pad_zero(d, ldd, pl.so, g.rows, g.cols, g.dr, g.dc);
    return OMNICAST_SUCCESS;
}

omnicast_status_t omnicast_convert_inplace(omnicast_dtype_t st, omnicast_dtype_t dt, void *buf, size_t count,
                                 const omnicast_options_t *opts) {
    if (count == 0) return OMNICAST_SUCCESS;
    if (!buf) return OMNICAST_ERROR_INVALID_VALUE;
    FpEnvGuard fpe;
    if (opts && (opts->flags & OMNICAST_FLAG_TRANSPOSE)) return OMNICAST_ERROR_INVALID_VALUE;
    Plan pl;
    omnicast_status_t r = make_plan(st, dt, opts, pl, buf, (int64_t)count, (int64_t)count, 1);
    if (r != OMNICAST_SUCCESS) return r;
    if (pl.memcpy_ok) return OMNICAST_SUCCESS;
    inplace_run(pl, (char *)buf, (char *)buf, count, 0, 0);
    return OMNICAST_SUCCESS;
}

omnicast_status_t omnicast_convert_inplace_2d(omnicast_dtype_t st, omnicast_dtype_t dt, void *buf, int64_t ld,
                                    int64_t m, int64_t n, const omnicast_options_t *opts) {
    FpEnvGuard fpe;
    return inplace_2d(st, dt, buf, ld, ld, m, n, opts);
}

omnicast_status_t omnicast_amax_2d(omnicast_dtype_t type, const void *src, int64_t ld, int64_t m, int64_t n, double *amax) {
    if ((unsigned)type >= OMNICAST_NUM_DTYPES || !amax || m < 0 || n < 0 || (m > 0 && ld < m))
        return OMNICAST_ERROR_INVALID_VALUE;
    *amax = 0.0;
    FpEnvGuard fpe;
    const AmaxFn f = table().amax[type];
    if (!f) return OMNICAST_ERROR_NOT_SUPPORTED;
    if (m == 0 || n == 0) return OMNICAST_SUCCESS;
    if (!src) return OMNICAST_ERROR_INVALID_VALUE;
    const size_t sz = omnicast_dtype_size(type);
    double r = 0.0;
    if (ld == m) {
        r = f(src, (size_t)m * n);
    } else {
        for (int64_t j = 0; j < n; j++) r = std::max(r, f((const char *)src + (size_t)j * ld * sz, (size_t)m));
    }
    *amax = r;
    return OMNICAST_SUCCESS;
}

omnicast_status_t omnicast_convert_scalar(omnicast_dtype_t st, const void *src, omnicast_dtype_t dt, void *dst,
                                const omnicast_options_t *opts) {
    return omnicast_convert(st, src, dt, dst, 1, opts);
}

/* Scalars */
uint16_t omnicast_fp32_to_fp16(float x) { FpEnvGuard fpe; return (uint16_t)enc_f32<FmtF16>(x, false); }
uint16_t omnicast_fp64_to_fp16(double x) { FpEnvGuard fpe; return (uint16_t)enc_f32<FmtF16>(f64_to_f32_ro(x), false); }
float    omnicast_fp16_to_fp32(uint16_t h) { FpEnvGuard fpe; return dec_f32<FmtF16>(h); }
uint16_t omnicast_fp32_to_bf16(float x) { FpEnvGuard fpe; return (uint16_t)enc_f32<FmtBF16>(x, false); }
uint16_t omnicast_fp64_to_bf16(double x) { FpEnvGuard fpe; return (uint16_t)enc_f32<FmtBF16>(f64_to_f32_ro(x), false); }
float    omnicast_bf16_to_fp32(uint16_t h) { FpEnvGuard fpe; return dec_f32<FmtBF16>(h); }
uint8_t  omnicast_fp32_to_e4m3(float x, int sat) { FpEnvGuard fpe; return (uint8_t)enc_f32<FmtE4M3>(x, sat != 0); }
uint8_t  omnicast_fp64_to_e4m3(double x, int sat) { FpEnvGuard fpe; return (uint8_t)enc_f32<FmtE4M3>(f64_to_f32_ro(x), sat != 0); }
float    omnicast_e4m3_to_fp32(uint8_t h) { FpEnvGuard fpe; return dec_f32<FmtE4M3>(h); }
uint8_t  omnicast_fp32_to_e5m2(float x, int sat) { FpEnvGuard fpe; return (uint8_t)enc_f32<FmtE5M2>(x, sat != 0); }
uint8_t  omnicast_fp64_to_e5m2(double x, int sat) { FpEnvGuard fpe; return (uint8_t)enc_f32<FmtE5M2>(f64_to_f32_ro(x), sat != 0); }
float    omnicast_e5m2_to_fp32(uint8_t h) { FpEnvGuard fpe; return dec_f32<FmtE5M2>(h); }

} /* extern "C" */
