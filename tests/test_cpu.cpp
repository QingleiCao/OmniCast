/**
 * @file test_cpu.cpp
 * @brief Host API correctness: every type pair on every CPU code path against
 * the scalar core, 2-D layouts, transposition, padding, in place, scaling,
 * threads, and stochastic rounding against the HiCMA-X 0.2 implementation.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <typeinfo>
#include <string>
#include "omnicast/omnicast.h"
#include "../src/core/omnicast_scalar.hpp"
#include "../src/cpu/cpu_kernels.hpp"
#include "legacy_hicma_sr.h"
#include "legacy_sr_ref.h"

using namespace omnicast;

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; if (g_fail < 40) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

/* ---- reference: scalar core, element by element -------------------------- */

template <class D, class S>
static void ref_one(const void *s, void *d, const ElemOpts &o) { *(D *)d = cvt<D>(*(const S *)s, o); }

using RefFn = void (*)(const void *, void *, const ElemOpts &);
static RefFn g_ref[OMNICAST_NUM_DTYPES][OMNICAST_NUM_DTYPES];

template <class S, class D> static void reg_pair(int si, int di) { g_ref[si][di] = &ref_one<D, S>; }
template <class S> static void reg_src(int si) {
#define X(E, T) reg_pair<S, T>(si, (int)E);
    OMNICAST_FOR_EACH_TYPE(X)
#undef X
}
static void reg_all() {
#define X(E, T) reg_src<T>((int)E);
    OMNICAST_FOR_EACH_TYPE(X)
#undef X
}

/* value equality with NaN == NaN (any payload) */
static bool is_nan_bits(omnicast_dtype_t t, const void *p) {
    switch (t) {
    case OMNICAST_FP64: { double v; memcpy(&v, p, 8); return v != v; }
    case OMNICAST_FP32: { float v; memcpy(&v, p, 4); return v != v; }
    case OMNICAST_FP16: { uint16_t h; memcpy(&h, p, 2); return (h & 0x7c00) == 0x7c00 && (h & 0x3ff); }
    case OMNICAST_BF16: { uint16_t h; memcpy(&h, p, 2); return (h & 0x7f80) == 0x7f80 && (h & 0x7f); }
    case OMNICAST_FP8_E4M3: { uint8_t h = *(const uint8_t *)p; return (h & 0x7f) == 0x7f; }
    case OMNICAST_FP8_E5M2: { uint8_t h = *(const uint8_t *)p; return (h & 0x7c) == 0x7c && (h & 3); }
    default: return false;
    }
}
static bool same(omnicast_dtype_t t, const void *a, const void *b) {
    size_t sz = omnicast_dtype_size(t);
    if (!memcmp(a, b, sz)) return true;
    return is_nan_bits(t, a) && is_nan_bits(t, b);
}

/* ---- source data with edge cases ----------------------------------------- */

static std::vector<unsigned char> make_src(omnicast_dtype_t t, size_t n, std::mt19937_64 &g) {
    size_t sz = omnicast_dtype_size(t);
    std::vector<unsigned char> v(n * sz + 64);
    for (size_t k = 0; k < n; k++) {
        unsigned char *p = v.data() + k * sz;
        uint64_t r = g();
        if (t == OMNICAST_FP64) {
            double x;
            switch (r % 8) {
            case 0: x = ldexp((double)(g() >> 11) / 9007199254740992.0, (int)(g() % 40) - 20); break;
            case 1: x = ldexp((double)(g() >> 11) / 9007199254740992.0, (int)(g() % 300) - 150); break;
            case 2: { static const double sp[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 1.7976931348623157e308, 65504.0, 65520.0, 448.0, 464.0,
                       57344.0, 1e300, -1e-300, 5e-324, 3.4028234663852886e38, 3.5e38, 6.103515625e-05, 5.9604644775390625e-08,
                       127.5, -128.5, 255.5, 2147483647.5, -2147483648.7, 9.3e18, -9.3e18, 1.9e19, 4294967296.0};
                      x = sp[g() % (sizeof(sp) / sizeof(sp[0]))]; break; }
            case 3: x = (double)(int64_t)(g() % 70000) - 35000.0 + 0.5 * (double)(g() % 3); break;
            default: x = ((double)(g() >> 11) / 9007199254740992.0 - 0.5) * 8.0; break;
            }
            if (r & 0x100) x = -x;
            memcpy(p, &x, 8);
        } else if (t == OMNICAST_FP32) {
            float x;
            if (r % 4 == 0) { uint32_t u = (uint32_t)g(); memcpy(&x, &u, 4); }
            else if (r % 4 == 1) x = ldexpf((float)(g() >> 40) / 16777216.0f, (int)(g() % 60) - 30);
            else x = ((float)(g() >> 40) / 16777216.0f - 0.5f) * 1000.0f;
            memcpy(p, &x, 4);
        } else {
            memcpy(p, &r, sz);   /* every bit pattern of small floats and integers */
            if ((r >> 56) < 24) {   /* and their special codes, often */
                static const uint64_t sp16[] = {0x7c00, 0xfc00, 0x7e00, 0x7bff, 0x0001, 0x8000, 0x7f80, 0xff80, 0x7f7f, 0x0400};
                static const uint64_t sp8[]  = {0x7f, 0xff, 0x7e, 0x7c, 0xfc, 0x7b, 0x01, 0x80, 0x08, 0x04};
                uint64_t c = (sz == 2) ? sp16[(r >> 40) % 10] : (sz == 1) ? sp8[(r >> 40) % 10] : (r >> 63 ? ~0ULL : (1ULL << (8 * sz - 1)));
                memcpy(p, &c, sz);
            }
        }
    }
    return v;
}

static ElemOpts eopts(const omnicast_options_t &o) {
    return ElemOpts{(o.flags & OMNICAST_FLAG_SATURATE) != 0, o.rounding == OMNICAST_ROUND_NEAREST_EVEN};
}

/* ---- 1-D: every pair, every ISA, lengths that exercise the tails --------- */

static void test_pairs(const char *isa) {
    if (omnicast_cpu_set_isa(isa) != 0) { printf("  (ISA %s not available)\n", isa); return; }
    std::mt19937_64 g(42);
    const size_t lens[] = {1, 3, 7, 8, 15, 16, 17, 31, 33, 63, 64, 65, 127, 129, 255, 513, 1000, 4099};
    long checked = 0;
    for (int si = 0; si < OMNICAST_NUM_DTYPES; si++)
        for (int di = 0; di < OMNICAST_NUM_DTYPES; di++)
            for (int variant = 0; variant < 3; variant++) {
                omnicast_options_t o = {};
                if (variant == 1) o.flags = OMNICAST_FLAG_SATURATE;
                if (variant == 2) o.rounding = OMNICAST_ROUND_NEAREST_EVEN;
                const omnicast_dtype_t st = (omnicast_dtype_t)si, dt = (omnicast_dtype_t)di;
                const size_t ss = omnicast_dtype_size(st), ds = omnicast_dtype_size(dt);
                for (size_t n : lens) {
                    auto src = make_src(st, n, g);
                    /* misaligned source/destination too */
                    size_t off = (n % 3);
                    std::vector<unsigned char> dst(n * ds + 64, 0xcd), ref(n * ds + 64, 0xcd);
                    memmove(src.data() + off * ss, src.data(), n * ss);
                    omnicast_status_t r = omnicast_convert(st, src.data() + off * ss, dt, dst.data() + off * ds, n, &o);
                    CHECK(r == OMNICAST_SUCCESS, "%s->%s status %d", omnicast_dtype_name(st), omnicast_dtype_name(dt), r);
                    ElemOpts eo = eopts(o);
                    for (size_t k = 0; k < n; k++)
                        g_ref[si][di](src.data() + (off + k) * ss, ref.data() + (off + k) * ds, eo);
                    int bad = 0;
                    for (size_t k = 0; k < n && bad < 3; k++) {
                        if (!same(dt, dst.data() + (off + k) * ds, ref.data() + (off + k) * ds)) {
                            bad++;
                            uint64_t sb = 0, db = 0, rb = 0;
                            memcpy(&sb, src.data() + (off + k) * ss, ss);
                            memcpy(&db, dst.data() + (off + k) * ds, ds);
                            memcpy(&rb, ref.data() + (off + k) * ds, ds);
                            CHECK(false, "[%s] %s->%s v%d n=%zu k=%zu src=0x%llx got=0x%llx ref=0x%llx", isa,
                                  omnicast_dtype_name(st), omnicast_dtype_name(dt), variant, n, k,
                                  (unsigned long long)sb, (unsigned long long)db, (unsigned long long)rb);
                        }
                    }
                    /* no write past the end */
                    CHECK(dst[(off + n) * ds] == 0xcd, "%s->%s overrun", omnicast_dtype_name(st), omnicast_dtype_name(dt));
                    checked += n;
                }
            }
    printf("  [%s] all %d pairs x 3 option sets: %ld elements checked\n", isa, OMNICAST_NUM_DTYPES * OMNICAST_NUM_DTYPES, checked);
}

/* ---- stochastic rounding vs HiCMA-X 0.2 ---------------------------------- */

static void test_sr() {
    std::mt19937_64 g(9);
    const int m = 37, n = 23, ld = 41;
    std::vector<double> A(ld * n);
    for (auto &x : A) x = ldexp((double)(g() >> 11) / 9007199254740992.0 - 0.5, (int)(g() % 40) - 25);
    A[0] = 1.0 / 3.0; A[1] = 65504.0; A[2] = 65510.0; A[3] = 1e-9; A[4] = -2.5e-6; A[5] = 0.0; A[6] = -0.0;
    const uint64_t seed = 0x1234abcdULL;
    omnicast_options_t o = {};
    o.rounding = OMNICAST_ROUND_STOCHASTIC;
    o.seed = seed;
    /* FP64 -> FP32: HiCMA-X double2float_round_CPU */
    std::vector<float> got(ld * n, 0.f), ref(ld * n, 0.f);
    omnicast_status_t r = omnicast_convert_2d(OMNICAST_FP64, A.data(), ld, OMNICAST_FP32, got.data(), ld, m, n, &o);
    CHECK(r == OMNICAST_SUCCESS, "SR d2s status %d", r);
    legacy_double2float_round_CPU(m, n, A.data(), ld, ref.data(), ld, seed);
    int bad = 0;
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++)
        if (memcmp(&got[j * ld + i], &ref[j * ld + i], 4)) bad++;
    CHECK(bad == 0, "SR fp64->fp32 differs from HiCMA-X at %d entries", bad);
    /* FP64/FP32 -> FP16: HiCMA-X stochastic_rounding_fp16 (GPU code, ported) */
    std::vector<uint16_t> h(ld * n), hr(ld * n);
    r = omnicast_convert_2d(OMNICAST_FP64, A.data(), ld, OMNICAST_FP16, h.data(), ld, m, n, &o);
    CHECK(r == OMNICAST_SUCCESS, "SR d2h status %d", r);
    bad = 0;
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) {
        double v = A[j * ld + i];
        uint64_t bits; memcpy(&bits, &v, 8);
        uint16_t e = legacy_sr_fp16(v, legacy_sr_u01(i, j, seed, bits));
        if (e != h[j * ld + i]) bad++;
    }
    CHECK(bad == 0, "SR fp64->fp16 differs from HiCMA-X at %d entries", bad);
    std::vector<float> S(ld * n);
    for (int k = 0; k < ld * n; k++) S[k] = (float)A[k];
    r = omnicast_convert_2d(OMNICAST_FP32, S.data(), ld, OMNICAST_FP16, h.data(), ld, m, n, &o);
    bad = 0;
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) {
        float v = S[j * ld + i];
        uint32_t b32; memcpy(&b32, &v, 4);
        uint16_t e = legacy_sr_fp16((double)v, legacy_sr_u01(i, j, seed, (uint64_t)b32));
        if (e != h[j * ld + i]) bad++;
    }
    CHECK(bad == 0, "SR fp32->fp16 differs from HiCMA-X at %d entries", bad);
    /* unbiasedness: mean of SR(1/3 + tiny) over many seeds */
    double acc = 0; const int T = 200000;
    std::vector<double> one(T, 1.0 / 3.0); std::vector<uint16_t> oh(T);
    o.seed = 77;
    omnicast_convert(OMNICAST_FP64, one.data(), OMNICAST_FP16, oh.data(), T, &o);
    for (int k = 0; k < T; k++) acc += omnicast_fp16_to_fp32(oh[k]);
    acc /= T;
    CHECK(fabs(acc - 1.0 / 3.0) < 2e-6, "SR mean %.9f vs %.9f", acc, 1.0 / 3.0);
    /* SR for the other targets: every result is one of the two neighbours */
    for (omnicast_dtype_t dt : {OMNICAST_BF16, OMNICAST_FP8_E4M3, OMNICAST_FP8_E5M2}) {
        const size_t ds = omnicast_dtype_size(dt);
        const uint32_t magmask = (dt == OMNICAST_BF16) ? 0x7fff : 0x7f;
        std::vector<uint8_t> out(ld * n * 2);
        o.seed = seed;
        r = omnicast_convert_2d(OMNICAST_FP64, A.data(), ld, dt, out.data(), ld, m, n, &o);
        CHECK(r == OMNICAST_SUCCESS, "SR fp64->%s status %d", omnicast_dtype_name(dt), r);
        auto dec = [&](uint32_t c) { float f; omnicast_convert(dt, &c, OMNICAST_FP32, &f, 1, nullptr); return (double)f; };
        bad = 0;
        for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) {
            const double a = fabs(A[j * ld + i]);
            uint32_t c = 0; memcpy(&c, out.data() + (j * ld + i) * ds, ds);
            c &= magmask;
            const double v = dec(c);
            /* no representable value strictly between v and a */
            if (v < a && c + 1 <= magmask && dec(c + 1) < a) bad++;
            if (v > a && c > 0 && dec(c - 1) > a) bad++;
        }
        CHECK(bad == 0, "SR fp64->%s: %d results not adjacent", omnicast_dtype_name(dt), bad);
    }
    printf("  stochastic rounding: bit-identical to HiCMA-X 0.2 (fp64->fp32, fp64->fp16, fp32->fp16), unbiased\n");
}

/* ---- 2-D, transposition, padding ----------------------------------------- */

/* The integer stochastic rounding of omnicast_scalar.hpp against the floating-
 * point form it replaced (tests/legacy_sr_ref.h), on every SR pair: random
 * values over the whole exponent range (target subnormals, the overflow
 * region, NaN, Inf, signed zeros), random positions and seeds, both
 * saturation modes, and every FP32 bit pattern with a stride of 61. */
template <class D, class S>
static long sr_ref_pair(const S *v, size_t n, std::mt19937_64 &g) {
    long bad = 0;
    for (int sat = 0; sat < 2; sat++) {
        const ElemOpts o{sat != 0, false};
        for (size_t k = 0; k < n; k++) {
            const uint32_t i = (uint32_t)g(), j = (uint32_t)g();
            const uint64_t seed = g();
            const D a = SR<D, S>::go(v[k], i, j, seed, o);
            const D b = ref::SR<D, S>::go(v[k], i, j, seed, o);
            if (memcmp(&a, &b, sizeof(D))) {
                if (bad < 3) {
                    double x = (double)Src<S>::get(v[k]);
                    uint64_t ua = 0, ub = 0; memcpy(&ua, &a, sizeof(D)); memcpy(&ub, &b, sizeof(D));
                    printf("  SR %s <- %s, x = %a sat %d: 0x%llx, reference 0x%llx\n", typeid(D).name(), typeid(S).name(),
                           x, sat, (unsigned long long)ua, (unsigned long long)ub);
                }
                bad++;
            }
        }
    }
    return bad;
}

static void test_sr_integer_core() {
    std::mt19937_64 g(99);
    const size_t N = 1 << 21;
    std::vector<double> d(N);
    std::vector<float> f(N);
    for (size_t k = 0; k < N; k++) {
        const uint64_t r = g();
        double x;
        switch (r % 7) {
        case 0: x = ldexp((double)(g() >> 11) / 9007199254740992.0, (int)(g() % 2200) - 1100); break;  /* any exponent */
        case 1: x = ldexp((double)(g() >> 11) / 9007199254740992.0, (int)(g() % 60) - 40); break;
        case 2: { static const double sp[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 65504.0, 65519.99, 65520.0, 448.0,
                   464.0, 480.0, 57344.0, 61440.0, 3.4028234663852886e38, 3.4028235677973366e38, 1e39, 5.96e-8,
                   2.98e-8, 1.4e-45, 7e-46, 1.1754943508222875e-38, 1.9531250e-03, 1.52587890625e-05, 6.103515625e-05};
                  x = sp[g() % (sizeof(sp) / sizeof(sp[0]))]; break; }
        case 3: { uint64_t b = g(); memcpy(&x, &b, 8); break; }                                         /* any pattern */
        case 4: x = (double)(float)ldexp((double)(g() >> 40), (int)(g() % 300) - 170); break;            /* FP32 values */
        default: x = ((double)(g() >> 11) / 9007199254740992.0 - 0.5) * 1000.0; break;
        }
        if (r & 0x100) x = -x;
        d[k] = x;
        f[k] = (float)x;
        if ((r >> 12) % 5 == 0) { uint32_t b = (uint32_t)g(); memcpy(&f[k], &b, 4); }
    }
    std::vector<f16> h(N);
    std::vector<bf16> bh(N);
    for (size_t k = 0; k < N; k++) { h[k].bits = (uint16_t)g(); bh[k].bits = (uint16_t)g(); }
    long bad = 0;
    bad += sr_ref_pair<float, double>(d.data(), N, g);
    bad += sr_ref_pair<f16, double>(d.data(), N, g);
    bad += sr_ref_pair<bf16, double>(d.data(), N, g);
    bad += sr_ref_pair<e4m3, double>(d.data(), N, g);
    bad += sr_ref_pair<e5m2, double>(d.data(), N, g);
    bad += sr_ref_pair<f16, float>(f.data(), N, g);
    bad += sr_ref_pair<bf16, float>(f.data(), N, g);
    bad += sr_ref_pair<e4m3, float>(f.data(), N, g);
    bad += sr_ref_pair<e5m2, float>(f.data(), N, g);
    bad += sr_ref_pair<e4m3, f16>(h.data(), N, g);
    bad += sr_ref_pair<e5m2, f16>(h.data(), N, g);
    bad += sr_ref_pair<e4m3, bf16>(bh.data(), N, g);
    bad += sr_ref_pair<e5m2, bf16>(bh.data(), N, g);
    /* every FP32 pattern with a stride of 61 (70M values) into FP16 and E4M3 */
    std::vector<float> all;
    all.reserve((1ull << 32) / 61 + 1);
    for (uint64_t b = 0; b < (1ull << 32); b += 61) { float x; uint32_t u = (uint32_t)b; memcpy(&x, &u, 4); all.push_back(x); }
    bad += sr_ref_pair<f16, float>(all.data(), all.size(), g);
    bad += sr_ref_pair<e4m3, float>(all.data(), all.size(), g);
    CHECK(bad == 0, "integer stochastic rounding differs from the floating-point form at %ld values", bad);
    printf("  stochastic rounding: integer core = floating-point form on %zu values x 13 pairs + %zu FP32 patterns x 2, both saturation modes\n",
           2 * N, 2 * all.size());
}

static void test_2d() {
    std::mt19937_64 g(5);
    const omnicast_dtype_t pairs[][2] = {{OMNICAST_FP64, OMNICAST_FP32}, {OMNICAST_FP64, OMNICAST_FP8_E4M3}, {OMNICAST_FP32, OMNICAST_FP16},
                                    {OMNICAST_FP16, OMNICAST_FP64}, {OMNICAST_FP32, OMNICAST_FP8_E4M3}, {OMNICAST_FP16, OMNICAST_FP8_E5M2},
                                    {OMNICAST_FP32, OMNICAST_INT8}, {OMNICAST_INT32, OMNICAST_FP64}, {OMNICAST_FP64, OMNICAST_FP64}};
    int cases = 0;
    for (auto &pr : pairs) {
        const omnicast_dtype_t st = pr[0], dt = pr[1];
        const size_t ss = omnicast_dtype_size(st), ds = omnicast_dtype_size(dt);
        for (int tr = 0; tr < 2; tr++)
            for (int pad = 0; pad < 2; pad++)
                for (int m : {1, 5, 64, 70, 131}) for (int n : {1, 3, 64, 77}) {
                    const int lds = m + (int)(g() % 5);
                    const int rows = tr ? n : m, cols = tr ? m : n;
                    const int dr = rows + (pad ? 3 : 0), dc = cols + (pad ? 2 : 0);
                    const int ldd = dr + (int)(g() % 4);
                    auto src = make_src(st, (size_t)lds * n, g);
                    std::vector<unsigned char> dst((size_t)ldd * dc * ds + 16, 0xab), ref((size_t)ldd * dc * ds + 16, 0xab);
                    omnicast_options_t o = {};
                    o.flags = (tr ? OMNICAST_FLAG_TRANSPOSE : 0) | OMNICAST_FLAG_SATURATE;
                    if (pad) { o.dst_rows = dr; o.dst_cols = dc; }
                    omnicast_status_t r = omnicast_convert_2d(st, src.data(), lds, dt, dst.data(), ldd, m, n, &o);
                    CHECK(r == OMNICAST_SUCCESS, "2d status %d", r);
                    ElemOpts eo{true, false};
                    for (int j = 0; j < dc; j++) for (int i = 0; i < dr; i++) {
                        unsigned char *rp = ref.data() + ((size_t)j * ldd + i) * ds;
                        int si_ = tr ? j : i, sj = tr ? i : j;   /* source (row, col) */
                        if (si_ < m && sj < n) g_ref[st][dt](src.data() + ((size_t)sj * lds + si_) * ss, rp, eo);
                        else memset(rp, 0, ds);
                    }
                    int bad = 0;
                    for (int j = 0; j < dc; j++) for (int i = 0; i < dr; i++)
                        if (!same(dt, dst.data() + ((size_t)j * ldd + i) * ds, ref.data() + ((size_t)j * ldd + i) * ds)) bad++;
                    /* rows between dr and ldd are untouched */
                    for (int j = 0; j < dc; j++) for (int i = dr; i < ldd; i++)
                        if (dst[((size_t)j * ldd + i) * ds] != 0xab) bad++;
                    CHECK(bad == 0, "2d %s->%s tr=%d pad=%d m=%d n=%d: %d bad", omnicast_dtype_name(st), omnicast_dtype_name(dt), tr, pad, m, n, bad);
                    cases++;
                }
    }
    printf("  2-D / transpose / padding: %d cases\n", cases);
}

/* ---- in place -------------------------------------------------------------- */

static void test_inplace() {
    std::mt19937_64 g(11);
    int cases = 0;
    for (int si = 0; si < OMNICAST_NUM_DTYPES; si++) for (int di = 0; di < OMNICAST_NUM_DTYPES; di++) {
        const omnicast_dtype_t st = (omnicast_dtype_t)si, dt = (omnicast_dtype_t)di;
        const size_t ss = omnicast_dtype_size(st), ds = omnicast_dtype_size(dt), mx = ss > ds ? ss : ds;
        for (size_t n : {1, 7, 1000, 1024, 1025, 5000}) {
            auto src = make_src(st, n, g);
            std::vector<unsigned char> buf(n * mx + 16), ref(n * ds + 16);
            memcpy(buf.data(), src.data(), n * ss);
            omnicast_convert(st, src.data(), dt, ref.data(), n, nullptr);
            omnicast_status_t r = omnicast_convert_inplace(st, dt, buf.data(), n, nullptr);
            CHECK(r == OMNICAST_SUCCESS, "inplace status %d", r);
            int bad = 0;
            for (size_t k = 0; k < n; k++) if (!same(dt, buf.data() + k * ds, ref.data() + k * ds)) bad++;
            CHECK(bad == 0, "inplace %s->%s n=%zu: %d bad", omnicast_dtype_name(st), omnicast_dtype_name(dt), n, bad);
            cases++;
        }
        /* 2-D with ld > m: the rows between m and ld keep their bytes in neither layout, only the matrix counts */
        const int m = 300, n2 = 9, ld = 333;
        auto src = make_src(st, (size_t)ld * n2, g);
        std::vector<unsigned char> buf((size_t)ld * n2 * mx + 16), ref((size_t)ld * n2 * ds + 16);
        memcpy(buf.data(), src.data(), (size_t)ld * n2 * ss);
        omnicast_convert_2d(st, src.data(), ld, dt, ref.data(), ld, m, n2, nullptr);
        omnicast_status_t r = omnicast_convert_inplace_2d(st, dt, buf.data(), ld, m, n2, nullptr);
        CHECK(r == OMNICAST_SUCCESS, "inplace2d status %d", r);
        int bad = 0;
        for (int j = 0; j < n2; j++) for (int i = 0; i < m; i++)
            if (!same(dt, buf.data() + ((size_t)j * ld + i) * ds, ref.data() + ((size_t)j * ld + i) * ds)) bad++;
        CHECK(bad == 0, "inplace2d %s->%s: %d bad", omnicast_dtype_name(st), omnicast_dtype_name(dt), bad);
        cases++;
    }
    /* in place with stochastic rounding equals out of place */
    {
        const int m = 50, n = 20;
        std::vector<double> A(m * n); for (auto &x : A) x = (double)(g() % 100000) / 7777.0;
        std::vector<float> ref(m * n);
        omnicast_options_t o = {}; o.rounding = OMNICAST_ROUND_STOCHASTIC; o.seed = 3;
        omnicast_convert_2d(OMNICAST_FP64, A.data(), m, OMNICAST_FP32, ref.data(), m, m, n, &o);
        omnicast_convert_inplace_2d(OMNICAST_FP64, OMNICAST_FP32, A.data(), m, m, n, &o);
        CHECK(!memcmp(A.data(), ref.data(), sizeof(float) * m * n), "inplace SR differs");
    }
    printf("  in place (1-D and 2-D, every pair): %d cases\n", cases);
}

/* ---- scaling, amax, threads, scalars, errors ------------------------------ */

static void test_misc() {
    std::mt19937_64 g(13);
    const int n = 10000;
    std::vector<double> A(n);
    for (auto &x : A) x = ((double)(g() >> 11) / 9007199254740992.0 - 0.5) * 1e-3;
    A[17] = -3.75e-3;
    double amax = 0;
    CHECK(omnicast_amax_2d(OMNICAST_FP64, A.data(), n, n, 1, &amax) == OMNICAST_SUCCESS && amax == 3.75e-3, "amax %g", amax);
    float sc[3] = {0, 0, 0};
    omnicast_options_t o = {};
    o.scale_mode = OMNICAST_SCALE_DYNAMIC_POW2; o.scale_ptr = sc; o.flags = OMNICAST_FLAG_SATURATE;
    std::vector<uint8_t> q(n), q2(n);
    CHECK(omnicast_convert(OMNICAST_FP64, A.data(), OMNICAST_FP8_E4M3, q.data(), n, &o) == OMNICAST_SUCCESS, "dyn scale");
    CHECK(sc[0] == (float)3.75e-3 && sc[1] == 65536.0f && sc[2] == 1.0f / 65536.0f, "dyn scale %g %g %g", sc[0], sc[1], sc[2]);
    omnicast_options_t h = {}; h.scale_mode = OMNICAST_SCALE_HOST; h.scale = 65536.0f; h.flags = OMNICAST_FLAG_SATURATE;
    omnicast_convert(OMNICAST_FP64, A.data(), OMNICAST_FP8_E4M3, q2.data(), n, &h);
    CHECK(!memcmp(q.data(), q2.data(), n), "dynamic and host scale differ");
    int zeros = 0; for (auto c : q) zeros += ((c & 0x7f) == 0);
    CHECK(zeros < n / 100, "scaled fp8 has %d zeros", zeros);
    /* threads give the same bits */
    std::vector<float> f1(n), f2(n);
    omnicast_options_t t8 = {}; t8.num_threads = 8;
    omnicast_convert(OMNICAST_FP64, A.data(), OMNICAST_FP32, f1.data(), n, nullptr);
    omnicast_convert(OMNICAST_FP64, A.data(), OMNICAST_FP32, f2.data(), n, &t8);
    CHECK(!memcmp(f1.data(), f2.data(), 4 * n), "threads differ");
    /* scalars */
    CHECK(omnicast_fp32_to_fp16(1.0f) == 0x3c00 && omnicast_fp16_to_fp32(0x3c00) == 1.0f, "scalar fp16");
    CHECK(omnicast_fp32_to_bf16(1.0f) == 0x3f80 && omnicast_fp64_to_e4m3(448.0, 0) == 0x7e && omnicast_fp64_to_e4m3(500.0, 1) == 0x7e, "scalar small");
    CHECK(omnicast_fp64_to_e4m3(500.0, 0) == 0x7f && omnicast_fp32_to_e5m2(1e6f, 0) == 0x7c && omnicast_e5m2_to_fp32(0x3c) == 1.0f, "scalar fp8");
    /* names */
    CHECK(omnicast_dtype_from_name("double") == OMNICAST_FP64 && omnicast_dtype_from_name("half") == OMNICAST_FP16 &&
          omnicast_dtype_from_name("e4m3") == OMNICAST_FP8_E4M3 && omnicast_dtype_from_name("bogus") == OMNICAST_NUM_DTYPES, "names");
    /* errors */
    CHECK(omnicast_convert(OMNICAST_FP64, nullptr, OMNICAST_FP32, f1.data(), 4, nullptr) == OMNICAST_ERROR_INVALID_VALUE, "null");
    CHECK(omnicast_convert_2d(OMNICAST_FP64, A.data(), 2, OMNICAST_FP32, f1.data(), 4, 4, 4, nullptr) == OMNICAST_ERROR_INVALID_VALUE, "lds < m");
    omnicast_options_t bad = {}; bad.rounding = OMNICAST_ROUND_STOCHASTIC;
    CHECK(omnicast_convert(OMNICAST_FP32, f1.data(), OMNICAST_FP64, A.data(), 4, &bad) == OMNICAST_ERROR_NOT_SUPPORTED, "SR widening");
    printf("  scaling, amax, threads, scalars, errors: ok\n");
}

/* The SIMD FP8 encoders (AVX2: F16C rounding to odd, then the 16-bit
 * pattern) against the scalar core: every FP32 pattern with a stride of 47
 * (OMNICAST_TEST_FP8_STRIDE=1: all of them, about 4 minutes per ISA), every
 * FP16 and BF16 pattern, both formats and saturation modes, and FP64 values
 * around the FP8 range. */
static void test_fp8_encoders(const char *isa) {
    if (omnicast_cpu_set_isa(isa) != 0) { printf("  (ISA %s not available)\n", isa); return; }
    long checked = 0;
    const char *se = getenv("OMNICAST_TEST_FP8_STRIDE");
    const uint64_t stride = (se && atoi(se) > 0) ? (uint64_t)atoi(se) : 47;
    const size_t B = 1u << 22;
    std::vector<float> x(B);
    std::vector<uint8_t> got(B);
    for (omnicast_dtype_t dt : {OMNICAST_FP8_E4M3, OMNICAST_FP8_E5M2})
    for (int sat = 0; sat < 2; sat++) {
        omnicast_options_t o = {}; if (sat) o.flags = OMNICAST_FLAG_SATURATE;
        for (uint64_t b0 = 0; b0 < (1ull << 32); b0 += stride * (uint64_t)B) {
            size_t n = 0;
            for (uint64_t b = b0; b < (1ull << 32) && n < B; b += stride, n++) { uint32_t u = (uint32_t)b; memcpy(&x[n], &u, 4); }
            omnicast_convert(OMNICAST_FP32, x.data(), dt, got.data(), n, &o);
            for (size_t q = 0; q < n; q++) {
                const uint8_t ref = (dt == OMNICAST_FP8_E4M3) ? omnicast_fp32_to_e4m3(x[q], sat) : omnicast_fp32_to_e5m2(x[q], sat);
                if (got[q] != ref) {
                    uint32_t u; memcpy(&u, &x[q], 4);
                    CHECK(false, "[%s] fp32 0x%08x -> %s sat %d: got 0x%02x ref 0x%02x", isa, u, omnicast_dtype_name(dt), sat, got[q], ref);
                    break;
                }
            }
            checked += (long)n;
        }
        for (omnicast_dtype_t st : {OMNICAST_FP16, OMNICAST_BF16}) {
            std::vector<uint16_t> h(65536);
            std::vector<float> f(65536);
            for (uint32_t q = 0; q < 65536; q++) h[q] = (uint16_t)q;
            omnicast_convert(st, h.data(), OMNICAST_FP32, f.data(), 65536, nullptr);      /* exact */
            std::vector<uint8_t> g8(65536);
            omnicast_convert(st, h.data(), dt, g8.data(), 65536, &o);
            for (uint32_t q = 0; q < 65536; q++) {
                const uint8_t ref = (dt == OMNICAST_FP8_E4M3) ? omnicast_fp32_to_e4m3(f[q], sat) : omnicast_fp32_to_e5m2(f[q], sat);
                if (g8[q] != ref) { CHECK(false, "[%s] %s 0x%04x -> %s sat %d", isa, omnicast_dtype_name(st), q, omnicast_dtype_name(dt), sat); break; }
            }
            checked += 65536;
        }
        std::mt19937_64 g(5);
        std::vector<double> d(B);
        for (auto &v : d) { uint64_t z = g(); z = (z & 0x800fffffffffffffull) | ((uint64_t)(1023 - 30 + (int)((z >> 52) % 52)) << 52); memcpy(&v, &z, 8); }
        const double sp[] = {NAN, -NAN, INFINITY, -INFINITY, 0.0, -0.0, 1e300, -1e300, 1e-300, -1e-300, 3.5e38, 6.9e38,
                             448.0, 464.0, 463.99999999999994, 464.00000000000006, 57344.0, 61440.0, 61439.999999999993,
                             0x1p-10, 0x1.0000000000001p-10, 0x1p-17, 0x1.0000000000001p-17, 1.4e-45, 1e-46};
        for (size_t q = 0; q < sizeof sp / sizeof sp[0]; q++) d[q * 17] = sp[q];
        omnicast_convert(OMNICAST_FP64, d.data(), dt, got.data(), B, &o);
        for (size_t q = 0; q < B; q++) {
            const uint8_t ref = (dt == OMNICAST_FP8_E4M3) ? omnicast_fp64_to_e4m3(d[q], sat) : omnicast_fp64_to_e5m2(d[q], sat);
            if (got[q] != ref) { CHECK(false, "[%s] fp64 %a -> %s sat %d", isa, d[q], omnicast_dtype_name(dt), sat); break; }
        }
        checked += (long)B;
    }
    printf("  [%s] FP8 encoders: %ld values checked\n", isa, checked);
}

/* Results must not depend on the caller's floating-point environment: run
 * each case in the default environment, then with FTZ, DAZ and rounding
 * toward zero set in this thread and in the OpenMP threads, and compare the
 * bits. */
#if defined(__SSE2__)
#include <xmmintrin.h>
static void set_fp_env(unsigned int csr) {
    _mm_setcsr(csr);
#if defined(_OPENMP)
    #pragma omp parallel num_threads(8)
    _mm_setcsr(csr);
#endif
}

static void test_fp_env() {
    const unsigned int def = 0x1F80u, hostile = 0x1F80u | 0x8000u | 0x0040u | 0x6000u;  /* FTZ, DAZ, toward zero */
    std::mt19937_64 g(7);
    /* values around the FP32 / BF16 subnormal range, FP16/FP8 halfway cases and ordinary numbers */
    const size_t N = 200000;   /* enough for 4 OpenMP threads (32K elements each) */
    std::vector<double> d(N);
    std::vector<float> f(N);
    for (size_t i = 0; i < N; i++) {
        const int e = (int)(g() % 7);
        const double u = std::ldexp((double)(g() >> 11), -53) * ((g() & 1) ? 1 : -1);
        d[i] = e == 0 ? u * 0x1p-127 : e == 1 ? u * 0x1p-140 : e == 2 ? u * 0x1p-14 : e == 3 ? u * 0x1p-20 : u * 300.0;
        uint32_t b = (uint32_t)g();
        if (e < 2) b &= 0x807FFFFFu;          /* FP32 subnormal sources */
        memcpy(&f[i], &b, 4);
        if (std::isnan(f[i])) f[i] = 1.0f;
    }
    struct Case { omnicast_dtype_t st, dt; int opt; };
    const Case cases[] = {
        {OMNICAST_FP64, OMNICAST_FP32, 0}, {OMNICAST_FP64, OMNICAST_FP32, 1}, {OMNICAST_FP64, OMNICAST_FP32, 2}, {OMNICAST_FP64, OMNICAST_FP16, 0},
        {OMNICAST_FP64, OMNICAST_FP16, 1}, {OMNICAST_FP64, OMNICAST_BF16, 0}, {OMNICAST_FP64, OMNICAST_FP8_E4M3, 3}, {OMNICAST_FP64, OMNICAST_FP8_E5M2, 4},
        {OMNICAST_FP64, OMNICAST_INT32, 5}, {OMNICAST_FP32, OMNICAST_FP64, 0}, {OMNICAST_FP32, OMNICAST_BF16, 0}, {OMNICAST_FP32, OMNICAST_FP16, 2},
        {OMNICAST_FP32, OMNICAST_FP8_E4M3, 4}, {OMNICAST_FP32, OMNICAST_INT16, 5},
    };
    long checked = 0;
    for (const char *isa : {"generic", "avx2", "avx512"}) {
        if (omnicast_cpu_set_isa(isa) != 0) continue;
        for (const Case &c : cases) {
            for (int layout = 0; layout < 5; layout++) {   /* 1-D, 1-D threads, 2-D ld, 2-D transposed, in place */
                omnicast_options_t o;
                memset(&o, 0, sizeof o);
                if (c.opt == 1) { o.scale_mode = OMNICAST_SCALE_HOST; o.scale = 0.3f; }
                if (c.opt == 2) { o.rounding = OMNICAST_ROUND_STOCHASTIC; o.seed = 11; }
                if (c.opt == 3) { o.flags = OMNICAST_FLAG_SATURATE; o.scale_mode = OMNICAST_SCALE_HOST; o.scale = 1e30f; }
                if (c.opt == 4) { static float sc[3]; o.flags = OMNICAST_FLAG_SATURATE; o.scale_mode = OMNICAST_SCALE_DYNAMIC_POW2; o.scale_ptr = sc; }
                if (c.opt == 5) o.rounding = OMNICAST_ROUND_NEAREST_EVEN;
                const void *src = (c.st == OMNICAST_FP64) ? (const void *)d.data() : (const void *)f.data();
                const size_t ss = omnicast_dtype_size(c.st), ds = omnicast_dtype_size(c.dt);
                const int64_t m = 300, ld = 317, n = (int64_t)(N / ld);
                std::vector<unsigned char> out[2];
                for (int pass = 0; pass < 2; pass++) {
                    std::vector<unsigned char> &r = out[pass];
                    r.assign(N * std::max(ss, ds), 0);
                    set_fp_env(pass ? hostile : def);
                    omnicast_status_t st = OMNICAST_SUCCESS;
                    switch (layout) {
                    case 0: st = omnicast_convert(c.st, src, c.dt, r.data(), 4096, &o); break;
                    case 1: o.num_threads = 4; st = omnicast_convert(c.st, src, c.dt, r.data(), N, &o); break;
                    case 2: o.num_threads = 4; st = omnicast_convert_2d(c.st, src, ld, c.dt, r.data(), ld, m, n, &o); break;
                    case 3: { omnicast_options_t t = o; t.flags |= OMNICAST_FLAG_TRANSPOSE; t.num_threads = 4;
                              st = omnicast_convert_2d(c.st, src, ld, c.dt, r.data(), n, m, n, &t); break; }
                    case 4: memcpy(r.data(), src, N * ss);
                            st = omnicast_convert_inplace_2d(c.st, c.dt, r.data(), ld, m, n, &o); break;
                    }
                    set_fp_env(def);
                    if (st == OMNICAST_ERROR_NOT_SUPPORTED) break;
                    CHECK(st == OMNICAST_SUCCESS, "[%s] fp env %s->%s layout %d status %d", isa,
                          omnicast_dtype_name(c.st), omnicast_dtype_name(c.dt), layout, st);
                }
                if (out[1].empty() || out[0].size() != out[1].size()) continue;
                const bool same_bits = memcmp(out[0].data(), out[1].data(), out[0].size()) == 0;
                CHECK(same_bits, "[%s] %s->%s option %d layout %d: results change with FTZ/DAZ/rounding mode", isa,
                      omnicast_dtype_name(c.st), omnicast_dtype_name(c.dt), c.opt, layout);
                checked++;
            }
        }
        /* amax of a subnormal-only array */
        double a[2];
        for (int pass = 0; pass < 2; pass++) {
            set_fp_env(pass ? hostile : def);
            omnicast_amax_2d(OMNICAST_FP32, f.data(), 64, 64, 1, &a[pass]);
            set_fp_env(def);
        }
        CHECK(a[0] == a[1], "[%s] amax changes with FTZ/DAZ: %a vs %a", isa, a[0], a[1]);
    }
    /* scalars */
    for (size_t i = 0; i < 4096; i++) {
        uint32_t r0[6], r1[6];
        for (int pass = 0; pass < 2; pass++) {
            uint32_t *r = pass ? r1 : r0;
            set_fp_env(pass ? hostile : def);
            r[0] = omnicast_fp64_to_bf16(d[i]); r[1] = omnicast_fp32_to_bf16(f[i]); r[2] = omnicast_fp64_to_fp16(d[i]);
            r[3] = omnicast_fp64_to_e4m3(d[i], 1); r[4] = omnicast_fp32_to_e5m2(f[i], 0);
            const float x = omnicast_bf16_to_fp32((uint16_t)r[1]); memcpy(&r[5], &x, 4);
            set_fp_env(def);
        }
        CHECK(!memcmp(r0, r1, sizeof r0), "scalar conversions of %a / %a change with FTZ/DAZ", d[i], (double)f[i]);
    }
    printf("  floating-point environment (FTZ, DAZ, toward zero; caller and OpenMP threads): %ld cases\n", checked);
}
#else
static void test_fp_env() {}
#endif

int main() {
    reg_all();
    const char *isa0 = omnicast_cpu_isa();
    printf("OmniCast %s, CPU path %s, GPU backend %s\n", omnicast_version_string(), isa0, omnicast_gpu_backend());
    for (const char *isa : {"generic", "avx2", "avx512"}) test_pairs(isa);
    for (const char *isa : {"avx2", "avx512"}) test_fp8_encoders(isa);
    omnicast_cpu_set_isa(isa0);
    test_sr();
    test_sr_integer_core();
    test_2d();
    test_inplace();
    test_misc();
    test_fp_env();
    printf(g_fail ? "FAILED (%d)\n" : "PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
