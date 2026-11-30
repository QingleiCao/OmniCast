/**
 * @file omnicast.h
 * @brief OmniCast: fast data-type conversion on CPUs and GPUs (NVIDIA, AMD).
 *
 * One C API converts arrays and column-major matrices between
 *
 *   FP64, FP32, FP16, BF16, FP8 (E4M3, E5M2) and 8/16/32/64-bit integers
 *
 * on the host (SIMD, chosen at run time for the CPU in use) and on a GPU
 * (CUDA or HIP, asynchronous on a stream).
 *
 * Semantics (the same on every backend, bit for bit, except NaN payloads):
 *   - float -> narrower float: round to nearest even (default) or stochastic
 *     rounding (OMNICAST_ROUND_STOCHASTIC). FP64 sources are rounded once,
 *     directly to the target (no double rounding through FP32).
 *   - overflow: Inf for formats that have it (FP32, FP16, BF16, E5M2), NaN for
 *     E4M3 (which has no Inf); with OMNICAST_FLAG_SATURATE the largest finite
 *     value.
 *   - float -> integer: truncation (C cast) by default, round to nearest even
 *     with OMNICAST_ROUND_NEAREST_EVEN; always saturating, NaN -> 0.
 *   - integer -> float and widening float conversions: exact where the target
 *     can hold the value, otherwise round to nearest even.
 *
 * Matrices are column-major: element (i, j) of an m-by-n matrix with leading
 * dimension ld is at index i + j * ld, ld counted in elements of that matrix.
 *
 * Every conversion, with every option, is available out of place and in
 * place, on the host and on the GPU. In place means the result overwrites the
 * source: call the omnicast_*_inplace* functions, or pass dst == src to
 * omnicast_convert / omnicast_convert_2d (and the GPU versions). Source and
 * destination must be either identical or disjoint.
 *
 * All functions are thread-safe. GPU functions run on the current device and
 * the given stream (NULL: the default stream), and return once the work is
 * enqueued.
 *
 * Names: since 2.2.0 every name starts with omnicast_ / OMNICAST_. The
 * omc_ / OMC_ names of 2.0 and 2.1 still work, deprecated
 * (omnicast/omnicast_compat.h, included below unless OMNICAST_NO_COMPAT is
 * defined).
 */
#ifndef OMNICAST_H
#define OMNICAST_H

#include <stddef.h>
#include <stdint.h>

#define OMNICAST_VERSION_MAJOR 2
#define OMNICAST_VERSION_MINOR 2
#define OMNICAST_VERSION_PATCH 0

#ifdef __cplusplus
extern "C" {
#endif

/** Element types. FP8 types are the OCP formats (E4M3 = E4M3FN, no Inf). */
typedef enum omnicast_dtype {
    OMNICAST_FP64 = 0,
    OMNICAST_FP32,
    OMNICAST_FP16,
    OMNICAST_BF16,
    OMNICAST_FP8_E4M3,
    OMNICAST_FP8_E5M2,
    OMNICAST_INT8,
    OMNICAST_INT16,
    OMNICAST_INT32,
    OMNICAST_INT64,
    OMNICAST_UINT8,
    OMNICAST_UINT16,
    OMNICAST_UINT32,
    OMNICAST_UINT64,
    OMNICAST_NUM_DTYPES
} omnicast_dtype_t;

typedef enum omnicast_status {
    OMNICAST_SUCCESS = 0,
    OMNICAST_ERROR_INVALID_VALUE,   /**< bad argument (NULL pointer, ld < m, ...) */
    OMNICAST_ERROR_NOT_SUPPORTED,   /**< conversion/option not available (or no GPU backend built) */
    OMNICAST_ERROR_DEVICE,          /**< CUDA/HIP runtime error */
    OMNICAST_ERROR_ALLOCATION       /**< workspace allocation failed */
} omnicast_status_t;

typedef enum omnicast_round {
    OMNICAST_ROUND_DEFAULT = 0,     /**< nearest even for float targets, truncation for integer targets */
    OMNICAST_ROUND_NEAREST_EVEN,    /**< nearest even for every target */
    OMNICAST_ROUND_TOWARD_ZERO,     /**< truncation (integer targets only) */
    OMNICAST_ROUND_STOCHASTIC       /**< stochastic rounding (float targets narrower than the source);
                                         combines with every scale mode (rounds src * scale) */
} omnicast_round_t;

/** Option flags (omnicast_options_t::flags) */
#define OMNICAST_FLAG_SATURATE  0x1u  /**< clamp overflow (and +-Inf) to the largest finite value */
#define OMNICAST_FLAG_TRANSPOSE 0x2u  /**< 2-D only: dst(j, i) = cvt(src(i, j)); dst is n-by-m */

typedef enum omnicast_scale_mode {
    OMNICAST_SCALE_NONE = 0,        /**< dst = cvt(src) */
    OMNICAST_SCALE_HOST,            /**< dst = cvt(src * scale) */
    OMNICAST_SCALE_DEVICE,          /**< dst = cvt(src * scale_ptr[0]), read when the conversion runs
                                         (a device pointer for GPU calls, a host pointer for CPU calls) */
    OMNICAST_SCALE_DYNAMIC_POW2     /**< float sources, any target: s = largest power of two with
                                         s * amax(src) <= scale_max (default: the largest finite value of
                                         a float target, the largest value of an integer target);
                                         dst = cvt(src * s); writes scale_ptr[0..2] = {amax, s, 1/s}
                                         (device memory for GPU calls, host memory for CPU calls) */
} omnicast_scale_mode_t;

/**
 * Conversion options. A zero-initialized struct (or a NULL pointer) gives the
 * defaults, so C callers can write
 * `&(omnicast_options_t){ .flags = OMNICAST_FLAG_SATURATE }`.
 */
typedef struct omnicast_options {
    uint32_t              flags;        /**< OMNICAST_FLAG_* */
    omnicast_round_t      rounding;     /**< OMNICAST_ROUND_* */
    uint64_t              seed;         /**< stochastic rounding seed */
    omnicast_scale_mode_t scale_mode;   /**< OMNICAST_SCALE_* */
    float                 scale;        /**< OMNICAST_SCALE_HOST factor */
    float                *scale_ptr;    /**< OMNICAST_SCALE_DEVICE input / OMNICAST_SCALE_DYNAMIC_POW2 output */
    float                 scale_max;    /**< OMNICAST_SCALE_DYNAMIC_POW2 target (0: largest finite value of dst) */
    int64_t               dst_rows;     /**< 2-D: rows of dst to write (0: m, or n when transposed); */
    int64_t               dst_cols;     /**<   the part outside the converted matrix is set to zero */
    int                   num_threads;  /**< CPU: threads to use (0 or 1: the calling thread only) */
    void                 *workspace;    /**< GPU: optional zeroed device workspace (NULL: internal) */
    size_t                workspace_bytes;
} omnicast_options_t;

/* ------------------------------------------------------------------------ */
/* Queries                                                                   */
/* ------------------------------------------------------------------------ */

/** Bytes per element (0 if invalid). */
size_t           omnicast_dtype_size(omnicast_dtype_t t);
/** "fp64", "fp32", "fp16", "bf16", "e4m3", ... */
const char      *omnicast_dtype_name(omnicast_dtype_t t);
/** Inverse of omnicast_dtype_name, also "double", "float", "half", "int", ...;
 *  OMNICAST_NUM_DTYPES if unknown. */
omnicast_dtype_t omnicast_dtype_from_name(const char *name);
int              omnicast_dtype_is_float(omnicast_dtype_t t);
const char      *omnicast_status_string(omnicast_status_t s);
/** What failed in the last GPU call of the calling thread that returned
 *  OMNICAST_ERROR_DEVICE or OMNICAST_ERROR_ALLOCATION: the CUDA or HIP call,
 *  its error name and description, for instance
 *  "launch of k_cvt: cudaErrorLaunchOutOfResources (too many resources
 *  requested for launch)". "" until such an error occurs. Successful calls
 *  leave it as it is, so read it right after the call that failed.
 *  Since 2.1.0. */
const char      *omnicast_last_error_detail(void);
const char      *omnicast_version_string(void);

/** Name of the CPU code path in use: "avx512", "avx2", "neon", "generic". */
const char      *omnicast_cpu_isa(void);
/** Force a CPU code path by name (for testing); returns 0 on success.
 *  The OMNICAST_CPU_ISA environment variable does the same at start-up. */
int              omnicast_cpu_set_isa(const char *name);

/** GPU backend compiled in: "cuda", "hip" or "none". */
const char      *omnicast_gpu_backend(void);

/* ------------------------------------------------------------------------ */
/* Host (CPU) conversions                                                    */
/* ------------------------------------------------------------------------ */

/** dst[k] = cvt(src[k]) for k < count. dst == src converts in place. */
omnicast_status_t omnicast_convert(omnicast_dtype_t src_type, const void *src,
                                   omnicast_dtype_t dst_type, void *dst,
                                   size_t count, const omnicast_options_t *opts);

/** m-by-n column-major matrices. With OMNICAST_FLAG_TRANSPOSE dst is n-by-m.
 *  dst == src converts in place (src read with lds, the result written with
 *  ldd; see omnicast_convert_inplace_2d). */
omnicast_status_t omnicast_convert_2d(omnicast_dtype_t src_type, const void *src, int64_t lds,
                                      omnicast_dtype_t dst_type, void *dst, int64_t ldd,
                                      int64_t m, int64_t n, const omnicast_options_t *opts);

/** In place: buf holds count src_type elements on entry, count dst_type
 *  elements on exit (the buffer must be large enough for both). One pass
 *  through an L1-sized buffer, no allocation. */
omnicast_status_t omnicast_convert_inplace(omnicast_dtype_t src_type, omnicast_dtype_t dst_type,
                                           void *buf, size_t count, const omnicast_options_t *opts);

/** In place, m-by-n matrix with the same leading dimension ld (in elements of
 *  each type) before and after; buf must hold the larger of the two
 *  footprints. All options are available. When the element size changes, the
 *  rows m..ld-1 of the result are left undefined (they may hold source bytes).
 *  Without transposition or padding this is a single pass with no allocation;
 *  with OMNICAST_FLAG_TRANSPOSE or dst_rows / dst_cols the result (dr-by-dc,
 *  ld >= dr) is built in a temporary and copied back. */
omnicast_status_t omnicast_convert_inplace_2d(omnicast_dtype_t src_type, omnicast_dtype_t dst_type,
                                              void *buf, int64_t ld, int64_t m, int64_t n,
                                              const omnicast_options_t *opts);

/** Largest |src(i, j)| (NaN entries are ignored). Float types only. */
omnicast_status_t omnicast_amax_2d(omnicast_dtype_t type, const void *src, int64_t ld,
                                   int64_t m, int64_t n, double *amax);

/* ------------------------------------------------------------------------ */
/* GPU conversions (device pointers, asynchronous on `stream`)               */
/* ------------------------------------------------------------------------ */

typedef void *omnicast_stream_t;   /**< cudaStream_t or hipStream_t */

omnicast_status_t omnicast_gpu_convert(omnicast_dtype_t src_type, const void *src,
                                       omnicast_dtype_t dst_type, void *dst,
                                       size_t count, const omnicast_options_t *opts,
                                       omnicast_stream_t stream);

omnicast_status_t omnicast_gpu_convert_2d(omnicast_dtype_t src_type, const void *src, int64_t lds,
                                          omnicast_dtype_t dst_type, void *dst, int64_t ldd,
                                          int64_t m, int64_t n, const omnicast_options_t *opts,
                                          omnicast_stream_t stream);

/** Single-pass in-place conversion of a buffer (one kernel, no temporary copy
 *  of the data). Uses a small internal per-stream workspace unless
 *  opts->workspace is given (see omnicast_gpu_workspace_size). */
omnicast_status_t omnicast_gpu_convert_inplace(omnicast_dtype_t src_type, omnicast_dtype_t dst_type,
                                               void *buf, size_t count,
                                               const omnicast_options_t *opts, omnicast_stream_t stream);

/** In place for an m-by-n matrix with leading dimension ld, as
 *  omnicast_convert_inplace_2d: one ordered single-pass kernel for any ld >= m
 *  (gaps neither read nor written). With OMNICAST_FLAG_TRANSPOSE or dst_rows /
 *  dst_cols the result goes through a stream-ordered temporary
 *  (cudaMallocAsync / hipMallocAsync) and a copy back. */
omnicast_status_t omnicast_gpu_convert_inplace_2d(omnicast_dtype_t src_type, omnicast_dtype_t dst_type,
                                                  void *buf, int64_t ld, int64_t m, int64_t n,
                                                  const omnicast_options_t *opts, omnicast_stream_t stream);

/** d_amax[0] = largest |src(i, j)| as a float (device pointer). Float types only. */
omnicast_status_t omnicast_gpu_amax_2d(omnicast_dtype_t type, const void *src, int64_t ld,
                                       int64_t m, int64_t n, float *d_amax, omnicast_stream_t stream);

/** Bytes of zeroed workspace that an in-place or dynamically scaled call on
 *  `count` elements needs when the caller provides it (for a matrix, count =
 *  (n - 1) * ld + m). The workspace must be zero-filled once (e.g.
 *  cudaMemset) and must not be used by two calls that can run at the same
 *  time; OmniCast leaves it zeroed after each call. */
size_t omnicast_gpu_workspace_size(size_t count);

/** Release the internal per-stream workspaces (e.g. before a stream is destroyed). */
void   omnicast_gpu_release_workspaces(void);

/* ------------------------------------------------------------------------ */
/* Scalars (host)                                                            */
/* ------------------------------------------------------------------------ */

uint16_t omnicast_fp32_to_fp16(float x);
uint16_t omnicast_fp64_to_fp16(double x);
float    omnicast_fp16_to_fp32(uint16_t h);
uint16_t omnicast_fp32_to_bf16(float x);
uint16_t omnicast_fp64_to_bf16(double x);
float    omnicast_bf16_to_fp32(uint16_t h);
uint8_t  omnicast_fp32_to_e4m3(float x, int saturate);
uint8_t  omnicast_fp64_to_e4m3(double x, int saturate);
float    omnicast_e4m3_to_fp32(uint8_t h);
uint8_t  omnicast_fp32_to_e5m2(float x, int saturate);
uint8_t  omnicast_fp64_to_e5m2(double x, int saturate);
float    omnicast_e5m2_to_fp32(uint8_t h);

/** Convert one value; both pointers address host memory. */
omnicast_status_t omnicast_convert_scalar(omnicast_dtype_t src_type, const void *src,
                                          omnicast_dtype_t dst_type, void *dst,
                                          const omnicast_options_t *opts);

#ifdef __cplusplus
}
#endif

#ifndef OMNICAST_NO_COMPAT
#include "omnicast/omnicast_compat.h"
#endif

#endif /* OMNICAST_H */
