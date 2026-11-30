/**
 * @file omnicast_compat.h
 * @brief The omc_ / OMC_ names of OmniCast 2.0 and 2.1, deprecated since 2.2.0.
 *
 * Each old name is the new omnicast_ / OMNICAST_ name: the types are
 * typedefs, the constants macros, and the functions are kept in the library
 * (thin wrappers), so code and binaries built against 2.1 keep working. Using
 * an old type or function gives a deprecation warning. omnicast.h includes
 * this file unless OMNICAST_NO_COMPAT is defined; define it to make sure a
 * code base uses the new names only. To be removed in OmniCast 3.0.
 */
#ifndef OMNICAST_COMPAT_H
#define OMNICAST_COMPAT_H

#include "omnicast/omnicast.h"

#if defined(__GNUC__) || defined(__clang__)
#define OMNICAST_DEPRECATED(new_name) __attribute__((deprecated("use " #new_name)))
#elif defined(_MSC_VER)
#define OMNICAST_DEPRECATED(new_name) __declspec(deprecated("use " #new_name))
#else
#define OMNICAST_DEPRECATED(new_name)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Types */
typedef omnicast_dtype_t omc_dtype_t OMNICAST_DEPRECATED(omnicast_dtype_t);
typedef omnicast_status_t omc_status_t OMNICAST_DEPRECATED(omnicast_status_t);
typedef omnicast_round_t omc_round_t OMNICAST_DEPRECATED(omnicast_round_t);
typedef omnicast_scale_mode_t omc_scale_mode_t OMNICAST_DEPRECATED(omnicast_scale_mode_t);
typedef omnicast_options_t omc_options_t OMNICAST_DEPRECATED(omnicast_options_t);
typedef omnicast_stream_t omc_stream_t OMNICAST_DEPRECATED(omnicast_stream_t);

/* Constants */
#define OMC_FP64                     OMNICAST_FP64
#define OMC_FP32                     OMNICAST_FP32
#define OMC_FP16                     OMNICAST_FP16
#define OMC_BF16                     OMNICAST_BF16
#define OMC_FP8_E4M3                 OMNICAST_FP8_E4M3
#define OMC_FP8_E5M2                 OMNICAST_FP8_E5M2
#define OMC_INT8                     OMNICAST_INT8
#define OMC_INT16                    OMNICAST_INT16
#define OMC_INT32                    OMNICAST_INT32
#define OMC_INT64                    OMNICAST_INT64
#define OMC_UINT8                    OMNICAST_UINT8
#define OMC_UINT16                   OMNICAST_UINT16
#define OMC_UINT32                   OMNICAST_UINT32
#define OMC_UINT64                   OMNICAST_UINT64
#define OMC_NUM_DTYPES               OMNICAST_NUM_DTYPES
#define OMC_SUCCESS                  OMNICAST_SUCCESS
#define OMC_ERROR_INVALID_VALUE      OMNICAST_ERROR_INVALID_VALUE
#define OMC_ERROR_NOT_SUPPORTED      OMNICAST_ERROR_NOT_SUPPORTED
#define OMC_ERROR_DEVICE             OMNICAST_ERROR_DEVICE
#define OMC_ERROR_ALLOCATION         OMNICAST_ERROR_ALLOCATION
#define OMC_ROUND_DEFAULT            OMNICAST_ROUND_DEFAULT
#define OMC_ROUND_NEAREST_EVEN       OMNICAST_ROUND_NEAREST_EVEN
#define OMC_ROUND_TOWARD_ZERO        OMNICAST_ROUND_TOWARD_ZERO
#define OMC_ROUND_STOCHASTIC         OMNICAST_ROUND_STOCHASTIC
#define OMC_FLAG_SATURATE            OMNICAST_FLAG_SATURATE
#define OMC_FLAG_TRANSPOSE           OMNICAST_FLAG_TRANSPOSE
#define OMC_SCALE_NONE               OMNICAST_SCALE_NONE
#define OMC_SCALE_HOST               OMNICAST_SCALE_HOST
#define OMC_SCALE_DEVICE             OMNICAST_SCALE_DEVICE
#define OMC_SCALE_DYNAMIC_POW2       OMNICAST_SCALE_DYNAMIC_POW2

/* Functions */
OMNICAST_DEPRECATED(omnicast_dtype_size) size_t omc_dtype_size(omnicast_dtype_t t);
OMNICAST_DEPRECATED(omnicast_dtype_name) const char * omc_dtype_name(omnicast_dtype_t t);
OMNICAST_DEPRECATED(omnicast_dtype_from_name) omnicast_dtype_t omc_dtype_from_name(const char *name);
OMNICAST_DEPRECATED(omnicast_dtype_is_float) int omc_dtype_is_float(omnicast_dtype_t t);
OMNICAST_DEPRECATED(omnicast_status_string) const char * omc_status_string(omnicast_status_t s);
OMNICAST_DEPRECATED(omnicast_last_error_detail) const char * omc_last_error_detail(void);
OMNICAST_DEPRECATED(omnicast_version_string) const char * omc_version_string(void);
OMNICAST_DEPRECATED(omnicast_cpu_isa) const char * omc_cpu_isa(void);
OMNICAST_DEPRECATED(omnicast_cpu_set_isa) int omc_cpu_set_isa(const char *name);
OMNICAST_DEPRECATED(omnicast_gpu_backend) const char * omc_gpu_backend(void);
OMNICAST_DEPRECATED(omnicast_convert) omnicast_status_t omc_convert(omnicast_dtype_t src_type, const void *src, omnicast_dtype_t dst_type, void *dst, size_t count, const omnicast_options_t *opts);
OMNICAST_DEPRECATED(omnicast_convert_2d) omnicast_status_t omc_convert_2d(omnicast_dtype_t src_type, const void *src, int64_t lds, omnicast_dtype_t dst_type, void *dst, int64_t ldd, int64_t m, int64_t n, const omnicast_options_t *opts);
OMNICAST_DEPRECATED(omnicast_convert_inplace) omnicast_status_t omc_convert_inplace(omnicast_dtype_t src_type, omnicast_dtype_t dst_type, void *buf, size_t count, const omnicast_options_t *opts);
OMNICAST_DEPRECATED(omnicast_convert_inplace_2d) omnicast_status_t omc_convert_inplace_2d(omnicast_dtype_t src_type, omnicast_dtype_t dst_type, void *buf, int64_t ld, int64_t m, int64_t n, const omnicast_options_t *opts);
OMNICAST_DEPRECATED(omnicast_amax_2d) omnicast_status_t omc_amax_2d(omnicast_dtype_t type, const void *src, int64_t ld, int64_t m, int64_t n, double *amax);
OMNICAST_DEPRECATED(omnicast_gpu_convert) omnicast_status_t omc_gpu_convert(omnicast_dtype_t src_type, const void *src, omnicast_dtype_t dst_type, void *dst, size_t count, const omnicast_options_t *opts, omnicast_stream_t stream);
OMNICAST_DEPRECATED(omnicast_gpu_convert_2d) omnicast_status_t omc_gpu_convert_2d(omnicast_dtype_t src_type, const void *src, int64_t lds, omnicast_dtype_t dst_type, void *dst, int64_t ldd, int64_t m, int64_t n, const omnicast_options_t *opts, omnicast_stream_t stream);
OMNICAST_DEPRECATED(omnicast_gpu_convert_inplace) omnicast_status_t omc_gpu_convert_inplace(omnicast_dtype_t src_type, omnicast_dtype_t dst_type, void *buf, size_t count, const omnicast_options_t *opts, omnicast_stream_t stream);
OMNICAST_DEPRECATED(omnicast_gpu_convert_inplace_2d) omnicast_status_t omc_gpu_convert_inplace_2d(omnicast_dtype_t src_type, omnicast_dtype_t dst_type, void *buf, int64_t ld, int64_t m, int64_t n, const omnicast_options_t *opts, omnicast_stream_t stream);
OMNICAST_DEPRECATED(omnicast_gpu_amax_2d) omnicast_status_t omc_gpu_amax_2d(omnicast_dtype_t type, const void *src, int64_t ld, int64_t m, int64_t n, float *d_amax, omnicast_stream_t stream);
OMNICAST_DEPRECATED(omnicast_gpu_workspace_size) size_t omc_gpu_workspace_size(size_t count);
OMNICAST_DEPRECATED(omnicast_gpu_release_workspaces) void omc_gpu_release_workspaces(void);
OMNICAST_DEPRECATED(omnicast_fp32_to_fp16) uint16_t omc_fp32_to_fp16(float x);
OMNICAST_DEPRECATED(omnicast_fp64_to_fp16) uint16_t omc_fp64_to_fp16(double x);
OMNICAST_DEPRECATED(omnicast_fp16_to_fp32) float omc_fp16_to_fp32(uint16_t h);
OMNICAST_DEPRECATED(omnicast_fp32_to_bf16) uint16_t omc_fp32_to_bf16(float x);
OMNICAST_DEPRECATED(omnicast_fp64_to_bf16) uint16_t omc_fp64_to_bf16(double x);
OMNICAST_DEPRECATED(omnicast_bf16_to_fp32) float omc_bf16_to_fp32(uint16_t h);
OMNICAST_DEPRECATED(omnicast_fp32_to_e4m3) uint8_t omc_fp32_to_e4m3(float x, int saturate);
OMNICAST_DEPRECATED(omnicast_fp64_to_e4m3) uint8_t omc_fp64_to_e4m3(double x, int saturate);
OMNICAST_DEPRECATED(omnicast_e4m3_to_fp32) float omc_e4m3_to_fp32(uint8_t h);
OMNICAST_DEPRECATED(omnicast_fp32_to_e5m2) uint8_t omc_fp32_to_e5m2(float x, int saturate);
OMNICAST_DEPRECATED(omnicast_fp64_to_e5m2) uint8_t omc_fp64_to_e5m2(double x, int saturate);
OMNICAST_DEPRECATED(omnicast_e5m2_to_fp32) float omc_e5m2_to_fp32(uint8_t h);
OMNICAST_DEPRECATED(omnicast_convert_scalar) omnicast_status_t omc_convert_scalar(omnicast_dtype_t src_type, const void *src, omnicast_dtype_t dst_type, void *dst, const omnicast_options_t *opts);

#ifdef __cplusplus
}
#endif

#endif /* OMNICAST_COMPAT_H */
