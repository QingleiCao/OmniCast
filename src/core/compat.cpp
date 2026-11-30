/* The deprecated omc_ functions of OmniCast 2.0 and 2.1 (omnicast/omnicast_compat.h):
 * each calls its omnicast_ replacement. Kept so that code and binaries built
 * against 2.1 keep working; to be removed in OmniCast 3.0. */

#include "omnicast/omnicast.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

extern "C" {

size_t omc_dtype_size(omnicast_dtype_t t) { return omnicast_dtype_size(t); }
const char * omc_dtype_name(omnicast_dtype_t t) { return omnicast_dtype_name(t); }
omnicast_dtype_t omc_dtype_from_name(const char *name) { return omnicast_dtype_from_name(name); }
int omc_dtype_is_float(omnicast_dtype_t t) { return omnicast_dtype_is_float(t); }
const char * omc_status_string(omnicast_status_t s) { return omnicast_status_string(s); }
const char * omc_last_error_detail(void) { return omnicast_last_error_detail(); }
const char * omc_version_string(void) { return omnicast_version_string(); }
const char * omc_cpu_isa(void) { return omnicast_cpu_isa(); }
int omc_cpu_set_isa(const char *name) { return omnicast_cpu_set_isa(name); }
const char * omc_gpu_backend(void) { return omnicast_gpu_backend(); }
omnicast_status_t omc_convert(omnicast_dtype_t src_type, const void *src, omnicast_dtype_t dst_type, void *dst, size_t count, const omnicast_options_t *opts) { return omnicast_convert(src_type, src, dst_type, dst, count, opts); }
omnicast_status_t omc_convert_2d(omnicast_dtype_t src_type, const void *src, int64_t lds, omnicast_dtype_t dst_type, void *dst, int64_t ldd, int64_t m, int64_t n, const omnicast_options_t *opts) { return omnicast_convert_2d(src_type, src, lds, dst_type, dst, ldd, m, n, opts); }
omnicast_status_t omc_convert_inplace(omnicast_dtype_t src_type, omnicast_dtype_t dst_type, void *buf, size_t count, const omnicast_options_t *opts) { return omnicast_convert_inplace(src_type, dst_type, buf, count, opts); }
omnicast_status_t omc_convert_inplace_2d(omnicast_dtype_t src_type, omnicast_dtype_t dst_type, void *buf, int64_t ld, int64_t m, int64_t n, const omnicast_options_t *opts) { return omnicast_convert_inplace_2d(src_type, dst_type, buf, ld, m, n, opts); }
omnicast_status_t omc_amax_2d(omnicast_dtype_t type, const void *src, int64_t ld, int64_t m, int64_t n, double *amax) { return omnicast_amax_2d(type, src, ld, m, n, amax); }
omnicast_status_t omc_gpu_convert(omnicast_dtype_t src_type, const void *src, omnicast_dtype_t dst_type, void *dst, size_t count, const omnicast_options_t *opts, omnicast_stream_t stream) { return omnicast_gpu_convert(src_type, src, dst_type, dst, count, opts, stream); }
omnicast_status_t omc_gpu_convert_2d(omnicast_dtype_t src_type, const void *src, int64_t lds, omnicast_dtype_t dst_type, void *dst, int64_t ldd, int64_t m, int64_t n, const omnicast_options_t *opts, omnicast_stream_t stream) { return omnicast_gpu_convert_2d(src_type, src, lds, dst_type, dst, ldd, m, n, opts, stream); }
omnicast_status_t omc_gpu_convert_inplace(omnicast_dtype_t src_type, omnicast_dtype_t dst_type, void *buf, size_t count, const omnicast_options_t *opts, omnicast_stream_t stream) { return omnicast_gpu_convert_inplace(src_type, dst_type, buf, count, opts, stream); }
omnicast_status_t omc_gpu_convert_inplace_2d(omnicast_dtype_t src_type, omnicast_dtype_t dst_type, void *buf, int64_t ld, int64_t m, int64_t n, const omnicast_options_t *opts, omnicast_stream_t stream) { return omnicast_gpu_convert_inplace_2d(src_type, dst_type, buf, ld, m, n, opts, stream); }
omnicast_status_t omc_gpu_amax_2d(omnicast_dtype_t type, const void *src, int64_t ld, int64_t m, int64_t n, float *d_amax, omnicast_stream_t stream) { return omnicast_gpu_amax_2d(type, src, ld, m, n, d_amax, stream); }
size_t omc_gpu_workspace_size(size_t count) { return omnicast_gpu_workspace_size(count); }
void omc_gpu_release_workspaces(void) { omnicast_gpu_release_workspaces(); }
uint16_t omc_fp32_to_fp16(float x) { return omnicast_fp32_to_fp16(x); }
uint16_t omc_fp64_to_fp16(double x) { return omnicast_fp64_to_fp16(x); }
float omc_fp16_to_fp32(uint16_t h) { return omnicast_fp16_to_fp32(h); }
uint16_t omc_fp32_to_bf16(float x) { return omnicast_fp32_to_bf16(x); }
uint16_t omc_fp64_to_bf16(double x) { return omnicast_fp64_to_bf16(x); }
float omc_bf16_to_fp32(uint16_t h) { return omnicast_bf16_to_fp32(h); }
uint8_t omc_fp32_to_e4m3(float x, int saturate) { return omnicast_fp32_to_e4m3(x, saturate); }
uint8_t omc_fp64_to_e4m3(double x, int saturate) { return omnicast_fp64_to_e4m3(x, saturate); }
float omc_e4m3_to_fp32(uint8_t h) { return omnicast_e4m3_to_fp32(h); }
uint8_t omc_fp32_to_e5m2(float x, int saturate) { return omnicast_fp32_to_e5m2(x, saturate); }
uint8_t omc_fp64_to_e5m2(double x, int saturate) { return omnicast_fp64_to_e5m2(x, saturate); }
float omc_e5m2_to_fp32(uint8_t h) { return omnicast_e5m2_to_fp32(h); }
omnicast_status_t omc_convert_scalar(omnicast_dtype_t src_type, const void *src, omnicast_dtype_t dst_type, void *dst, const omnicast_options_t *opts) { return omnicast_convert_scalar(src_type, src, dst_type, dst, opts); }

} /* extern "C" */
