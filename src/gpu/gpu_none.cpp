/** @file gpu_none.cpp  @brief GPU entry points of a CPU-only build. */
#include "omnicast/omnicast.h"

extern "C" {
const char *omnicast_gpu_backend(void) { return "none"; }
omnicast_status_t omnicast_gpu_convert(omnicast_dtype_t, const void *, omnicast_dtype_t, void *, size_t,
                             const omnicast_options_t *, omnicast_stream_t) { return OMNICAST_ERROR_NOT_SUPPORTED; }
omnicast_status_t omnicast_gpu_convert_2d(omnicast_dtype_t, const void *, int64_t, omnicast_dtype_t, void *, int64_t,
                                int64_t, int64_t, const omnicast_options_t *, omnicast_stream_t) { return OMNICAST_ERROR_NOT_SUPPORTED; }
omnicast_status_t omnicast_gpu_convert_inplace(omnicast_dtype_t, omnicast_dtype_t, void *, size_t,
                                     const omnicast_options_t *, omnicast_stream_t) { return OMNICAST_ERROR_NOT_SUPPORTED; }
omnicast_status_t omnicast_gpu_convert_inplace_2d(omnicast_dtype_t, omnicast_dtype_t, void *, int64_t, int64_t, int64_t,
                                        const omnicast_options_t *, omnicast_stream_t) { return OMNICAST_ERROR_NOT_SUPPORTED; }
omnicast_status_t omnicast_gpu_amax_2d(omnicast_dtype_t, const void *, int64_t, int64_t, int64_t, float *,
                             omnicast_stream_t) { return OMNICAST_ERROR_NOT_SUPPORTED; }
size_t omnicast_gpu_workspace_size(size_t) { return 0; }
void omnicast_gpu_release_workspaces(void) {}
}
