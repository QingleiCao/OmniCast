/** @file omnicast_common.hpp  @brief Internal helpers shared by the backends. */
#ifndef OMNICAST_COMMON_HPP
#define OMNICAST_COMMON_HPP
#include "omnicast/omnicast.h"

namespace omnicast {
/** Largest finite value of a float type (FLT_MAX for FP64); for integers the
 *  largest float not above the largest value (the dynamic scaling target) */
float max_finite_of(omnicast_dtype_t t);
/** Pairs with stochastic rounding: float source, float target of lower
 *  precision (FP64 > FP32 > FP16, BF16 > FP8); mirrors sr_ok<D, S> */
bool sr_supported(omnicast_dtype_t src, omnicast_dtype_t dst);
/** Sets the calling thread's omnicast_last_error_detail (printf format) */
void set_error_detail(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
}
#endif
