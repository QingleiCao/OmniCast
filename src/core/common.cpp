/** @file common.cpp  @brief Type and status queries, error details. */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include "omnicast/omnicast.h"
#include "omnicast_common.hpp"

namespace {
struct Info { const char *name; size_t size; int is_float; float maxf; };
const Info kInfo[OMNICAST_NUM_DTYPES] = {
    {"fp64", 8, 1, 3.4028234663852886e38f},
    {"fp32", 4, 1, 3.4028234663852886e38f},
    {"fp16", 2, 1, 65504.0f},
    {"bf16", 2, 1, 3.3895313892515355e38f},
    {"e4m3", 1, 1, 448.0f},
    {"e5m2", 1, 1, 57344.0f},
    /* integers: the largest float not above the largest value (dynamic scaling target) */
    {"int8", 1, 0, 127.0f},  {"int16", 2, 0, 32767.0f},  {"int32", 4, 0, 2147483520.0f},
    {"int64", 8, 0, 9223371487098961920.0f},
    {"uint8", 1, 0, 255.0f}, {"uint16", 2, 0, 65535.0f}, {"uint32", 4, 0, 4294967040.0f},
    {"uint64", 8, 0, 18446742974197923840.0f},
};
struct Alias { const char *name; omnicast_dtype_t t; };
const Alias kAlias[] = {
    {"double", OMNICAST_FP64}, {"d", OMNICAST_FP64}, {"float64", OMNICAST_FP64},
    {"float", OMNICAST_FP32}, {"single", OMNICAST_FP32}, {"s", OMNICAST_FP32}, {"float32", OMNICAST_FP32},
    {"half", OMNICAST_FP16}, {"h", OMNICAST_FP16}, {"float16", OMNICAST_FP16},
    {"bfloat16", OMNICAST_BF16},
    {"fp8", OMNICAST_FP8_E4M3}, {"fp8_e4m3", OMNICAST_FP8_E4M3}, {"e4m3fn", OMNICAST_FP8_E4M3},
    {"fp8_e5m2", OMNICAST_FP8_E5M2},
    {"i8", OMNICAST_INT8}, {"i16", OMNICAST_INT16}, {"int", OMNICAST_INT32}, {"i32", OMNICAST_INT32}, {"i", OMNICAST_INT32},
    {"i64", OMNICAST_INT64}, {"u8", OMNICAST_UINT8}, {"u16", OMNICAST_UINT16}, {"uint", OMNICAST_UINT32},
    {"u32", OMNICAST_UINT32}, {"u64", OMNICAST_UINT64},
};
}

namespace omnicast {
float max_finite_of(omnicast_dtype_t t) { return ((unsigned)t < OMNICAST_NUM_DTYPES) ? kInfo[t].maxf : 0.0f; }
bool sr_supported(omnicast_dtype_t s, omnicast_dtype_t d) {
    static const int rank[OMNICAST_NUM_DTYPES] = {4, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0};
    if ((unsigned)s >= OMNICAST_NUM_DTYPES || (unsigned)d >= OMNICAST_NUM_DTYPES) return false;
    return rank[d] > 0 && rank[d] < rank[s];
}

/* omnicast_last_error_detail: one per thread, zero-initialized (""), no constructor */
static thread_local char t_error_detail[512];

void set_error_detail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t_error_detail, sizeof t_error_detail, fmt, ap);
    va_end(ap);
}
}

extern "C" {

size_t omnicast_dtype_size(omnicast_dtype_t t) { return ((unsigned)t < OMNICAST_NUM_DTYPES) ? kInfo[t].size : 0; }
const char *omnicast_dtype_name(omnicast_dtype_t t) { return ((unsigned)t < OMNICAST_NUM_DTYPES) ? kInfo[t].name : "invalid"; }
int omnicast_dtype_is_float(omnicast_dtype_t t) { return ((unsigned)t < OMNICAST_NUM_DTYPES) ? kInfo[t].is_float : 0; }

omnicast_dtype_t omnicast_dtype_from_name(const char *name) {
    if (!name) return OMNICAST_NUM_DTYPES;
    for (int t = 0; t < OMNICAST_NUM_DTYPES; t++)
        if (!strcasecmp(name, kInfo[t].name)) return (omnicast_dtype_t)t;
    for (const Alias &a : kAlias)
        if (!strcasecmp(name, a.name)) return a.t;
    return OMNICAST_NUM_DTYPES;
}

const char *omnicast_status_string(omnicast_status_t s) {
    switch (s) {
    case OMNICAST_SUCCESS:             return "success";
    case OMNICAST_ERROR_INVALID_VALUE: return "invalid value";
    case OMNICAST_ERROR_NOT_SUPPORTED: return "not supported";
    case OMNICAST_ERROR_DEVICE:        return "device runtime error";
    case OMNICAST_ERROR_ALLOCATION:    return "allocation failed";
    }
    return "unknown status";
}

const char *omnicast_last_error_detail(void) { return omnicast::t_error_detail; }

/* OMNICAST_VERSION_STRING comes from project(OmniCast VERSION ...) in CMakeLists.txt */
const char *omnicast_version_string(void) { return OMNICAST_VERSION_STRING; }

} /* extern "C" */
