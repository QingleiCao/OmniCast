/* The omc_ / OMC_ names of OmniCast 2.0 and 2.1 still compile, link and give
 * the same results as the omnicast_ names (omnicast/omnicast_compat.h). */
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <omnicast/omnicast.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
    const double x[4] = { 1.0, 1.0 + 1.0 / 2048.0, 65504.0, 1.0e6 };
    uint16_t h_old[4], h_new[4];
    omc_options_t sr;

    if( OMC_FP64 != OMNICAST_FP64 || OMC_FP8_E5M2 != OMNICAST_FP8_E5M2 || OMC_SUCCESS != OMNICAST_SUCCESS
        || OMC_FLAG_TRANSPOSE != OMNICAST_FLAG_TRANSPOSE || OMC_SCALE_DYNAMIC_POW2 != OMNICAST_SCALE_DYNAMIC_POW2 ) {
        printf("an OMC_ constant differs from its OMNICAST_ name\n");
        return 1;
    }
    memset(&sr, 0, sizeof(sr));
    sr.rounding = OMC_ROUND_STOCHASTIC;
    sr.seed = 42;
    if( OMC_SUCCESS != omc_convert(OMC_FP64, x, OMC_FP16, h_old, 4, &sr)
        || OMNICAST_SUCCESS != omnicast_convert(OMNICAST_FP64, x, OMNICAST_FP16, h_new, 4, &sr)
        || 0 != memcmp(h_old, h_new, sizeof(h_old)) ) {
        printf("omc_convert and omnicast_convert differ\n");
        return 1;
    }
    if( 0 != strcmp(omc_version_string(), omnicast_version_string())
        || omc_dtype_size(OMC_BF16) != 2 || 0x3C00 != omc_fp32_to_fp16(1.0f) ) {
        printf("an omc_ query differs from its omnicast_ name\n");
        return 1;
    }
    printf("omc_ names: ok (%s)\n", omc_version_string());
    return 0;
}
