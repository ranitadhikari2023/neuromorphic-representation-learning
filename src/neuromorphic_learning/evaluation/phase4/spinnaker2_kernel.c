/* Phase 4.1 (WP2.2) SpiNNaker2 ARM Cortex-M4F Fixed-Point Variable-dt SSM Kernel
 * Precision Contract: INT8 weights, INT16 symmetric [-32767, 32767] complex states,
 * INT64 intermediate products (overflow-safe), Q0.15 contractive decays (scale = 32767).
 */
#include <stdint.h>

#ifdef _WIN32
#define SP2_EXPORT __declspec(dllexport)
#else
#define SP2_EXPORT
#endif

static inline int16_t sat_int16(int64_t x) {
    if (x > 32767) return 32767;
    if (x < -32767) return -32767;
    return (int16_t)x;
}

/* Exact round-to-nearest division by 32767 in pure integer arithmetic.
 * Since 32767 is odd, 2 * |r| == 32767 has no integer solutions (no 0.5 ties).
 */
static inline int64_t div_round_32767(int64_t prod) {
    int64_t q = prod / 32767;
    int64_t r = prod % 32767;
    if (r > 16383) {
        q += 1;
    } else if (r < -16383) {
        q -= 1;
    }
    return q;
}

SP2_EXPORT void var_dt_ssm_step_int16(
    int16_t *h_re,
    int16_t *h_im,
    const int16_t *a_re_q15,
    const int16_t *a_im_q15,
    const int16_t *bu_re,
    const int16_t *bu_im,
    uint32_t state_dim,
    uint32_t *saturation_counter
) {
    for (uint32_t p = 0; p < state_dim; ++p) {
        int64_t prod_re = ((int64_t)a_re_q15[p] * (int64_t)h_re[p])
                        - ((int64_t)a_im_q15[p] * (int64_t)h_im[p]);
        int64_t prod_im = ((int64_t)a_re_q15[p] * (int64_t)h_im[p])
                        + ((int64_t)a_im_q15[p] * (int64_t)h_re[p]);
        int64_t next_re = div_round_32767(prod_re) + (int64_t)bu_re[p];
        int64_t next_im = div_round_32767(prod_im) + (int64_t)bu_im[p];
        if (next_re > 32767 || next_re < -32767 || next_im > 32767 || next_im < -32767) {
            (*saturation_counter)++;
        }
        h_re[p] = sat_int16(next_re);
        h_im[p] = sat_int16(next_im);
    }
}
