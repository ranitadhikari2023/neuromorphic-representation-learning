# WP2.2 Stage A: SpiNNaker2 C Kernel vs. `FixedPointVariableDtSpikingSSM` Audit

**Date:** 2026-12-08  
**C Kernel Source:** `generate_spinnaker2_c_kernel_source()` in [platform_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/platform_adapter.py#L65-L103)  
**Python Emulator:** `FixedPointVariableDtSpikingSSM` / `_run_fixed_point_ssm_layer` in [fixed_point.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/fixed_point.py#L284-L323)

---

## 1. State-Transition Mapping

| Category | Python Emulator (`_run_fixed_point_ssm_layer`) | Original C Kernel (`var_dt_ssm_step_int16`) |
|---|---|---|
| **Input state** | `h_re_int`, `h_im_int` (`np.int64`, values in `[-32767, 32767]`) | `int16_t *h_re`, `int16_t *h_im` (in-place updated) |
| **Input parameters** | `a_re_q`, `a_im_q` (`round(a * 32767.0)`), `bu_re_q`, `bu_im_q` (`round(bu / state_scale)`), `state_dim`, `valid_mask` | `const int16_t *a_re_q15`, `const int16_t *a_im_q15`, `const int16_t *bu_re`, `const int16_t *bu_im`, `uint32_t state_dim`, `uint32_t *saturation_counter` |
| **Fixed-point format** | `state_bits = 16` (`qmax_st = 32767`), `decay_cfg.quantize_bits = 16` (`decay_q_scale = 32767.0`), `accumulator_bits = 32` | `int16_t` state, Q0.15 decay, `int32_t` intermediates |
| **Complex multiply** | `prod_re = a_re_q * h_re_int - a_im_q * h_im_int`<br>`prod_im = a_re_q * h_im_int + a_im_q * h_re_int` (in `int64`) | `prod_re = (int32_t)a_re_q15[p] * h_re[p] - (int32_t)a_im_q15[p] * h_im[p]`<br>`prod_im = (int32_t)a_re_q15[p] * h_im[p] + (int32_t)a_im_q15[p] * h_re[p]` |
| **Scaling & rounding** | `np.round(prod / 32767.0).astype(np.int64) + bu_q` (round-half-to-even by `32767.0`) | `(prod >> 15) + bu` (floor division by `32768`) |
| **Saturation** | `saturate_int_array(next, 16)` clamps to `[-32767, 32767]` | `sat_int16(next)` clamps to `[-32767, 32767]` |
| **Saturation count** | `+1` per `(b, p)` where `abs(next_re) > 32767 \|\| abs(next_im) > 32767` (if `m_k`) | `(*saturation_counter)++` when `next_re > 32767 \|\| next_re < -32767 \|\| next_im > 32767 \|\| next_im < -32767` |
| **Output state** | `h_re_int`, `h_im_int` updated in-place when `m_k` is True | `h_re[p]`, `h_im[p]` updated in-place |

---

## 2. Critical Semantic & UB Findings

1. **Division/Rounding Mismatch (`>> 15` vs `np.round(prod / 32767.0)`):**  
   The original 36-line C template used `(prod_re >> 15)`, which divides by `32768` with floor truncation toward $-\infty$, whereas `FixedPointVariableDtSpikingSSM` computes `np.round(prod_re / 32767.0).astype(np.int64)` (IEEE-754 round-half-to-even after dividing by `32767.0`). For bit-exact equivalence with `FixedPointVariableDtSpikingSSM`, the C kernel must use exact integer round-half-to-even division by `32767` (using pure integer arithmetic: `q = prod / 32767`, `r = prod % 32767`, with symmetric round-half-to-even tie-breaking on `2 * |r| == 32767`, note `32767` is odd so `2 * |r| == 32767` is impossible for integers—meaning **exact** rounding to nearest integer of `prod / 32767` has NO half-way ties at all! `2 * |r| > 32767` is 100% exact and deterministic in pure integer arithmetic, with zero floating-point!).
2. **Signed 32-bit Overflow UB:**  
   In `int32_t`, `(-32768) * (-32768) - (-32768 * 32768) = 2^31 = INT32_MAX + 1`, which is C11 undefined behavior. Promoting intermediate products and accumulators to `int64_t` eliminates signed overflow UB completely while preserving exact values on both host and Cortex-M4F.
3. **Host & ARM Toolchain Availability Check (Pre-Build):**  
   Initial environment inspection found no `gcc`, `clang`, `cl`, or `arm-none-eabi-gcc` in `PATH` or standard directories, and `WSL` returned `Wsl/E_ACCESSDENIED`.
