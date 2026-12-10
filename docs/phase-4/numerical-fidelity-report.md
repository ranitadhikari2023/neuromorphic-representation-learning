# Phase 4 Numerical Fidelity & Continuous-Time Decay LUT Report (`HV-03`, `HV-06`, `HV-07`)

**Experiment IDs:** `HV-03`, `HV-06`, `HV-07`  
**Stage:** Stage B — Hardware-Aware Quantization & Bit-Accurate Software Conversion  
**Gate:** `P4-HV2` (Software / Bit-Accurate Fixed-Point Validation)  
**Source Data:** [stage_b_fidelity_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/stage_b_fidelity_report.json)  
**Implementation:** [fixed_point.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/fixed_point.py), [decay_approximations.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/decay_approximations.py), [numerical_fidelity.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/numerical_fidelity.py), [validate_fixed_point_luts.py](file:///d:/neuromorphic-representation-learning/scripts/phase4/validate_fixed_point_luts.py)

---

## 1. Executive Summary (`P4-HV2` Evidence)

All Stage B experiments ran across the **full 2,264-sample SHD test set** plus **32-sample layer-by-layer state-trace diagnostics** against Stage A FP32 references.

- **Mixed-Precision Requirement Verified (`HV-03`, `HV-06`):** Both `spinnaker2_int8w_int16s` (INT8 weights / INT16 state / 16-bit decay) and `loihi2_int8w_24bit` (INT8 weights / 24-bit state / 16-bit decay) exceed the Gate `P4-HV2` `99.0%` retention bar across `ARCH-01`, `ARCH-01-ZOH`, and `ARCH-02` with **0 saturation events**, **contraction satisfied** ($\max |\bar{A}| \le 1.0$), and minimum retention **`99.90%`**.
- **Uniform INT8 Rejection Confirmed (`HV-03`):** On primary deployment candidate `ARCH-01` (Dirac discretization), `int8_uniform_negative_control` (`INT8w/INT8s/8b decay`) drops `-8.88 pp` (`78.49%` vs `87.37%` FP32, `89.84%` retention, state L2 error `0.3601`), failing `P4-HV2` and confirming the Phase 3 finding in true integer arithmetic.
- **Variable-$\Delta t$ Decay Discretization & Causal Integrity (`HV-07`):** Log-spaced decay LUT (`log1p_lut`, $N \in \{128, 256, 512\}$) achieves **`87.54%–88.34%`** accuracy (`100.20%–101.11%` retention) with `~10x` lower host lookup cost (`0.41 us/token`) than `direct_exp` (`4.06 us/token`). Uniform $\Delta t$ spacing (`uniform_lut@256`, `24.91%`) and power-of-two bitshift (`radix2_shift`, `55.39%`) fail severely. Replacing `true_delta_t` with `shuffled_delta_t` (`47.04%`) or `uniform_reference` (`11.75%`) confirms intact causal continuous-time dynamics under fixed-point execution.
- **On-Chip Non-Spiking Ops (`LayerNorm` + `GLU Sigmoid`):** Eliminating FP32 host offload via integer `fixed_point_int32` LayerNorm paired with `pwl_16seg` or `lut_256` GLU sigmoid preserves **`87.54%`** (`+0.18 pp`, `100.20%` retention). Naively folding dynamic LayerNorm statistics into static affine weights (`static_affine_folded`) without re-training collapses accuracy to `27.47%`.

> **Boundary Note:** These metrics establish Tier 2 bit-accurate software equivalence (`FixedPointVariableDtSpikingSSM`). Physical chip execution (`Tier 4`) remains `BLOCKED` pending INRC (Loihi 2) and SpiNNcloud (SpiNNaker2) access.

---

## 2. Precision-Fidelity Chain (`HV-03`, `HV-06`)

All runs evaluated on `data/manifests/shd_raw_manifest.json` (`N = 2,264` full test; `N = 32` state trace).

| Arch ID | Contract | Weight / State / Decay Bits | Weight SQNR (dB) | FP32 Acc | Target Acc | $\Delta$ Acc (pp) | Retention | Pred Agree | Logit Cos (mean / min) | Diag32 State Rel L2 | Sat Events |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ARCH-01` | `spinnaker2_int8w_int16s` | 8 / 16 / 16 | 41.34 | 87.37% | 87.54% | +0.18 | 100.20% | 98.14% | 0.9995 / 0.9896 | 0.1613 | 0 |
| `ARCH-01` | `loihi2_int8w_24bit` | 8 / 24 / 16 | 41.34 | 87.37% | 87.54% | +0.18 | 100.20% | 98.14% | 0.9995 / 0.9894 | 0.1614 | 0 |
| `ARCH-01` | `int16_uniform_reference` | 16 / 16 / 16 | 89.53 | 87.37% | 87.59% | +0.22 | 100.25% | 98.14% | 0.9995 / 0.9900 | 0.1613 | 0 |
| `ARCH-01` | `int8_uniform_negative_control` | 8 / 8 / 8 | 41.34 | 87.37% | 78.49% | **-8.88** | **89.84%** | 83.97% | 0.9531 / 0.7063 | **0.3601** | 0 |
| `ARCH-01-ZOH` | `spinnaker2_int8w_int16s` | 8 / 16 / 16 | 41.32 | 87.77% | 87.68% | -0.09 | 99.90% | 99.51% | 0.9999 / 0.9933 | 0.0326 | 0 |
| `ARCH-01-ZOH` | `loihi2_int8w_24bit` | 8 / 24 / 16 | 41.32 | 87.77% | 87.72% | -0.04 | 99.95% | 99.56% | 0.9999 / 0.9934 | 0.0328 | 0 |
| `ARCH-01-ZOH` | `int16_uniform_reference` | 16 / 16 / 16 | 89.51 | 87.77% | 87.68% | -0.09 | 99.90% | 99.38% | 0.9999 / 0.9932 | 0.0324 | 0 |
| `ARCH-01-ZOH` | `int8_uniform_negative_control` | 8 / 8 / 8 | 41.32 | 87.77% | 87.68% | -0.09 | 99.90% | 96.78% | 0.9978 / 0.9558 | 0.1249 | 0 |
| `ARCH-02` | `spinnaker2_int8w_int16s` | 8 / 16 / 16 | 41.22 | 89.71% | 89.93% | +0.22 | 100.25% | 98.76% | 0.9998 / 0.9945 | 0.0609 | 0 |
| `ARCH-02` | `loihi2_int8w_24bit` | 8 / 24 / 16 | 41.22 | 89.71% | 90.11% | +0.40 | 100.44% | 98.94% | 0.9998 / 0.9941 | 0.0609 | 0 |
| `ARCH-02` | `int16_uniform_reference` | 16 / 16 / 16 | 89.49 | 89.71% | 89.89% | +0.18 | 100.20% | 99.12% | 0.9998 / 0.9965 | 0.0605 | 0 |
| `ARCH-02` | `int8_uniform_negative_control` | 8 / 8 / 8 | 41.22 | 89.71% | 88.47% | -1.24 | 98.62% | 94.52% | 0.9958 / 0.8930 | 0.1826 | 0 |

**Key Observation:** Dirac (`ARCH-01`) exhibits higher hidden-state perturbation sensitivity under `int8_uniform_negative_control` (`0.3601` relative L2, `-8.88 pp`) than ZOH (`ARCH-01-ZOH`, `0.1249` relative L2), because Dirac feeds discrete delta impulses directly into high-frequency complex oscillatory modes, whereas ZOH low-pass smooths inputs across $\Delta t$. However, once state/decay precision is upgraded to 16 bits (`spinnaker2_int8w_int16s`) or 24 bits (`loihi2_int8w_24bit`), both Dirac and ZOH achieve $\ge 99.90\%$ retention.

---

## 3. Decay Approximation & Causal Timing Integrity (`HV-07`)

Microbenchmark (`N = 1,000` $\Delta t$ grid across all complex-state modes) and end-to-end SHD evaluation on `ARCH-01` (`spinnaker2_int8w_int16s` precision):

| Method | LUT Entries | LUT SRAM (KiB) | Mean Decay Error | Max $|\bar{A}|$ | Host Latency ($\mu$s/token) | $\Delta t$ Mode | SHD Acc | Retention vs FP32 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `direct_exp` | 0 | 0.0 | $1.17 \times 10^{-5}$ | 0.9934 | 4.06 | `true_delta_t` | 87.41% | 100.05% |
| `direct_exp` | 0 | 0.0 | — | — | — | `shuffled_delta_t` | **47.31%** | 54.15% |
| `direct_exp` | 0 | 0.0 | — | — | — | `uniform_reference` | **13.38%** | 15.32% |
| `uniform_lut` | 256 | 64.0 | 0.700 | 1.0000 | 0.40 | `true_delta_t` | **24.91%** | 28.51% |
| `log1p_lut` | 64 | 16.0 | 0.362 | 0.9930 | 0.43 | `true_delta_t` | 87.15% | 99.75% |
| `log1p_lut` | 128 | 32.0 | 0.233 | 0.9931 | 0.41 | `true_delta_t` | **88.34%** | 101.11% |
| `log1p_lut` | 256 | 64.0 | 0.146 | 0.9935 | 0.41 | `true_delta_t` | **87.54%** | 100.20% |
| `log1p_lut` | 256 | 64.0 | — | — | — | `shuffled_delta_t` | **47.04%** | 53.84% |
| `log1p_lut` | 256 | 64.0 | — | — | — | `uniform_reference` | **11.75%** | 13.45% |
| `log1p_lut` | 512 | 128.0 | 0.091 | 0.9934 | 0.40 | `true_delta_t` | 87.59% | 100.25% |
| `pwl` | 128 | 32.0 | 0.180 | 0.9934 | 3.51 | `true_delta_t` | 87.81% | 100.51% |
| `radix2_shift` | 0 | 0.0 | 0.090 | 1.0000 | 4.91 | `true_delta_t` | **55.39%** | 63.40% |

**Recommended Decay Policy:**
1. **SpiNNaker2 (with hardware `Exp` accelerator / small SRAM budget):** Use on-chip hardware `Exp` (`0 KiB` LUT overhead, best fidelity) or fallback `log1p_lut` ($N=128$ at `32 KiB` or $N=256$ at `64 KiB` per core-replica).
2. **Loihi 2 / microcode-constrained platforms without hardware complex `exp()`:** Use `log1p_lut` ($N=128$ or $N=256$) or `pwl` ($N=128$); **never** use uniform-spaced $\Delta t$ LUTs or unconstrained radix-2 shift quantization.

---

## 4. Non-Spiking Layer Ablation (`LayerNorm` & `GLU Sigmoid`)

Evaluated on `ARCH-01` (`N = 2,264` SHD test, `spinnaker2_int8w_int16s`):

| LayerNorm Mode | GLU Sigmoid Mode | SHD Acc | $\Delta$ Acc vs FP32 (pp) | Retention | Pred Agreement | Hardware Implication |
|---|---|---:|---:|---:|---:|---|
| `fp32_offload` | `fp32_offload` | 87.59% | +0.22 | 100.25% | 98.10% | Reference upper bound |
| `fp32_offload` | `lut_256` | 87.59% | +0.22 | 100.25% | 98.10% | Sigmoid LUT lossless |
| `fp32_offload` | `pwl_16seg` | 87.54% | +0.18 | 100.20% | 98.14% | 16-seg PWL sigmoid lossless |
| `fixed_point_int32` | `fp32_offload` | 87.54% | +0.18 | 100.20% | 98.14% | Integer LayerNorm lossless |
| `fixed_point_int32` | `lut_256` | **87.54%** | +0.18 | **100.20%** | 98.14% | **Full on-chip ARM fixed-point** |
| `fixed_point_int32` | `pwl_16seg` | **87.54%** | +0.18 | **100.20%** | 98.14% | **Full on-chip zero-LUT sigmoid** |
| `static_affine_folded` | `lut_256` | **27.47%** | **-59.89** | **31.45%** | 25.04% | Fails without retraining |

> [!NOTE]
> **Phase 4.1 WP3.4 Addendum:** The `27.47%` result above reflects post-training static-affine folding without QAT adaptation. Under QAT-aware training in WP3.4 (`results/phase-4.1/wp3-4-layernorm-glu-alternatives/`), QAT folded BatchNorm (`A2`) achieved `84.08% ± 2.05%` across 3 seeds (`+0.19 pp` vs `B0` QAT reference `83.89% ± 1.22%`) with exact `0.0` max logit difference between unfurled and folded inference models. See `docs/phase-4.1/wp3-4-layernorm-glu-alternatives.md`.
