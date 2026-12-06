# WP1.2 Deployment Evaluation Report — `ARCH-04` and `ARCH-05` (`TimeConditionedS5`)

**Work Package:** Wave 1, WP1.2 | **Backbone:** `TimeConditionedS5` (`ZOH`, `d_model=128`, `state_dim=64`, `num_layers=2`, `225,300` params) | **Tokenizer:** `SigmaDelta K=64` (`threshold=114.1015625`, binary) | **Dataset:** SHD Speaker-Held-Out Test (`N = 2,264`)

---

## 1. Executive Summary

WP1.2 extends the Stage B (`HV-03`, `HV-06`, `HV-07`) and Stage D (`HV-04`, `HV-05`) deployment evaluation pipeline to cover `TimeConditionedS5` across all three prescribed seeds (`42`, `43`, `44`) under both **`ARCH-04`** (`REFERENCE_FP32`) and **`ARCH-05`** (`NON_SPIKING_EMULATOR` via `FixedPointTimeConditionedS5`).

- **`ARCH-04` (`REFERENCE_FP32`):** **`86.84% ± 0.61%`** (`0.868375 ± 0.006136`), verified against the unquantized float-mode emulator (`MAE <= 1.88e-6`, `100.00%` prediction agreement).
- **`ARCH-05` (`NON_SPIKING_EMULATOR`):**
  - SpiNNaker2 `INT8w / INT16s` (`log1p_lut@256`, `fixed_point_int32` LayerNorm, `lut_256` GLU sigmoid, float `GELU`): **`87.01% ± 0.79%`** (`+0.18 pp` vs. `ARCH-04`, `99.20%–99.65%` prediction agreement).
  - Loihi 2 `INT8w / 24-bit` software contract (`log1p_lut@256`, `fp32_offload` LayerNorm, `pwl_16seg` GLU sigmoid, float `GELU`): **`87.04% ± 0.72%`** (`+0.21 pp` vs. `ARCH-04`, `99.29%–99.65%` prediction agreement; software comparison only — **not** natively compatible with Loihi 2 spiking NeuroCores).

---

## 2. Three-Seed Results (`N = 2,264` SHD Test)

### `ARCH-04` (`TimeConditionedS5`, `REFERENCE_FP32`)

| Seed | Correct | Total | FP32 Accuracy | Macro-F1 | Float Emulator Parity `MAE` | Float Emulator `L_inf` |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1,959 | 2,264 | 86.53% (`0.865283`) | 0.861232 | `1.21e-6` | `1.15e-5` |
| 43 | 1,957 | 2,264 | 86.44% (`0.864399`) | 0.857092 | `1.19e-6` | `1.51e-5` |
| 44 | 1,982 | 2,264 | 87.54% (`0.875442`) | 0.873646 | `1.88e-6` | `1.88e-5` |
| **Mean ± Std** | — | 2,264 | **86.84% ± 0.61%** | — | — | — |

### `ARCH-05` (`TimeConditionedS5`, `NON_SPIKING_EMULATOR`)

| Seed | Contract | Correct | Total | Accuracy | Retention | Pred Agreement | Logit MAE | Saturations |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | `spinnaker2_int8w_int16s` | 1,964 | 2,264 | 86.75% (`0.867491`) | 100.26% | 99.43% | 0.0466 | 0 |
| 42 | `loihi2_int8w_24bit` | 1,965 | 2,264 | 86.79% (`0.867933`) | 100.31% | 99.29% | 0.0493 | 0 |
| 43 | `spinnaker2_int8w_int16s` | 1,956 | 2,264 | 86.40% (`0.863958`) | 99.95% | 99.65% | 0.0569 | 0 |
| 43 | `loihi2_int8w_24bit` | 1,958 | 2,264 | 86.48% (`0.864841`) | 100.05% | 99.65% | 0.0631 | 0 |
| 44 | `spinnaker2_int8w_int16s` | 1,990 | 2,264 | 87.90% (`0.878975`) | 100.40% | 99.20% | 0.0711 | 15 |
| 44 | `loihi2_int8w_24bit` | 1,989 | 2,264 | 87.85% (`0.878534`) | 100.35% | 99.38% | 0.0724 | 0 |
| **Mean ± Std** | **`spinnaker2_int8w_int16s`** | — | 2,264 | **87.01% ± 0.79%** | — | — | — | — |
| **Mean ± Std** | **`loihi2_int8w_24bit`** | — | 2,264 | **87.04% ± 0.72%** | — | — | — | — |

---

## 3. Stage B Numerical Verification Summary (`seed=42`)

1. **Precision Chain (`ARCH-05` vs. `ARCH-04` FP32 `86.53%`):**
   - `spinnaker2_int8w_int16s`: `86.75%` (`100.26%` retention, `diag32` state rel L2 `0.0264`, `0` saturations)
   - `loihi2_int8w_24bit`: `86.79%` (`100.31%` retention, `diag32` state rel L2 `0.0265`, `0` saturations)
   - `int16_uniform_reference`: `86.79%` (`100.31%` retention, `diag32` state rel L2 `0.0259`, `0` saturations)
   - `int8_uniform_negative_control`: `86.75%` (`100.26%` retention, `diag32` state rel L2 `0.1136`, `0` saturations)
2. **Decay Approximation & Causal `Δt` (`HV-07`):**
   - `log1p_lut` (`64 / 128 / 256 / 512`): `86.97% / 86.84% / 86.75% / 86.62%` (`>= 100.10%` retention), whereas `uniform_lut@256` drops to `66.61%` (`-19.92 pp`) and `radix2_shift` drops to `37.01%` (`-49.51 pp`).
   - Causal Δt ablation (`log1p_lut@256`): `shuffled_delta_t` collapses to `41.43%` (`-45.10 pp`) and `uniform_reference` collapses to `30.83%` (`-55.70 pp`).
3. **Non-Spiking Ops Ablation (`LayerNorm` + `GLU`):**
   - `fixed_point_int32` LayerNorm + `lut_256` / `pwl_16seg` retain `100.26%–100.31%`; `static_affine_folded` LayerNorm collapses to `53.80%` (`-32.73 pp`).

---

## 4. Evidence Classification & Unified Comparison

| Architecture | Backbone | Payload / Activation | Evidence Level | Classification | 3-Seed Mean ± Std (SP2 / L2) |
|---|---|---|---|---|---|
| `ARCH-01` *(Phase 4 preserved + WP1.1)* | `VariableDtSpikingSSM` (`Dirac`) | `graded_8bit` spikes | `4_bit_accurate_software_emulation` | `BIT_ACCURATE_FIXED_POINT_SW` | FP32 dyn `87.38%` / WP1.1 `FP32-static` `87.34%`; SP2 `87.47%` / L2 `87.49%` |
| `ARCH-02` *(Phase 4 preserved)* | `VariableDtSpikingSSM` (`Dirac`) | `binary` spikes | `4_bit_accurate_software_emulation` | `BIT_ACCURATE_FIXED_POINT_SW` | FP32 `87.59%`; SP2 `87.96%` / L2 `88.02%` |
| **`ARCH-04`** *(WP1.2)* | `TimeConditionedS5` (`ZOH`) | Continuous `FP32` `GELU` | `1_reference_fp32_evaluation` | `REFERENCE_FP32` | **FP32 `86.84% ± 0.61%`** |
| **`ARCH-05`** *(WP1.2)* | `TimeConditionedS5` (`ZOH`) | `INT8w/INT16s` SSM + float `GELU` | `3_software_deployment_emulation` | `NON_SPIKING_EMULATOR` | **SP2 `87.01% ± 0.79%` / L2 `87.04% ± 0.72%`** |

*Note on Physical Silicon & Hardware Compatibility:* Physical silicon execution (`5_physical_hardware_validation`) has **not** been performed for any architecture. `ARCH-05` (`TimeConditionedS5`) is a non-spiking continuous ANN (`GELU` + `LayerNorm` + dense `Linear+GLU`); it maps analytically onto SpiNNaker2 ARM Cortex-M4F MAC cores (`11` cores) via software emulation, whereas Loihi 2 spiking NeuroCores cannot execute continuous `GELU`, `LayerNorm`, or dense `Linear+GLU` without host/Lakemont offload.
