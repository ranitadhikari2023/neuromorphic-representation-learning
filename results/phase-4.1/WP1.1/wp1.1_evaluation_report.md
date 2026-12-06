# WP1.1 Evaluation Report — Static GradedQuantizer Scales in FP32 Evaluation (`FP32-static`)

**Work Package:** Wave 1, WP1.1 | **Architecture:** `ARCH-01` (`VariableDtSpikingSSM`, `Dirac` + `GradedSigmaDelta K=64 8-bit` + `STE QAT`) | **Dataset:** SHD Speaker-Held-Out Test (`N = 2,264`)

---

## 1. Executive Summary

Validation-calibrated static `GradedQuantizer` scales (`FP32-static`), combined with strict IEEE-754 FP32 CUDA execution (`allow_tf32=False` for cuBLAS matmul and cuDNN `Conv1d`), eliminate all CPU/CUDA prediction-count discrepancies across all three prescribed `ARCH-01` seeds (`42`, `43`, `44`).

- **`FP32-static` CPU Mean Accuracy:** `87.34% ± 1.83%` (`0.873380 ± 0.018341`)
- **`FP32-static` CUDA Mean Accuracy:** `87.34% ± 1.83%` (`0.873380 ± 0.018341`)
- **CPU vs. CUDA Count Difference (All Seeds):** `0` (`0` sample-level prediction mismatches across `6,792` total evaluations)

---

## 2. Three-Seed CPU vs. CUDA Exact-Count Results (`FP32-static`)

Evaluated strictly from persisted calibrated checkpoints (`results/phase-4.1/WP1.1/checkpoints/seed_{42,43,44}/best_model_calibrated.pt`), preserving the original Phase 4 trained weights bit-for-bit.

| Seed | CPU correct | CUDA correct | Total samples | CPU accuracy | CUDA accuracy | Count difference |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 1,979 | 1,979 | 2,264 | 87.41% (`0.874117`) | 87.41% (`0.874117`) | 0 |
| 43 | 1,935 | 1,935 | 2,264 | 85.47% (`0.854682`) | 85.47% (`0.854682`) | 0 |
| 44 | 2,018 | 2,018 | 2,264 | 89.13% (`0.891343`) | 89.13% (`0.891343`) | 0 |

### Sample-Level & Logit Consistency Details

| Seed | Sample Prediction Mismatches | CPU Macro-F1 | CUDA Macro-F1 | Max `|Δlogit|` | Mean `|Δlogit|` |
|---|---:|---:|---:|---:|---:|
| 42 | 0 | 0.866176 | 0.866176 | 0.027623 | 0.000730 |
| 43 | 0 | 0.841381 | 0.841381 | 0.030373 | 0.001113 |
| 44 | 0 | 0.892801 | 0.892801 | 0.048098 | 0.001491 |

---

## 3. Device Consistency Analysis

1. **Resolution of Dynamic Per-Batch `GradedQuantizer` Drift:**
   Previously, `GradedQuantizer.forward()` recomputed `max_abs = x.detach().abs().amax()` dynamically per batch in `eval()` mode. On `seed=44`, this caused a 1-sample tie-break difference between Stage A CUDA (`2,020 / 2,264`) and HV-04 CPU (`2,019 / 2,264`). With validation-calibrated static `static_amax` buffers restored identically on CPU and CUDA, `seed=44` scores `2,018 / 2,264` on both devices (`0` mismatches).
2. **Strict IEEE FP32 Requirement on Ampere CUDA (`cudnn.allow_tf32 = False`):**
   During diagnostic testing on the RTX 3050 Ti Laptop GPU (Ampere SM 8.6), PyTorch `2.6.0+cu124` had `torch.backends.cuda.matmul.allow_tf32 == False` but `torch.backends.cudnn.allow_tf32 == True` by default. Enabling TF32 inside cuDNN `Conv1d` (`VariableDtSpikingSSMBlock.output_linear`) flipped one borderline sample on `seed=42` (sample `#1568`, CPU margin `0.0053` vs. cuDNN-TF32 margin `-0.0003`). Enforcing `allow_tf32 = False` on both matmul and cuDNN during `FP32-static` evaluation restores IEEE-754 FP32 parity and achieves `0` prediction mismatches on all three seeds.
3. **Residual Logit Differences (`0.028–0.048`):**
   Small non-zero max logit differences remain because `VariableDtSpikingSSMBlock` retains `16`-bit `ste_complex_fake_quant` on `states`/`a_bar`/`b_scale` and `SpikingSSMResetNeuron` applies a discontinuous step threshold (`u_norm >= 1.0`), so `~1e-7` float32 reduction-order differences can flip a single borderline spike. None of these altered any argmax class prediction across all `6,792` evaluated samples.

---

## 4. Historical vs. `FP32-static` vs. Phase 4 Fixed-Point Comparison

Historical Phase 4 figures (`87.40%` and `87.38%`) remain preserved unchanged as historical evidence of the original dynamic-`amax` evaluation pathway.

| Reference Pathway | Device / Arithmetic | Graded Activation Scale Policy | Seed 42 | Seed 43 | Seed 44 | 3-Seed Mean ± Std |
|---|---|---|---:|---:|---:|---:|
| **Historical FP32 (`Stage A`)** | CUDA (`FP32` + cuDNN default) | Dynamic per-batch `amax` | 87.37% (`1,978`) | 85.60% (`1,938`) | 89.22% (`2,020`) | **87.40% ± 1.81%** |
| **Historical FP32 (`HV-04`)** | CPU (`FP32`) | Dynamic per-batch `amax` | 87.37% (`1,978`) | 85.60% (`1,938`) | 89.18% (`2,019`) | **87.38% ± 1.79%** |
| **`FP32-static` (WP1.1, New)** | CPU & CUDA (strict `FP32`, `no TF32`) | Static validation-calibrated `static_amax` | 87.41% (`1,979`) | 85.47% (`1,935`) | 89.13% (`2,018`) | **87.34% ± 1.83%** |
| **Phase 4 SpiNNaker2 (`HV-04`)** | Bit-accurate `INT8w / INT16s` (`log1p_lut@256`) | Static validation-calibrated scales | 87.54% | 85.64% | 89.22% | **87.47% ± 1.79%** |
| **Phase 4 Loihi 2 (`HV-04`)** | Bit-accurate `INT8w / 24-bit` (`log1p_lut@256`) | Static validation-calibrated scales | — | — | — | **87.49% ± 1.81%** |

### Why `FP32-static` Is Methodologically Superior for Fixed-Point Comparison

Phase 4 fixed-point emulation (`FixedPointVariableDtSpikingSSM`) already calibrates static `input_max_abs` and `layer_spike_max_abs` scales on the validation split and freezes them before test evaluation. Previously, comparing fixed-point (`87.47%` / `87.49%`) against historical FP32 (`87.40%` / `87.38%`) mixed **static-scale fixed-point** with **dynamic per-batch `amax` FP32** (which leaks batch-level range information and causes CPU/CUDA tie-breaks). `FP32-static` (`87.34% ± 1.83%`) aligns both evaluation pathways on identical validation-only static activation scaling without altering training-time QAT or historical artifacts.
