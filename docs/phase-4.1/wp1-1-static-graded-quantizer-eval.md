# Phase 4.1 WP1.1 — Static GradedQuantizer Scales in FP32 Evaluation

**Status:** Wave 1, WP1.1 | **Reference Label:** `FP32-static` | **Date:** 2026-12-06

---

## 1. Purpose and Methodological Context

During Phase 4 (`Stage A` and `HV-04`), `ARCH-01` (`VariableDtSpikingSSM`, `Dirac` + `GradedSigmaDelta K=64 8-bit` + `STE QAT`) exhibited a 1-sample FP32 evaluation discrepancy on `seed=44` over the `2,264`-sample SHD speaker-held-out test split:

- **Historical Stage A (`CUDA`, dynamic `amax`):** `2,020 / 2,264` (`89.22%`), 3-seed mean **`87.40% ± 1.81%`**
- **Historical HV-04 (`CPU`, dynamic `amax`):** `2,019 / 2,264` (`89.18%`), 3-seed mean **`87.38% ± 1.79%`**

The root cause was dynamic per-batch `amax` computation inside `GradedQuantizer` (`GradedSpikeTokenizer.quantizer` and `SpikingSSMResetNeuron.graded_quantizer`) during `eval()`, making quantized activations dependent on batch composition and device floating-point execution. Meanwhile, Phase 4 fixed-point emulation (`FixedPointVariableDtSpikingSSM`) already calibrated static activation scales on the validation split (`87.47% ± 1.79%` SpiNNaker2 `INT16`, `87.49% ± 1.81%` Loihi 2 `24-bit`).

WP1.1 introduces **validation-calibrated static `GradedQuantizer` scales** persisted as checkpoint buffers and establishes a reproducible **`FP32-static`** reference without modifying or invalidating any completed Phase 0–4 artifacts or training-time dynamic QAT behavior.

---

## 2. Design Summary

1. **Training Behavior Preserved:** In `train()` mode (`self.training == True`), `GradedQuantizer` continues to compute per-batch dynamic `amax` (or `amin`/`amax`) with Straight-Through Estimator (STE) gradient flow.
2. **Validation-Only Calibration:** `calibrate_graded_quantizers` calibrates `GradedSpikeTokenizer.quantizer` and `blocks.{0,1}.neuron.graded_quantizer` stage-by-stage on the stratified SHD validation split (`816` samples, `0` test samples) under `torch.no_grad()`, storing `static_amax`, `static_x_min`, `static_x_max`, and `static_calibrated` as registered PyTorch buffers without modifying learned weights.
3. **Strict Evaluation Enforcement & Legacy Compatibility:**
   - Calibrated checkpoints persist both `model_state_dict` and `tokenizer_state_dict`.
   - `load_and_verify_checkpoint(..., require_static_calibration=True)` enforces static scale availability and sets `require_static_eval=True`, raising `RuntimeError` if static evaluation is attempted without calibration.
   - Legacy pre-WP1.1 checkpoints are explicitly flagged (`legacy_uncalibrated_checkpoint=True`, `graded_quantizer_static_calibrated=False`) and can be migrated non-destructively via `calibrate_and_save_checkpoint`.
4. **Strict IEEE FP32 CUDA Parity:** On Ampere GPUs, disabling cuDNN TF32 (`torch.backends.cudnn.allow_tf32 = False` alongside `matmul.allow_tf32 = False`) ensures true 23-bit-mantissa FP32 execution matching CPU, resolving a 1-sample TF32 flip on `seed=42` (`#1568`).

---

## 3. Re-Evaluated `ARCH-01` Results (`FP32-static`, `N = 2,264`)

| Seed | CPU correct | CUDA correct | Total samples | CPU accuracy | CUDA accuracy | Count difference |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 1,979 | 1,979 | 2,264 | 87.41% | 87.41% | 0 |
| 43 | 1,935 | 1,935 | 2,264 | 85.47% | 85.47% | 0 |
| 44 | 2,018 | 2,018 | 2,264 | 89.13% | 89.13% | 0 |

- **Historical References (Preserved Unchanged):** `87.40% ± 1.81%` (Stage A CUDA dynamic) and `87.38% ± 1.79%` (HV-04 CPU dynamic)
- **New `FP32-static` Reference:** **`87.34% ± 1.83%`** (identical on CPU and CUDA, `0` sample-level prediction mismatches across all `6,792` evaluations)
- **Phase 4 Fixed-Point References (Unchanged):** `87.47% ± 1.79%` (SpiNNaker2 `INT8w/INT16s`) and `87.49% ± 1.81%` (Loihi 2 `INT8w/24-bit`)

---

## 4. Artifact Locations

- [wp1.1_evaluation_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.1/wp1.1_evaluation_report.md) / [wp1.1_evaluation_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.1/wp1.1_evaluation_report.json)
- [wp1.1_calibration_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.1/wp1.1_calibration_report.md) / [wp1.1_calibration_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.1/wp1.1_calibration_report.json)
- [wp1.1_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.1/wp1.1_manifest.json)
- [wp1.1_test_evidence.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.1/wp1.1_test_evidence.json)
- [wp1.1_implementation_summary.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.1/wp1.1_implementation_summary.md)
