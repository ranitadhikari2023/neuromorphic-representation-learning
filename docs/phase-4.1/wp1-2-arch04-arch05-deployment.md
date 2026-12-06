# Phase 4.1 WP1.2 — `ARCH-04` and `ARCH-05` Deployment Evaluation (`TimeConditionedS5`)

**Status:** Wave 1, WP1.2 | **Backbone:** `TimeConditionedS5` (`ZOH`, non-spiking ANN) | **Date:** 2026-12-06

---

## 1. Objective and Architectural Distinction

Phase 4 Stage B and Stage D previously omitted `ARCH-04` (`TimeConditionedS5` FP32 continuous ANN reference) and `ARCH-05` (`TimeConditionedS5` `INT8w/INT16s` quantized comparison). Unlike `VariableDtSpikingSSM` (`ARCH-01`, `ARCH-02`), `TimeConditionedS5` is a **non-spiking continuous ANN**:

- Uses `SigmaDelta K=64` binary input tokens (`threshold = 114.1015625`).
- Applies pre-norm residual blocks (`blocks.{i}.norm`), ZOH diagonal complex SSM (`blocks.{i}.ssm`), **continuous float-valued `GELU` activations** (`blocks.{i}.act`), dense `Linear(128 -> 256) + GLU` (`blocks.{i}.mix`), and a **final post-block `LayerNorm`** (`model.norm`) before masked mean pooling.
- Contains **no** spiking neuron threshold, membrane reset, or binary/graded spike emission.

To preserve these semantics faithfully, WP1.2 implements `FixedPointTimeConditionedS5` (`NON_SPIKING_EMULATOR`) and `calibrate_time_conditioned_s5_scales` in [fixed_point.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/fixed_point.py), sharing only the diagonal complex SSM recurrence and precision contracts with `FixedPointVariableDtSpikingSSM`.

---

## 2. Three-Seed Evaluation Summary (`N = 2,264` SHD Test)

| Architecture | Evidence Level | Classification | Seed 42 | Seed 43 | Seed 44 | 3-Seed Mean ± Std |
|---|---|---|---:|---:|---:|---:|
| **`ARCH-04`** | `1_reference_fp32_evaluation` | `REFERENCE_FP32` | 86.53% (`1,959`) | 86.44% (`1,957`) | 87.54% (`1,982`) | **86.84% ± 0.61%** |
| **`ARCH-05` (SpiNNaker2 `INT8w/INT16s`)** | `3_software_deployment_emulation` | `NON_SPIKING_EMULATOR` | 86.75% (`1,964`) | 86.40% (`1,956`) | 87.90% (`1,990`) | **87.01% ± 0.79%** |
| **`ARCH-05` (Loihi 2 `INT8w/24-bit` SW)** | `3_software_deployment_emulation` | `NON_SPIKING_EMULATOR` | 86.79% (`1,965`) | 86.48% (`1,958`) | 87.85% (`1,989`) | **87.04% ± 0.72%** |

All historical Phase 0–4 artifacts (`results/phase-4/aggregated/hv04_hv05_full_deployment_report.json`, `stage_b_fidelity_report.json`) and WP1.1 artifacts (`results/phase-4.1/WP1.1/`) remain untouched.

---

## 3. Artifact Locations

- Unified Report: [hv04_hv05_full_deployment_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.2/hv04_hv05_full_deployment_report.json)
- Stage B Report: [stage_b_arch04_arch05_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.2/stage_b_arch04_arch05_report.json)
- Markdown Report: [wp1.2_deployment_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.2/wp1.2_deployment_report.md)
- Implementation Summary: [wp1.2_implementation_summary.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.2/wp1.2_implementation_summary.md)
- Manifest: [wp1.2_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.2/wp1.2_manifest.json)
- Test Evidence: [wp1.2_test_evidence.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.2/wp1.2_test_evidence.json)
