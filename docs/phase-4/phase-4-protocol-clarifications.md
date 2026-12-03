# Phase 4 Protocol Clarifications — Namespace & Contract Disambiguation

**Project:** Neuromorphic Representation Learning  
**Reference Protocol:** [phase-4-hardware-validation-benchmark-protocol.md](./phase-4-hardware-validation-benchmark-protocol.md)  
**Date:** 2026-12-03

---

## 1. Resolution of `HV-01`–`HV-05` Identifier Collision

In [phase-4-hardware-validation-benchmark-protocol.md](./phase-4-hardware-validation-benchmark-protocol.md), the identifier range `HV-01` through `HV-05` is reused across two distinct tables:

- **Section 8 (Table 8.1):** Uses `HV-01`–`HV-05` as **benchmark architecture candidate identifiers**.
- **Section 13 (Table 13.1):** Uses `HV-01`–`HV-12` as **experimental programme identifiers**.

To eliminate ambiguity in Phase 4 YAML configurations, Python modules, result schemas, and MLflow tags while **preserving the original protocol document verbatim**, Phase 4 code and artifacts enforce two strictly separated identifier namespaces:

### 1.1 Architecture Candidate Namespace (`architecture_id`: `ARCH-01`–`ARCH-05`)

| `architecture_id` | Protocol Section 8 Label | Architecture & Discretization | Tokenizer & Payload | Precision Contract | Checkpoint Source |
|---|---|---|---|---|---|
| **`ARCH-01`** | Protocol Sec. 8 `HV-01` | `VariableDtSpikingSSM` (`Dirac` target / `ZOH` Phase 3 ref) | `GradedSigmaDelta K=64` (`graded_8bit`) | `INT8w / INT16s` (STE QAT target) | **Target:** `results/phase-4/predeployment/arch01_dirac_graded8b_qat/` (seeds 42–44); **Ref:** `results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit/` |
| **`ARCH-02`** | Protocol Sec. 8 `HV-02` | `VariableDtSpikingSSM` (`Dirac` & `ZOH`) | `SigmaDelta K=64` (`binary`) | `INT8w / INT16s` (PTQ on Dirac; STE QAT on ZOH) | `results/phase-3/raw/wp3_ablations/discretization/k64_dirac/` & `results/phase-3/raw/wp3_ablations/qat/k64_int8w_int16s/` |
| **`ARCH-03`** | Protocol Sec. 8 `HV-03` | `VariableDtSpikingSSM` (`ZOH` / `Dirac`) | `GradedSigmaDelta K=64` (`graded_8bit`) | `FP32` / `INT16w / INT16s` | `results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit/` |
| **`ARCH-04`** | Protocol Sec. 8 `HV-04` | `TimeConditionedS5` (`ZOH`, non-spiking ANN) | `SigmaDelta K=64` (`K=100` secondary) | `FP32` | `results/phase-3/raw/wp2_shd/sigma_delta_k64/time_conditioned_s5/` |
| **`ARCH-05`** | Protocol Sec. 8 `HV-05` | `TimeConditionedS5` (`ZOH`, non-spiking ANN) | `SigmaDelta K=64` | `INT8w / INT16s` PTQ | Quantized from `ARCH-04` checkpoints |

### 1.2 Experiment Programme Namespace (`experiment_id`: `HV-01`–`HV-12`)

`HV-01` through `HV-12` in all Phase 4 scripts, configs, and result logs refer **exclusively** to the twelve experiments defined in Section 13 of the protocol (`HV-01`: Environment Readiness, `HV-02`: Early Probe, `HV-03`: Numerical Conversion & LUTs, `HV-04`: Primary K=64 Deployment, `HV-05`: Binary vs Graded Comparison, `HV-06`: INT8w/INT16s/24-bit State Validation, `HV-07`: Variable-Δt & Exponential Approximations, `HV-08`: Latency & Throughput, `HV-09`: Energy & Power, `HV-10`: Long-Sequence Stress Test, `HV-11`: CPU/GPU Baselines, `HV-12`: Conditional Cross-Modal Validation).

---

## 2. Clarifications on Tokenizer Calibration & Static Graded Scales

1. **Tokenizer Threshold Source of Truth:** All `SigmaDeltaTokenizer` instantiations for SHD in Phase 4 must read `calibrated_threshold` from [sigma_delta_calibrated.json](../../configs/phase-2/tokenizer/sigma_delta_calibrated.json) (`K=16: 472.578125`, `K=32: 238.7890625`, `K=64: 114.1015625`, `K=100: 71.240234375`, `K=128: 51.7578125`) and write that exact value into every resolved Phase 4 YAML config.
2. **Static Scale Calibration Policy:** Software `GradedQuantizer` uses dynamic per-batch `amax`. For hardware fixed-point deployment (`Stage B`), static scale factors for graded input tokens and post-SSM graded spikes are calibrated strictly on the SHD **train/validation** splits (`7,340 + 816`), never on the `2,264`-sample speaker-held-out test split.

---

## 3. Clarifications on Platform Arithmetic Non-Interchangeability

- **SpiNNaker2 Fixed-Point Contract:** `INT8` weights (`[-127, 127]`), `INT16` recurrent states and decays (with `INT32` intermediate accumulators and saturating writeback), `29-bit` MAC array accumulator for `INT8 × INT8` projections, and `Exp/Log` accelerator + `Q15` trig LUTs.
- **Intel Loihi 2 Fixed-Point Contract:** `INT8` synaptic weights, `24-bit` signed fixed-point compartment states (`[-2^23, 2^23 - 1]` with documented radix shift), `8-bit` graded spike payloads, and quantized LUT / PWL / radix-2 decay (or explicitly tagged Lakemont/host-assisted $\bar{A}_k$ generation).
- **Strict Separation:** No result obtained from `INT16` SpiNNaker2 fixed-point emulation is claimed as `24-bit` Loihi 2 execution, and no Tier 1–3 software/simulator result is claimed as Tier 4–5 physical silicon measurement.
