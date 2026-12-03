# Phase 4 Repository & Experimental Readiness Audit

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 4 — Stream 3: Neuromorphic Hardware Validation & Algorithm–Hardware Co-Design  
**Audit Date:** 2026-12-03  
**Git Branch & Base Commit:** `main` @ `120488b` (`Complete Phase 3 variable-dt spiking sequence modelling`)  
**Working Tree State at Audit:** Clean tracked files; untracked `docs/phase-4/phase-4-hardware-validation-benchmark-protocol.md` present prior to Phase 4 implementation.

---

## Verification Classification Legend

Every capability, artifact, and dependency below is tagged strictly according to direct repository inspection and command execution:

- **VERIFIED:** Directly observed, loaded, or executed successfully in this session.
- **IMPLEMENTED BUT UNVERIFIED:** Source code or configuration exists in the repository, but end-to-end execution or hardware/archive validation has not been verified in this session.
- **NOT IMPLEMENTED:** Required for Phase 4 and does not yet exist in the repository.
- **BLOCKED:** Cannot execute due to an external dependency (missing dataset archive, absent SDK, or unprovisioned physical hardware).
- **REQUIRES HARDWARE ACCESS:** Dependent on physical Intel Loihi 2 (INRC) or SpiNNaker2 (SpiNNcloud/Manchester) hardware allocation or proprietary SDKs (`lava-loihi`).
- **PROPOSED:** Threshold or design parameter specified in the Phase 4 protocol awaiting research-lead sign-off or empirical calibration.

---

## 1. Existing Architecture

The repository implements the three-level neuromorphic pipeline across `src/neuromorphic_learning/`:

| Pipeline Level | Module / Class | Verified Implementation Details | Status |
|---|---|---|---|
| **Level 1 (Data & Raw Events)** | [shd.py](../../src/neuromorphic_learning/data/datasets/shd.py), [ssc_raw_events.py](../../src/neuromorphic_learning/data/datasets/phase3/ssc_raw_events.py), [dvs_gesture_raw_events.py](../../src/neuromorphic_learning/data/datasets/phase3/dvs_gesture_raw_events.py), [token_cache.py](../../src/neuromorphic_learning/data/datasets/phase3/token_cache.py) | Lossless CSR raw microsecond event loading (`SHDDataset`), `FrozenTokenDataset` / `FrozenTokenBatch` cache, `SSC` and `DVS128` loaders. | **VERIFIED** (SHD); **IMPLEMENTED BUT UNVERIFIED** on real data (SSC/DVS128 archives absent) |
| **Level 2 (Event Tokenizers)** | [sigma_delta.py](../../src/neuromorphic_learning/tokenization/sigma_delta.py), [graded.py](../../src/neuromorphic_learning/tokenization/graded.py), [alif.py](../../src/neuromorphic_learning/tokenization/alif.py), [brf.py](../../src/neuromorphic_learning/tokenization/brf.py), [registry.py](../../src/neuromorphic_learning/tokenization/registry.py) | `SigmaDeltaTokenizer` (`l1`, `soft_reset`, `step_us=500.0`, calibrated `K=64` threshold `114.1015625`), `GradedSpikeTokenizer` + `GradedQuantizer` (`8/16-bit` symmetric STE preserving exact `0.0` sparsity), `ALIFTokenizer`, `SpatialPatchEventTokenizer`. | **VERIFIED** |
| **Level 3 (Variable-Δt SSMs)** | [variable_dt_ssm.py](../../src/neuromorphic_learning/models/spiking_ssm/variable_dt_ssm.py), [variable_dt_dynamics.py](../../src/neuromorphic_learning/models/spiking_ssm/variable_dt_dynamics.py), [dt_discretization.py](../../src/neuromorphic_learning/models/spiking_ssm/dt_discretization.py), [spiking_resets.py](../../src/neuromorphic_learning/models/spiking_ssm/spiking_resets.py), [time_conditioned_s5.py](../../src/neuromorphic_learning/models/ann/time_conditioned_s5.py) | `VariableDtSpikingSSM` (`d_model=128`, `state_dim=64`, `num_layers=2`, `225,556` params): `Linear(700, 128)` → 2×(`LayerNorm(128)` + complex diagonal SSM (`zoh`/`dirac`/`bilinear`/`euler`) + `SpikingSSMResetNeuron` (`parallel_no_reset`/`sequential_reset`, `binary`/`graded_8bit`) + `Conv1d(128, 256, k=1)` + `GLU`) → `mean` pool → `Linear(128, 20)`. | **VERIFIED** |
| **End-to-End Wrapper** | [tokenized_pipeline.py](../../src/neuromorphic_learning/models/tokenized_pipeline.py) | `TokenizedSequenceClassifier` passes `tokens`, `token_lengths`, `token_timestamps_us`, `sample_durations_us` when `backbone.supports_timestamps == True`. | **VERIFIED** |

### Critical Architectural Findings for Hardware Mapping
1. **Tokenizer External to Backbone Checkpoints:** In Phase 3, `VariableDtSpikingSSM` backbones were trained on `FrozenTokenDataset` caches (`data/processed/phase3_token_caches/`), so `best_model.pt` stores only the 32 backbone tensors (`encoder`, `blocks.0/1`, `norms.0/1`, `classifier`) and **not** the tokenizer state.
2. **Stale Static Threshold in Phase 3 `config.resolved.yaml`:** In `scripts/phase3/run_sequence_benchmarks.py`, `_load_frozen_tokenizer()` loaded the calibrated threshold `114.1015625` from [sigma_delta_calibrated.json](../../configs/phase-2/tokenizer/sigma_delta_calibrated.json), while `deep_merge()` left `tokenizer.threshold: 71.240234375` (from `sigma_delta.yaml`) in `k64_dirac` and `k64_int8w_int16s` `config.resolved.yaml` files. Phase 4 must resolve thresholds strictly from `sigma_delta_calibrated.json` and save the true calibrated threshold in resolved configs.
3. **Dynamic Per-Batch `amax` in `GradedQuantizer`:** `GradedQuantizer` in `graded.py` computes `max_abs = x.detach().abs().amax()` dynamically per batch/sample, which cannot be deployed directly on neuromorphic silicon without static `train/val`-calibrated fixed-point scaling.
4. **Non-Spiking & Transcendental Operators:** `VariableDtSpikingSSM` contains `nn.LayerNorm(128)`, `Conv1d + nn.GLU` (sigmoid + elementwise product), complex `B/C` projections, and `128` complex `exp()` evaluations per token (`P=64, L=2`).

---

## 2. Completed Phase 0–3 Capabilities

- **Phase 0–2 Regression Suite:** `38 / 38` tests pass in `47.264s` (`python -m unittest discover -s tests -v`). **VERIFIED**.
- **Phase 3 Unit/Integration Suite:** `19 / 19` tests pass in `2.258s` (`python -m unittest discover -s tests/phase3 -v`). *(Note: `pytest 9.2.0` fails internally in this `.venv` with `AttributeError: 'NodeId' object has no attribute '_str_cache'`, so `unittest` is the verified test runner.)* **VERIFIED**.
- **Linter:** `ruff check src tests scripts` passes with zero errors (`ruff 0.17.6`). **VERIFIED**.
- **Historical Data & Checkpoints Preserved:** `27` Phase 1 checkpoints (`experiments/phase-1/`), `42` Phase 2 checkpoints (`experiments/phase-2/`), `135` Phase 3 checkpoints (`results/phase-3/raw/`: `3` smoke + `84` WP2 + `48` WP3), and all aggregated CSVs/manifests in `results/phase-1/`, `results/phase-2/`, `results/phase-3/` are intact and untouched. **VERIFIED**.
- **Phase 3 Scientific Results (Software Only):**
  - `GradedSigmaDelta 8-bit K=64` + `VariableDtSpikingSSM` (`ZOH`, `graded_8bit`, FP32): `87.66% ± 0.11%` SHD test accuracy (`mean_tokens = 67.29`, `31.30 µJ` analytical Horowitz proxy). **VERIFIED** (historical CSV/JSON).
  - `SigmaDelta K=64` + `VariableDtSpikingSSM` (`Dirac`, `binary`, FP32): `87.59% ± 2.29%` (`seed 42: 89.71%`, `22.96 µJ` analytical proxy). **VERIFIED** (historical CSV/JSON).
  - `SigmaDelta K=64` + `VariableDtSpikingSSM` (`ZOH`, `binary`, STE QAT `INT8w/INT16s`): `84.23% ± 0.54%` (`100.31%` probe retention). **VERIFIED** (historical CSV/JSON).
  - Gate G3 Decision: `SG-BPTT` primary, `TBPTT (W=64)` memory-bounded fallback; `e-prop` and `PCN` excluded from primary supervised deployment. **VERIFIED**.

---

## 3. Available Checkpoints and Actual Configurations

| Checkpoint Group | Path Pattern | Seeds | Discretization | Output Mode | STE QAT | Status |
|---|---|---:|---|---|---|---|
| **Combined Primary Target (`ARCH-01` target)** | *Does not exist yet* | — | `dirac` | `graded_8bit` | `True (INT8w/INT16s)` | **NOT IMPLEMENTED** (Must train in WP4.1 / Stage A) |
| **Graded 8-bit ZOH (`ARCH-01` baseline / `ARCH-03`)** | `results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit/seed_{42,43,44}/checkpoints/best_model.pt` | 3 | `zoh` | `graded_8bit` | `False` | **VERIFIED** (loaded `seed_42`, 32 keys, finite) |
| **Dirac Binary (`ARCH-02`)** | `results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_{42,43,44}/checkpoints/best_model.pt` | 3 | `dirac` | `binary` | `False` | **VERIFIED** |
| **ZOH Binary STE QAT (`ARCH-02` QAT)** | `results/phase-3/raw/wp3_ablations/qat/k64_int8w_int16s/seed_{42,43,44}/checkpoints/best_model.pt` | 3 | `zoh` | `binary` | `True (8w/16s)` | **VERIFIED** |
| **TimeConditionedS5 (`ARCH-04` / `ARCH-05`)** | `results/phase-3/raw/wp2_shd/sigma_delta_k64/time_conditioned_s5/seed_{42,43,44}/checkpoints/best_model.pt` | 3 | `zoh` | Continuous ANN | `False` | **VERIFIED** |
| **K=16 / K=100 / K=128 Checkpoints** | `results/phase-3/raw/wp2_shd/sigma_delta_k{16,100,128}/.../seed_{42,43,44}/checkpoints/best_model.pt` | 3 | `zoh` | `binary` | `False` (QAT at K=100) | **VERIFIED** |
| **Early Tiny Probe (`HV-02`: `d=32, P=16, L=1`)** | *Does not exist yet* | — | `dirac` | `binary` & `graded_8bit` | `True` | **NOT IMPLEMENTED** (Must train in WP4.3) |

---

## 4. Current Dataset Readiness

| Dataset | Split Counts | Local Files & Integrity | Status |
|---|---|---|---|
| **SHD** | `7,340` train / `816` val (`seed=42`) / `2,264` official test | `data/raw/SHD/shd_{train,test}.h5` + CSR caches `data/processed/shd_raw_events_csr/shd_{train,test}_raw.pt` + [shd_raw_manifest.json](../../data/manifests/shd_raw_manifest.json) + `phase3_token_caches/` | **VERIFIED** |
| **SSC** | `75,466` / `9,981` / `20,382` (official) | `ssc_raw_events.py` implemented; raw HDF5 archives **absent** from `data/` | **BLOCKED** (missing archives) |
| **DVS128 Gesture** | `~1,076` / `~120` / `264` (subject-isolated) | `dvs_gesture_raw_events.py` + `SpatialPatchEventTokenizer` implemented; raw archives **absent** from `data/` | **BLOCKED** (missing archives) |

---

## 5. Existing Quantization Capabilities

- **In-Training STE QAT (`variable_dt_ssm.py`):** `ste_symmetric_fake_quant` (8-bit weights: `encoder`, `B_re/im`, `C_re/im`, `D`, `Conv1d`, `classifier`) and `ste_complex_fake_quant` (16-bit states/decays: `a_bar`, `b_scale`, `states`). Does **not** quantize `LayerNorm` parameters, `log_dt`, `log_lambda_neg_real`, `lambda_imag`, `ln_vth`, or `GLU` sigmoid in QAT. **VERIFIED**.
- **Phase 3 Zero-Exemption PTQ Audit (`quantization_metrics.py`):** Applies post-training symmetric fake quantization (`INT16`, `INT8w/INT16s`, `INT8`, `INT4`) in floating-point representation (`round(x / scale) * scale`) without integer fixed-point Q-format arithmetic, bit-shift scaling, saturating overflow tracking, or `exp(A * dt)` LUT/PWL approximations. **VERIFIED** (as fake-quant only).
- **True Bit-Accurate Integer Fixed-Point Inference:** Not yet implemented. **NOT IMPLEMENTED**.

---

## 6. Hardware SDK Availability

| Package / Toolchain | `.venv` Status | Notes & Constraints | Classification |
|---|---|---|---|
| `nir` (`1.0.8`), `nirtorch` (`2.6`) | Installed | Verified importable in `.venv` | **VERIFIED** (software IR) |
| `snntorch` (`1.0.0`), `tonic` (`1.7.0`), `neurobench` (`2.4.0`) | Installed | Verified importable in `.venv` | **VERIFIED** |
| `lava-nc`, `lava-dl` | **Not installed** | Requires isolated Linux/WSL2 env; absent from `.venv` | **NOT IMPLEMENTED / BLOCKED IN SANDBOX** |
| `lava-loihi` | **Not installed** | Proprietary Intel INRC package | **REQUIRES HARDWARE ACCESS** |
| `py-spinnaker2`, `brian2` | **Not installed** | Targets Linux / official Docker container (`spinnaker2/py-spinnaker2`) | **NOT IMPLEMENTED / BLOCKED IN SANDBOX** |
| Docker (`29.9.3`) & `wsl.exe` | Detected on Windows host | `docker --version` returns `29.9.3`; `docker config.json` and `wsl --status` return `Access is denied` inside sandbox | **IMPLEMENTED BUT UNVERIFIED** (host-only outside sandbox) |
| Physical Loihi 2 / SpiNNaker2 Boards | **None attached** | Neither INRC nor SpiNNcloud allocation requested/provisioned | **REQUIRES HARDWARE ACCESS** |

---

## 7. Available Computing Resources

- **Host OS:** `Windows-10-10.0.26300-SP0` (Windows 11 host). **VERIFIED**.
- **CPU:** `12th Gen Intel(R) Core(TM) i7-12650H` (`16` logical processors). **VERIFIED**.
- **System RAM:** `~15.68 GiB` (`16,831,729,664` bytes). **VERIFIED**.
- **GPU:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4,096 MiB` VRAM, Driver `621.47`, CUDA `12.4`, `torch 2.6.0+cu124`). **VERIFIED**.
- **Host GPU Power Telemetry:** `nvidia-smi --query-gpu=name,power.draw,power.limit,temperature.gpu` returns live `power.draw` (e.g., `13.52 W` idle) and temperature, with `power.limit = [N/A]` on laptop VBIOS. **VERIFIED** (host baseline telemetry only).

---

## 8. Existing Reusable Evaluation Utilities

- [accuracy.py](../../src/neuromorphic_learning/evaluation/accuracy.py): Classification accuracy, macro/weighted F1, confusion matrices. **VERIFIED**.
- [latency.py](../../src/neuromorphic_learning/evaluation/latency.py): `measure_inference_latency()` with `torch.cuda.synchronize()`, single-sample and batched decomposition (`prep`, `tok`, `model`, `e2e`). Needs Phase 4 extension for `T_io`, `T_decode`, P95/P99 percentiles, `q_RTF`, and `>= 100` `B=1` raw vectors. **VERIFIED**.
- [energy.py](../../src/neuromorphic_learning/evaluation/energy.py): Horowitz 45 nm analytical proxy (`is_estimated=True, is_measured=False`), `nvidia-smi` single-shot note, and physical-status guardrails. Needs Phase 4 time-series telemetry integration and 5-tier attribution. **VERIFIED**.
- [memory.py](../../src/neuromorphic_learning/evaluation/memory.py) & [variable_dt_metrics.py](../../src/neuromorphic_learning/evaluation/phase3/variable_dt_metrics.py): `estimate_hardware_sram_footprint()` provides analytical parameter+state byte sum (`~221.27 KiB`), excluding LUTs, code, buffers, and per-core `124 KiB` SpiNNaker2 limits. **VERIFIED**.
- [reproducibility.py](../../src/neuromorphic_learning/utils/reproducibility.py): Git SHA/dirty state, hardware metadata, `pip freeze`, deterministic seeds. **VERIFIED**.

---

## 9. Missing Implementation Components

1. **Protocol Namespace Clarification (`docs/phase-4/phase-4-protocol-clarifications.md`):** Disambiguate `HV-01..HV-05` architecture IDs (`ARCH-01..ARCH-05`) from `HV-01..HV-12` experiment IDs. **NOT IMPLEMENTED**.
2. **Phase 4 Configs, Results, and Package Skeleton:** `configs/phase-4/`, `src/neuromorphic_learning/evaluation/phase4/`, `scripts/phase4/`, `tests/phase4/`, `results/phase-4/`. **NOT IMPLEMENTED**.
3. **WP4.0 Environment Audit Artifacts:** `env_audit.json`, `requirements-hw.txt`, `requirements-lock.txt`, `docs/phase-4/hardware-readiness-report.md`. **NOT IMPLEMENTED**.
4. **WP4.1 Combined Deployment Checkpoints (`ARCH-01` target):** 3-seed (`42, 43, 44`) `VariableDtSpikingSSM + Dirac + GradedSigmaDelta K=64 + graded_8bit + STE QAT (INT8w/INT16s)` checkpoints, SHA-256 verification, and 2,264-sample FP32 reference + 32-sample state traces. **NOT IMPLEMENTED**.
5. **WP4.2 Fixed-Point & Decay Approximation Engine:** True integer/Q-format arithmetic (`INT8` weights, `INT16` Q-format vs `24-bit` Loihi 2 compartment simulation, saturating arithmetic, overflow counters, static `train/val` `GradedQuantizer` scales, `LayerNorm`/`GLU` fixed-point & affine folding analysis, and 5 `exp(A * dt)` approximation methods across LUT sizes `64, 128, 256, 512`). **NOT IMPLEMENTED**.
6. **WP4.3 Early Hardware Probe (`HV-02`):** Compact `d=32, P=16, L=1, Dirac, Mode B, K=32` binary/graded probe checkpoint, NIR export check, SpiNNaker2 C kernel & partitioning probe, Loihi 2 Lava/microcode mapping & simulator adapter. **NOT IMPLEMENTED**.
7. **WP4.4 / WP4.5 / WP4.6 / WP4.7 Benchmark & Stress Runners:** `HV-01..HV-12` runners, CPU/GPU controlled baselines (`B=1, 32, 64`), latency decomposition (`P95/P99`, `q_RTF`), NVML/RAPL/hardware energy framework, `K=128/512` stress tests, gate tracker (`P4-HV0`..`P4-HV6`), and final synthesis reports. **NOT IMPLEMENTED**.

---

## 10. Dependencies and Blockers

1. **Physical Hardware Access (`BLOCKED / REQUIRES HARDWARE ACCESS`):** Physical Intel Loihi 2 (`lava-loihi`, INRC) and SpiNNaker2 (`py-spinnaker2` physical board / SpiNNcloud) are not provisioned. Blocks Tier 4–5 physical silicon compilation, execution, and energy measurements.
2. **Local Neuromorphic SDKs & Sandbox Isolation (`BLOCKED` in sandbox / `UNVERIFIED` on host):** `lava-nc`, `lava-dl`, `py-spinnaker2`, and `brian2` are not installed in `.venv`, and Windows sandbox blocks WSL2/Docker socket access (`Wsl/E_ACCESSDENIED`, `.docker/config.json: Access is denied`).
3. **Absent Cross-Modal Archives (`BLOCKED`):** `SSC` and `DVS128 Gesture` archives are absent from `data/`, blocking `HV-12`.
4. **Software Prerequisites (Executable Immediately):** Combined Stage A checkpoint (`ARCH-01` target) must be trained and frozen before Stage B/C/D and `HV-03..HV-11` execution on `ARCH-01`.

---

## 11. Recommended Execution Order

1. **Phase 4 Infrastructure & Clarifications:** Create `docs/phase-4/phase-4-protocol-clarifications.md`, `configs/phase-4/`, `src/neuromorphic_learning/evaluation/phase4/`, `scripts/phase4/`, `tests/phase4/`, and `results/phase-4/`.
2. **WP4.0 Environment Audit (`HV-01`):** Run `audit_environment.py`, export `env_audit.json`, `requirements-hw.txt`, `requirements-lock.txt`, and `docs/phase-4/hardware-readiness-report.md`.
3. **WP4.1 Stage A Checkpoint Preparation:** Train 3-seed (`42, 43, 44`) combined `ARCH-01` checkpoints (`Dirac + GradedSigmaDelta K=64 + graded_8bit + STE QAT INT8w/INT16s`), verify SHA-256 and config parity for both new and existing Phase 3 comparison checkpoints, and export 2,264-sample FP32 reference + 32-sample state traces.
4. **WP4.6 Controlled CPU/GPU Baselines (`HV-11`):** Run single-thread CPU, multi-thread CPU, RTX 3050 Ti GPU (`FP32` and `AMP FP16`), and initial latency/power baselines across `B ∈ {1, 32, 64}`.
5. **WP4.2 Numerical Conversion & Decay Approximations (`HV-03, HV-06, HV-07`):** Run bit-accurate `INT8w/INT16s` (SpiNNaker2) and `INT8w/24-bit` (Loihi 2) conversion, `exp(A * dt)` LUT/PWL/radix-2 sweeps (`64..512` entries), `LayerNorm`/`GLU` fixed-point checks, and causal `shuffled_delta_t` / `uniform_reference` controls.
6. **WP4.3 Early Hardware Probe (`HV-02`):** Train compact probe (`d=32, P=16, L=1`), implement Loihi 2 & SpiNNaker2 probe adapters, run 100 repeated bit-accurate/NIR/C-kernel/partition checks, and document simulator/SDK blockers cleanly.
7. **WP4.4 Full-Model Mapping & Stress Tests (`HV-04, HV-05, HV-08, HV-09, HV-10, HV-12`):** Run multi-core partitioning, full 2,264-sample Stage D bit-accurate inference, latency decomposition, NVML/CPU energy benchmarking, `K=128/512` drift stress tests, and `HV-12` blocker verification.
8. **WP4.8 Synthesis & Regression:** Aggregate all evidence, evaluate Gates `P4-HV0`–`P4-HV6`, run full Phase 0–4 test suites and `ruff`, and deliver the final Phase 4 validation report and co-design guidelines.
