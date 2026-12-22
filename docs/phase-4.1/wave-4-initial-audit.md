# Wave 4 Initial Repository Audit (WP4.0)

**Date:** 2026-12-10  
**Repository:** `neuromorphic-representation-learning`  
**Branch:** `main`  
**Starting HEAD SHA:** `dfedaa2` (`fix(ci): restore Wave 3 reproducibility and test portability`)  
**Scope:** Pre-execution audit for Phase 4.1 — Wave 4 (Cross-Modal Data Validation)

> **Superseded (Phase 4.1 Wave 4):** This pre-execution audit snapshot (2026-12-10) captured the repository state *before* Wave 4 downloaded `N-MNIST`, `DVS128 Gesture`, and `SSC` and ran the 3-seed cross-modal benchmarks. All three datasets are now present locally (MD5 verified) and Wave 4 is **COMPLETE** in software and fixed-point emulation; see [wave-4-final-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-final-report.md) and [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md).

---

## 1. Current Repository State

- **Git status:** Clean except for one pre-existing user-modified file (`M results/phase-4.1/wp3-3-real-long-sequence/experimental_protocol.md`), which is preserved untouched.
- **Tooling & Baseline Verification:**
  - Python: `3.11.9` (`.venv`)
  - PyTorch: `2.6.0+cu124`
  - `ruff check src tests scripts`: **PASS** (0 issues)
  - `mypy src`: **PASS** (0 issues in 83 source files)
  - `pytest -q`: **PASS** (`155 passed in 50.69s`)

---

## 2. Completed Waves 0–3 Confirmation

Repository artifacts under `results/phase-4.1/` confirm Waves 0–3 are complete and frozen:
- **Wave 0 (`wave-0/`):** Environment rebuilt to Python `3.11.9`, Linux CI added, status docs synchronized (`wp0.1_manifest.json`, `wp0.2_manifest.json`, `wp0.3_manifest.json`).
- **Wave 1 (`WP1.1`–`WP1.3`):** Static-scale `GradedQuantizer`, `ARCH-04`/`ARCH-05` Stage B/D comparisons, and 3-seed `HV-09` energy telemetry.
- **Wave 2 (`WP2.1`–`WP2.3`):** Event-driven `SigmaDeltaTokenizer` (`O(N_events)` CSR path), Cortex-M4F C kernel audit/cross-compile verification, and matched-architecture Gate G3 controls.
- **Wave 3 (`wp3-1`–`wp3-4`):** Phase 2 secondary seeds (`WP3.1`), speed invariance (`WP3.2`), real long-sequence `sMNIST T=784` + `SHD K=512` (`WP3.3`), and `LayerNorm`/`GLU` hardware-friendly alternatives (`WP3.4`).

---

## 3. Existing Dataset Support

| Dataset | Existing Loader | Current Mode | Local Archive Status |
|---|---|---|---|
| **SHD** | `src/neuromorphic_learning/data/datasets/shd.py` | `fixed_frame_toframe` & `raw_events` CSR | Present & verified |
| **sMNIST** | `src/neuromorphic_learning/data/datasets/sequential_mnist.py` | Dense sequence (`T=784`) | Present & verified |
| **N-MNIST** | `src/neuromorphic_learning/data/datasets/nmnist.py` | `EventToDenseFrames` (`ToFrame`) only | **Absent** under `data/raw/` |
| **DVS128 Gesture** | `src/neuromorphic_learning/data/datasets/dvs_gesture.py` & `phase3/dvs_gesture_raw_events.py` | `fixed_frame_toframe` & `raw_events` CSR (`32x32x2 -> 2048 ch`) | **Absent** under `data/raw/` |
| **SSC** | `src/neuromorphic_learning/data/datasets/phase3/ssc_raw_events.py` | `fixed_frame_toframe` & `raw_events` CSR (`700 ch`) | **Absent** under `data/raw/` |

---

## 4. Existing Tokenizer and Model Support

- **Tokenizers (`src/neuromorphic_learning/tokenization/`):**
  - `SigmaDeltaTokenizer` (`sigma_delta.py`): Vectorized `event_driven` CSR accumulator supporting arbitrary `input_channels` and `token_dim` (identity or projected), `soft_reset`/`error_feedback`, and `binary_output=True/False`.
  - `SpatialPatchEventTokenizer` (`dvs_gesture_raw_events.py`, registered as `dvs_spatial_patch` in `tokenization/registry.py`): Maps `32x32x2` (`2048` ch) DVS128 events into `64` `4x4x2` spatial patches with microsecond timestamps and `max_tokens=128`.
  - `GradedSpikeTokenizer` / `GradedQuantizer` (`graded.py`): Symmetric 8-bit STE payload quantization.
- **Sequence Models (`src/neuromorphic_learning/models/`):**
  - `VariableDtSpikingSSM` (`variable_dt_ssm.py`): Continuous-time spiking SSM supporting `dirac`/`zoh`, `parallel_no_reset`/`sequential_reset`, `binary`/`graded_8bit`, and STE QAT (`ARCH-01`: `d_model=128, state_dim=64, num_layers=2, dirac, graded_8bit, qat_enabled=True`).
  - `TimeConditionedS5` (`time_conditioned_s5.py`): Continuous-time ANN S5 reference.
  - `TBPTT` (`training/tbptt.py`): Chunked truncated backpropagation through time (`W=64`) for memory-constrained long sequences.

---

## 5. Existing Fixed-Point Support

- `FixedPointVariableDtSpikingSSM` (`src/neuromorphic_learning/evaluation/phase4/fixed_point.py`):
  - `PlatformPrecisionContract.spinnaker2_int16()`: `INT8` weights, `INT16` state, `INT16` decay, `INT32` accumulator, `fixed_point_int32` LayerNorm, `lut_256` GLU sigmoid.
  - `PlatformPrecisionContract.loihi2_24bit()`: `INT8` weights, `24-bit` state/accumulator, `INT16` decay, `fp32_offload` LayerNorm, `pwl_16seg` GLU sigmoid.
  - `calibrate_fixed_point_scales()` + `DecayApproximationConfig` (`direct_exp`, `log1p_lut`).
  - Compatible with arbitrary `input_dim` and `num_classes` once a `VariableDtSpikingSSM` checkpoint is loaded.

---

## 6. Dataset Archive Availability

- None of `N-MNIST`, `DVS128 Gesture`, or `SSC` raw archives are currently present in `data/raw/`.
- All three are supported by `tonic.datasets` (`NMNIST`, `DVSGesture`, `SSC`) with documented official MD5 checksums in `nmnist.py`, `dvs_gesture_raw_events.py`, and `ssc_raw_events.py`.
- Acquisition will proceed in priority order (N-MNIST -> DVS128 Gesture -> SSC), checking archive sizes and disk space before downloading, and recording SHA-256/MD5 checksums and dataset manifests under `results/phase-4.1/wave-4/`.

---

## 7. Storage and Compute Constraints

- **Disk Space:** `D:\` has `185.14 GB` free; `C:\` has `21.32 GB` free. Sufficient for N-MNIST (~1.1 GB), DVS128 Gesture (~1.3 GB), and SSC (~6–7 GB) plus CSR caches and checkpoints.
- **Compute:**
  - GPU: `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4.29 GB` VRAM), CUDA `12.4`.
  - Due to `4.29 GB` VRAM, GPU-heavy runs must execute sequentially (never concurrently), and SSC (`L >= 1000`, ~104k samples) will require memory-bounded `TBPTT (W=64)` and/or reduced batch size / token budget `K` if feasible.

---

## 8. Missing Implementation Components

1. **N-MNIST Raw-Event Pipeline (`nmnist_raw_events.py`):** Existing `NMNISTDataset` only outputs dense `ToFrame` tensors. A `NMNISTRawEventDataset` + CSR cache (serializing `(t, x, y, p)` on `34x34x2 = 2312` channels, analogous to `DVSGestureRawEventDataset`) is needed to run event-driven tokenization (`SpatialPatchEventTokenizer` or `SigmaDeltaTokenizer`) and `VariableDtSpikingSSM` without losing microsecond timing.
2. **Wave 4 Execution Queue & Experiment Runner:** Reuse the `execution_queue.json` schema under `results/phase-4.1/wave-4/execution_queue.json` (preserving historical `results/phase-3/manifests/execution_queue.json` untouched) and add a reproducible Wave 4 runner for training, FP32 reference evaluation, and fixed-point validation (`spinnaker2_int8w_int16s` & `loihi2_int8w_24bit`).
3. **Cross-Modal Aggregation & Tests:** Automated tests for N-MNIST raw-event pipeline, `SpatialPatchEventTokenizer` edge cases, fixed-point cross-modal compatibility, and `cross_modal_comparison.csv` synthesis.

---

## 9. Proposed Wave 4 Experiment Matrix

| Priority | Modality | Dataset Split | Tokenizer | Backbone | Seeds | Fixed-Point Contracts |
|---|---|---|---|---|---|---|
| **1 (WP4.1–4.3)** | N-MNIST (`34x34x2`, 10 classes) | Official train/test (stratified 10% val) | `SigmaDeltaTokenizer` (`2312 -> 256` or `SpatialPatch` `34x34x2`) | `VariableDtSpikingSSM` (`ARCH-01`: `Dirac + graded_8bit + QAT`) | 42, 43, 44 | `spinnaker2_int8w_int16s`, `loihi2_int8w_24bit` |
| **2 (WP4.4)** | DVS128 Gesture (`32x32x2`, 11 classes) | Official subject-isolated train/test (10% val) | `SpatialPatchEventTokenizer` (`4x4x2 -> 64` patches) | `VariableDtSpikingSSM` (`ARCH-01`: `Dirac + graded_8bit + QAT`) | 42, 43, 44 | `spinnaker2_int8w_int16s`, `loihi2_int8w_24bit` |
| **3 (WP4.5)** | SSC (`700 ch`, 35 classes) | Official speaker-disjoint train/valid/test | `SigmaDeltaTokenizer` (`700 ch`, `event_driven`) | `VariableDtSpikingSSM` (`TBPTT W=64` if VRAM-bound) | 42, 43, 44 (if feasible) | `spinnaker2_int8w_int16s`, `loihi2_int8w_24bit` |

---

## 10. Identified Risks and Dependencies

- **Network/Archive Availability:** Tonic upstream mirrors for N-MNIST, DVS128 Gesture, and SSC must be reachable; large downloads (especially SSC) may take substantial time or encounter mirror throttling.
- **4.29 GB VRAM Limit:** Full-sequence `SG-BPTT` on SSC (`~104k` samples, `L >= 1000`) will exceed 4.29 GB VRAM; `TBPTT (W=64)` and smaller batch sizes are required, and any reduced configuration must be explicitly distinguished in cross-modal comparisons.
- **DVS128 `SpatialPatchEventTokenizer` Grid Cap:** `n_steps = min(4096, ceil(max_dur / step_us) + 1)` at `step_us = 5000.0` covers up to `20.48 s`, which must be verified against actual DVS128 gesture recording durations (`~6 s`).
