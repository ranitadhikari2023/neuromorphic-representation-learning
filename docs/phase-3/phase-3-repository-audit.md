# Phase 3 Repository Audit (WP0)

**Project:** Neuromorphic Representation Learning  
**Repository:** `D:\neuromorphic-representation-learning`  
**Audit Date:** 2026-12-03  
**Base Commit:** `c0ec910cc16615516f9b162b72f0444b9305863d` (with untracked Phase 3 protocol files `configs/phase-3/benchmark_protocol.yaml`, `docs/phase-3/benchmark-protocol.md`, and `data/manifests/shd_raw_manifest.json` present at audit start)  
**Audit Snapshot:** [wp0_audit_snapshot.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/wp0_audit_snapshot.json)  
**Audit Script:** [audit_repository.py](file:///d:/neuromorphic-representation-learning/scripts/phase3/audit_repository.py)

---

## 1. Scientific Objective & Research Context

Before implementing Phase 3 variable-$\Delta t$ sequence architectures (WP1–WP3), alternative learning rules (WP4), and cross-modal datasets (WP5), WP0 audits the exact repository state, verifies Phase 0–2 preservation, validates existing tests and dependencies, and identifies interface gaps and compatibility risks.

---

## 2. Verified Repository Structure

The repository follows a modular `src/` layout:

- `src/neuromorphic_learning/`:
  - `data/`: `base.py`, `manifest.py`, `preprocessing/events.py`, `datasets/{shd.py, sequential_mnist.py, nmnist.py, dvs_gesture.py, lra.py, language.py, registry.py}`
  - `tokenization/`: `base.py`, `sigma_delta.py`, `alif.py`, `brf.py`, `graded.py`, `registry.py`
  - `models/`: `base.py`, `registry.py`, `tokenized_pipeline.py`, `ann/{gru.py, s5.py, transformer.py}`, `snn/rate_snn.py`, `spiking_ssm/{spiking_ssm_adapter.py, assets/mem_pred_d8k8_125.pkl}`
  - `training/`: `trainer.py`
  - `evaluation/`: `accuracy.py`, `benchmark_runner.py`, `embeddings.py`, `energy.py`, `latency.py`, `memory.py`, `neurobench_adapter.py`, `quantization.py`, `sparsity.py`, `synops.py`, `tokens.py`
  - `tracking/`: `mlflow_logger.py`
  - `utils/`: `config.py`, `reproducibility.py`
- `configs/`: `base.yaml`, `phase-1/`, `phase-2/`, `phase-3/benchmark_protocol.yaml`
- `data/`: `raw/{SHD, mnist}`, `processed/{shd_cache_bins100_twNone_binary, shd_raw_events_csr}`, `manifests/{sequential_mnist_manifest.json, shd_manifest.json, shd_raw_manifest.json}`
- `experiments/`: `phase-1/` (`27` checkpoints), `phase-2/` (`42` checkpoints), `_external_audit/`
- `results/`: `phase-1/`, `phase-2/` (`42` runs in `per_run_results.csv`, `22` groups in `aggregated_comparison.csv`)
- `docs/`: `hardware/`, `phase-0/`, `phase-1/`, `phase-2/`, `phase-3/benchmark-protocol.md`
- `scripts/`: `check_environment.py`, `train_baseline.py`, `train_tokenizer.py`, `run_phase2_sweeps.py`, `compare_baselines.py`, `compare_tokenizers.py`, `calibrate_sigma_delta.py`, `prepare_dataset.py`, `prepare_raw_events.py`, plus new `scripts/phase3/`
- `tests/`: `10` existing test files covering Phase 0–2 (`38` total tests)
- `mlruns/`: Local MLflow store (`140` total runs across experiments `280473520182411679` and `0`; `29` tagged `phase-1`, `42` tagged `phase-2`, `69` untagged/test runs)

---

## 3. Existing Model & Tokenizer Inventory

### 3.1 Sequence Models (`src/neuromorphic_learning/models/`)

| Model Class | File | Mechanism | Accepts `lengths`? | Accepts `timestamps_us`? |
|---|---|---|---|---|
| `GRUBaseline` | [gru.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/gru.py) | `nn.GRU` with `pack_padded_sequence` | Yes | No |
| `TransformerBaseline` | [transformer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/transformer.py) | `nn.TransformerEncoder` + sinusoidal PE | Yes (`src_key_padding_mask`) | No |
| `S5Baseline` | [s5.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py) | Diagonal HiPPO-LegS ZOH + `parallel_linear_scan(a_bar, b_u)` | Yes (`pool_sequence`) | No (uses uniform `a_bar` `(T, P)`) |
| `RateCodedSNN` | [rate_snn.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/snn/rate_snn.py) | `snntorch.Leaky` feedforward SNN | Yes | No |
| `SpikingSSMBaseline` | [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py) | `S4DKernel` + FFT conv (`SS4DBlock`) + `SDNNeuron` / `BPTTNeuron` | Yes (`pool_sequence`) | No (LTI FFT assumes uniform steps) |
| `TokenizedSequenceClassifier` | [tokenized_pipeline.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/tokenized_pipeline.py) | `BaseEventTokenizer` -> `SpikingSSMBaseline` | Yes (`safe_lengths`) | **Discards `tok_out.token_timestamps_us`** |

### 3.2 Tokenizers (`src/neuromorphic_learning/tokenization/`)

| Tokenizer | File | Output | Verified Status |
|---|---|---|---|
| `FixedFrameControlTokenizer` | [base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/base.py) | Dense `ToFrame(100)` wrapped as `TokenizationOutput` | Verified 3-seed (`79.87% ± 1.22%`) |
| `SigmaDeltaTokenizer` | [sigma_delta.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/sigma_delta.py) | Binary or residual asynchronous innovation tokens + exact `token_timestamps_us` | Verified 3-seed across `K ∈ {16, 32, 64, 100, 128}` |
| `ALIFTokenizer` | [alif.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/alif.py) | Learnable heterogeneous $\tau_m, \tau_a, \beta_a$ adaptive spikes + timestamps | Verified 3-seed at `K=64` (`83.80% ± 0.22%`); 1-seed at `K ∈ {16, 32, 100, 128}` |
| `BRFTokenizer` | [brf.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/brf.py) | Balanced Resonate-and-Fire | Verified 3-seed at `K=64` (`70.51% ± 2.32%`, rejected) |
| `GradedSpikeTokenizer` | [graded.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/graded.py) | `8-bit`/`16-bit` STE graded payloads preserving exact zero sparsity | Verified 3-seed for SD `8b`/`16b` at `K=64`; 1-seed for ALIF `8b`/`16b` |

---

## 4. Existing Dataset Inventory

| Dataset | Local Files Verified | Cache Status | Raw-Events Support |
|---|---|---|---|
| **SHD** | `data/raw/SHD/shd_{train,test}.h5` & `.zip` present; [shd_raw_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/shd_raw_manifest.json) present | `shd_train_raw.pt` (`704,127,620` B), `shd_test_raw.pt` (`205,002,938` B), plus `shd_cache_bins100_twNone_binary/` | **Implemented & verified** (`7,340 / 816 / 2,264`) |
| **sMNIST** | `data/raw/mnist/MNIST/raw/` present | N/A | N/A (Phase 1 discrete sequence anchor) |
| **SSC** | **No archive in `data/raw/SSC/`** | None | `SSCDataset` in [lra.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/lra.py) supports `ToFrame` only; `raw_events` + CSR cache missing |
| **DVS128 Gesture** | **No archive in `data/raw/DVSGesture/`** | None | `DVSGestureDataset` in [dvs_gesture.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/dvs_gesture.py) supports `ToFrame` only; `raw_events` + CSR cache missing |
| **Char-LM Stub** | Stub only in [language.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/language.py) | None | Optional conditional probe only |

---

## 5. Phase 2 Checkpoint Registry

- **Phase 1 Checkpoints:** `27` `best_model.pt` files preserved in `experiments/phase-1/`.
- **Phase 2 Checkpoints:** `42` `best_model.pt` files verified in `experiments/phase-2/`, matching all `42` `COMPLETED` entries in [experiment_status_audit.json](file:///d:/neuromorphic-representation-learning/results/phase-2/experiment_status_audit.json).
- **Verified Primary Anchors Present:**
  - `SigmaDelta K=16`: seeds `42, 43, 44` (`82.39% ± 1.47%`)
  - `SigmaDelta K=32`: seeds `42, 43, 44` (`83.42% ± 2.45%`)
  - `SigmaDelta K=64`: seeds `42, 43, 44` (`81.95% ± 1.80%`)
  - `SigmaDelta K=100`: seeds `42, 43, 44` (`86.70% ± 0.98%`)
  - `SigmaDelta K=128`: seeds `42, 43, 44` (`83.97% ± 1.04%`)
  - `ALIF K=64`: seeds `42, 43, 44` (`83.80% ± 0.22%`)
  - `Graded SigmaDelta 8-bit K=64`: seeds `42, 43, 44` (`84.45% ± 1.14%`)
  - `Graded SigmaDelta 16-bit K=64`: seeds `42, 43, 44` (`84.54% ± 3.06%`)
  - `FixedFrameControl`: seeds `42, 43, 44` (`79.87% ± 1.22%`)
- **Deferred Phase 2 Single-Seed Cells (Verified Absent for seeds 43, 44):**
  - `ALIF K=100` (`seed 42` present: `86.75%`; `seeds 43, 44` **not run**)
  - `ALIF K=16, 32, 128` (`seed 42` present; `seeds 43, 44` **not run**)
  - `Graded ALIF 8-bit K=64` (`seed 42` present: `85.51%`; `seeds 43, 44` **not run**)
  - `Graded ALIF 16-bit K=64` (`seed 42` present: `86.00%`; `seeds 43, 44` **not run**)

---

## 6. Dependency, Environment, and Hardware Readiness Status

Verified in `D:\neuromorphic-representation-learning\.venv\Scripts\python.exe`:

- **OS & Compute:** `Windows-10-10.0.26300-SP0`, `16` logical CPUs, `15.68 GiB` total RAM (`5.96 GiB` available at audit time), `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4,294,443,008` bytes = `4.0 GiB` VRAM, CUDA `12.4`). Note: global system Python is `3.14.4` without `torch`; all Phase 3 commands must target `.venv\Scripts\python.exe` (`Python 3.10.0`).
- **Core Packages:** `torch 2.6.0+cu124`, `snntorch 1.0.0`, `tonic 1.7.0`, `nir 1.0.8`, `nirtorch 2.6`, `neurobench 2.4.0`, `mlflow 3.18.0`, `numpy 2.2.6`, `scipy 1.15.3`, `scikit-learn 1.7.2`, `PyYAML 6.0.4`, `ruff 0.17.6`.
- **Hardware SDKs (Stream 3):** `brian2`, `spinnaker2`, and `lava` are **not installed** in the Windows `.venv`.

---

## 7. Existing Test & Linter Results

- **Unit & Integration Suite:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` → **38 tests ran in 39.872s, `OK` (100% pass)**.
- **Linter:** `.\.venv\Scripts\ruff.exe check src tests scripts` → **`All checks passed!`**.
- **Phase 1 Preservation Check:** Verified `results/phase-1/shd_multi_seed/aggregated_comparison.csv` (`spiking_ssm` = `0.806832`).

---

## 8. Missing Components (To Implement in Phase 3)

1. **WP1 Infrastructure:** Variable-$\Delta t$ extraction, clamping (`[1 us, 2e6 us]`), normalization ($\Delta t_{\text{ref}} = 0.01\text{ s}$), identity-freeze padding mask, $\log(1 + \Delta t^{\text{ms}})$ feature projector, timestamp-aware `TokenizedSequenceClassifier` & `BaseSequenceModel` interface, sequential reference vs. `parallel_linear_scan(B, K, P)` parity checks.
2. **WP2 Architectures:** `TimeConditionedS5`, `VariableDtSpikingSSM` (parallel post-scan spiking, sequential event-driven reset, binary & 8/16-bit graded output), and Group 3 `S5 + log_dt` / `SpikingSSM + log_dt` controls.
3. **WP3 Dynamics & Quantization:** Discretization variants (`ZOH`, `Dirac impulse`, `Bilinear`, `Fixed-point Euler`), temporal robustness suite (`500/2000/10000 us` jitter, `0.5x–2.0x` speed scaling, `shuffled_delta_t`), comprehensive quantization covering SSM complex states/decays/thresholds/accumulators + STE QAT.
4. **WP4 Learning Rules:** `TBPTT` ($W \in \{8,16,32,64\}$), causal `e-prop` (symmetric & random feedback), Temporal Spiking Predictive Coding (`D1`) and Hybrid PC+Readout (`D2`), and `Split-SHD` continual-learning harness.
5. **WP5 Datasets:** `SSCDataset(..., representation_mode="raw_events")` + CSR cache, `DVSGestureDataset(..., representation_mode="raw_events")` + `32×32×2` flattened and `4×4×2` spatial-patch tokenizers.

---

## 9. Risks & Compatibility Issues

1. **Timestamp Discard & Interface Backward Compatibility:** `TokenizedSequenceClassifier` currently hardcodes `isinstance(backbone, SpikingSSMBaseline)` in `scripts/train_tokenizer.py` and discards `token_timestamps_us` in `tokenized_pipeline.py`. Extending `forward_with_stats(..., timestamps_us=..., durations_us=...)` optionally preserves Phase 1/2 call sites while routing time intervals to Phase 3 backbones.
2. **`quantization.py` FP32 Exemptions:** Phase 2 `evaluate_quantization_sensitivity()` skips complex parameters and `SDNNeuron.predictor`. Phase 3 must explicitly quantize SSM real/imag states, decay multipliers, thresholds, and projections (or clearly report any hardware-unmapped exemptions).
3. **`4.0 GiB` VRAM & Sequential Runtime Constraints:** RTX 3050 Ti (`4 GiB` VRAM, `~6 GiB` free system RAM) limits large batch sizes and full `SSC` (`105,829` samples) sweeps; Phase 3 must use compact batch sizes, cached frozen tokens where valid, and clear execution manifests for any deferred institutional-GPU runs.
4. **`generate_run_id()` Format:** Currently accepts `tokenizer: str | None = None` but not `learning_rule`. Extending it optionally preserves Phase 1/2 tests while matching the Phase 3 MLflow naming schema.

---

## 10. Implementation Recommendations

1. Execute WP1 first and verify **Gate G1** (`max_abs_diff < 1e-4`, zero padding drift, finite gradients) before any WP2 training.
2. Keep `train_tokenizer.py` and all Phase 1/2 scripts/configs untouched; build Phase 3 runners under `scripts/phase3/` and `configs/phase-3/`.
3. Pre-extract / cache frozen Phase 2 token tensors (`tokens`, `token_lengths`, `token_timestamps_us`, `sample_durations_us`) for WP4 frozen-tokenizer learning-rule comparisons to guarantee identical input representations and 10–30× faster controlled GPU runs on the 4 GiB RTX 3050 Ti.
4. Complete deferred Phase 2 `ALIF K=100` (`s43, 44`) and `graded_alif_8bit` (`s43, 44`) checks only if needed for 3-seed Phase 3 parity, explicitly tagged as Phase 2 baseline completions without altering `results/phase-2/` immutable exports.
