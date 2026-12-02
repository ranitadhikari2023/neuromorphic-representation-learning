# Phase 2 Research Planning and Implementation Roadmap — Spatio-Temporal Feature Extraction and Tokenization

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 2 — Spatio-Temporal Feature Extraction and Tokenization (Stream 1 Primary; Streams 2 & 3 Interface Preparation)  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Workspace:** `D:\neuromorphic-representation-learning`  
**Document Date:** 2026-12-02  
**Planning Status:** Research planning, repository audit, and technical roadmap only. **No Phase 2 tokenizer algorithms have been implemented or executed.**

---

## 1. Executive Summary

Phase 1 established a reproducible foundation on `D:\neuromorphic-representation-learning`: verified datasets (Sequential MNIST and Spiking Heidelberg Digits [SHD]), five reference sequence architectures (`SpikingSSMBaseline`, `S5Baseline`, `RateCodedSNN`, `TransformerBaseline`, `GRUBaseline`), separated front-end/backbone/head computational accounting, NeuroBench 2.4.0 integration, local MLflow tracking, and Phase 2 readiness interfaces (`TokenizationOutput`, `TokenStatsAccumulator`, `embeddings.py`, and `summarize_token_budget_curve()`).

A critical empirical finding from Phase 1 motivates Phase 2: on SHD binned into 100 binary frames via `ToFrame(100)`, `SpikingSSMBaseline` (`SDN-SS4D`) achieves `80.68% ± 2.08%` test accuracy with `76.39%` downstream spike sparsity, **yet `73.05%` of its dense MACs (`8,960,000 / 12,264,960` per sample) occur in its dense `Linear(700, 128)` front-end**, while `ToFrame(100)` discards sub-window microsecond timing (`SHD` recordings span `233 ms–1,369 ms` with `2,410–16,257` native events per sample).

Phase 2 addresses this **"missing front-end problem"** by asking:

> **Can a learned, event-driven spatio-temporal tokenizer generate more informative representations using fewer tokens and lower computational cost than fixed-window dense binning (`ToFrame(100)`)?**

This roadmap translates the [Phase 2 Benchmark Protocol](file:///d:/neuromorphic-representation-learning/docs/phase-2/benchmark-protocol.md) and [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml) into eight dependency-ordered Work Packages (**WP0–WP7**) without weakening any fixed experimental control:

1. **WP0 — Repository & Protocol Audit:** Lock protocol discrepancies, fix `benchmark_runner.py` linear-probe split wiring and Phase 2 run-directory routing, and validate padding-aware accounting.
2. **WP1 — Native SHD Event Pipeline (Highest Priority Prerequisite):** Expose native `(t_us, x, p)` events via a raw-event dataset mode and sparse variable-length collator `(events, event_counts, durations_us, targets)` without altering the preserved `ToFrame(100)` baseline.
3. **WP2 — Common Tokenization Interface:** Formalize `BaseEventTokenizer` and `TokenizedSequencePipeline` connecting raw-event batches to `TokenizationOutput` and `SpikingSSMBaseline`.
4. **WP3 — Sigma-Delta Event Tokenizer (Highest Priority Experiment):** Implement an asynchronous residual-accumulation tokenizer and execute the first matched-token-budget sweep (`[16, 32, 64, 100, 128]`).
5. **WP4 — ALIF Learnable Encoder (High Priority):** Implement adaptive-threshold spiking token emission with surrogate gradients (`piecewise_quadratic_surrogate` / `snnTorch`).
6. **WP5 — Balanced Resonate-and-Fire (BRF) Encoder (High Priority):** Investigate damped oscillatory frequency-selective tokenization tailored to cochlear SHD signals.
7. **WP6 — Graded-Spike Extension (Secondary Extension):** Add multi-bit quantized graded payloads (`TokenizationOutput(is_graded=True)`) and 8/16-bit QAT checks aligned with Intel Loihi 2 and SpiNNaker2.
8. **WP7 — Unified Phase 2 Benchmarking:** Cross-tokenizer Pareto comparison (`Embedding Quality vs. Token Rate vs. Compute`) across seeds `[42, 43, 44]` under fixed `SpikingSSMBaseline` (`d_model=128, d_state=64, num_layers=2, neuron_type="sdn", pooling="mean"`).

---

## 2. Phase 2 Scientific Objectives

Grounded in [research/problem-statement.md](file:///d:/neuromorphic-representation-learning/research/problem-statement.md) and [research/hypotheses/testable-hypotheses.md](file:///d:/neuromorphic-representation-learning/research/hypotheses/testable-hypotheses.md), Phase 2 tests the three-way trade-off:

$$\textbf{Embedding Quality} \quad \text{vs.} \quad \textbf{Token Generation Rate} \quad \text{vs.} \quad \textbf{Computational Cost}$$

### Core Scientific Objectives

1. **Bridge Temporal Level 1 ($\mu\text{s}$ spikes) to Level 2 (spatio-temporal tokens):** Replace fixed-window `ToFrame(100)` binning with asynchronous, microsecond-aware tokenizers while keeping the downstream Level 3 sequence model fixed.
2. **Test Hypothesis H1 (Temporal Representation Fidelity):** Determine whether tokenizers that preserve intra-window spike timing and multi-timescale dynamics outperform fixed-window `ToFrame(100)` controls at matched token budgets (`[16, 32, 64, 100, 128]`), verified via raw-event timing-jitter and local-shuffle ablations.
3. **Test Hypothesis H2 (Event-Driven Sparsity Pareto):** Measure whether innovation-triggered emission (Sigma-Delta residual, ALIF adaptive threshold, BRF resonance) dominates fixed-rate binning across accuracy/probe-quality vs. token rate and front-end/total SynOps.
4. **Prevent Metric Conflation:** Separate front-end tokenizer ops, downstream backbone ops, and classifier head ops; separate analytical energy estimates (`0.9 pJ/AC`, `4.6 pJ/MAC`, `is_estimated=True`) from physical silicon measurements (`status="unavailable"`); and avoid defining success solely via top-1 accuracy.
5. **Prepare Hardware & Stream 2 Contracts:** Enforce variable-length `(tokens, token_lengths, token_timestamps_us)` contracts so Stream 2 sequence models (e.g., variable-$\Delta t$ S5 / Spiking SSMs) and Stream 3 hardware mappings (SpiNNaker2, Intel Loihi 2) can consume Phase 2 tokenizers cleanly.

---

## 3. Relationship to the Overall Research Project

The project integrates three interdependent research streams:

```mermaid
flowchart LR
    S1["Stream 1: Spatio-Temporal Embeddings & Tokenization (Phase 2 Primary)"]
    S2["Stream 2: Efficient Sequence Modelling & Learning Rules (Phase 1 Controls + Phase 2 Interface + Phase 3)"]
    S3["Stream 3: Hardware Co-Design: SpiNNaker2 & Loihi 2 (Phase 2 Constraints + Phase 3 Validation)"]

    S1 -->|"TokenizationOutput: tokens, lengths, timestamps_us"| S2
    S1 -->|"8/16-bit precision, sparse/graded packets, SRAM budget"| S3
    S2 -->|"Fixed SpikingSSMBaseline control; future variable-dt SSMs"| S1
    S3 -->|"Neuron microcode, Exp/Log & MAC constraints"| S1
    S3 -->|"Quantization, q_RTF, E_syn feedback"| S2
```

- **Phase 0 (Completed):** Formulated `H1–H5`, 8 research gaps ([research-gap-matrix.md](file:///d:/neuromorphic-representation-learning/research/gap-analysis/research-gap-matrix.md)), 40-entry literature review, hardware access dossiers, and `.venv` (`Python 3.10.0`, `PyTorch 2.6.0+cu124`).
- **Phase 1 (Completed):** Established reproducible datasets, five baseline models, NeuroBench 2.4.0 adapter, local MLflow logging, and Phase 2 metric interfaces ([phase-1-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/phase-1-completion-report.md)).
- **Phase 2 (This Roadmap — Stream 1 Primary):** Resolves **Gaps #1, #2, #3, #4** (missing spike-to-token front-end, microsecond-to-token bridging, fixed-window information loss, and front-end/sequence integration) while collecting **H5** quantization and SRAM feasibility evidence for Stream 3.
- **Phase 3 (Future — Streams 2 & 3):** Couples winning Phase 2 tokenizers with variable-$\Delta t$ Spiking SSMs (`H3`), local/free-energy learning comparisons (`H4`), multi-dataset scaling (`SSC`, `DVS128 Gesture`), and physical deployment onto SpiNNaker2 and Intel Loihi 2 (`H5`).

---

## 4. Existing Repository Architecture

Direct inspection of `D:\neuromorphic-representation-learning` confirms the following active package layout under [src/neuromorphic_learning/](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/__init__.py):

| Module Path | Key Symbols Verified | Current Responsibility |
|---|---|---|
| `data/` | `BaseSequenceDataset`, `DatasetMetadata`, `SequenceDataModule`, `stratified_train_val_indices`, `pad_sequence_collate`, `apply_temporal_window`, `maybe_subset` | Unified dense sequence loading, deterministic splits, padded collation `(sequences, targets, lengths)`, JSON manifests |
| `data/datasets/` | `SHDDataset`, `build_shd_datamodule`, `build_datamodule`, `list_supported_datasets` | Dataset loaders for `shd`, `sequential_mnist`, `psmnist`, `nmnist`, `dvs_gesture`, `lra_scifar`, `lra_listops`, `ssc` |
| `data/preprocessing/` | `EventFrameConfig`, `EventToDenseFrames`, `EventToVoxelGrid` | Explicit Tonic `ToFrame` and `ToVoxelGrid` conversion wrappers |
| `models/` | `BaseSequenceModel`, `ModelOutput`, `pool_sequence`, `build_model` | Unified model API (`forward_with_stats`, `extract_embeddings`) |
| `models/spiking_ssm/` | `SpikingSSMBaseline`, `SS4DBlock`, `S4DKernel`, `SDNNeuron`, `BPTTNeuron`, `piecewise_quadratic_surrogate` | MIT-licensed `shenshuaijie/SDN` adapter (`mem_pred_d8k8_125.pkl`) |
| `models/ann/` | `S5Baseline`, `S5Layer`, `TransformerBaseline`, `GRUBaseline` | Conventional ANN sequence baselines |
| `models/snn/` | `RateCodedSNN`, `_RateSNNStepCore`, `encode_rate_spikes` | `snnTorch` LIF rate/direct-spike baseline |
| `evaluation/` | `evaluate_full_benchmark`, `TokenizationOutput`, `TokenStatsAccumulator`, `evaluate_embedding_quality`, `evaluate_temporal_sensitivity`, `summarize_token_budget_curve`, `estimate_theoretical_synops`, `estimate_split_operation_energy`, `measure_inference_latency`, `measure_inference_memory`, `evaluate_quantization_sensitivity`, `SpikeStatsAccumulator`, `run_neurobench_evaluation` | Standardized benchmarking, SynOps/energy separation, latency, memory, quantization, NeuroBench 2.4.0, Phase 2 token & embedding interfaces |
| `training/` | `train_baseline_experiment`, `evaluate_split` | Deterministic training loop, checkpointing (`best_model.pt`, `last_model.pt`), status file, MLflow logging |
| `tracking/` | `MLflowTracker` | Offline-safe local MLflow wrapper (`file:///D:/neuromorphic-representation-learning/mlruns`) |
| `utils/` | `load_config`, `save_resolved_config`, `deep_merge`, `set_seed`, `generate_run_id`, `get_git_metadata`, `get_hardware_metadata`, `export_pip_freeze` | Declarative YAML inheritance, RNG seeding, provenance capture |
| `scripts/` | `check_environment.py`, `prepare_dataset.py`, `train_baseline.py`, `evaluate_baseline.py`, `run_benchmark.py`, `compare_baselines.py`, `plot_phase1_results.py` | CLI-first workflow (avoiding JupyterLab `_zmq` restriction) |

**No `tokenization/` package exists yet** under `src/neuromorphic_learning/`, and `configs/phase-2/` currently contains only [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml).

---

## 5. Phase 1 Infrastructure Audit

All components requested in Section 4 of the Phase 2 task brief were directly inspected in source files and verified via read-only environment/unit-test execution (`.\.venv\Scripts\python.exe scripts\check_environment.py` and `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v` -> **`23/23` tests passing in `9.263s`**).

### 5.1 Environment Verification (`D:\neuromorphic-representation-learning\.venv`)

Observed live on `2026-12-02`:
- **OS / Python:** `Windows-10-10.0.26300-SP0`, `Python 3.10.0` (`.venv\Scripts\python.exe`).
- **GPU / CUDA:** `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`, `torchaudio 2.6.0+cu124`, `CUDA 12.4`, `torch.cuda.is_available() == True`, `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4096 MiB` VRAM).
- **Neuromorphic & ML Libraries:** `snntorch 1.0.0`, `tonic 1.7.0`, `nir 1.0.8`, `nirtorch 2.6`, `neurobench 2.4.0`, `mlflow 3.18.0`, `numpy 2.2.6`, `scipy 1.15.3`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `PyYAML 6.0.4`, `pydantic 2.14.4`, `python-dotenv 1.2.4`.
- **Known Host/Toolchain Constraints:**
  - `pytest 9.2.0` fails at startup on `Python 3.10.0` (`AttributeError: 'NodeId' object has no attribute '_str_cache'`); `unittest` is the verified test runner.
  - JupyterLab (`4.6.6`) is blocked on host by Windows Application Control (`_zmq` DLL restriction); all Phase 2 execution must use modular `.py` scripts.
  - `mypy 2.4.1` (`mypyc` C-extension DLL) was flagged in [phase-1-plan.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/phase-1-plan.md#L23) as blocked by Windows Application Control during the Phase 1 update audit, while `ruff 0.17.6` runs cleanly.

### 5.2 Dataset Infrastructure & Empirical Raw SHD Audit

Inspected [shd.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/shd.py), [base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/base.py), [events.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/preprocessing/events.py), and [shd_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/shd_manifest.json).

Direct read-only inspection of `data/raw/SHD/shd_train.h5` and `data/raw/SHD/shd_test.h5` revealed exact empirical properties critical for Phase 2 engineering:

| Property | `shd_train.h5` (`N = 8,156`) | `shd_test.h5` (`N = 2,264`) | Phase 2 Engineering Implication |
|---|---|---|---|
| **Raw HDF5 dtypes** | `spikes/times`: `float16` (seconds); `spikes/units`: `uint16` | Same | `float16` seconds `* 1e6` yields discrete quantized $\mu\text{s}$ steps; simultaneous spikes across channels share exact timestamps |
| **Tonic structured dtype** | `[('t', '<i8'), ('x', '<i8'), ('p', '<i8')]` | Same | `SHDDataset._read_events_and_label` casts `times * 1e6` (`float64`) into `int64` `events["t"]`, `events["x"] = units`, `events["p"] = 1` |
| **Events per sample** | min `2,410`, median `7,605`, mean `7,846.2`, p95 `12,183.3`, max `14,917` | min `2,472`, median `8,008`, mean `8,229.4`, p95 `12,229.1`, max `16,257` | Zero empty samples (`zero_len = 0`); max `16,257` events/sample means packed `(N_total, 3)` batching for `B=32` uses `~250k` events (`~3–4 MB`) |
| **Timestamp range (`t_min_us`)** | `0.0` | `0.0` | All samples start at or near `t = 0` |
| **Duration / `t_max_us`** | min `233,398.4`, median `704,589.8`, p95 `958,007.8`, max `1,369,140.6` $\mu\text{s}$ | min `315,918.0`, median `699,462.9`, p95 `901,782.2`, max `1,169,921.9` $\mu\text{s}$ | Sample durations vary nearly `6×` (`0.23 s` to `1.37 s`); `durations_us` must be tracked per sample for `average_tokens_per_sec` |
| **Temporal ordering** | `0` unsorted samples (`diff >= 0`) | `0` unsorted samples (`diff >= 0`) | Non-decreasing `t_us` verified; simultaneous timestamps (`dt == 0`) are common and must not cause divide-by-zero in continuous decay |
| **Channel range** | `[0, 699]` | `[0, 699]` | Fits `uint16` / `int64` within `SENSOR_SIZE=(700, 1, 1)` |
| **Extra HDF5 metadata** | `['keys', 'meta_info', 'speaker']` | Same | Preserves speaker IDs in `extra/speaker` for auditability |

**Critical Gaps Identified in `SHDDataset` & `base.py`:**
1. **`__getitem__` always converts to frames:** [SHDDataset.__getitem__](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/shd.py#L125-L130) returns either cached `ToFrame(100)` tensors or calls `self.frame_converter(events)`. There is no `representation_mode="raw_events"` switch.
2. **Unpicklable HDF5 handle:** `self._h5_handle` ([shd.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/shd.py#L78-L81)) is cached on `self`, which breaks `num_workers > 0` multiprocessing unless opened lazily per worker (`_h5_handle` excluded in `__getstate__` or per-worker cache) or pre-packed into a compact CSR raw-event `.pt` cache on `D:\` (mirroring the Phase 1 Windows NTFS optimization).
3. **No raw-event batch collator:** `pad_sequence_collate` in [base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/base.py#L90-L130) expects `(T, F)` tensors and returns `(sequences, targets, lengths)`. No collator produces `(events, event_counts, durations_us, targets)`.
4. **No raw-event YAML config / registry routing:** [datasets/registry.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/registry.py#L65-L74) always passes `n_time_bins`, `time_window`, `normalize` to `build_shd_datamodule`.

### 5.3 Tokenization Infrastructure (`tokens.py`)

Inspected [tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py) (`194` lines) and [test_phase1_phase2_readiness.py](file:///d:/neuromorphic-representation-learning/tests/test_phase1_phase2_readiness.py#L212-L262):
- **`TokenizationOutput` dataclass:** Fully implemented with fields `tokens: (B, K_max, D)`, `token_lengths: (B,)`, `token_timestamps_us: (B, K_max) | None`, `raw_event_counts: (B,) | None`, `sample_durations_us: (B,) | None`, `max_possible_tokens: int | None`, `encoder_type: str`, `is_graded: bool`, `tokenizer_ac_ops_per_sample: float`, `tokenizer_mac_ops_per_sample: float`, `tokenizer_latency_ms: float | None`, `metadata: dict[str, Any]`.
- **`TokenStatsAccumulator`:** Fully implemented and unit-tested (`test_token_generation_metrics_synthetic`), computing total/mean tokens, distribution (`min, p10, p25, median, p75, p95, max, std`), `average_tokens_per_sec`, `token_emission_rate_per_event`, `inter_token_interval_us` (`mean, median, std` for valid slices `ts_cpu[i, 1:k] - ts_cpu[i, :k-1]` where `k >= 2`), `token_sparsity`, `event_to_token_compression_ratio`, latency, and `tokenizer_computational_cost` via `estimate_operation_energy`.
- **Missing Pieces:**
  1. `TokenizationOutput` is not yet produced by any `BaseEventTokenizer` class or integrated into `train_baseline_experiment`, `evaluate_full_benchmark`, or `MLflowTracker`.
  2. `TokenStatsAccumulator` tracks scalar per-batch `tokenizer_ac_ops_per_sample` / `tokenizer_mac_ops_per_sample`, but `measure_inference_latency`'s `tokenizer_fn` hook ([latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py#L47)) currently assumes `tokenizer_fn(x: Tensor) -> Tensor | tuple[Tensor, Tensor]` — it does not unwrap `TokenizationOutput` or accept `(events, event_counts, durations_us)`.

### 5.4 Embedding Evaluation (`embeddings.py`)

Inspected [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py) (`395` lines):
- **Implemented:** `compute_embedding_dimensionality` (SVD effective rank $\exp(H)$, PCA 95% variance dim, L2 norms), `compute_classwise_embedding_stats` (per-class count, norms, RMS spread, nearest-other-centroid margin), `compute_embedding_separability` (intra-class cosine similarity, inter-centroid cosine similarity, Euclidean distances, Fisher discriminant ratio $S_B / S_W$, Euclidean Silhouette score), `evaluate_frozen_linear_probe` (`LogisticRegression`), `evaluate_temporal_sensitivity`, `evaluate_embedding_quality`, and `summarize_token_budget_curve`.
- **Identified Gaps & Discrepancies:**
  1. **Critical Linear-Probe Split Bug in `benchmark_runner.py`:** Lines `248–256` of [benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py#L248-L256) pass `z_val, y_val_arr` (`816` validation samples) as `train_embeddings` / `train_labels` to `evaluate_embedding_quality(embeddings=z_test, labels=y_test_arr, train_embeddings=z_val, ...)`. Fitting the frozen linear probe on only `816` validation samples instead of the `7,340` training split under-fits the probe (~40 samples/class) and conflates validation vs. training splits. Phase 2 must fit on `train` (`7,340`), tune probe `C` (if swept) strictly on `val` (`816`), and report `val` and `test` probe metrics separately.
  2. **No Tokenizer-Level Embedding Evaluation:** `collect_model_embeddings` only calls `model.extract_embeddings(x, lengths)` (downstream backbone pooled output). Evaluating **front-end tokenizer embeddings directly** (e.g., masked mean/multi-scale pooling of `TokenizationOutput.tokens` before `SpikingSSMBaseline`) is needed to isolate tokenizer quality from backbone capacity.
  3. **Discrete-Step-Only Temporal Sensitivity:** `evaluate_temporal_sensitivity` perturbs `(B, T, D)` frames/tokens via discrete index permutation and integer frame shifts (`jitter_std_steps`). To test Hypothesis **H1** on native microsecond events, Phase 2 also needs **raw-event temporal perturbation** (`event_jitter_us` with $\sigma_t \in \{500, 1000, 2000, 5000, 10000\}\ \mu\text{s}$ and intra-window spike-time shuffling *prior* to tokenization).
  4. **Linear Probe Scaling:** `LogisticRegression(max_iter=500)` runs on unstandardized embeddings, risking non-convergence across tokenizers with differing norm scales unless `StandardScaler` (fit strictly on train split) is applied or `max_iter` is increased.

### 5.5 Computational Accounting, Latency, Quantization, & NeuroBench

Inspected [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py), [energy.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/energy.py), [latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py), [quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py), and [neurobench_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/neurobench_adapter.py):

1. **SynOps & Energy Separation (`synops.py`, `energy.py`):**
   - `_build_cost_breakdown` cleanly separates `frontend`, `backbone`, `head`, `downstream`, and `total` ACs and MACs, and `estimate_theoretical_synops` already accepts `frontend_ac_ops` and `frontend_mac_ops`.
   - `EnergyCostModel` enforces Horowitz 45nm CMOS constants (`0.9 pJ/AC`, `4.6 pJ/MAC`) with `is_estimated=True, is_measured=False`, while `get_measured_neuromorphic_energy_status()` returns `status="unavailable"`.
   - **Phase 2 Gaps in `synops.py` & `benchmark_runner.py`:**
     - `benchmark_runner.py` line `183` passes `seq_len = int(x.shape[1])` (padded `K_max`) instead of valid mean `lengths` (`float(lengths.float().mean().item())`), which would overcount padded tail steps for variable-length tokenizers.
     - `estimate_theoretical_synops` for `SpikingSSMBaseline` always counts `model.encoder` as dense MACs (`_count_linear_macs(model.encoder, seq_len)`). When a tokenizer emits **binary `{0, 1}` spikes** (e.g., Sigma-Delta or ALIF/BRF binary spike tokens of width `D_tok`), `model.encoder` is driven by presynaptic binary spikes and should be counted as **sparse AC ops** (`count_nonzero(tokens) * d_model / B`), not dense MACs—whereas dense graded/continuous tokens consume MACs (or `nn.Identity` if `D_tok == d_model` and adapter projection is omitted).
2. **Latency (`latency.py`):**
   - Supports separated `preprocessing`, `tokenizer`, `model_inference`, and `end_to_end` CUDA-synchronized timings (`warmup_iters=5`, `timed_iters=15` in [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml#L79-L80)).
   - **Gap:** `measure_inference_latency` assumes `sample_batch` is a single `torch.Tensor` and computes `tokens_per_sec` using `x_batch.shape[1]` rather than emitted `token_lengths`.
3. **Quantization (`quantization.py`):**
   - Evaluates `fp32` (native), `fp16` (CUDA AMP native), `int8_dynamic_cpu` (native CPU, skipped for complex/FFT SSMs), and `int16_simulated` / `int8_simulated` / `int4_simulated` (`param.ndim >= 2` symmetric weight fake-quantization).
   - **Gap:** Does not quantize 1D parameters (`ln_vth`, biases, learnable `tau`/`beta`/thresholds), activations/graded-spike payloads, or internal membrane/SSM states; does not unpack raw-event batches; does not yet implement QAT.
4. **NeuroBench 2.4.0 (`neurobench_adapter.py`):**
   - Supports `RateCodedSNN` (`SNNTorchModel`) and `GRUBaseline` (`TorchModel`, noting `nn.GRU` MAC limitation), while flagging `SpikingSSMBaseline`, `S5Baseline`, and `TransformerBaseline` as `custom_analytical_fallback`. Needs raw-event/tokenized batch support and optional standalone `SNNTorchModel` wrapping for `snnTorch`-based ALIF tokenizers.

### 5.6 Downstream Models & Experiment Infrastructure

Inspected [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py), [trainer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/trainer.py), [config.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/utils/config.py), [reproducibility.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/utils/reproducibility.py), and [mlflow_logger.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tracking/mlflow_logger.py):
- **Verified `SpikingSSMBaseline` sequence-length compatibility:** Direct read-only test on `SpikingSSMBaseline(input_dim=128, d_model=128, num_classes=20, d_state=64, num_layers=2, neuron_type="sdn")` confirmed forward and backward pass execution across `L in [1, 4, 8, 16, 32, 64, 100, 128, 256]` without shape errors from `mem_pred_d8k8_125.pkl`.
- **Padding Masking Observation in `SpikingSSMBaseline`:** `SS4DBlock` runs `rfft`/`irfft` and `SDNNeuron` across the full `L = K_max` tensor before `pool_sequence(..., lengths=lengths, mode="mean")` masks valid positions. In Phase 2, `spike_records["ssm_layer_k"]` must be multiplied by the valid length mask `(t < lengths)` prior to `SpikeStatsAccumulator` and `synops.py` so padded steps do not pollute backbone sparsity/AC counts.
- **Discrepancies Found Between Protocol & Experiment Infrastructure:**
  1. `trainer.py` line `116` hardcodes `exp_root / "phase-1" / run_id`; Phase 2 runs must route to `exp_root / proj_cfg.get("phase", "phase-1") / run_id`.
  2. `generate_run_id()` in `reproducibility.py` expects `(phase, stream, dataset, backbone, seed)`, whereas [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml#L11) defines `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}_s{seed}_{timestamp}`. Using `backbone=f"{tokenizer}-{backbone}"` (or adding an explicit `tokenizer` argument) aligns both without breaking Phase 1.
  3. `benchmark_runner.py` line `317` names benchmark MLflow runs `bench_{dataset}_{model_architecture}_s{seed}` instead of `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}_s{seed}_{timestamp}` (or `bench_...` tagged with tokenizer).
  4. `docs/reproducibility.md` lists `{42, 123, 456}` as an example seed set, whereas `configs/phase-1/benchmark/default.yaml` and `configs/phase-2/benchmark_protocol.yaml` mandate `seeds: [42, 43, 44]`. **Resolution:** Retain `[42, 43, 44]` per the authoritative Phase 2 Benchmark Protocol and Phase 1 multi-seed runs.

---

## 6. Phase 2 Readiness Assessment & Consolidated Readiness Matrix

Status taxonomy used below:
- **Completed:** Implemented, unit/integration-tested, and verified in repository outputs.
- **Partially Ready:** Core API or underlying data exists, but key Phase 2 wiring/collation/extensions are missing.
- **Ready for Implementation:** Prerequisites and interfaces exist; algorithm/module has not yet been written.
- **Pending:** Blocked on upstream Phase 2 work packages or secondary extension scope.
- **Blocked:** Unavailable due to external hardware/software policy restrictions.

| Component | Readiness Status | Repository Evidence | Identified Gaps / Remaining Work |
|---|---|---|---|
| **Raw SHD event access** | **Partially Ready** | `SHDDataset.read_raw_events(index)` in [shd.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/shd.py#L118-L123); verified `shd_train.h5` (`8,156`) & `shd_test.h5` (`2,264`) MD5s in [shd_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/shd_manifest.json) | No `raw_events` mode in `__getitem__`; `duration_us` not returned; unpicklable `_h5_handle` prevents `num_workers > 0`; no fast packed raw cache |
| **Variable-length event collator** | **Pending** *(Missing)* | [base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/base.py#L90-L130) only implements `pad_sequence_collate` for `(T, F)` tensors | Implement `sparse_event_collate` returning `(events, event_counts, durations_us, targets)` with ordering/boundary validation |
| **Raw-event YAML mode** | **Pending** *(Missing)* | [registry.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/registry.py#L65-L74) only supports `ToFrame` args; `configs/phase-2/` has no `dataset/` subdir | Add `representation_mode: raw_events` to `build_shd_datamodule` and create `configs/phase-2/dataset/shd_raw.yaml` |
| **`TokenizationOutput`** | **Completed** *(Contract)* | Defined in [tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py#L21-L36); tested in [test_phase1_phase2_readiness.py](file:///d:/neuromorphic-representation-learning/tests/test_phase1_phase2_readiness.py#L214-L244) | Add `BaseEventTokenizer` ABC (`tokenization/base.py`) returning `TokenizationOutput` and wire into trainer/benchmark |
| **Token statistics** | **Completed** *(Metric Engine)* | `TokenStatsAccumulator` & `compute_token_generation_metrics` in [tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py#L39-L194); tested on synthetic graded/variable-length batches | Integrate `TokenStatsAccumulator` into `evaluate_full_benchmark` and MLflow logging |
| **Sigma-Delta tokenizer** | **Ready for Implementation** *(Metrics Ready; Algorithm Pending)* | `TokenizationOutput`, `TokenStatsAccumulator`, split SynOps, latency hooks ready; no `tokenization/` module exists | Implement WP1 + WP2 first, then Sigma-Delta residual encoder, emission threshold sweep, and tests (WP3) |
| **ALIF encoder** | **Ready for Implementation** *(Metrics Ready; Algorithm Pending)* | `snnTorch 1.0.0` verified; `piecewise_quadratic_surrogate` in [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py#L47-L49); `SpikeStatsAccumulator` ready | Implement WP1 + WP2 first, then `ALIFEventTokenizer` emitting `(tokens, token_lengths, token_timestamps_us)` (WP4) |
| **BRF encoder** | **Ready for Implementation** *(Metrics Ready; Algorithm Pending)* | Token/spike/embedding/SynOps interfaces ready; S5/S4D complex-eigenvalue utilities in [s5.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py) provide design precedent | Implement WP1 + WP2 first, then complex damped resonator + refractory reset `BRFEventTokenizer` (WP5) |
| **Graded-spike support** | **Partially Ready** *(Secondary Extension)* | `TokenizationOutput(is_graded=True)` and `SpikeStatsAccumulator` (`count_nonzero` handles non-binary values) verified | Needs graded-payload quantizer/emitter, `SpikingSSMBaseline` graded input adapter & MAC/AC accounting, and 8/16-bit QAT (WP6) |
| **Embedding metrics** | **Completed** *(Core)* / **Partially Ready** *(Tokenizer-level)* | `compute_embedding_dimensionality`, `compute_embedding_separability`, `compute_classwise_embedding_stats`, `summarize_token_budget_curve` in [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py) | Add direct pre-backbone pooled token embedding extraction alongside backbone `extract_embeddings` |
| **Linear probe** | **Partially Ready** | `evaluate_frozen_linear_probe` in [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py#L205-L243) | Fix [benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py#L248-L256) so probe trains on `train` split (`7,340`), tunes on `val` (`816`), and evaluates `val`/`test` cleanly with `StandardScaler` |
| **Temporal sensitivity** | **Partially Ready** | `evaluate_temporal_sensitivity` in [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py#L247-L348) | Currently perturbs only discrete `(B, T, D)` frames/tokens; add microsecond raw-event jitter & intra-window shuffle before tokenization |
| **SynOps accounting** | **Partially Ready** | `_build_cost_breakdown` and `estimate_theoretical_synops` in [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py) separate front-end/backbone/head | Fix `benchmark_runner.py` to pass mean valid `lengths` instead of padded `K_max`; handle binary-spike vs. dense-graded token inputs into `SpikingSSMBaseline.encoder`; mask padded backbone spikes |
| **Energy estimation** | **Completed** | `EnergyCostModel` (`0.9 pJ/AC`, `4.6 pJ/MAC`, `is_estimated=True, is_measured=False`), `estimate_split_operation_energy`, `get_measured_neuromorphic_energy_status` in [energy.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/energy.py) | Preserve strict `estimated` vs. `measured` boundary; add optional 8/16-bit fixed-point analytical note only as clearly labeled proxy extension |
| **Latency evaluation** | **Partially Ready** | `measure_inference_latency` in [latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py) (`warmup=5`, `timed=15`, `cuda.synchronize`) | Extend `tokenizer_fn` & batch handling to accept raw-event `(events, event_counts, durations_us)` batches and compute `tokens_per_sec` using actual emitted `token_lengths` |
| **Quantization** | **Partially Ready** | `evaluate_quantization_sensitivity` in [quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py) supports `fp32`, `fp16`, `int8_dynamic_cpu`, `int16/8/4_simulated` weights | Extend `_eval_accuracy` for raw-event/tokenizer pipelines; add simulated activation/graded-payload/state quantization and QAT support (WP6) |
| **MLflow tracking** | **Partially Ready** | `MLflowTracker` in [mlflow_logger.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tracking/mlflow_logger.py) verified with `MLFLOW_ALLOW_FILE_STORE=true` (`56` Phase 1 runs) | Log `TokenStatsAccumulator`, `embedding_quality`, `temporal_sensitivity`, and tokenizer params; align run naming & `experiments/phase-2/` path |
| **Automated testing** | **Completed** *(Phase 1)* / **Pending** *(Phase 2)* | `23/23` `unittest` tests pass (`9.263s`); `ruff 0.17.6` works; `pytest 9.2.0` fails on Python `3.10.0` | Add Phase 2 `unittest` suites under `tests/data/`, `tests/tokenization/`, `tests/evaluation/`, `tests/integration/` |
| **Hardware compatibility** | **Blocked** *(Physical Silicon)* / **Documented** *(Specs)* | Loihi 2 & SpiNNaker2 dossiers in [docs/hardware/](file:///d:/neuromorphic-representation-learning/docs/hardware/hardware-access-checklist.md); `nir 1.0.8` installed | Physical silicon requires INRC / SpiNNcloud approval; WSL2/Docker `py-spinnaker2` (`Brian2`) unverified locally; custom ALIF/BRF/SSM nodes lack native NIR parity |

---

## 7. Research Direction Comparison

Phase 2 investigates five directions ordered by dependency and scientific risk:

| Direction | Priority | Readiness | Core Inductive Bias | Emitted Token Form | Learnable Parameters | Primary Hypothesis Link | Hardware Alignment (Loihi 2 / SpiNNaker2) |
|---|---|---|---|---|---|---|---|
| **1. Raw SHD Event Pipeline** | Highest *(Prerequisite)* | Partially Ready | Native asynchronous `(t_us, x, p)` stream | Raw sparse event batch `(events, event_counts, durations_us)` | `0` | Prerequisite for **H1, H2** | Mirrors AER input packets (`700` cochlear channels) |
| **2. Sigma-Delta Event Tokenizer** | Highest *(1st Algorithm)* | Metrics Ready; Algorithm Pending | Innovation / residual threshold crossing | Sparse event-triggered delta/spike packets + timestamps | Optional learnable projection / fixed or calibrated $\theta$ | **H2** (sparsity–rate Pareto), **H1** | Very High (native Loihi 2 SDNN concept; simple integer threshold/accumulator on both) |
| **3. ALIF Learnable Encoder** | High | Metrics Ready; Algorithm Pending | Slow spike-frequency threshold adaptation ($\tau_a$) | Binary or gated adaptive spike-population tokens + timestamps | Input weights, $\tau_m, \tau_a, \beta_{\text{adapt}}$ (SG-BPTT) | **H1, H2** | High (2-state LIF+adaptation supported via Loihi 2 microcode & SpiNNaker2 ARM C) |
| **4. Balanced Resonate-and-Fire (BRF)** | High | Metrics Ready; Algorithm Pending | Damped complex oscillation ($\omega$) + refractory balance | Phase/frequency-selective sparse spike tokens + timestamps | Input weights, $\omega_j$, damping $b_j$, refractory $q$ | **H1** (audio/cochlear spectral cues), **H2** | Moderate–High (Loihi 2 resonator microcode; 3 states/neuron SRAM cost) |
| **5. Graded-Spike Embeddings** | Secondary *(Extension)* | Metrics Ready; Algorithm Pending | Multi-bit payload per sparse event | Quantized 8/16-bit integer/fixed-point payload tokens (`is_graded=True`) | Shared with WP3/WP4/WP5 + QAT quantizers | **H1, H2, H5** (bandwidth vs. precision) | Very High on Loihi 2 (up to 32-bit graded spikes) & SpiNNaker2 (hybrid packet payloads + 8/16-bit MACs) |

---

## 8. Native SHD Event Pipeline Design (WP1)

### 8.1 Strict Protection of the Phase 1 Control

`ToFrame(sensor_size=(700, 1, 1), n_time_bins=100, normalize="binary")` in [shd.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/shd.py) and [events.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/preprocessing/events.py) **must remain untouched as the default behavior** when `representation_mode` is omitted or set to `"fixed_frame_toframe"`. Native raw-event loading is activated only when `dataset.representation_mode == "raw_events"` is explicitly configured.

### 8.2 Native Event Schema & CSR Packed Batch Representation

Because SHD sample event counts vary from `2,410` to `16,257` events (`mean ~7,846` train / `8,229` test), padding every batch to `(B, N_max, 3)` wastes memory and forces tokenizers to skip zero-padded rows, whereas **packed ragged CSR batching** stores zero wasted padding and enables vectorized scatter/segment operations or exact per-sample slicing (`offsets[i]:offsets[i+1]`).

**Recommended Batch Contract (`RawEventBatch` dataclass or structured dict/tuple):**

| Field | Tensor Shape & Dtype | Semantics |
|---|---|---|
| `events` | `torch.Tensor` or `RawEvents` container with: `t_us: float64` or `int64` `(N_total,)`, `x: int64` `(N_total,)`, `p: int8` `(N_total,)` — or packed float/structured representation `(N_total, 3)` when `t_us <= 2^24` | Packed concatenation of valid raw events preserving exact microsecond timestamp and original temporal ordering (`diff(t_us) >= 0`). **Design decision:** Expose a typed `RawEventBatch(t_us, x, p, event_counts, durations_us, targets)` alongside an optional `(N_total, 3)` view so `x` stays exact `int64` channel indices (`0..699`) without float rounding! |
| `event_counts` | `torch.LongTensor` `(B,)` | Number of raw events $N_i$ for sample $i$; `sum(event_counts) == N_total`. |
| `durations_us` | `torch.FloatTensor` `(B,)` (or `float64`) | Recording duration per sample in microseconds. Computed consistently as `max(t_us) - min(t_us)` or `t_max_us` (`t_min_us = 0.0` verified across all `10,420` SHD samples, so `duration_us = float(events["t"][-1])` when `t_0 = 0`, or `max(t_end, max_t - 0)` with explicit minimum `1.0 us` guard). |
| `targets` | `torch.LongTensor` `(B,)` | Spoken digit class label `0..19`. |

> **Compatibility Bridge with `BaseSequenceModel` & Protocol Naming:** Where downstream utilities expect a 4-tuple `(events, event_counts, durations_us, targets)` vs. `RawEventBatch`, `events` can be provided as a `(N_total, 3)` `float32` tensor `(t_us, x, p)` (exact integer precision up to $16.77\text{ s}$ — safe for SHD max $1.37\text{ s}$) **and/or** a `RawEventBatch` object exposing `.events` (`(N_total, 3)`), `.t_us`, `.x`, `.p`, `.event_counts`, `.durations_us`, and `.targets`. Using `float64` or `int64` for `t_us` inside `RawEventBatch` future-proofs longer streams (SSC, DVS Gesture > `16.7 s`).

### 8.3 High-Throughput Caching & DataLoader Pickling Fix

1. **Lazy Worker-Safe HDF5 Access:** Replace eager/instance-shared `self._h5_handle` with worker-safe lazy opening (`__getstate__` drops `_h5_handle = None`) so `num_workers >= 0` never fails pickling on Windows `spawn`.
2. **Optional Packed Raw-Event Disk Cache on `D:\`:** Mirroring Phase 1's `data/processed/shd_cache_bins100_twNone_binary/`, build a deterministic raw-event CSR cache (`data/processed/shd_raw_events_csr/shd_{split}_raw.pt`) storing flat `t_us (int64)`, `x (uint16)`, `p (uint8)`, `offsets (int64)`, `durations_us (float64)`, and `labels (int64)` verified against `shd_train.h5` / `shd_test.h5` SHA-256 checksums. Estimated total disk size for all `10,420` SHD samples (`~82.6M` events × `11 bytes`) is `~0.91 GB`—well within `D:\`'s `179+ GiB` free space—eliminating per-epoch HDF5 random reads!
3. **Validation Checks:** Enforce monotonic non-decreasing timestamps (`torch.all(t_us[start+1:end] >= t_us[start:end-1])`), channel bounds (`0 <= x < 700`), non-empty event counts (`event_counts > 0`), sample boundary conservation (`offsets[-1] == N_total`), and exact split parity (`7,340 / 816 / 2,264` with `seed=42`).

### 8.4 Pipeline Data Flow

```mermaid
flowchart LR
    H5["Raw SHD HDF5 (shd_train.h5 / shd_test.h5)"] -->|"read_raw_events / CSR cache"| DS["SHDDataset (mode=raw_events)"]
    DS -->|"7340 / 816 / 2264 split (seed=42)"| COL["sparse_event_collate"]
    COL -->|"events (t_us,x,p), event_counts, durations_us, targets"| TOK["Phase 2 Tokenizer (WP3/WP4/WP5/WP6)"]
    TOK -->|"TokenizationOutput: tokens, token_lengths, token_timestamps_us"| SSM["Fixed SpikingSSMBaseline (d_model=128, d_state=64, L=2, sdn)"]
```

---

## 9. Common Tokenization Interface Design

All Phase 2 tokenizers (plus an explicit `FixedFrameControlAdapter` wrapping `ToFrame(100)` into `TokenizationOutput` for apples-to-apples metric parity) will share a unified contract in `src/neuromorphic_learning/tokenization/`.

### 9.1 Abstract Base Interface (`BaseEventTokenizer`)

Proposed contract (`src/neuromorphic_learning/tokenization/base.py`):

```python
class BaseEventTokenizer(nn.Module):
    encoder_type: str = "unspecified"
    is_graded: bool = False
    token_dim: int  # D_tok emitted per token

    def forward(
        self,
        events: torch.Tensor,          # (N_total, 3) [t_us, x, p] or RawEventBatch
        event_counts: torch.Tensor,    # (B,)
        durations_us: torch.Tensor,    # (B,)
        *,
        max_tokens: int | None = None,
    ) -> TokenizationOutput: ...

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        """Return (ac_ops_per_sample, mac_ops_per_sample) for tokenizer stage."""
```

**Mandatory Output Invariants (enforced by WP2 unit tests):**
1. `tokens` has shape `(B, K_max, D_tok)` where `K_max = max(1, int(token_lengths.max().item()))` (or capped by `max_tokens` with overflow counter logged in `metadata["truncated_samples"]`).
2. `token_lengths` has shape `(B,)`, `dtype=torch.long`, `0 <= token_lengths <= K_max`. (If a sample emits 0 tokens, downstream adapter clamps/handles empty-sequence safety via a single zero/fallback token or length-1 mask guard and logs `zero_token_samples`.)
3. `token_timestamps_us` has shape `(B, K_max)`, `dtype=torch.float32/float64`, **monotonically non-decreasing** on `[0, token_lengths[b])`, and padded positions `>= token_lengths[b]` zeroed.
4. `raw_event_counts`, `sample_durations_us`, `max_possible_tokens`, `encoder_type`, `is_graded`, `tokenizer_ac_ops_per_sample`, and `tokenizer_mac_ops_per_sample` are populated on every `TokenizationOutput` so `TokenStatsAccumulator.update(tok_out)` works out-of-the-box.

### 9.2 Downstream Coupling (`TokenizedSequenceClassifier`)

To preserve `SpikingSSMBaseline` unchanged (Section 4.5 & 6.4 of protocol) while supporting end-to-end training of learnable tokenizers (ALIF, BRF, learnable Sigma-Delta projections):

- **`TokenizedSequenceClassifier(tokenizer, backbone)`** wraps a `BaseEventTokenizer` and a frozen-architecture `SpikingSSMBaseline` (`d_model=128, d_state=64, num_layers=2, neuron_type="sdn", pooling="mean"`):
  1. Runs `tok_out = tokenizer(events, event_counts, durations_us)`.
  2. Guards `safe_lengths = tok_out.token_lengths.clamp(min=1)`.
  3. Runs `backbone_out = backbone.forward_with_stats(tok_out.tokens, lengths=safe_lengths)`.
  4. **Length-masks `spike_records`:** For every `ssm_layer_k` in `backbone_out.spike_records`, zeros out positions `t >= safe_lengths` so padded tail steps never inflate backbone spike/AC metrics.
  5. **Standardizes `input_dim` coupling:**
     - Option A (**Channel-space / Projection-consistent**): Tokenizer outputs `D_tok = 128` directly, OR `D_tok = 700` (matching `ToFrame(100)` width) into `SpikingSSMBaseline.encoder = Linear(D_tok, 128)`.
     - **Recommended Convention:** Set `D_tok` explicitly per tokenizer (e.g., `D_tok = 700` or `D_tok = 128` for Sigma-Delta, `D_tok = 128` for ALIF/BRF hidden spike populations) and **account for `backbone.encoder` (`Linear(D_tok, 128)`) transparently**: if `tok_out.tokens` are binary `{0, 1}` spikes (`not tok_out.is_graded`), `backbone.encoder` executes as **ACs** (`count_nonzero(valid_tokens) * 128 / B`); if `tok_out.tokens` are graded/continuous (`is_graded=True`), `backbone.encoder` executes as **MACs** (`mean_valid_tokens * D_tok * 128`). Even better: when `D_tok == 128` and the tokenizer already performs a learnable `700 -> 128` spiking layer, keeping vs. bypassing `backbone.encoder` (`nn.Identity()` vs. `Linear(128, 128)`) should be explicitly benchmarked as a controlled parameter-count ablation!

---

## 10. Sigma-Delta Event Tokenizer Implementation Plan (WP3)

### 10.1 Scientific Motivation

Fixed-window binning emits a dense frame every $\Delta T$ regardless of whether sensory activity is silent or bursting. Asynchronous Pulse Sigma-Delta Modulation (Yoon, 2017; Nair & Indiveri, 2019; Loihi 2 SDNNs) provides a mathematically grounded **innovation trigger**: state updates are accumulated locally as spikes arrive, and a token is emitted **only when the accumulated residual vector diverges from the last emitted representation by a threshold $\theta$**. This directly tests Hypothesis **H2** (sparsity–rate–quality Pareto dominance over `ToFrame(100)`) with minimal algorithmic complexity and strong Loihi 2 / SpiNNaker2 compatibility.

### 10.2 Mathematical & Algorithmic Formulation

Let incoming raw events for a sample be sorted by timestamp $\{(t_k, x_k, p_k)\}_{k=1}^{N}$, where $x_k \in \{0, \dots, C-1\}$ ($C = 700$ for SHD) and polarity $p_k \in \{+1\}$.

To process variable microsecond events efficiently on GPU while preserving exact sub-millisecond timing, we discretize or segment **event-driven micro-slices** at fine resolution $\delta t_{\text{sim}}$ (e.g., $\delta t_{\text{sim}} = 500\ \mu\text{s}$ or $1000\ \mu\text{s}$—yielding $T_{\text{fine}} \sim 700\text{–}1,400$ active steps per SHD sample, or pure event-packet steps grouped by unique timestamps / fixed $K_{\text{micro}}$ event packets of $m$ events):

1. **Micro-state update (per fine step or event group $s$ at timestamp $t_s$ with $\Delta t_s = t_s - t_{s-1}$):**
   - Optional leaky input trace (or pure integrator when $\tau_r = \infty$):
     $$r_s = \exp\!\left(-\frac{\Delta t_s}{\tau_r}\right) r_{s-1} + W_{\text{in}}\, e_s \quad \in \mathbb{R}^{D_{\text{tok}}}$$
     where $e_s \in \mathbb{R}^{700}$ is the sparse event incidence vector in micro-slice $s$ (for pure channel-space Sigma-Delta, $W_{\text{in}} = I_{700}$; for projected Sigma-Delta, $W_{\text{in}} \in \mathbb{R}^{D_{\text{tok}} \times 700}$ is a learned or fixed sparse projection).
2. **Residual error / innovation relative to last emitted token $\hat{z}$ (or resettable accumulator $\tilde{r}_s$):**
   $$\Delta_s = r_s - \hat{z}_{m-1} \quad \text{(output-feedback Sigma-Delta)} \qquad \text{or} \qquad \tilde{r}_s = \alpha_s \tilde{r}_{s-1} + W_{\text{in}} e_s \quad \text{(resetting accumulator)}$$
3. **Token emission trigger:** Emit token $m$ at timestamp $t_s$ when innovation norm exceeds threshold $\theta$:
   $$\|\Delta_s\|_p \ge \theta \quad (p \in \{1, 2, \infty\}) \qquad \text{or per-channel threshold} \quad \mathbb{1}[|\Delta_{s,j}| \ge \theta]$$
   - **Population-level token emission:** Emits a single vector token $z_m = Q(\Delta_s) \in \mathbb{R}^{D_{\text{tok}}}$ (binary $\{0, 1\}^{D_{\text{tok}}}$ via per-channel thresholding $\mathbb{1}[\Delta_{s,j} \ge \theta_{\text{ch}}]$, or ternary $\{-1, 0, +1\}$ for signed delta) at timestamp $\tau_m = t_s$, then updates $\hat{z}_m \leftarrow \hat{z}_{m-1} + z_m$ (error-shaping feedback) or subtracts soft reset $\tilde{r}_s \leftarrow \tilde{r}_s - \theta_{\text{ch}} z_m$.
   - **Timeout / minimum-progress guard:** Optional `max_silent_gap_us` (disabled in pure event-driven baseline; tested only as ablation).

### 10.3 Event Processing Pipeline

1. Ingest `(events, event_counts, durations_us)` from WP1.
2. Group/bin into sparse event packets at microsecond resolution $\delta t_{\text{sim}}$ (default `500 us` or `1000 us`—explicitly ablation-tested against exact unique-timestamp event-by-event processing on a validation subset to prove numerical parity!).
3. Accumulate sparse input spikes (`AC` operations only when $W_{\text{in}} = I$ or when $W_{\text{in}}$ is indexed by active channel IDs $x_k$: `r.index_add_(0, x_k, W_in[:, x_k])` — zero dense matrix multiply!).
4. Check emission condition; record emitted token vector `tokens[b, m]` and exact microsecond timestamp `token_timestamps_us[b, m] = t_s`.
5. Pad batch to `K_max = max(token_lengths)` (clamped by safety cap `max_tokens` e.g. `256` to protect 4 GiB VRAM).

### 10.4 Threshold Configuration & Matched-Token-Budget Calibration

To sweep target budgets $B_{\text{tok}} \in [16, 32, 64, 100, 128]$ tokens/sample without test-set leakage:
- Run **threshold calibration exclusively on the validation split (`816` samples)** or training split (`7,340` samples) via binary search / quantile grid over $\theta$ (and $\tau_r$), locating the $\theta^*$ whose **training/validation mean token count** lies within $\pm 5\%$ of each target budget `[16, 32, 64, 100, 128]`.
- Freeze $\theta^*$ per budget point before evaluating on the `2,264`-sample test set. Always report **actual achieved mean/median/p95 token counts** alongside target budget.

### 10.5 Computational Complexity & Accounting

- **Front-end operations per sample:**
  - *Channel-space ($W_{\text{in}} = I_{700}$):* Each raw event $N_{\text{ev}}$ performs 1 accumulate into residual ($1 \times N_{\text{ev}}$ ACs) + decay/norm checks only on active channels/steps (`0` dense MACs!).
  - *Projected ($W_{\text{in}} \in \mathbb{R}^{D_{\text{tok}} \times 700}$, e.g. $D_{\text{tok}}=128$):* Event-driven lookup/accumulate on arrival of each spike performs $N_{\text{ev}} \times D_{\text{tok}}$ ACs (`~7,846 * 128 ≈ 1.00M` ACs vs. `8.96M` dense MACs in `ToFrame(100)` + `Linear(700, 128)` — **zero MACs** when input spikes are binary!).
  - *Token-emission projection into `SpikingSSMBaseline`:* If emitted tokens are binary spikes `{0, 1}` of width $D_{\text{tok}}$, `SpikingSSMBaseline.encoder` operates with sparse ACs (`mean_active_token_dims * 128`) rather than `8.96M` dense MACs.

### 10.6 Required Tests & Evaluation Methodology

- **Unit tests:** Residual accumulation conservation without leak ($\tau_r = \infty$), exact error-feedback subtraction, monotonic `token_timestamps_us`, threshold monotonicity ($\theta_1 < \theta_2 \implies \text{tokens}(\theta_1) \ge \text{tokens}(\theta_2)$), zero-event edge case, and determinism under `set_seed(42)`.
- **Integration tests:** End-to-end 1-epoch smoke train + `evaluate_full_benchmark` + `TokenStatsAccumulator` + MLflow logging on synthetic raw events and SHD mini-subset.
- **Evaluation:** Full 3-seed (`[42, 43, 44]`) sweep across `[16, 32, 64, 100, 128]` with fixed `SpikingSSMBaseline`, plotted via `summarize_token_budget_curve()`.

---

## 11. ALIF-Based Learnable Encoder Implementation Plan (WP4)

### 11.1 Scientific Motivation & Adaptive Threshold Contribution

Standard LIF neurons suffer from single-timescale exponential decay ($\tau_m$), erasing context across pauses between SHD spoken syllables and firing excessively during high-rate bursts. **Adaptive LIF (ALIF)** neurons (Bellec et al., 2018; Yin et al., 2021) pair a fast membrane potential $V(t)$ with a slow spike-frequency adaptation state $b(t)$ that dynamically raises the effective threshold $V_{\text{th}}(t) = V_{\text{th},0} + \beta_a\, b(t)$ after each spike:
- **During dense spike bursts:** Rapid firing drives $b(t)$ up, automatically throttling redundant token emission (rate normalization).
- **During onset / silent transitions:** $b(t)$ decays slowly ($\tau_a \gg \tau_m$), priming neurons to fire sensitively on sudden acoustic onsets—yielding **information-triggered, multi-timescale sparse tokens**.

### 11.2 Neuron Dynamics & Mathematical Formulation

Discretized over fine temporal step $\Delta t$ (e.g. `1 ms` / `500 us` micro-bins or event-interval $\Delta t_s = t_s - t_{s-1}$):

$$\alpha_m = \exp\!\left(-\frac{\Delta t}{\tau_m}\right), \qquad \alpha_a = \exp\!\left(-\frac{\Delta t}{\tau_a}\right)$$

$$V_j[s] = \alpha_{m,j} V_j[s-1] + (1 - \alpha_{m,j}) (W_{\text{in}} e[s])_j - V_{\text{th},j}[s-1]\, z_j[s-1]$$

$$V_{\text{th},j}[s] = V_{\text{th},0} + \beta_{a,j}\, b_j[s], \qquad b_j[s] = \alpha_{a,j}\, b_j[s-1] + z_j[s-1]$$

$$z_j[s] = H_{\text{surr}}\!\left(V_j[s] - V_{\text{th},j}[s]\right) \in \{0, 1\}^{D_{\text{tok}}}$$

where $H_{\text{surr}}$ uses `piecewise_quadratic_surrogate` (from [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py#L47-L49)) or `snnTorch` `fast_sigmoid(slope=25.0)` for exact consistency with Phase 1.

### 11.3 Token Emission & Interface Contract

To map fine-step ALIF population spikes $Z \in \{0, 1\}^{B \times T_{\text{fine}} \times D_{\text{tok}}}$ into compact variable-length tokens `(tokens, token_lengths, token_timestamps_us)`:

1. **Active-Step Compaction / Event-Triggered Gate:** A token at fine step $s$ is emitted whenever the population firing count exceeds a sparsity gate:
   $$\sum_{j=1}^{D_{\text{tok}}} z_j[s] \ge m_{\min} \quad (\text{e.g., } m_{\min} \ge 1)$$
   (or when a dedicated learnable gate neuron fires).
2. **Gradient-Preserving Compaction:** During training, active steps $(b, s)$ are gathered via mask indexing into padded `(B, K_max, D_tok)` tensors, preserving `grad_fn` through $z_j[s]$ for end-to-end SG-BPTT training jointly with `SpikingSSMBaseline`!
3. **Budget Control Regularization:** Add a differentiable firing-rate / token-budget regularizer to the training loss:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{tok}} \left(\frac{\bar{K}_{\text{batch}}}{K_{\text{target}}} - 1\right)^2 + \lambda_{\text{spk}}\, \bar{r}_{\text{ALIF}}$$
   sweeping $(\lambda_{\text{tok}}, V_{\text{th},0}, m_{\min})$ to hit target budgets `[16, 32, 64, 100, 128]`.
4. **Expected Interface:** Returns `TokenizationOutput(tokens=(B, K_max, D_tok), token_lengths=(B,), token_timestamps_us=(B, K_max), ...)` directly exposing `(tokens, token_lengths, token_timestamps_us)`.

### 11.4 Initialization, Training Strategy & Memory Budget (4 GiB VRAM)

- **Initialization:** Log-uniform heterogeneous $\tau_m \in [2, 20]\text{ ms}$ and $\tau_a \in [50, 500]\text{ ms}$ (spanning SHD syllable and word timescales `0.23–1.37 s`); $\beta_a = 1.8$, $V_{\text{th},0} = 1.0$ (following Bellec et al., 2018 / Yin et al., 2021 conventions). Clamp $\tau_m, \tau_a > 0$ via softplus/exp parameterization.
- **Memory Optimization on RTX 3050 Ti (4 GiB VRAM):** Unrolling $T_{\text{fine}} = 1,000$ steps at $D_{\text{tok}} = 128, B = 32$ stores only `~16 MB` per state tensor (`32 * 1000 * 128 * 4 B`), well inside 4 GiB VRAM; gradient checkpointing (`torch.utils.checkpoint`) over temporal chunks can be enabled in config if $T_{\text{fine}} > 2,000$.
- **Evaluation:** Compare heterogeneous learnable $(\tau_m, \tau_a)$ vs. fixed-threshold LIF ($\beta_a = 0$) ablation at matched token budgets (`H1/H2`), plus raw-event microsecond jitter sensitivity.

---

## 12. Balanced Resonate-and-Fire (BRF) Encoder Implementation Plan (WP5)

### 12.1 Scientific Motivation for Cochlear / Temporal Signals

SHD spikes originate from a 700-channel artificial cochlea encoding spoken digits with rich harmonic formants, pitch transitions, and temporal phase modulation. Standard LIF/ALIF neurons act purely as **low-pass integrators** and cannot selectively resonate at specific modulation frequencies or inter-spike intervals. **Balanced Resonate-and-Fire (BRF)** neurons (Higuchi et al., ICML 2024; building on Izhikevich, 2001) introduce damped complex oscillations with a divergence-free integration step and refractory stabilization—making them uniquely suited for **frequency-selective, sparse spike tokenization** of cochlear streams while sharing mathematical structure with diagonal complex SSMs (`S4D`/`S5`).

### 12.2 Oscillatory Neuron Formulation & Reset/Refractory Dynamics

Following Higuchi et al. (2024), each BRF neuron $j \in \{1, \dots, D_{\text{tok}}\}$ maintains a 2D oscillatory state $(u_j, v_j)$ (equivalently complex $z_j = u_j + i v_j$) plus a refractory state $q_j$:

1. **Subthreshold damped oscillation** with angular frequency $\omega_j > 0$ and adaptive damping $b_j < 0$:
   $$b_{\text{eff}, j}[s] = -b_{0,j} - q_j[s-1], \qquad \begin{pmatrix} u_j[s] \\ v_j[s] \end{pmatrix} = \exp(b_{\text{eff},j}[s]\Delta t) \begin{pmatrix} \cos(\omega_j \Delta t) & -\sin(\omega_j \Delta t) \\ \sin(\omega_j \Delta t) & \cos(\omega_j \Delta t) \end{pmatrix} \begin{pmatrix} u_j[s-1] \\ v_j[s-1] \end{pmatrix} + \Delta t \begin{pmatrix} I_j[s] \\ 0 \end{pmatrix}$$
   *(Alternatively using exact divergence-free smooth/trapezoidal boundary from Higuchi et al., 2024 ensuring stability at arbitrary $\Delta t$ without Euler blow-up.)*
2. **Smooth refractory adaptation & balanced spike condition:**
   $$\theta_{\text{eff}, j}[s] = \theta_0 + q_j[s-1], \qquad s_j[s] = H_{\text{surr}}\!\left(u_j[s] - \theta_{\text{eff}, j}[s]\right)$$
   $$q_j[s] = \alpha_q\, q_j[s-1] + \gamma_q\, s_j[s]$$
   Unlike naive RF hard reset—which collapses phase and causes post-spike bursts—BRF preserves phase trajectory $(u_j, v_j)$ (or applies smooth refractory damping via $b_{\text{eff}, j}$ and $\theta_{\text{eff}, j}$), yielding **sustained sparse resonance without burst explosion**.

### 12.3 Frequency-Band Initialization & Token Generation Strategy

- **Frequency-band initialization:** Log-uniformly or Mel/Bark-spaced eigenfrequencies $f_j = \omega_j / (2\pi) \in [2\text{ Hz}, 100\text{ Hz}]$ (envelope/syllable/phoneme modulation band over $0.2\text{–}1.4\text{ s}$ SHD utterances, optionally spanning up to Nyquist $1/(2\Delta t)$ for sub-ms coincidence). Keep stability constraint $b_{0,j} = \text{softplus}(\tilde{b}_j) + b_{\min} > 0$ and $\Delta t$ divergence boundary enforced per step.
- **Token emission:** Same active-step population compaction as WP4 (`sum_j s_j[s] >= m_min`) producing `(tokens, token_lengths, token_timestamps_us)`, enabling a direct **controlled comparison against ALIF and Sigma-Delta** at identical $D_{\text{tok}}$ and token budgets.

### 12.4 Computational Complexity, Training & Ablations

- **Complexity per step:** 4 scalar multiplications + 2 trig evaluations (precomputed per $\Delta t$ if uniform fine grid, or SpiNNaker2 Exp/rotation table) + refractory update per neuron = $O(D_{\text{tok}})$ elementwise ops after sparse event accumulation $I = W_{\text{in}} e[s]$ (`ACs` when $e[s]$ binary). Note 3D state footprint $(u, v, q)$ vs. 2D $(V, b)$ in ALIF and 1D in LIF.
- **Ablations (WP5):**
  1. BRF vs. unstabilized vanilla RF (quantifying burst suppression and convergence stability).
  2. Learnable $\omega_j$ vs. frozen log-spaced $\omega_j$ filterbank.
  3. Phase-preserving refractory BRF vs. hard-reset RF.
  4. Sensitivity to raw-event microsecond jitter ($\sigma_t$).

---

## 13. Graded-Spike Extension Plan (WP6 — Secondary Extension)

### 13.1 Scope & Non-Blocking Positioning

WP6 is explicitly **decoupled from the binary-spike critical path** (WP1–WP5 can complete full SHD comparisons using binary `{0, 1}` tokens first). WP6 extends winning tokenizers (`Sigma-Delta`, `ALIF`, or `BRF`) to emit **multi-bit graded payloads** (`TokenizationOutput(is_graded=True)`), directly testing Hypothesis **H5** and preparing Intel Loihi 2 / SpiNNaker2 packet co-design.

### 13.2 Graded-Payload Emitter & Downstream Adapter

1. **Graded Payload Definition:** Instead of binary $z_j[s] \in \{0, 1\}$, emit quantized membrane overshoot or residual amplitude $g_j[s] = z_j[s] \cdot Q_b(\Delta_j[s])$ (e.g., `INT8` symmetric/asymmetric or `INT16` fixed-point payload when spike fires, `0` otherwise—preserving event sparsity while carrying multi-bit amplitude/phase!).
2. **Downstream Graded-Input Adapter:**
   - `SpikingSSMBaseline.encoder` (`Linear(D_tok, 128)`) natively accepts continuous/quantized floats in PyTorch; however, **computational accounting (`synops.py`) must switch** from AC-only (`0.9 pJ`) when `is_graded=False` to **sparse-triggered MACs** (`count_nonzero(tokens) * 128 / B` MACs at `4.6 pJ` proxy, or 8/16-bit integer MACs explicitly annotated as `sparse_graded_macs`) so graded traffic is never misreported as free ACs!
3. **Precision Configurations & QAT Investigation:**
   - Given Phase 1's discovery that post-training `INT4` caused `-18.33%` collapse on SHD (`80.08% -> 61.75%`) and `-80.35%` on sMNIST (`91.05% -> 10.70%`) in `SpikingSSMBaseline`, WP6 excludes `INT4` as a primary hardware target and focuses on **8-bit and 16-bit fixed-point QAT** (`INT8` weights + `INT16` states/accumulators + `8/16-bit` graded spike payloads) using Straight-Through Estimator (STE) fake quantization during training.
4. **Loihi 2 & SpiNNaker2 Compatibility Assessment:**
   - *Loihi 2:* Documented support for up to 32-bit integer graded spikes (Orchard et al., 2022); sending one 8/16-bit graded token packet instead of a burst of unary spikes directly reduces NoC packet traffic.
   - *SpiNNaker2:* Documented 8/16-bit fixed-point MAC arrays + packetized event payloads (Gonzalez et al., 2024); graded spike amplitudes can be carried as fixed-point packet payloads or integer synaptic weights.

---

## 14. Standardized Benchmarking Methodology

All Phase 2 experiments strictly obey [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml) and [docs/phase-2/benchmark-protocol.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/benchmark-protocol.md) without weakening any control:

1. **Dataset & Deterministic Split:** SHD (`700` channels, `20` classes) split deterministically into `7,340` train / `816` val (`seed=42`, stratified 90/10) and `2,264` official speaker-held-out test. **Never** use the test set for checkpoint selection, emission-threshold calibration, or hyperparameter tuning.
2. **Preserved Control Condition:** `ToFrame(sensor_size=(700, 1, 1), n_time_bins=100, normalize="binary")` remains unchanged (`(B, 100, 700)` dense tensor; `8.96M` front-end MACs in `SpikingSSMBaseline`).
3. **Preserved Phase 1 Reference Hierarchy:** Compare all Phase 2 tokenizers against the preserved Phase 1 3-seed SHD table:
   - `SpikingSSMBaseline` (`SDN-SS4D`): `80.68% ± 2.08%` (`76.39%` spike sparsity, `57.81 µJ` est.) — **Primary spiking downstream reference**
   - `S5Baseline`: `84.14% ± 1.61%` (`71.37 µJ` est.) — **ANN SSM reference**
   - `RateCodedSNN`: `73.48% ± 1.35%` (`75.80%` sparsity, `1.34M` ACs, `0` MACs, `1.21 µJ` est.) — **Sparse AC-only reference**
   - `TransformerBaseline`: `86.26% ± 1.54%` (`116.59 µJ` est.) — **Attention reference**
   - `GRUBaseline`: `78.09% ± 1.80%` (`191.49 µJ` est.) — **Gated RNN reference**
4. **Matched Downstream Backbone:** Fix `SpikingSSMBaseline` (`d_model=128`, `d_state=64`, `num_layers=2`, `neuron_type="sdn"`, `pooling="mean"`) across all primary tokenizer comparisons. Do not alter backbone depth, state dim, or neuron type simultaneously with tokenizer changes.
5. **Matched Token Budgets:** Sweep emission thresholds / regularizers targeting `[16, 32, 64, 100, 128]` tokens/sample; aggregate via `summarize_token_budget_curve()` and always report actual achieved token-count distributions (`mean, std, min, p10, p25, median, p75, p95, max`).
6. **Reproducibility:** Minimum 3 seeds `[42, 43, 44]` reporting `mean ± std`, with validation and test metrics separated.
7. **Token-Generation Metrics (`TokenStatsAccumulator`):** Total tokens/sample, `average_tokens_per_sec`, `token_emission_rate_per_event`, `inter_token_interval_us` (`mean, median, std`), `token_count_distribution`, `token_sparsity`, `event_to_token_compression_ratio`, `token_generation_latency_ms`, and `tokenizer_computational_cost`.
8. **Latency (`latency.py`):** Separate `preprocessing`, `tokenizer`, `model_inference`, and `end_to_end` timings with `warmup_iters=5`, `timed_iters=15`, `torch.cuda.synchronize()`, single-sample (`B=1`) and batched (`B=32/64`), recording device and software metadata.

---

## 15. Computational and Energy Accounting

Extending [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py) and [energy.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/energy.py):

1. **Four-Way Operation Separation:** Every Phase 2 run reports `ACs` and `MACs` per sample across:
   - **Front-end tokenizer:** Event-driven accumulation ACs + any dense projection MACs inside the tokenizer.
   - **Downstream backbone:** `SpikingSSMBaseline` `encoder` ops (counted as sparse ACs if input tokens are binary `{0, 1}`, or sparse/dense MACs if graded/continuous) + `SS4DBlock` continuous SSM/FFT MACs + post-spike `Conv1d` ACs (computed strictly over **valid** unpadded timesteps `< token_lengths`).
   - **Classification head:** `Linear(128, 20)` (`2,560` MACs).
   - **Total end-to-end ops:** Sum of the three components, weighted by actual batch sample counts.
2. **Analytical Energy vs. Measured Energy Guardrail:**
   - Analytical proxy uses Horowitz (2014) 45nm CMOS constants (`0.9 pJ/AC`, `4.6 pJ/MAC`) strictly tagged `is_estimated=True, is_measured=False` (`cost_model="horowitz_45nm_fp32_proxy"`).
   - Physical silicon energy remains `get_measured_neuromorphic_energy_status()` (`status="unavailable"`, `is_measured=False`) until physical Loihi 2 or SpiNNaker2 measurements are executed. Host `nvidia-smi` board power is never reported as neuromorphic energy.

---

## 16. Embedding Evaluation Methodology

Building on [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py):

1. **Metric Suite:** Evaluate both **backbone pooled embeddings** (`model.extract_embeddings`) and **tokenizer-level pooled representations** (length-masked mean/max pool of `TokenizationOutput.tokens`) across:
   - Dimensionality & effective SVD rank (`effective_rank`, `pca_dim_95_variance`, L2 norm mean/std).
   - Separability (`mean_intra_class_cosine_similarity`, `mean_inter_centroid_cosine_similarity`, `fisher_discriminant_ratio`, `silhouette_score`).
   - Class-wise spread (`intra_class_rms_spread`) and margins (`nearest_other_centroid_distance`).
2. **Leakage-Free Frozen Linear Probe (`evaluate_frozen_linear_probe`):**
   - **Fix `benchmark_runner.py` line 249:** Fit `StandardScaler` + `LogisticRegression` strictly on **train embeddings (`7,340`)**, tune `c_reg` (if swept) strictly on **validation embeddings (`816`)**, and report frozen probe `accuracy` and `f1_macro` separately on **val** and **test (`2,264`)**.
3. **Two-Level Temporal Sensitivity (Hypothesis H1):**
   - **Token-level perturbation (existing `evaluate_temporal_sensitivity`):** Permutes or shifts emitted token sequence steps `[0, token_lengths)` to measure downstream sensitivity to token ordering.
   - **Raw-event microsecond perturbation (Phase 2 addition):** Perturbs raw `(t_us, x, p)` timestamps *before* tokenization via:
     - *Gaussian microsecond jitter:* $t_k' = \text{clip}(t_k + \mathcal{N}(0, \sigma_t^2), 0, T_{\max})$ for $\sigma_t \in \{500, 1000, 2000, 5000, 10000\}\ \mu\text{s}$ (re-sorted monotonically).
     - *Local intra-window spike-time shuffle:* Randomly permutes timestamps within fixed $10\text{ ms}$ bins (note: `ToFrame(100)` is **invariant** to intra-$10\text{ ms}$ shuffling by construction, whereas timing-preserving tokenizers must exhibit measurable sensitivity!).

---

## 17. Quantization Strategy

Guided by Phase 1 findings ([phase-1-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/phase-1-completion-report.md#L208-L223)) and [quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py):

| Precision Mode | Execution Tier | Phase 1 Baseline Evidence | Phase 2 Plan |
|---|---|---|---|
| `fp32` | `native` (`native_fp32`) | Baseline reference (`80.08%` SHD `SpikingSSM` s42) | Primary training & reference evaluation |
| `fp16` | `native` (`native_cuda_amp_fp16`) | `80.08%` (`0.00%` delta on SHD `SpikingSSM` s42) | Benchmark native CUDA AMP inference |
| `int8_dynamic_cpu` | `native` (where supported) | Unsupported on `SpikingSSM`/`S5` (complex/FFT ops); `75.13%` on `RateCodedSNN` | Evaluate on pure real-valued ALIF/Sigma-Delta front-ends separately if decoupled |
| `int16_simulated` | `simulated` | Prepared in `quantization.py` | Target primary hardware fixed-point precision for SSM states, ALIF/BRF decays, and graded payloads |
| `int8_simulated` | `simulated` | `80.65%` (`+0.57%`) on SHD `SpikingSSM` s42 | Extend from 2D+ weights to **1D thresholds/decays + graded token activations**; run QAT in WP6 |
| `int4_simulated` | `simulated` | **Severe collapse:** `61.75%` (`-18.33%`) SHD `SpikingSSM`; `10.70%` (`-80.35%`) sMNIST `SpikingSSM`; `67.62%` (`-7.42%`) SHD `RateCodedSNN` | Include in sensitivity sweeps solely to document degradation floor; do not target INT4 for deployment without dedicated mixed-precision QAT |

**Guardrail:** All simulated quantization results (`is_simulated=True, is_native=False`) are reported strictly as software approximations and never claimed as physical silicon quantization performance.

---

## 18. Hardware-Awareness and Deployment Preparation

Ground truth from [docs/hardware/loihi2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/loihi2-access-requirements.md), [docs/hardware/spinnaker2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/spinnaker2-access-requirements.md), and [stream-3-neuromorphic-hardware.md](file:///d:/neuromorphic-representation-learning/research/literature-review/stream-3-neuromorphic-hardware.md):

### 18.1 Hardware Compatibility Classification

| Architectural Dimension | Intel Loihi 2 (`Intel 4`, 128 NeuroCores) | SpiNNaker2 (`22nm` FDSOI, 153 ARM Cortex-M4F cores) | Evidence Classification |
|---|---|---|---|
| **On-chip SRAM & fan-in** | Distributed on-chip SRAM (~1M neurons, ~120M synapses/chip; no high-BW per-core DRAM) | 19 MB on-chip SRAM + 2 GB external LPDDR4 DRAM | **Documented but unverified** (literature specs: Orchard et al., 2022; Gonzalez et al., 2024); SHD `700 -> 128` (`89.6k` synapses) + 2-layer `128`-wide SSM (`192.7k` total params = `~0.77 MB` FP32 / `~0.19 MB` INT8) fits comfortably inside `19 MB` SRAM analytically, **Requires hardware access** to measure exact core partitioning |
| **Numerical & state precision** | Integer/fixed-point microcode pipeline (no native FP32/softmax) | 64× 8/16-bit fixed-point MAC units (29-bit accumulator) + fixed-point Exp/Log accelerators | **Documented but unverified**; motivates WP6 8/16-bit QAT and avoiding softmax |
| **Neuron compatibility: Sigma-Delta** | Native SDNN / error-feedback microcode paradigm | Straightforward ARM C / MAC array integer accumulation + threshold | **Documented but unverified** (requires Lava/py-spinnaker2 compilation probe) |
| **Neuron compatibility: ALIF** | Programmable microcode supports 2-state adaptation | Supported in ARM Cortex-M4F C + Exp/Log decay | **Documented but unverified**; standard `nir 1.0.8` lacks a universal ALIF hardware-compiled target without custom subgraphing (`Unknown` for zero-edit `NIR -> Loihi2/SpiNNaker2`) |
| **Neuron compatibility: BRF** | Resonator neurons demonstrated in Loihi 2 microcode (Orchard et al., 2022) | Feasible on ARM cores; 3D state $(u, v, q)$ increases per-neuron SRAM by `3×` vs. LIF | **Documented but unverified** (BRF exact refractory form `Requires hardware access` for microcode validation) |
| **Spike vs. graded payloads** | Native binary + **up to 32-bit integer graded spikes** | Packetized multicast/point-to-point hybrid SNN/ANN packets | **Documented but unverified**; graded payloads avoid unary burst NoC saturation |
| **Downstream `SDN-SS4D` (`rfft`)** | FFT convolutions do not map directly to asynchronous event cores; must unroll recurrently ($O(1)$ per step) as diagonal discrete state updates | Recurrent diagonal form `exp(A Δt)` aligns with Exp/Log + MAC accelerators; `TorchScript SDNNeuron` (`mem_pred_d8k8_125.pkl`) is GPU-only | **Documented / Partial mismatch:** Recurrent LIF/diagonal SSM form is conceptually aligned, while TorchScript `SDNNeuron` + `rfft` is **Verified GPU-only** (`Requires hardware access` / recurrent conversion for silicon) |
| **Physical silicon metrics ($q_{\text{RTF}}, E_{\text{syn}}$)** | `status: "unavailable"` (INRC membership pending) | `status: "unavailable"` (SpiNNcloud/Manchester access pending) | **Requires hardware access** |

### 18.2 Non-Blocking Early Deployment Probe

Without blocking local GPU experiments (WP1–WP7), prepare a lightweight **Deployment Probe Prototype**:
- **Candidate Probe:** `RateCodedSNN` (`108.8k` params, `snnTorch -> NIR 1.0.8 -> py-spinnaker2 [Brian2 fallback]`) and/or a small `INT8/INT16` **Sigma-Delta + 2-layer LIF** (`700 -> 64 -> 20`) exported via `nir` / `nirtorch` (`nir 1.0.8` is already verified in `.venv`).
- **Host Prep (User/PI-gated):** Verify WSL2 + Docker Desktop (`spinnaker2/py-spinnaker2`) outside sandbox and obtain PI sign-off before any INRC / SpiNNcloud registration.

---

## 19. Proposed Repository File Structure

Keeping all existing Phase 1 modules, configs, scripts, and checkpoint paths intact, Phase 2 extends the repository cleanly:

```text
neuromorphic-representation-learning/
├── configs/
│   ├── base.yaml                                  # [EXISTING] Preserved
│   ├── phase-1/                                   # [EXISTING] Preserved untouched
│   └── phase-2/
│       ├── benchmark_protocol.yaml                # [EXISTING] Fixed protocol (read-only)
│       ├── dataset/
│       │   └── shd_raw.yaml                       # [PROPOSED] Raw (t_us, x, p) SHD config
│       ├── tokenizer/
│       │   ├── fixed_frame_control.yaml           # [PROPOSED] Wrapped ToFrame(100) control
│       │   ├── sigma_delta.yaml                   # [PROPOSED] + budget sweep overrides
│       │   ├── alif.yaml                          # [PROPOSED]
│       │   ├── brf.yaml                           # [PROPOSED]
│       │   └── graded_spike.yaml                  # [PROPOSED]
│       └── experiments/
│           ├── shd_sigma_delta_ssm.yaml           # [PROPOSED] WP3 matched-backbone config
│           ├── shd_alif_ssm.yaml                  # [PROPOSED] WP4
│           ├── shd_brf_ssm.yaml                   # [PROPOSED] WP5
│           └── shd_graded_ssm.yaml                # [PROPOSED] WP6
├── docs/
│   └── phase-2/
│       ├── benchmark-protocol.md                  # [EXISTING] Preserved
│       └── phase-2-implementation-plan.md         # [CREATED HERE]
├── src/neuromorphic_learning/
│   ├── data/
│   │   ├── base.py                                # [EXTEND] Add RawEventBatch & sparse_event_collate
│   │   └── datasets/
│   │       ├── shd.py                             # [EXTEND] Add representation_mode="raw_events" & CSR cache
│   │       └── registry.py                        # [EXTEND] Route representation_mode
│   ├── tokenization/                              # [PROPOSED NEW PACKAGE]
│   │   ├── __init__.py
│   │   ├── base.py                                # BaseEventTokenizer, FixedFrameControlTokenizer
│   │   ├── registry.py                            # build_tokenizer(cfg)
│   │   ├── sigma_delta.py                         # WP3 SigmaDeltaTokenizer
│   │   ├── alif.py                                # WP4 ALIFTokenizer
│   │   ├── brf.py                                 # WP5 BRFTokenizer
│   │   └── graded.py                              # WP6 GradedSpikeWrapper / QAT quantizers
│   ├── models/
│   │   ├── spiking_ssm/spiking_ssm_adapter.py     # [PRESERVE ARCH] Optionally mask padded spike_records
│   │   └── tokenized_pipeline.py                  # [PROPOSED] TokenizedSequenceClassifier wrapper
│   ├── evaluation/
│   │   ├── benchmark_runner.py                    # [EXTEND] Raw-event & tokenizer support, fix linear probe split & valid lengths
│   │   ├── embeddings.py                          # [EXTEND] Raw-event temporal sensitivity & token-level pooling
│   │   ├── latency.py                             # [EXTEND] RawEventBatch tokenizer_fn timing
│   │   ├── quantization.py                        # [EXTEND] Activation/graded/state sim + raw-event eval
│   │   └── synops.py                              # [EXTEND] Sparse-input encoder AC vs. graded MAC & valid lengths
│   ├── training/
│   │   └── trainer.py                             # [EXTEND] Phase-aware output dir & raw-event batch loop
│   └── utils/reproducibility.py                   # [EXTEND] Support tokenizer-backbone run_id format
├── scripts/
│   ├── prepare_raw_events.py                      # [PROPOSED] Build/verify SHD CSR raw cache & manifest
│   ├── train_tokenizer.py                         # [PROPOSED] Train & checkpoint Phase 2 tokenizer + fixed SSM
│   ├── evaluate_tokenizer.py                      # [PROPOSED] Standalone embedding & token-budget eval
│   └── compare_tokenizers.py                      # [PROPOSED] Aggregate Pareto curves & Phase 1 controls
└── tests/
    ├── test_phase2_raw_shd_pipeline.py            # [PROPOSED] WP1 tests
    ├── test_phase2_tokenization_contract.py       # [PROPOSED] WP2 tests
    ├── test_phase2_tokenizers.py                  # [PROPOSED] WP3-WP6 unit tests
    └── test_phase2_integration.py                 # [PROPOSED] End-to-end WP7 smoke & Phase 1 regression
```

*Note:* Retaining flat test modules in `tests/` (`tests/test_phase2_*.py`) matches `unittest discover -s tests -p "test_*.py"` directly without requiring `__init__.py` package nesting.

---

## 20. Work-Package Dependencies & Detailed Specifications

```mermaid
flowchart TD
    WP0["WP0: Repo & Protocol Fixes"] --> WP1["WP1: Native SHD Event Pipeline"]
    WP1 --> WP2["WP2: Common Tokenization Interface & Pipeline"]
    WP0 --> WP2
    WP2 --> WP3["WP3: Sigma-Delta Tokenizer"]
    WP2 --> WP4["WP4: ALIF Learnable Encoder"]
    WP2 --> WP5["WP5: BRF Encoder"]
    WP3 --> WP6["WP6: Graded-Spike & QAT Extension"]
    WP4 --> WP6
    WP3 --> WP7["WP7: Unified Phase 2 Benchmark"]
    WP4 --> WP7
    WP5 --> WP7
    WP6 --> WP7
```

**Parallelization Opportunities:**
- Once **WP2** is merged, **WP3 (Sigma-Delta)**, **WP4 (ALIF)**, and **WP5 (BRF)** have zero mutual code dependencies and can be developed/tested in parallel (subject to single-GPU sequential execution for training runs).
- **WP0** bug fixes (`benchmark_runner.py` linear probe split, `trainer.py` phase directory) can run in parallel with **WP1**.
- Host WSL2/Docker `py-spinnaker2` (`Brian2`) onboarding prep can run asynchronously alongside WP3–WP5.

---

### WP0 — Phase 2 Repository & Protocol Audit Fixes

- **Research Objective:** Eliminate evaluation/accounting biases (validation-fit linear probe, padded-tail SynOps overcounting) before running any Phase 2 experiment.
- **Technical Objective:** Align `trainer.py`, `benchmark_runner.py`, `synops.py`, `embeddings.py`, and `reproducibility.py` with `configs/phase-2/benchmark_protocol.yaml` while keeping Phase 1 reproduction tests 100% green.
- **Dependencies:** None (starting package).
- **Relevant Existing Files:** [benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py), [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py), [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py), [trainer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/trainer.py), [reproducibility.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/utils/reproducibility.py).
- **Proposed New Files:** None (documentation discrepancy notes captured here; small surgical fixes in existing evaluation/training files when implementation phase begins).
- **Required Interfaces:** `generate_run_id(..., tokenizer: str | None = None)`, `evaluate_frozen_linear_probe(..., standardize: bool = True)`.
- **Implementation Tasks:**
  1. Fix `benchmark_runner.py` to fit frozen linear probe on `train` split (`datamodule.train_dataloader()`), validate on `val`, and test on `test` separately.
  2. Update `trainer.py` run output directory from hardcoded `"phase-1"` to `proj_cfg.get("phase", "phase-1")`.
  3. Update `benchmark_runner.py` MLflow benchmark run naming to match `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}_s{seed}_{timestamp}`.
  4. Document `seeds: [42, 43, 44]` as authoritative over the `docs/reproducibility.md` `{42, 123, 456}` example.
- **Unit Tests:** Verify `generate_run_id` formatting, train-fit linear probe split separation, and Phase 1 `test_phase1_phase2_readiness.py` backward compatibility.
- **Integration Tests:** Re-run full `unittest` suite (`23/23` + new WP0 checks) verifying no regressions on Phase 1 checkpoints.
- **Experimental Acceptance Criteria:** Zero Phase 1 test regressions; linear probe confirmed zero test/val leakage.
- **Expected Deliverables:** Cleanly aligned evaluation and experiment tracking harness.
- **Potential Failure Modes:** Breaking Phase 1 `config.resolved.yaml` reload compatibility if `generate_run_id` positional args change (mitigate via optional keyword arg).

### WP1 — Native SHD Event Pipeline

- **Research Objective:** Provide lossless microsecond-resolution SHD event streams (`(t_us, x, p)`) for Stream 1 tokenizers without altering the `ToFrame(100)` control.
- **Technical Objective:** Implement raw-event mode in `SHDDataset`, lazy worker-safe HDF5/CSR disk cache on `D:\`, `RawEventBatch`, `sparse_event_collate`, and `configs/phase-2/dataset/shd_raw.yaml`.
- **Dependencies:** WP0.
- **Relevant Existing Files:** [shd.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/shd.py), [base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/base.py), [registry.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/registry.py), [manifest.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/manifest.py).
- **Proposed New Files:** `configs/phase-2/dataset/shd_raw.yaml`, `scripts/prepare_raw_events.py`, `tests/test_phase2_raw_shd_pipeline.py`.
- **Required Interfaces:** `RawEventBatch(events, t_us, x, p, event_counts, durations_us, targets)`, `sparse_event_collate(batch) -> RawEventBatch`, `SHDDataset(..., representation_mode="raw_events")`.
- **Implementation Tasks:**
  1. Add `RawEventBatch` and `sparse_event_collate` in `data/base.py`.
  2. Extend `SHDDataset` with `representation_mode` (`"fixed_frame_toframe"` default vs. `"raw_events"`), worker-safe HDF5 handling (`__getstate__`), and optional CSR `.pt` cache under `data/processed/shd_raw_events_csr/`.
  3. Extend `build_shd_datamodule` and `datasets/registry.py` to instantiate raw-event DataLoaders preserving the exact `7,340 / 816 / 2,264` (`seed=42`) split.
  4. Write `scripts/prepare_raw_events.py` to generate/verify the CSR cache and emit `data/manifests/shd_raw_manifest.json` with SHA-256/MD5 parity against `shd_train.h5` / `shd_test.h5`.
- **Unit Tests:** Verify `events` shape/dtypes, monotonic `t_us` (`diff >= 0`), `x in [0, 699]`, `sum(event_counts) == len(t_us)`, positive `durations_us`, exact match between CSR cache and `SHDDataset.read_raw_events(idx)`, and identical split indices to Phase 1 `ToFrame(100)`.
- **Integration Tests:** Iterate full `train`/`val`/`test` DataLoaders (`batch_size=32`, `num_workers=0` and `2`), measuring throughput and verifying zero empty batches.
- **Experimental Acceptance Criteria:** `100%` bit-exact match with `SHDDataset.read_raw_events` across sampled indices; `7,340 / 816 / 2,264` counts verified; Phase 1 `ToFrame(100)` loader unchanged.
- **Expected Deliverables:** Validated raw SHD DataModule, CSR cache, manifest, and unit test suite.
- **Potential Failure Modes:** Windows multiprocessing pickling errors on open `h5py.File` handles; `float32` timestamp precision loss on future longer datasets (mitigated by storing `t_us` in `int64`/`float64` inside `RawEventBatch`).

### WP2 — Common Tokenization Interface & Pipeline Validation

- **Research Objective:** Standardize the plug-and-play boundary between any front-end event tokenizer and the fixed `SpikingSSMBaseline` downstream backbone.
- **Technical Objective:** Build `BaseEventTokenizer`, `FixedFrameControlTokenizer`, `TokenizedSequenceClassifier`, `build_tokenizer`, and extend `benchmark_runner.py`, `synops.py`, `latency.py`, `embeddings.py`, and `trainer.py` to consume `RawEventBatch` and `TokenizationOutput`.
- **Dependencies:** WP0, WP1.
- **Relevant Existing Files:** [tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py), [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py), [benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py), [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py), [latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py), [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py), [trainer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/trainer.py).
- **Proposed New Files:** `src/neuromorphic_learning/tokenization/__init__.py`, `src/neuromorphic_learning/tokenization/base.py`, `src/neuromorphic_learning/tokenization/registry.py`, `src/neuromorphic_learning/models/tokenized_pipeline.py`, `configs/phase-2/tokenizer/fixed_frame_control.yaml`, `scripts/train_tokenizer.py`, `scripts/evaluate_tokenizer.py`, `tests/test_phase2_tokenization_contract.py`.
- **Required Interfaces:** `BaseEventTokenizer`, `TokenizedSequenceClassifier`, raw-event temporal sensitivity `evaluate_raw_event_temporal_sensitivity(...)`, padding-masked `SpikeStatsAccumulator` & `synops.py`.
- **Implementation Tasks:**
  1. Implement `BaseEventTokenizer` + `FixedFrameControlTokenizer` (wrapping `ToFrame(100)` into `TokenizationOutput` for unified token/embedding/compute comparison).
  2. Implement `TokenizedSequenceClassifier` masking `ssm_layer_k` spikes beyond `token_lengths` and tagging `input_is_binary` for accurate AC vs. MAC accounting in `synops.py`.
  3. Fix `benchmark_runner.py` to accumulate `TokenStatsAccumulator`, pass mean valid `token_lengths` to `synops.py`, log token & embedding metrics to MLflow, and support `RawEventBatch`.
  4. Extend `latency.py` for `RawEventBatch` `tokenizer_fn` timing and `embeddings.py` for raw-event $\mu\text{s}$ jitter/shuffle tests + pre-backbone token embedding pooling.
- **Unit Tests:** Contract invariants on `(tokens, token_lengths, token_timestamps_us)`, padding-mask SynOps verification (confirming padded steps contribute `0` ACs/MACs), binary-input AC vs. graded-input MAC split, and `FixedFrameControlTokenizer` parity with Phase 1 `SpikingSSMBaseline`.
- **Integration Tests:** End-to-end dummy/control tokenizer train + benchmark + MLflow run on synthetic `RawEventBatch`.
- **Experimental Acceptance Criteria:** Running `FixedFrameControlTokenizer + SpikingSSMBaseline` reproduces Phase 1 `ToFrame(100)` baseline (`~80.68%` SHD test acc across seeds `[42, 43, 44]`, `8.96M` front-end MACs).
- **Expected Deliverables:** Validated tokenization contract, control baseline inside Phase 2 harness, and training/eval CLI scripts.
- **Potential Failure Modes:** Mismatch in `input_dim` vs. `d_model` changing parameter counts silently; double-counting `model.encoder` MACs inside `synops.py`.

### WP3 — Sigma-Delta Event Tokenizer (1st Novel Tokenizer)

- **Research Objective:** Test Hypothesis **H2** (and **H1**) by evaluating whether asynchronous residual-triggered token emission achieves superior representation quality per token and lower front-end compute than `ToFrame(100)`.
- **Technical Objective:** Implement `SigmaDeltaTokenizer` (`sigma_delta.py`), validation-only threshold calibrator for budgets `[16, 32, 64, 100, 128]`, and run 3-seed SHD experiments.
- **Dependencies:** WP1, WP2.
- **Relevant Existing Files:** [tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py), [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py).
- **Proposed New Files:** `src/neuromorphic_learning/tokenization/sigma_delta.py`, `configs/phase-2/tokenizer/sigma_delta.yaml`, `configs/phase-2/experiments/shd_sigma_delta_ssm.yaml`, tests in `tests/test_phase2_tokenizers.py`.
- **Required Interfaces:** `SigmaDeltaTokenizer(BaseEventTokenizer)` supporting channel-space ($D_{\text{tok}}=700$) and sparse-projected ($D_{\text{tok}}=128$) modes, leak $\tau_r$, norm $p \in \{1, 2, \infty\}$, and threshold $\theta$.
- **Implementation Tasks:**
  1. Implement sparse event-driven micro-slice accumulation and error-feedback Sigma-Delta residual check.
  2. Verify numerical equivalence between vectorized fine-step execution (`dt_sim = 500 us`) and exact event-by-event reference loop on validation samples.
  3. Calibrate $\theta$ on **train/val** (never test) for target mean token counts `[16, 32, 64, 100, 128]`.
  4. Run 3-seed (`[42, 43, 44]`) training & full benchmark with matched `SpikingSSMBaseline` (`12` epochs, `batch_size=32`, `AdamW`).
- **Unit Tests:** Exact event-by-event parity, threshold monotonicity, timestamp monotonicity, AC/MAC op formula, and zero-event boundary handling.
- **Integration Tests:** 1-epoch SHD mini-subset end-to-end train + benchmark + `summarize_token_budget_curve()`.
- **Experimental Acceptance Criteria:** Complete 5-budget × 3-seed Pareto curve (`15` runs) with `mean ± std`, separated front-end/backbone ops, embedding quality, and raw-event temporal sensitivity; compare against `ToFrame(100)` (`100` frames, `80.68%`). *(Scientific outcome is evaluated neutrally at Decision Gate G3 without presupposing outperformance.)*
- **Expected Deliverables:** `SigmaDeltaTokenizer`, calibrated threshold configs, first matched-budget Pareto report.
- **Potential Failure Modes:** Burst emission exhausting `max_tokens` on loud samples while silent samples emit `0–1` tokens; high inter-sample variance in `token_lengths` causing large padding ratios in batches (mitigate via length-bucketed batching or `max_tokens` reporting).

### WP4 — ALIF Learnable Encoder

- **Research Objective:** Test whether learnable multi-timescale threshold adaptation ($\tau_m, \tau_a, \beta_a$) produces more discriminative, jitter-robust sparse tokens than non-adaptive/heuristic triggers (**H1, H2**).
- **Technical Objective:** Implement `ALIFTokenizer` (`alif.py`) using `piecewise_quadratic_surrogate` / `snnTorch` surrogates, differentiable active-step compaction, and token-budget regularization.
- **Dependencies:** WP1, WP2 *(parallelizable with WP3 and WP5)*.
- **Relevant Existing Files:** [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py), [rate_snn.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/snn/rate_snn.py).
- **Proposed New Files:** `src/neuromorphic_learning/tokenization/alif.py`, `configs/phase-2/tokenizer/alif.yaml`, `configs/phase-2/experiments/shd_alif_ssm.yaml`, tests in `tests/test_phase2_tokenizers.py`.
- **Required Interfaces:** `ALIFTokenizer(BaseEventTokenizer)` outputting `(tokens, token_lengths, token_timestamps_us)` via `TokenizationOutput` plus auxiliary `budget_loss` / `firing_rate` in `metadata`.
- **Implementation Tasks:**
  1. Implement multi-timescale ALIF layer (`tau_m` log-uniform `[2, 20] ms`, `tau_a` log-uniform `[50, 500] ms`, `beta_a=1.8`, learnable clamps).
  2. Implement differentiable population-gate token compaction (`sum_j z_j[s] >= m_min`) preserving gradients to $W_{\text{in}}, \tau_m, \tau_a, \beta_a$.
  3. Add token-budget regularizer $\lambda_{\text{tok}} (\bar{K} / K_{\text{target}} - 1)^2$ and verify 4 GiB VRAM peak at $T_{\text{fine}} = 1000, B = 32$.
  4. Execute ablation (`ALIF` vs. fixed-threshold `LIF` with $\beta_a=0$) and 3-seed matched-budget sweep `[16, 32, 64, 100, 128]`.
- **Unit Tests:** Gradient flow through `W_in`, `tau_m`, `tau_a`, `beta_a`; adaptation threshold rise on constant burst input; valid `(tokens, token_lengths, token_timestamps_us)` shapes; VRAM smoke check.
- **Integration Tests:** End-to-end 2-epoch training verifying loss decreases and `token_lengths` tracks `K_target`.
- **Experimental Acceptance Criteria:** Verified gradient stability, converged budget sweeps across `[16, 32, 64, 100, 128]` × 3 seeds, and quantified ALIF vs. LIF ablation delta.
- **Expected Deliverables:** `ALIFTokenizer`, LIF ablation, 3-seed Pareto curve.
- **Potential Failure Modes:** Dead neurons (`0` spikes -> `0` tokens -> gradient collapse) if `lambda_tok` or initial threshold is too high (mitigate with soft firing-rate floor penalty and balanced threshold init); OOM if `T_fine` exceeds `2000` without chunked checkpointing.

### WP5 — Balanced Resonate-and-Fire (BRF) Encoder

- **Research Objective:** Test whether frequency-selective oscillatory dynamics (`ω_j`, damped resonance, smooth refractory reset) capture cochlear SHD harmonic/temporal structure better than monotonic integrators (**H1**).
- **Technical Objective:** Implement `BRFTokenizer` (`brf.py`) with divergence-free discrete update, refractory stabilization, and Mel/log-spaced eigenfrequency initialization.
- **Dependencies:** WP1, WP2 *(parallelizable with WP3 and WP4)*.
- **Relevant Existing Files:** [s5.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py) (complex eigenvalue pattern reference), [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py).
- **Proposed New Files:** `src/neuromorphic_learning/tokenization/brf.py`, `configs/phase-2/tokenizer/brf.yaml`, `configs/phase-2/experiments/shd_brf_ssm.yaml`, tests in `tests/test_phase2_tokenizers.py`.
- **Required Interfaces:** `BRFTokenizer(BaseEventTokenizer)` exposing `omega`, `b0`, `q_decay`, `theta_0` and returning `TokenizationOutput`.
- **Implementation Tasks:**
  1. Implement divergence-free BRF step (`(u, v, q)` state) with smooth refractory feedback preventing post-spike bursting.
  2. Initialize $\omega_j = 2\pi f_j$ log-spaced across `[2, 100] Hz` (plus optional high-frequency band ablation).
  3. Couple active-step compaction and budget regularization matching WP4's interface.
  4. Run ablations (BRF vs. vanilla hard-reset RF; learnable vs. frozen $\omega_j$) and 3-seed matched-budget evaluation.
- **Unit Tests:** Subthreshold damped oscillation check on impulse input, stability check (bounded norm over `2,000` zero-input steps), refractory burst suppression vs. vanilla RF, and gradient flow to $\omega_j, b_j$.
- **Integration Tests:** End-to-end 2-epoch SHD smoke run + benchmark verification.
- **Experimental Acceptance Criteria:** Zero numerical divergence across all 3 seeds and 5 budgets; completed ablations comparing BRF vs. vanilla RF and ALIF.
- **Expected Deliverables:** `BRFTokenizer`, RF vs. BRF stability report, 3-seed SHD benchmark.
- **Potential Failure Modes:** Eigenvalue instability if $b_{\text{eff}} \ge 0$ (enforce $b_0 > b_{\min} > 0$ via softplus); slow Python loop latency on GPU (mitigate via precomputed rotation tensors and chunked torch ops / `torch.compile` check if Windows-safe).

### WP6 — Graded-Spike Extension & QAT Preparation

- **Research Objective:** Assess whether transmitting quantized multi-bit graded payloads (`8/16-bit`) per sparse token improves accuracy–bandwidth–compute trade-offs and resolves Phase 1 `INT4`/`INT8` quantization sensitivity (**H5**).
- **Technical Objective:** Implement `GradedSpikeEmitter` / QAT fake-quantization wrappers (`graded.py`), extend `synops.py` & `quantization.py` for graded sparse MAC accounting and activation/state quantization, and evaluate 8/16-bit QAT.
- **Dependencies:** WP3 and/or WP4 (only after binary tokenizers stabilize).
- **Relevant Existing Files:** [tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py), [quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py), [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py).
- **Proposed New Files:** `src/neuromorphic_learning/tokenization/graded.py`, `configs/phase-2/tokenizer/graded_spike.yaml`, `configs/phase-2/experiments/shd_graded_ssm.yaml`, tests in `tests/test_phase2_tokenizers.py`.
- **Required Interfaces:** `GradedQuantizer(bits in {8, 16})`, `TokenizationOutput(is_graded=True, metadata={"payload_bits": 8|16})`.
- **Implementation Tasks:**
  1. Implement STE symmetric/asymmetric `8-bit` and `16-bit` graded-payload quantizers on top of the leading WP3/WP4/WP5 tokenizer.
  2. Update `synops.py` to distinguish binary AC front-end downstream transfers from graded sparse-MAC transfers.
  3. Extend `quantization.py` to evaluate quantized weights + 1D parameters + graded payloads + simulated fixed-point states (`int16_simulated`, `int8_simulated`, `int4_simulated`).
  4. Compare `Binary` vs. `INT8 Graded` vs. `INT16 Graded` tokens at matched token counts (testing bits/sample vs. accuracy).
- **Unit Tests:** Quantization bit-width level count (`<= 2^bits`), zero-preservation (`0 -> 0` so sparsity is unchanged), STE gradient flow, and `is_graded=True` `synops.py` MAC accounting.
- **Integration Tests:** 3-seed QAT comparison on best Phase 2 tokenizer + `SpikingSSMBaseline`.
- **Experimental Acceptance Criteria:** Complete `Binary vs. 8-bit Graded vs. 16-bit Graded` table and `FP32 -> INT16 -> INT8 -> INT4` retention report; explicit Loihi 2 / SpiNNaker2 SRAM & payload assessment.
- **Expected Deliverables:** Graded-spike extension module, QAT sensitivity results.
- **Potential Failure Modes:** Confusing graded MACs with binary ACs in energy proxy; bit-width mismatch when `SDNNeuron` TorchScript `mem_pred_d8k8_125.pkl` remains FP32 (must explicitly document which layers are quantized vs. FP32 TorchScript).

### WP7 — Unified Phase 2 Benchmarking & Cross-Tokenizer Synthesis

- **Research Objective:** Answer the central Phase 2 question by synthesizing all five directions along the `Embedding Quality vs. Token Rate vs. Computational Cost` frontier against preserved Phase 1 controls.
- **Technical Objective:** Build `scripts/compare_tokenizers.py`, aggregate 3-seed × 5-budget metrics across `ToFrame(100)`, `Sigma-Delta`, `ALIF`, `BRF`, and `Graded-Spike`, generate Pareto visualizations, and document findings.
- **Dependencies:** WP3, WP4, WP5, WP6 (and WP0–WP2).
- **Relevant Existing Files:** [compare_baselines.py](file:///d:/neuromorphic-representation-learning/scripts/compare_baselines.py), [plot_phase1_results.py](file:///d:/neuromorphic-representation-learning/scripts/plot_phase1_results.py), [benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py).
- **Proposed New Files:** `scripts/compare_tokenizers.py`, `tests/test_phase2_integration.py`, `results/phase-2/` exports, `docs/phase-2/phase-2-completion-report.md` (at phase completion).
- **Required Interfaces:** `summarize_token_budget_curve()`, Pareto CSV/Markdown/PNG generators.
- **Implementation Tasks:**
  1. Audit all MLflow runs (`experiments/phase-2/`) for protocol compliance (`seeds=[42,43,44]`, fixed `SpikingSSMBaseline`, `eval_embeddings=true`).
  2. Aggregate validation & test metrics separately (`mean ± std`), including linear probe, SVD rank, Fisher ratio, Silhouette, raw-event jitter/shuffle drops, split SynOps, analytical energy, latency, memory, and quantization.
  3. Generate Pareto frontier plots (`Test Acc / Linear Probe Acc / Fisher Ratio` vs. `Mean Tokens/Sample` and `Estimated Energy uJ`) overlaid with Phase 1 `ToFrame(100)` controls (`SpikingSSMBaseline`, `S5Baseline`, `RateCodedSNN`, `TransformerBaseline`, `GRUBaseline`).
- **Unit & Integration Tests:** `tests/test_phase2_integration.py` verifying end-to-end aggregation over synthetic multi-seed Phase 2 benchmark JSONs and strict non-regression of Phase 1 `results/phase-1/` artifacts.
- **Experimental Acceptance Criteria:** Complete multi-seed comparison matrix with preserved negative results and falsification checks for **H1** and **H2**.
- **Expected Deliverables:** Reproducible Phase 2 benchmark archive, comparison tables, Pareto figures, and Phase 3 handoff recommendations.
- **Potential Failure Modes:** Missing seed/budget combinations distorting `mean ± std`; unfair comparisons if any run altered `SpikingSSMBaseline` hyperparameters.

---

## 21. Testing and Quality Assurance Strategy

1. **Test Runner Policy:** Because `pytest 9.2.0` crashes on `Python 3.10.0` (`NodeId._str_cache` bug), all Phase 2 tests **must** be written using standard-library `unittest.TestCase` and executed via:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
   ```
2. **Static Verification:** Run `.\.venv\Scripts\python.exe -m ruff check src tests scripts` after every WP. Note `mypy 2.4.1` (`mypyc` DLL) may remain restricted under host Windows Application Control; preserve full Python 3.10 type annotations regardless.
3. **Regression Protection:**
   - All `23` existing Phase 0/1 tests (including `test_markdown_local_file_links_resolve` in [test_phase0_qa.py](file:///d:/neuromorphic-representation-learning/tests/test_phase0_qa.py) and `test_baseline_hierarchy_configs_and_embeddings` in [test_phase1_phase2_readiness.py](file:///d:/neuromorphic-representation-learning/tests/test_phase1_phase2_readiness.py)) must remain `100%` passing after every WP.
   - Verify `SHDDataset` default (`ToFrame(100)`) produces identical batch shapes `(B, 100, 700)` and checksums.
4. **Test Pyramid per WP:**
   - *Data tests (`test_phase2_raw_shd_pipeline.py`):* Ordering, dtypes, boundary conservation, split parity, pickling.
   - *Contract tests (`test_phase2_tokenization_contract.py`):* `TokenizationOutput` invariants, padding-masked SynOps/Sparsity, linear-probe leakage check.
   - *Algorithm unit tests (`test_phase2_tokenizers.py`):* Exact dynamics, numerical stability, gradient flow, zero-event edge cases, quantization bounds.
   - *End-to-end smoke tests (`test_phase2_integration.py`):* Synthetic raw-event train -> checkpoint -> reload -> benchmark -> MLflow round-trip.

---

## 22. Experiment Tracking and Reproducibility

1. **Local MLflow Tracking:** Use existing [MLflowTracker](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tracking/mlflow_logger.py) (`MLFLOW_ALLOW_FILE_STORE=true`, `file:///D:/neuromorphic-representation-learning/mlruns`). Do not introduce Weights & Biases or external cloud trackers.
2. **Standardized Naming:** Enforce `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}_s{seed}_{timestamp}` (e.g., `phase-2_stream-1-tokenization_shd_sigma_delta-spiking_ssm_s42_20261205-120000`).
3. **Logged Artifacts & Params per Run:**
   - `config.resolved.yaml` (self-contained, no dangling `base_config` paths).
   - `requirements-lock.txt` (`pip freeze`).
   - `training_summary.json` and `benchmark_report.json`.
   - `checkpoints/best_model.pt` (selected strictly by `best_val_accuracy`) and `checkpoints/last_model.pt`.
   - Dataset representation mode, tokenizer hyperparameters/threshold, target vs. achieved mean token count, git SHA & dirty flag, hardware metadata (`RTX 3050 Ti`), and package versions.
4. **Local Compute Budget (RTX 3050 Ti, 4 GiB VRAM, `D:\` Storage):**
   - Phase 1 12-epoch `SpikingSSMBaseline` on SHD took `~53.4 s` and `222.94 MiB` peak train VRAM.
   - With `batch_size=32` and `T_fine <= 1,000`, Phase 2 runs stay comfortably within `4 GiB` VRAM; each 5-budget × 3-seed sweep (`15` runs) is feasible sequentially via CLI `.py` scripts (`~15–45 min` per tokenizer family depending on unroll cost). Larger datasets (`SSC`, `DVS128 Gesture`) remain deferred to Phase 3 / institutional GPUs if VRAM or runtime exceeds local budgets.

---

## 23. Milestones and Decision Gates

Engineering completion is strictly separated from scientific validation:

| Milestone | Target WP | Engineering Acceptance | Scientific Decision Gate (Evidence-Based) |
|---|---|---|---|
| **M1: Raw-Event Pipeline Validated** | WP0–WP1 | CSR raw cache + `sparse_event_collate` pass all unit/split parity tests; `ToFrame(100)` untouched | Confirmed lossless `(t_us, x, p)` delivery across all `7,340 / 816 / 2,264` SHD samples |
| **M2: Tokenization Contract & Control Baseline** | WP2 | `BaseEventTokenizer` + `FixedFrameControlTokenizer` reproduce Phase 1 `SpikingSSMBaseline` (`~80.68%`) inside Phase 2 harness | Establishes verified `ToFrame(100)` control point on the Phase 2 Pareto plane |
| **M3: Sigma-Delta Prototype Ready** | WP3 | `SigmaDeltaTokenizer` passes event-by-event parity & monotonicity tests; calibration hits `[16..128]` within `±5%` on val | **Gate G1:** Does Sigma-Delta reduce front-end MACs/energy at equal/fewer tokens? Even if accuracy drops at `K=16`, document exact Pareto trade-off |
| **M4: First Matched-Budget Comparison** | WP3 | Completed 3-seed × 5-budget sweep (`15` runs) logged in MLflow with embedding & temporal-sensitivity reports | **Gate G2 (H2 Check):** Verify whether innovation triggers beat uniform subsampling / `ToFrame` at matched token counts |
| **M5: ALIF Encoder Evaluated** | WP4 | `ALIFTokenizer` trains stably without dead-neuron collapse; LIF ($\beta_a=0$) ablation completed | **Gate G3 (H1/H2 Check):** Does learnable adaptation improve Fisher ratio, linear-probe accuracy, and jitter robustness over Sigma-Delta and `ToFrame(100)`? |
| **M6: BRF Encoder Evaluated** | WP5 | `BRFTokenizer` passes bounded-norm stability tests; vanilla RF ablation completed | **Gate G4:** Does oscillatory resonance yield higher temporal/spectral separability on cochlear SHD than ALIF at matched SynOps and state footprint? |
| **M7: Graded-Spike Extension Assessed** | WP6 | `is_graded=True` emitter, graded MAC accounting, and 8/16-bit QAT completed | **Gate G5 (H5 Check):** Quantify `INT16` / `INT8` retention ($\ge 95\%$ target) and whether graded payloads outperform binary tokens at equal bit-bandwidth |
| **M8: Unified Phase 2 Benchmark Complete** | WP7 | `compare_tokenizers.py` aggregates all multi-seed runs, Pareto figures, and full `27`-section report consistency | **Gate G6 (Phase 2 -> Phase 3):** Select top 1–2 front-end tokenizers for Stream 2 (`variable-Δt` SSMs, `SSC`, `DVS128`) and Stream 3 (`py-spinnaker2` / `Lava` probes) |

---

## 24. Risk Assessment and Mitigation

| Risk | Likelihood / Impact | Technical Mitigation |
|---|---|---|
| **1. Information loss from fixed-window preprocessing** | High / High | Keep `ToFrame(100)` strictly as control; enforce `representation_mode="raw_events"` validation against `read_raw_events` |
| **2. Data leakage through test-set tuning** | Medium / Critical | Calibrate Sigma-Delta $\theta$, ALIF $\lambda_{\text{tok}}$, and linear-probe `C` exclusively on `train`/`val` (`816`); evaluate `test` (`2,264`) only once per finalized checkpoint |
| **3. Unequal token budgets distorting comparisons** | High / High | Sweep `[16, 32, 64, 100, 128]`; log actual `mean ± std` & percentiles via `TokenStatsAccumulator`; compare on continuous Pareto curves (`summarize_token_budget_curve`) |
| **4. Unfair comparisons from changing downstream models** | Medium / Critical | Lock `SpikingSSMBaseline` (`d_model=128, d_state=64, num_layers=2, neuron_type="sdn", pooling="mean"`) across WP2–WP7; log parameter counts and `encoder` accounting explicitly |
| **5. Excessive front-end computational cost** | Medium / High | Enforce sparse event-indexed accumulation (`0` dense input MACs for binary events); track `frontend` vs. `backbone` ops independently in `synops.py` |
| **6. Tokenizer instability (dead neurons / burst collapse)** | High / High | Use smooth refractory damping in BRF, softplus clamps on $\tau_m, \tau_a, b_0$, firing-rate floor regularization, and `grad_clip_norm=1.0` |
| **7. Poor embedding separability despite high/low accuracy** | Medium / Medium | Evaluate frozen linear probe (`train -> val/test`), Fisher ratio, SVD rank, and Silhouette independently of end-to-end logits; preserve negative findings |
| **8. Timing jitter sensitivity** | Medium / Medium | Run controlled raw-event jitter ($\sigma_t \in [0.5, 10]\text{ ms}$) and intra-$10\text{ ms}$ shuffle tests to verify true vs. brittle temporal reliance |
| **9. Quantization-related accuracy degradation** | High / High | Exclude `INT4` as primary deployment target based on Phase 1 `-18.33%` / `-80.35%` collapse; prioritize `INT16`/`INT8` QAT (WP6) |
| **10. GPU memory constraints (`4 GiB` RTX 3050 Ti)** | Medium / High | Use CSR raw-event batches, `T_fine <= 1000` (or chunked gradient checkpointing), `batch_size=32`, and monitor peak CUDA allocation |
| **11. Hardware access delays (Loihi 2 / SpiNNaker2)** | High / Medium | Decouple all Phase 2 GPU experiments from physical silicon; pursue `Brian2` / `py-spinnaker2` Docker prep asynchronously after PI sign-off |
| **12. Simulated vs. measured energy confusion** | Medium / Critical | Enforce `is_estimated=True, is_measured=False` on all Horowitz 45nm proxy fields and `status="unavailable"` on silicon metrics |
| **13. Incomplete experiment reproducibility** | Low / Critical | Enforce `set_seed`, `config.resolved.yaml`, `requirements-lock.txt`, git SHA, `MLflowTracker`, and `unittest` regression gates |

---

## 25. Expected Research Contributions

Grounded strictly in the research questions without pre-claiming positive experimental outcomes:

1. **First Controlled SHD Microsecond-to-Token Benchmark:** A reproducible open pipeline separating raw microsecond event loading from `ToFrame(100)` and comparing innovation-triggered (`Sigma-Delta`), adaptive-spiking (`ALIF`), oscillatory (`BRF`), and graded-payload front-ends under an identical `SpikingSSMBaseline` backbone.
2. **Disentangled Compute & Representation Pareto Methodology:** Empirical quantification of front-end vs. backbone ACs/MACs, embedding geometry (SVD rank, Fisher ratio, linear probe), and raw-event microsecond temporal sensitivity across matched token budgets.
3. **Hardware-Co-Designed Token Specifications:** Empirical characterization of `INT8`/`INT16` quantization and SRAM/packet-rate trade-offs bridging Stream 1 front-ends to SpiNNaker2 and Intel Loihi 2.

---

## 26. Phase 2 Completion Criteria

Phase 2 will be considered complete only when all of the following are verified:

1. **Infrastructure & Tests:** WP0–WP7 code and configs merged; all Phase 0/1 regression tests (`23/23`) plus new Phase 2 `unittest` suites pass with `ruff` reporting `0` errors.
2. **Protocol Fidelity:** `ToFrame(100)` control and all five Phase 1 reference baselines remain intact and unmodified; no test-set leakage in calibration or linear-probe training.
3. **Experimental Coverage:** Complete 3-seed (`[42, 43, 44]`) matched-budget (`[16, 32, 64, 100, 128]`) runs executed and logged to local MLflow for `Sigma-Delta`, `ALIF`, `BRF`, and the `Graded-Spike` extension.
4. **Scientific Integrity:** Both positive and negative results (e.g., regimes where a tokenizer fails to beat `ToFrame(100)` or degrades under jitter/quantization) are fully documented in `results/phase-2/` and `docs/phase-2/phase-2-completion-report.md` with strict `estimated` vs. `measured` energy labeling.

---

## 27. Open Scientific and Technical Decisions

The following design decisions require explicit resolution during WP0–WP2 before WP3–WP6 execution:

| ID | Discrepancy / Decision Point | Options & Trade-Offs | Recommended Resolution |
|---|---|---|---|
| **D1** | **Fixed-step vs. pure event-by-event GPU simulation for WP3–WP5** | Pure sequential event loops over `~8,000` SHD events/sample are `10–50×` slower on GPU than vectorized fine micro-bins (`500 us` / `1000 us`), whereas fine micro-bins introduce a sub-ms time grid. | Implement **both** for WP3 (`Sigma-Delta`): verify numerical equivalence of `dt_sim = 500 us` against exact event-by-event processing on a validation subset, and use `dt_sim = 500–1000 us` (with exact average event timestamps per emitted token) for fast GPU training in WP4/WP5. |
| **D2** | **Tokenizer output width `D_tok` (`700` vs. `128`) & `SpikingSSMBaseline.encoder`** | `D_tok = 700` preserves exact `Linear(700, 128)` backbone parity with Phase 1; `D_tok = 128` lets learnable ALIF/BRF populations compress spatial channels directly in the front-end. | Allow `D_tok` per tokenizer (`700` for channel-space Sigma-Delta; `128` for projected Sigma-Delta, ALIF, BRF), keep `SpikingSSMBaseline` unchanged, and test `Linear(128, 128)` vs. `Identity` adapter as an explicit parameter-matched control in WP2/WP4. |
| **D3** | **Handling irregular `token_timestamps_us` inside LTI `SS4DBlock`** | `SS4DBlock` (`S4DKernel` + `rfft`) assumes uniform step indexing, ignoring irregular $\Delta t_k$ between emitted tokens. | Keep `SpikingSSMBaseline` fixed in Phase 2 primary comparisons (Protocol Section 6.4); evaluate appending normalized $\log(\Delta t_k)$ channel features vs. raw sequence order as a controlled tokenizer ablation, and defer variable-$\Delta t$ S5/SpikingSSM backbone changes to Stream 2 (Phase 3). |
| **D4** | **Linear-probe split bug in `benchmark_runner.py`** | Currently fits on `val` (`816`) and tests on `test` (`2,264`). | Fix in **WP0** to fit on `train` (`7,340`), tune `C` (if needed) on `val` (`816`), and report `val` and `test` probe scores separately. |
| **D5** | **Run-ID & experiment path alignment** | `trainer.py` hardcodes `experiments/phase-1/` and `benchmark_runner.py` formats `bench_{dataset}_{arch}_s{seed}`. | Fix in **WP0** to route via `project.phase` (`experiments/phase-2/`) and `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}_s{seed}_{timestamp}`. |
| **D6** | **Seed set in `docs/reproducibility.md` vs. `benchmark_protocol.yaml`** | `docs/reproducibility.md` uses `{42, 123, 456}` as an illustrative example; `benchmark_protocol.yaml` mandates `[42, 43, 44]`. | Follow `[42, 43, 44]` per [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml) and Phase 1 multi-seed baselines. |
