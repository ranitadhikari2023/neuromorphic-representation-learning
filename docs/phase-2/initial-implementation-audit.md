# Phase 2 Initial Implementation Audit

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 2 — Spatio-Temporal Feature Extraction and Tokenization  
**Audit Date:** 2026-12-02  
**Workspace:** `D:\neuromorphic-representation-learning`  
**Git Baseline:** `main` at commit `7d97c9c` (`Update Phase 1 baselines and Phase 2 benchmark protocol`), with untracked planning snapshot `docs/phase-2/phase-2-implementation-plan.md`.

---

## 1. Existing Implementation Status

Baseline verification executed at audit start:
- **Unit & Integration Test Suite (`unittest discover`):** `23/23` tests passing (`7.657s`).
- **Static Linter (`ruff check src tests scripts`):** `All checks passed!`.
- **Environment (`scripts/check_environment.py`):** `Python 3.10.0`, `torch 2.6.0+cu124`, `CUDA 12.4`, `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4096 MiB` VRAM), `snntorch 1.0.0`, `tonic 1.7.0`, `neurobench 2.4.0`, `mlflow 3.18.0`.

Verified existing infrastructure:
1. **Data & Datasets ([base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/base.py), [shd.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/shd.py), [registry.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/registry.py)):**
   - `SHDDataset.read_raw_events(index)` returns native `(t, x, p)` structured arrays (`int64` microseconds, `0..699` channels, `p=1`).
   - Default `SHDDataset.__getitem__` returns cached or live `ToFrame(100)` binary frames (`7,340` train / `816` val / `2,264` test via `seed=42`).
   - `data/raw/SHD/shd_train.h5` and `shd_test.h5` are present and verified in [shd_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/shd_manifest.json).
2. **Downstream Models ([spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py), [base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/base.py)):**
   - All five Phase 1 reference models (`SpikingSSMBaseline`, `S5Baseline`, `RateCodedSNN`, `TransformerBaseline`, `GRUBaseline`) and their Phase 1 SHD multi-seed results ([aggregated_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-1/shd_multi_seed/aggregated_comparison.csv)) are intact.
   - `SpikingSSMBaseline` supports `forward_with_stats`, `extract_embeddings`, variable sequence lengths via `pool_sequence(..., lengths=...)`, and `piecewise_quadratic_surrogate`.
3. **Evaluation & Tracking ([tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py), [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py), [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py), [energy.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/energy.py), [latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py), [quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py), [benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py), [trainer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/trainer.py), [mlflow_logger.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tracking/mlflow_logger.py)):**
   - `TokenizationOutput` and `TokenStatsAccumulator` exist and are unit-tested.
   - `EnergyCostModel` enforces Horowitz 45nm proxy (`0.9 pJ/AC`, `4.6 pJ/MAC`, `is_estimated=True`, `is_measured=False`) and `get_measured_neuromorphic_energy_status()` returns `status="unavailable"`.
   - `MLflowTracker` logs to `file:///D:/neuromorphic-representation-learning/mlruns`.
4. **Protocol ([benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml)):**
   - Authoritative Phase 2 configuration exists and defines `seeds: [42, 43, 44]`, `matched_target_tokens_per_sample: [16, 32, 64, 100, 128]`, and fixed `SpikingSSMBaseline` (`d_model=128, d_state=64, num_layers=2, neuron_type="sdn", pooling="mean"`).

---

## 2. Missing Functionality & Audit Discrepancies

### WP0 Audit Findings (Existing Bugs / Discrepancies)
1. **Linear-probe split bug ([benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py#L248-L256)):** Currently passes `z_val, y_val_arr` (`816` validation samples) as `train_embeddings`/`train_labels` to `evaluate_embedding_quality(embeddings=z_test, ...)`. Needs to fit `StandardScaler` + `LogisticRegression` on the `7,340` training embeddings, optionally tune `C` on validation embeddings only, and report validation and test probe metrics separately.
2. **Hardcoded Phase 1 output directory ([trainer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/trainer.py#L116)):** Hardcodes `exp_root / "phase-1" / run_id` instead of routing via `proj_cfg.get("phase", "phase-1")`.
3. **Run naming convention ([reproducibility.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/utils/reproducibility.py#L56-L66), [benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py#L317)):** `generate_run_id` lacks an optional `tokenizer` parameter to emit `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}_s{seed}_{timestamp}`; benchmark MLflow runs use `bench_{dataset}_{arch}_s{seed}`.
4. **Computational accounting & padding ([benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py#L183-L195), [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py#L188-L237), [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py), [latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py)):**
   - `seq_len` is taken as padded `x.shape[1]` (`K_max`) instead of mean valid `lengths`.
   - `SpikingSSMBaseline.encoder` is always counted as dense MACs, not distinguishing binary `{0, 1}` sparse spike inputs (ACs) from graded/continuous inputs (MACs).
   - `SpikeStatsAccumulator` receives unmasked `ssm_layer_k` spikes if padded positions beyond `lengths` are non-zero.
   - `latency.py` computes `tokens_per_sec` from `x_batch.shape[1]` rather than emitted `token_lengths`.

### WP1–WP7 Missing Modules & Configs
- **WP1:** `RawEventBatch` and `sparse_event_collate` in `data/base.py`; `representation_mode="raw_events"`, worker-safe lazy HDF5 / `__getstate__`, and CSR cache in `shd.py`; `registry.py` routing; `scripts/prepare_raw_events.py`; `configs/phase-2/dataset/shd_raw.yaml`; `data/processed/shd_raw_events_csr/`; `data/manifests/shd_raw_manifest.json`.
- **WP2:** `src/neuromorphic_learning/tokenization/` (`__init__.py`, `base.py`, `registry.py`); `BaseEventTokenizer`, `FixedFrameControlTokenizer`; `src/neuromorphic_learning/models/tokenized_pipeline.py` (`TokenizedSequenceClassifier`); tokenizer-level embedding evaluation and raw-event temporal sensitivity in `embeddings.py`; `RawEventBatch` support across `trainer.py`, `benchmark_runner.py`, `latency.py`, `quantization.py`, `mlflow_logger.py`; `configs/phase-2/tokenizer/fixed_frame_control.yaml`; `scripts/train_tokenizer.py`, `scripts/evaluate_tokenizer.py`.
- **WP3:** `sigma_delta.py` (`SigmaDeltaTokenizer`), validation-only threshold calibrator, `configs/phase-2/tokenizer/sigma_delta.yaml`, `configs/phase-2/experiments/shd_sigma_delta_ssm.yaml`.
- **WP4:** `alif.py` (`ALIFTokenizer`), `LIF` (`beta_a=0`) ablation support, `configs/phase-2/tokenizer/alif.yaml`, `configs/phase-2/experiments/shd_alif_ssm.yaml`.
- **WP5:** `brf.py` (`BRFTokenizer`), vanilla RF / frozen-`omega` / hard-reset ablations, `configs/phase-2/tokenizer/brf.yaml`, `configs/phase-2/experiments/shd_brf_ssm.yaml`.
- **WP6:** `graded.py` (`GradedQuantizer`, graded wrapper/emitter), QAT support in `quantization.py` and `synops.py`, `configs/phase-2/tokenizer/graded_spike.yaml`, `configs/phase-2/experiments/shd_graded_ssm.yaml`.
- **WP7:** `scripts/compare_tokenizers.py`, `results/phase-2/` tables and Pareto figures, `docs/phase-2/phase-2-completion-report.md`.

---

## 3. Phase 1 Compatibility Risks

1. **SHD Default Loader Behavior:** Changing `SHDDataset` default arguments or return signature `(tensor, label)` when `representation_mode` is omitted would break Phase 1 scripts and `test_phase1_data_and_config.py`. **Mitigation:** Default `representation_mode="fixed_frame_toframe"` preserving exact Phase 1 behavior.
2. **Historical Checkpoint & Config Compatibility:** Existing `test_phase1_phase2_readiness.py` reloads `experiments/phase-1/shd_multi_seed/spiking_ssm/seed_42/checkpoints/best_model.pt` (`192,710` params) and asserts exact `synops.py` values (`12,264,960.0` dense MACs, `8,960,000.0` frontend MACs). **Mitigation:** Keep `SpikingSSMBaseline` state dict keys unchanged and default `input_is_binary=False` in `estimate_theoretical_synops`.
3. **Run-ID Positional Signature:** Callers of `generate_run_id(phase, stream, dataset, backbone, seed)` expect existing signature compatibility. **Mitigation:** Add `tokenizer: str | None = None` as an optional keyword parameter.
4. **Markdown Local File Link QA Test:** `test_phase0_qa.py::test_markdown_local_file_links_resolve` checks every `file:///d:/neuromorphic-representation-learning/...` link across all `.md` files. **Mitigation:** Only link existing files in Markdown documents.
5. **Test Runner & Linter:** `pytest 9.2.0` fails at startup under `Python 3.10.0`; `unittest` and `ruff` are the verified gates.

---

## 4. Required Modifications & Work-Package Dependency Status

| Work Package | Priority | Status | Dependencies | Next Action |
|---|---|---|---|---|
| **Stage 1: Initial Inspection** | Prerequisite | **Completed** | None | Proceeded to WP0 |
| **WP0: Repo & Protocol Audit** | Critical | **Completed** | Stage 1 | Verified (`27/27` tests, `ruff` 0 errors); proceed to WP1 |
| **WP1: Native SHD Raw-Event Pipeline** | Highest | **Completed** | WP0 | Verified (`29/29` tests, `ruff` 0 errors, CSR cache + `shd_raw_manifest.json` generated); proceed to WP2 |
| **WP2: Common Tokenization Interface** | Critical | **Completed** | WP0, WP1 | Verified (`32/32` tests, `ruff` 0 errors; 3-seed control `79.87% ± 1.22%`, `8.96M` frontend MACs); proceed to WP3 |
| **WP3: Sigma-Delta Tokenizer** | Highest Exp. | **Completed** | WP1, WP2 | Verified `SigmaDeltaTokenizer`, parity, val-only calibration, and all `15/15` (3-seed × 5-budget) SHD runs |
| **WP4: ALIF Learnable Encoder** | High | **Completed** *(Core & Ablations)* | WP1, WP2 | Verified `ALIFTokenizer` (`83.80% ± 0.21%` at `K=64`; `5`-budget curve `58.61%–86.75%`; LIF `74.07%` & identity `82.29%` ablations); extra `16/32/100/128` seeds `43,44` optional |
| **WP5: BRF Encoder** | High | **Completed** *(Core & Ablations)* | WP1, WP2 | Verified `BRFTokenizer`, stability tests, 3-seed `K=64` (`70.51% ± 2.32%`), `K=32,100` & `RF`/`frozen-$\omega$` ablations; extra `K=16,128` & `K=32,100` seeds `43,44` optional |
| **WP6: Graded-Spike & QAT** | Secondary | **Completed** *(Core)* | WP3, WP4 | Verified `GradedQuantizer` (`8/16`-bit), graded MAC accounting, `graded_sigma_delta_{8,16}bit` (3 seeds `K=64`: `84.45%`, `84.54%`) & `graded_alif_{8,16}bit` (`seed=42`: `85.51%`, `86.00%`) |
| **WP7: Unified Benchmarking** | Final | **Completed** | WP3–WP6 | Verified `scripts/compare_tokenizers.py` (`42` runs, `22` operating points), `results/phase-2/` tables & `6` Pareto figures, and [phase-2-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-completion-report.md) |
