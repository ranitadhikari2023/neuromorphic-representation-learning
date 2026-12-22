# Phase 2 Completion Report — Spatio-Temporal Feature Extraction and Tokenization

**Project:** Neuromorphic Representation Learning  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Phase:** Phase 2 — Primary Research Stream 1 (Spatio-Temporal Embeddings and Tokenization)  
**Supporting Streams:** Stream 2 (Temporal Sequence Modelling Interface) & Stream 3 (Neuromorphic Hardware Co-Design)  
**Repository Workspace:** `D:\neuromorphic-representation-learning`  
**Report Date:** 2026-12-02  

---

## 1. Executive Summary

Phase 2 investigates the central neuromorphic representation-learning question:

> **Can learned, event-driven spatio-temporal tokenizers generate more informative representations using fewer tokens and lower computational cost than fixed-window dense binning (`ToFrame(100)`)?**

Across `42` completed GPU runs (`22` tokenizer/budget/ablation operating points) evaluated under a locked downstream `SpikingSSMBaseline` (`d_model=128`, `d_state=64`, `num_layers=2`, `neuron_type="sdn"`, `pooling="mean"`) on Spiking Heidelberg Digits (SHD; `7,340` train / `816` val / `2,264` speaker-held-out test):

- **Yes — Event-driven asynchronous tokenization dominates `ToFrame(100)` across the accuracy, token-rate, and compute Pareto frontier**, while preserving `100%` backward compatibility with Phase 0 and Phase 1 milestones:
  - **Best overall accuracy & energy efficiency (`SigmaDeltaTokenizer`, `K=100`, 3 seeds):** Achieved **`86.70% ± 0.98%`** test accuracy (`mean_tokens = 104.55`, **`0` front-end MACs**, `18.32 uJ` estimated total energy), outperforming Phase 1 `ToFrame(100)` `SpikingSSMBaseline` (`80.68% ± 2.08%`, `57.81 uJ`) by **`+6.02%` at `3.15x` lower energy**, Phase 2 `FixedFrameControlTokenizer` (`79.87% ± 1.22%`, `57.77 uJ`) by **`+6.83%`**, and even surpassing the dense Phase 1 `TransformerBaseline` (`86.26% ± 1.54%`, `116.59 uJ`, `357,524` params) with `192,710` parameters.
  - **Ultra-low token-budget compression (`SigmaDeltaTokenizer`, `K=16`, 3 seeds):** Achieved **`82.39% ± 1.47%`** test accuracy using only **`16.67` tokens/sample** (`493.6x` event compression, `99.17%` token sparsity, **`3.29 uJ`** estimated energy — **`17.5x` lower energy** than Phase 1 `SpikingSSMBaseline`).
  - **Best embedding separability & token-level representation (`ALIFTokenizer`, `K=64` & `K=100`):** Reached **`83.80% ± 0.22%`** (`K=64`, 3 seeds, `12.50 uJ`) with the highest backbone Fisher discriminant ratio (**`5.37`** vs `4.68` control and `3.76` Sigma-Delta at `K=64`), highest frozen backbone probe (**`86.53% ± 1.22%`**), and highest frozen *tokenizer* probe (**`72.38%`** at `K=64`, **`76.77%`** at `K=128`), outperforming fixed-threshold `LIF` (`beta_a=0`, `74.07%`) by **`+9.73%`**.
  - **Graded 8-bit/16-bit payloads (`GradedSpikeTokenizer`):** Adding multi-bit spike payloads at `K=64` boosted `Sigma-Delta` test accuracy from `81.95% ± 1.80%` (binary) to **`84.45% ± 1.14%`** (`8-bit`, `15.74 uJ`) and **`84.54% ± 3.06%`** (`16-bit`, `15.72 uJ`), and boosted `ALIF` (`seed=42`) from `83.70%` to **`85.51%`** (`8-bit`) and **`86.00%`** (`16-bit`) at `14.08 uJ`. All primary tokenizers retained **`97.06%–100.17%`** of FP32 accuracy under simulated `INT8` and **`99.52%–100.05%`** under `INT16`.
  - **Preserved negative findings:** Under `12`-epoch SG-BPTT with `dt_us = 3000.0`, `ALIFTokenizer` underperformed at tight token budgets (`58.61%` at `K=16`, `71.78%` at `K=32`), and `BRFTokenizer` underperformed both `ALIF` and `Sigma-Delta` (**`70.51% ± 2.32%`** at `K=64`, `16.28 uJ`, `~24.6%` drop under `10 ms` jitter), while standard hard-reset `RF` (`78.75%`, `seed=42`) outperformed `BRF`'s balanced refractory reset (`68.77%`, `seed=42`).

---

## 2. Phase 2 Objectives, Scope, and Protocol Compliance

Per [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml), [benchmark-protocol.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/benchmark-protocol.md), and [phase-2-implementation-plan.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-implementation-plan.md), Phase 2 preserved strict experimental controls:

- **Phase 0 & Phase 1 Protection:** All five Phase 1 reference models (`SpikingSSMBaseline`, `S5Baseline`, `RateCodedSNN`, `TransformerBaseline`, `GRUBaseline`), `ToFrame(100)` default loader behavior, historical checkpoints, and [aggregated_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-1/shd_multi_seed/aggregated_comparison.csv) remain untouched.
- **Unmodified Authoritative Protocol:** [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml) was not altered.
- **Dataset & Leakage Isolation:** SHD (`700` cochlear channels, `20` classes, `7,340` train / `816` val via stratified `seed=42`, `2,264` speaker-held-out official test). Test data was never used for Sigma-Delta threshold calibration, regularization selection, linear-probe fitting, or checkpoint selection.
- **Locked Downstream Backbone:** `SpikingSSMBaseline` (`d_model=128`, `d_state=64`, `num_layers=2`, `neuron_type="sdn"`, `pooling="mean"`).

---

## 3. WP0 — Repository and Protocol Audit Summary

Audit findings documented in [initial-implementation-audit.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/initial-implementation-audit.md) were resolved before Phase 2 tokenizer development:

1. **Linear-Probe Split Correction ([benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py), [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py)):**
   - Replaced validation-fitted probe calls with strict `train` (`7,340`) fitting (`StandardScaler` + `LogisticRegression`), optional validation-only `C` regularization search (`c_grid`), and separate validation (`816`) and test (`2,264`) linear-probe accuracy reporting.
2. **Phase-Aware Experiment Routing ([trainer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/trainer.py)):**
   - Removed the hardcoded `"phase-1"` run root; now routes via `proj_cfg.get("phase", "phase-1")` so Phase 2 checkpoints, summaries, and resolved configs write to `experiments/phase-2/` without affecting Phase 1.
3. **Standardized Run Naming ([reproducibility.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/utils/reproducibility.py)):**
   - Extended `generate_run_id(..., tokenizer: str | None = None)` backward-compatibly to emit `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}_s{seed}_{timestamp}` (e.g., `phase-2_stream-1-tokenization_shd_sigma_delta-spiking_ssm_s42_20261201-215746`).
4. **Computational & Sparsity Accounting Audit ([sparsity.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/sparsity.py), [synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py), [latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py), [quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py), [mlflow_logger.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tracking/mlflow_logger.py)):**
   - Added `mask_spike_records()` and valid `lengths` masking in `SpikeStatsAccumulator` so zero-padded token positions cannot inflate SynOps or dilute sparsity.
   - Updated `estimate_theoretical_synops()` to accept mean valid sequence lengths, disentangle `frontend_ac_ops` / `frontend_mac_ops` from `backbone_ac_ops` / `backbone_mac_ops`, distinguish binary sparse inputs (`ACs`) from graded/dense inputs (`MACs`), and incorporate tokenizer recurrence (`aux_stats`).
   - Updated `latency.py` to benchmark tokenizer and backbone separately and compute `tokens_per_sec` from valid `token_lengths`.

---

## 4. WP1 — Native SHD Raw-Event Pipeline and CSR Cache Verification

Implemented lossless raw microsecond event access while preserving `SHDDataset(..., representation_mode="fixed_frame_toframe")` identically as default:

- **Packed Ragged Batching ([base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/base.py)):** Added `RawEventBatch` (`events`, `t_us`, `x`, `p`, `event_counts`, `durations_us`, `targets`, `offsets`) and `sparse_event_collate()` enforcing `int64`/`float64` timestamp precision, monotonic non-decreasing `t_us` per sample, valid channel bounds (`0 <= x < 700`), positive durations, and exact event-count / offset conservation.
- **Worker-Safe SHD Dataset & CSR Cache ([shd.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/shd.py), [registry.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/registry.py), [shd_raw.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/dataset/shd_raw.yaml), [prepare_raw_events.py](file:///d:/neuromorphic-representation-learning/scripts/prepare_raw_events.py)):**
  - Implemented PID-scoped lazy HDF5 opening plus `__getstate__`/`__setstate__` handle exclusion, verified under both `num_workers=0` and `num_workers=2` on Windows.
  - Built deterministic CSR `.pt` caches in `data/processed/shd_raw_events_csr/` (`shd_train_raw.pt` = `704,127,620` bytes; `shd_test_raw.pt` = `205,002,938` bytes) with lossless dtypes (`t_us: int64`, `x: uint16`, `p: uint8`, `offsets: int64`, `durations_us: float64`, `labels: int64`) and verified SHA-256/MD5 manifest in [shd_raw_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/shd_raw_manifest.json):
    - Train+Val HDF5 pool: `8,156` samples (`7,340` train / `816` val), `63,993,588` events (`t_us` in `[0, 1,369,140]`, `x` in `[0, 699]`).
    - Official Test split: `2,264` samples, `18,631,462` events.

---

## 5. Standardized Tokenization Architecture and Downstream Control

Implemented the unified tokenization interface and downstream wrapper:

- **Contracts ([base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/base.py), [registry.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/registry.py), [tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py)):** Every tokenizer inherits from `BaseEventTokenizer` and returns a standardized `TokenizationOutput` containing `(tokens [B, K_max, D_tok], token_timestamps_us [B, K_max], token_lengths [B], is_graded, aux_loss, aux_stats, metadata)`.
- **Unified Classifier ([tokenized_pipeline.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/tokenized_pipeline.py)):** `TokenizedSequenceClassifier` connects `BaseEventTokenizer` -> optional `linear` or `identity` adapter -> frozen architecture `SpikingSSMBaseline`, while computing valid-length masks (`lengths=out.token_lengths`) and preserving parameter parity when `D_tok=700` (`192,710` total params, identical to Phase 1 `SpikingSSMBaseline`).
- **WP2 Fixed-Frame Control Verification (`FixedFrameControlTokenizer`, [fixed_frame_control.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/fixed_frame_control.yaml), `3` seeds `[42, 43, 44]`, `12` epochs):**
  - `seed=42`: `81.01%`, `seed=43`: `80.04%`, `seed=44`: `78.58%` -> **`79.87% ± 1.22%`** test accuracy (`94.40% ± 0.83%` val accuracy), `100.0` tokens/sample, `8,960,000` front-end MACs, `57.77 ± 0.03 uJ`, closely matching Phase 1 `SpikingSSMBaseline` (`80.68% ± 2.08%`, `57.81 uJ`, `192,710` params).

---

## 6. Tokenizer Formulations and Algorithmic Designs

1. **`SigmaDeltaTokenizer` ([sigma_delta.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/sigma_delta.py), [sigma_delta.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/sigma_delta.yaml)):**
   - Accumulates incoming raw microsecond events across `700` cochlear channels (`dt = 500 us` vectorized path verified to match an exact event-by-event reference loop). When innovation norm $\lVert r \rVert_1 \ge \theta$, emits an asynchronous sparse token packet and applies `soft_reset`.
   - Validation-only calibration ([calibrate_sigma_delta.py](file:///d:/neuromorphic-representation-learning/scripts/calibrate_sigma_delta.py), `816` val samples) stored in [sigma_delta_calibrated.json](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/sigma_delta_calibrated.json) hit every matched budget `[16, 32, 64, 100, 128]` within `< 5%`: `K=16 -> theta=472.58 (val=15.92, 0.53% err)`, `K=32 -> 238.79 (31.52, 1.51%)`, `K=64 -> 114.10 (64.20, 0.32%)`, `K=100 -> 71.24 (99.72, 0.28%)`, `K=128 -> 51.76 (134.03, 4.71%)`.
2. **`ALIFTokenizer` ([alif.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/alif.py), [alif.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/alif.yaml)):**
   - Projects `(700 -> 128)` into heterogeneous Adaptive LIF populations with learnable membrane time constants $\tau_m \in [2, 20]\text{ ms}$, slow threshold adaptation $\tau_a \in [50, 500]\text{ ms}$, and adaptation strength $\beta_a$ (`1.8` init), simulated at `dt_us = 3000.0` (`max_steps = 350`). Emits a compacted population spike vector whenever active population spikes reach `min_active_spikes = 3`, trained end-to-end with piecewise-quadratic surrogate gradients and a differentiable token-budget regularization penalty (`lambda_tok`).
   - Key engineering fixes discovered during training audit: numerically overflow-safe `inv_softplus` (`y + log1p(-exp(-y))` avoiding `inf` for `y > 88`), `(1 - alpha_m)` input attenuation stability, and detaching `z_prev` on membrane reset (`z_det = z_prev.detach()`) to eliminate a `5000x` front-end BPTT gradient explosion.
3. **`BRFTokenizer` ([brf.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/brf.py), [brf.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/brf.yaml)):**
   - Damped complex harmonic oscillators (`128` units, initial eigenfrequencies linearly spaced in `[2.0, 100.0] Hz`, learnable damping `b0 >= 1.0`, smooth refractory state `q` with `q_decay=0.9`, `theta_0=1.8`, `min_active_spikes=4`).
4. **`GradedSpikeTokenizer` & `GradedQuantizer` ([graded.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/graded.py), [graded_spike.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/graded_spike.yaml)):**
   - Quantizes positive/signed continuous emission amplitudes via symmetric/asymmetric Straight-Through Estimator (`bits in {8, 16}`, exact `0 -> 0` preservation so spatial sparsity is preserved) and sets `is_graded=True`, upgrading sparse event downstream projections from `AC` (`0.9 pJ`) to sparse `MAC` (`4.6 pJ`). Applied to both `Sigma-Delta` (`binary_output=false`, `theta_64=114.1016`) and `ALIF` (`emit_overshoot=true`).

---

## 7. Experimental Matrix and Sweep Coverage Audit

All experiments were executed sequentially on the single local `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4 GiB` VRAM) via [run_phase2_sweeps.py](file:///d:/neuromorphic-representation-learning/scripts/run_phase2_sweeps.py) (`epochs=12`, `batch_size=32`, `AdamW lr=1e-3`, `grad_clip_norm=1.0`) and aggregated via [compare_tokenizers.py](file:///d:/neuromorphic-representation-learning/scripts/compare_tokenizers.py) into [per_run_results.csv](file:///d:/neuromorphic-representation-learning/results/phase-2/per_run_results.csv), [aggregated_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-2/aggregated_comparison.csv), and [experiment_status_audit.json](file:///d:/neuromorphic-representation-learning/results/phase-2/experiment_status_audit.json).

| Experiment Family (`variant_group`) | Tokenizer | Target Budgets Executed | Seeds per Budget | Total Runs | Sweep Coverage Status |
|---|---|---|---|---|---|
| `control_fixed_frame_ssm` | `fixed_frame_control` | `100` | `42, 43, 44` (`3`) | `3` | **Complete** (`100%` of control grid) |
| `sigma_delta_ssm` | `sigma_delta` | `16, 32, 64, 100, 128` | `42, 43, 44` (`3` each) | `15` | **Complete** (`15/15` full protocol grid) |
| `alif_ssm` (`budget=64`) | `alif` | `64` | `42, 43, 44` (`3`) | `3` | **Complete** 3-seed anchor |
| `alif_ssm` (budget curve) | `alif` | `16, 32, 100, 128` | `42` (`1` each) | `4` | `seed=42` complete; `seeds 43, 44` (`8` runs) deferred |
| `lif_ablation_ssm` / `alif_identity_adapter_ssm` | `lif` / `alif` | `64` | `42` (`1` each) | `2` | **Complete** (`seed=42` controlled ablations) |
| `brf_ssm` (`budget=64`) | `brf` | `64` | `42, 43, 44` (`3`) | `3` | **Complete** 3-seed anchor |
| `brf_ssm` (budget curve) | `brf` | `32, 100` | `42` (`1` each) | `2` | `seed=42` complete; `K=16,128` & `seeds 43,44` deferred |
| `rf_hard_reset_ablation_ssm` / `brf_frozen_omega_ablation_ssm` | `rf` / `brf` | `64` | `42` (`1` each) | `2` | **Complete** (`seed=42` controlled ablations) |
| `graded_sigma_delta_{8,16}bit_ssm` | `graded_spike` | `64` (`8`-bit & `16`-bit) | `42, 43, 44` (`3` each) | `6` | **Complete** (`6/6` full 3-seed comparison) |
| `graded_alif_{8,16}bit_ssm` | `graded_spike` | `64` (`8`-bit & `16`-bit) | `42` (`1` each) | `2` | `seed=42` complete; `seeds 43, 44` deferred |
| **Total Verified Phase 2 Runs** | — | **`22` operating points** | **`1`–`3` seeds** | **`42`** | All `42` runs `COMPLETED` & benchmarked |

*Compute note:* Each `ALIF` run required `~14–32 min` and each `BRF` run required `~20–83 min` (during laptop thermal throttling) on `RTX 3050 Ti`; multi-seed completion of the remaining secondary budget cells was documented transparently as deferred rather than fabricated or approximated.

> **Superseded (Phase 4.1 Wave 4):** Phase 4.1 `WP3.1` ([wp3_1_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/reports/wp3_1_completion_report.md)) subsequently completed seeds `43` and `44` for the 7 deferred cells (`alif_ssm` `K=16, 32, 100, 128`; `graded_alif_8bit_ssm` `K=64`; `brf_ssm` `K=32, 100`), bringing `17/22` operating points to 3-seed coverage. Five cells remain `seed=42` only: `graded_alif_16bit_ssm` (`K=64`), `alif_identity_adapter_ssm` (`K=64`), `brf_frozen_omega_ablation_ssm` (`K=64`), `lif_ablation_ssm` (`K=64`), and `rf_hard_reset_ablation_ssm` (`K=64`). See Section 19 below and [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md).

---

## 8. Accuracy and Task Performance Across Token Budgets

### 8.1 Phase 2 Master Comparison vs. Phase 1 Baselines (SHD Official Test Set, `N=2,264`)

| Variant / Reference Model | Tokenizer / Frontend | Target $K$ | Seeds ($n$) | Mean Tokens | Val Acc (%) | Test Acc (%) (`mean ± std`) | Test F1 Macro | Params |
|---|---|---|---|---|---|---|---|---|
| **Phase 1 References (`ToFrame(100)`)** | | | | | | | | |
| Phase 1 `TransformerBaseline` | `ToFrame(100)` | `100` | `3` | `100.00` | — | `86.26 ± 1.54` | `0.8546` | `357,524` |
| Phase 1 `S5Baseline` | `ToFrame(100)` | `100` | `3` | `100.00` | — | `84.14 ± 1.61` | `0.8376` | `225,300` |
| Phase 1 `SpikingSSMBaseline` | `ToFrame(100)` | `100` | `3` | `100.00` | — | `80.68 ± 2.08` | `0.8020` | `192,710` |
| Phase 1 `GRUBaseline` | `ToFrame(100)` | `100` | `3` | `100.00` | — | `78.09 ± 1.80` | `0.7778` | `420,628` |
| Phase 1 `RateCodedSNN` | `ToFrame(100)` | `100` | `3` | `100.00` | — | `73.48 ± 1.35` | `0.7225` | `108,820` |
| **Phase 2 Control (`SpikingSSMBaseline`)** | | | | | | | | |
| `control_fixed_frame_ssm` | `fixed_frame_control` | `100` | `3` | `100.00` | `94.40 ± 0.83` | `79.87 ± 1.22` | `0.7958` | `192,710` |
| **Phase 2 `SigmaDeltaTokenizer` (`binary`)** | | | | | | | | |
| `sigma_delta_ssm` (`K=16`) | `sigma_delta` | `16` | `3` | `16.67` | `91.38 ± 0.70` | `82.39 ± 1.47` | `0.8189` | `192,710` |
| `sigma_delta_ssm` (`K=32`) | `sigma_delta` | `32` | `3` | `33.05` | `94.08 ± 0.58` | `83.42 ± 2.45` | `0.8316` | `192,710` |
| `sigma_delta_ssm` (`K=64`) | `sigma_delta` | `64` | `3` | `67.29` | `94.24 ± 1.29` | `81.95 ± 1.80` | `0.8143` | `192,710` |
| `sigma_delta_ssm` (`K=100`) | `sigma_delta` | `100` | `3` | `104.55` | `95.02 ± 0.67` | **`86.70 ± 0.98`** | **`0.8637`** | `192,710` |
| `sigma_delta_ssm` (`K=128`) | `sigma_delta` | `128` | `3` | `140.75` | `94.32 ± 1.06` | `83.97 ± 1.04` | `0.8358` | `192,710` |
| **Phase 2 `ALIFTokenizer`** | | | | | | | | |
| `alif_ssm` (`K=16`) | `alif` | `16` | `1` | `17.20` | `70.96` | `58.61` | `0.5802` | `209,478` |
| `alif_ssm` (`K=32`) | `alif` | `32` | `1` | `34.41` | `85.54` | `71.78` | `0.7171` | `209,478` |
| `alif_ssm` (`K=64`) | `alif` | `64` | `3` | `66.36` | `91.83 ± 0.63` | `83.80 ± 0.22` | `0.8341` | `209,478` |
| `alif_ssm` (`K=100`) | `alif` | `100` | `1` | `104.69` | `92.40` | **`86.75`** | `0.8648` | `209,478` |
| `alif_ssm` (`K=128`) | `alif` | `128` | `1` | `123.84` | `91.18` | `85.29` | `0.8467` | `209,478` |
| **Phase 2 `BRFTokenizer`** | | | | | | | | |
| `brf_ssm` (`K=32`) | `brf` | `32` | `1` | `41.92` | `74.75` | `68.68` | `0.6795` | `209,350` |
| `brf_ssm` (`K=64`) | `brf` | `64` | `3` | `83.90` | `74.26 ± 2.06` | `70.51 ± 2.32` | `0.6983` | `209,350` |
| `brf_ssm` (`K=100`) | `brf` | `100` | `1` | `125.76` | `80.64` | `72.57` | `0.7218` | `209,350` |
| **Phase 2 `GradedSpikeTokenizer` (`K=64`)** | | | | | | | | |
| `graded_sigma_delta_8bit_ssm` | `graded_spike` (`SD 8b`) | `64` | `3` | `67.29` | **`95.22 ± 0.53`** | `84.45 ± 1.14` | `0.8399` | `192,710` |
| `graded_sigma_delta_16bit_ssm` | `graded_spike` (`SD 16b`) | `64` | `3` | `67.29` | `94.28 ± 1.13` | `84.54 ± 3.06` | `0.8415` | `192,710` |
| `graded_alif_8bit_ssm` | `graded_spike` (`ALIF 8b`) | `64` | `1` | `73.43` | `92.28` | `85.51` | `0.8484` | `209,478` |
| `graded_alif_16bit_ssm` | `graded_spike` (`ALIF 16b`) | `64` | `1` | `73.30` | `93.14` | `86.00` | `0.8554` | `209,478` |

*Key observations:*
1. **Validation-to-Test Generalization Gap:** All SHD models exhibit a `~8–14%` gap between `val_acc` (speaker-mixed stratified `10%` split) and `test_acc` (speaker-held-out test split). Notably, `ALIF` (`K=64`) shows a smaller generalization gap (`91.83%` val -> `83.80%` test, `-8.03%`) than `control_fixed_frame_ssm` (`94.40%` val -> `79.87%` test, `-14.53%`), indicating stronger speaker generalization at equal parameter count (`209k` vs `193k`).
2. **Low-Budget Asymmetry:** `SigmaDeltaTokenizer` shines at extreme compression (`82.39%` at `16.67` tokens), whereas `ALIFTokenizer` excels in the intermediate-to-matched regime (`K=64..100`: `83.80%` at `66.36` tokens, `86.75%` at `104.69` tokens) and struggles when strongly throttled to `<=32` tokens (`58.61%` at `K=16`).

---

## 9. Embedding Quality and Linear-Probe Representation Analysis

All frozen linear probes were trained strictly on the `7,340` training embeddings with validation-only `C` selection (`val_acc` / `test_acc` reported separately):

| Variant Group | Target $K$ | Backbone Probe Val (%) | Backbone Probe Test (%) | Backbone Fisher Ratio | Backbone SVD Rank | Backbone PCA95 Dim | Backbone Silhouette | Tokenizer Probe Test (%) | Tokenizer Fisher Ratio |
|---|---|---|---|---|---|---|---|---|---|
| `control_fixed_frame_ssm` | `100` | `94.98` | `80.08 ± 0.67` | `4.6844` | `4.819` | `6.00` | `0.2490` | `53.27` | `0.5752` |
| `sigma_delta_ssm` | `16` | `94.08` | `83.78 ± 0.32` | `3.3273` | `5.569` | `7.67` | `0.1904` | `45.66` | `0.2760` |
| `sigma_delta_ssm` | `32` | `95.42` | `84.69 ± 1.64` | `3.5229` | `5.490` | `7.00` | `0.1947` | `50.32` | `0.2606` |
| `sigma_delta_ssm` | `64` | `96.08` | `84.61 ± 1.46` | `3.7573` | `5.249` | `7.00` | `0.2052` | `50.81` | `0.2639` |
| `sigma_delta_ssm` | `100` | **`96.69`** | `86.28 ± 0.44` | `4.3401` | `5.108` | `6.00` | `0.2319` | `52.21` | `0.2602` |
| `sigma_delta_ssm` | `128` | `96.61` | `86.00 ± 0.47` | `4.8441` | `4.871` | `6.00` | `0.2406` | `51.47` | `0.2563` |
| `alif_ssm` | `16` | `73.28` | `61.48` | `2.7261` | `4.214` | `6.00` | `0.0027` | `51.46` | `0.5819` |
| `alif_ssm` | `32` | `87.99` | `75.18` | `3.3739` | `4.358` | `5.00` | `0.0947` | `60.82` | `0.9166` |
| `alif_ssm` | `64` | `94.24` | `86.53 ± 1.22` | **`5.3683`** | `4.683` | `5.33` | `0.2277` | `72.38` | `1.4331` |
| `alif_ssm` | `100` | `94.49` | `88.12` | `5.0881` | `4.786` | `5.00` | `0.2492` | `75.62` | **`2.0429`** |
| `alif_ssm` | `128` | `94.49` | **`88.78`** | **`5.4311`** | `4.635` | `5.00` | **`0.2695`** | **`76.77`** | `2.0401` |
| `brf_ssm` | `64` | `77.17` | `72.66 ± 1.07` | `3.7638` | `4.114` | `5.00` | `0.1398` | `65.34` | `0.6140` |
| `graded_sigma_delta_8bit_ssm` | `64` | `96.45` | `84.63 ± 0.87` | `3.8695` | `5.359` | `6.67` | `0.2058` | `48.13` | `0.2569` |
| `graded_sigma_delta_16bit_ssm` | `64` | `96.24` | `85.47 ± 1.04` | `3.9870` | `5.297` | `7.00` | `0.2137` | `48.45` | `0.2571` |
| `graded_alif_8bit_ssm` | `64` | `94.73` | `86.70` | `3.5948` | `4.790` | `6.00` | `0.1777` | `71.69` | `1.4808` |
| `graded_alif_16bit_ssm` | `64` | `94.36` | `87.63` | `3.6298` | `4.554` | `6.00` | `0.1763` | `72.04` | `1.4887` |

*Insight:* Pooled raw `Sigma-Delta` tokens (`700` binary cochlear channels) exhibit ~`46–52%` tokenizer-level linear separability before the SSM (`Fisher ~0.26`), roughly equivalent to pooled `ToFrame(100)` (`53.27%`). By contrast, `ALIFTokenizer` performs true *front-end representation learning*, raising tokenizer-level linear-probe accuracy to **`72.38%–76.77%`** (`Fisher = 1.43–2.04`) *before* any downstream SSM computation and producing the cleanest backbone class geometry (`88.78%` probe, `5.43` Fisher, `0.2695` Silhouette at `K=128`).

---

## 10. Temporal Representation Fidelity and Raw-Event Sensitivity (Hypothesis H1)

Raw-event perturbations were applied *prior to tokenization* (`evaluate_raw_event_temporal_sensitivity`, `eval_subset=640` test samples) to measure whether front-ends rely on microsecond/millisecond spike timing (`positive drop` = performance relies on fine timing; `near-zero` = robust/invariant to noise at that scale):

| Variant Group | Target $K$ | Jitter `500 us` Drop | Jitter `2000 us` Drop | Jitter `10000 us` Drop | Local Shuffle `10 ms` Drop |
|---|---|---|---|---|---|
| `control_fixed_frame_ssm` | `100` | `+0.36%` | `+0.31%` | `+1.67%` | `+0.47%` |
| `sigma_delta_ssm` | `16` | `+0.10%` | `+0.21%` | `+1.15%` | `+0.83%` |
| `sigma_delta_ssm` | `32` | `+0.68%` | `+1.04%` | `+4.43%` | `+0.89%` |
| `sigma_delta_ssm` | `64` | `+0.26%` | `+1.35%` | `+5.63%` | `+2.29%` |
| `sigma_delta_ssm` | `100` | `+0.52%` | `+4.64%` | `+9.27%` | `+5.78%` |
| `sigma_delta_ssm` | `128` | `+0.78%` | `+4.32%` | `+8.70%` | `+6.15%` |
| `alif_ssm` | `64` | **`-0.57%`** | `+1.98%` | `+8.70%` | `+2.34%` |
| `alif_ssm` | `100` | `-2.03%` | `-1.41%` | `+2.19%` | `-1.25%` |
| `brf_ssm` | `64` | `-0.31%` | `+4.43%` | **`+24.64%`** | **`+9.06%`** |
| `graded_sigma_delta_8bit_ssm` | `64` | `-0.68%` | `-0.31%` | **`+0.78%`** | **`+0.05%`** |
| `graded_sigma_delta_16bit_ssm` | `64` | `+0.94%` | `+2.24%` | `+2.66%` | `+2.24%` |

*Findings for **H1**:*
1. **Sub-millisecond robustness:** Both `SigmaDelta` (`+0.10% to +0.78%`) and `ALIF` (`-0.57% to -2.03%`) are completely robust to `500 us` microsecond spike jitter (matching asynchronous hardware timing tolerances).
2. **Resolution-dependent millisecond sensitivity:** As token count increases (`K=16 -> 100`), `SigmaDelta` transitions smoothly from jitter-tolerant coarse acoustic bursts (`+1.15%` at `10 ms` for `K=16`) to fine temporal discrimination (`+9.27%` drop at `10 ms` jitter and `+5.78%` drop under `10 ms` intra-window spike shuffling for `K=100`, vs only `+1.67%` and `+0.47%` for `ToFrame(100)`).
3. **Why `BRF` degraded:** `BRFTokenizer` exhibits extreme sensitivity to `10 ms` jitter (`+24.64%` drop) and `10 ms` local shuffle (`+9.06%` drop) because narrowband resonant phases de-synchronize when speaker pitch/timing shifts across the unseen test speakers.
4. **Unexpected `graded_sigma_delta_8bit` stability:** Coarse 8-bit payload quantization reduced `10 ms` shuffle sensitivity to `+0.05%` and `10 ms` jitter drop to `+0.78%` while retaining `84.45%` accuracy.

---

## 11. Controlled Ablation Studies

| Ablation Axis | Baseline / Variant | `seed=42` Val Acc (%) | `seed=42` Test Acc (%) | Mean Tokens | Backbone Probe Test (%) | Fisher Ratio | Finding |
|---|---|---|---|---|---|---|---|
| **WP4 Adaptation** | `alif_ssm` (`beta_a` learned, `1.8` init) | `91.30` | **`83.70`** (`83.80 ± 0.22` 3-seed) | `66.60` | `87.90` | `5.4326` | **Adaptive thresholds drive `+9.63%` gain** |
| | `lif_ablation_ssm` (`beta_a = 0`) | `87.25` | `74.07` | `69.15` | `77.08` | `4.0450` | Fixed-threshold LIF loses burst adaptation |
| **WP4 Adapter** | `alif_ssm` (`linear` `128->128` adapter) | `91.30` | **`83.70`** | `66.60` | `87.90` | `5.4326` | Modest `+1.41%` gain (`+16.5k` params) |
| | `alif_identity_adapter_ssm` (`identity`) | `90.20` | `82.29` | `69.31` | `84.72` | `4.8072` | Identity matches control params (`192,966`) & still beats `ToFrame` |
| **WP5 Reset / $\omega$** | `brf_ssm` (balanced refractory + learned $\omega$) | `73.53` | `68.77` (`70.51 ± 2.32` 3-seed) | `83.24` | `71.95` | `3.6725` | Balanced reset hurt SHD accuracy here |
| | `rf_hard_reset_ablation_ssm` (hard reset RF) | `88.97` | **`78.75`** | `73.05` | `80.87` | `4.3346` | **`+9.98%` over BRF on `seed=42`**, still below ALIF/SD |
| | `brf_frozen_omega_ablation_ssm` (fixed $\omega$) | `76.10` | `71.91` | `83.71` | `74.43` | `3.6993` | Freezing $\omega$ helps `+3.14%` over learned $\omega$ |
| **WP6 Graded (`SD K=64`)** | `sigma_delta_ssm` (`1-bit binary`, 3 seeds) | `94.24` | `81.95 ± 1.80` | `67.29` | `84.61` | `3.7573` | Baseline binary packet (`0` front-end MACs) |
| | `graded_sigma_delta_8bit_ssm` (3 seeds) | **`95.22`** | `84.45 ± 1.14` | `67.29` | `84.63` | `3.8695` | `+2.50%` over binary `K=64` |
| | `graded_sigma_delta_16bit_ssm` (3 seeds) | `94.28` | **`84.54 ± 3.06`** | `67.29` | `85.47` | `3.9870` | Virtually identical to 8-bit (`+0.09%`, higher variance) |
| **WP6 Graded (`ALIF K=64`)** | `alif_ssm` (`1-bit binary`, `seed=42`) | `91.30` | `83.70` | `66.60` | `87.90` | `5.4326` | Baseline binary population spikes |
| | `graded_alif_8bit_ssm` (`seed=42`) | `92.28` | `85.51` | `73.43` | `86.70` | `3.5948` | `+1.81%` at `+1.56 uJ` |
| | `graded_alif_16bit_ssm` (`seed=42`) | `93.14` | **`86.00`** | `73.30` | `87.63` | `3.6298` | `+2.30%` over binary `ALIF (seed=42)` |

*WP3 Calibration Mode Note:* Initial `error_feedback` calibration could not reach `K=16` cleanly under `binary_output=true` (`theta > 700` exceeded per-step binary max L1 and delayed initial tokens past `~35%` of the utterance). Switching [sigma_delta.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/sigma_delta.yaml) to `reset_mode: soft_reset` (packet-resetting innovation) aligned all 5 budgets within `< 5%` validation error.

---

## 12. Spike Sparsity, Token Statistics, and Split SynOps Accounting

All backbone operations were computed strictly over valid unpadded token lengths (`lengths=out.token_lengths`), disentangling front-end ops from `SpikingSSMBaseline` ops:

| Variant Group | Target $K$ | Mean Tokens | Compression Ratio ($\text{events}/\text{tok}$) | Mean ITI ($\mu\text{s}$) | Token Sparsity | Backbone Spike Sparsity | Frontend AC Ops | Frontend MAC Ops | Backbone AC Ops | Backbone MAC Ops | Total Ops |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `control_fixed_frame_ssm` | `100` | `100.00` | `82.3x` | `7,119` | `0.00%` | `77.20%` | `8,229` | **`8,960,000`** | `1,494,036` | `3,302,400` | `13,767,225` |
| `sigma_delta_ssm` | `16` | `16.67` | **`493.6x`** | `25,621` | **`99.17%`** | `76.71%` | `577,328` | **`0`** | `254,456` | `550,629` | **`1,384,973`** |
| `sigma_delta_ssm` | `32` | `33.05` | `249.0x` | `14,426` | `98.35%` | `76.39%` | `818,518` | **`0`** | `511,275` | `1,091,426` | `2,423,779` |
| `sigma_delta_ssm` | `64` | `67.29` | `122.3x` | `7,996` | `96.64%` | `76.81%` | `996,649` | **`0`** | `1,022,582` | `2,222,264` | `4,244,055` |
| `sigma_delta_ssm` | `100` | `104.55` | `78.7x` | `5,569` | `94.77%` | `75.94%` | `1,044,481` | **`0`** | `1,648,731` | `3,452,510` | `6,148,282` |
| `sigma_delta_ssm` | `128` | `140.75` | `58.5x` | `4,352` | `92.96%` | `76.45%` | `1,059,826` | **`0`** | `2,172,069` | `4,648,172` | `7,882,627` |
| `alif_ssm` | `64` | `66.36` | `124.0x` | `7,995` | `79.82%` | `80.33%` | `1,129,190` | `134,400` | `855,200` | `2,191,477` | `4,312,827` |
| `alif_ssm` | `100` | `104.69` | `78.6x` | `5,363` | `68.17%` | `78.95%` | `1,222,236` | `134,400` | `1,443,948` | `3,457,178` | `6,260,323` |
| `brf_ssm` | `64` | `83.90` | `98.1x` | `6,262` | `74.49%` | `74.15%` | `1,116,981` | `268,800` | `1,421,117` | `2,770,671` | `5,580,130` |
| `graded_sigma_delta_8bit_ssm` | `64` | `67.29` | `122.3x` | `7,996` | `96.64%` | `75.50%` | `12,940` | `983,709` | `1,080,571` | `2,222,264` | `4,302,045` |
| `graded_alif_8bit_ssm` | `64` | `73.43` | `112.1x` | `7,370` | `77.67%` | `78.86%` | `1,053,369` | `227,415` | `1,017,417` | `2,425,018` | `4,725,778` |

Notice how `SigmaDeltaTokenizer` (`binary`) eliminates `100%` of front-end MACs (`8,960,000 -> 0`) because binary `{0, 1}` residual emissions trigger sparse accumulate (`AC`) lookups into `SpikingSSMBaseline.encoder` instead of dense `MAC` matrix multiplications. When graded payloads (`graded_sigma_delta_8bit_ssm`) are enabled, those `983,709` active downstream channel transfers convert from `AC` to sparse graded `MAC`s while preserving `96.64%` spatial token sparsity.

---

## 13. Analytical Energy Estimation and Measurement Status

All energy numbers reported below are **analytical estimates** computed under the Horowitz 45nm CMOS proxy (`0.9 pJ/AC`, `4.6 pJ/MAC`, `is_estimated=True`, `is_measured=False`). No physical neuromorphic hardware measurements were performed (`get_measured_neuromorphic_energy_status() -> status="unavailable"`):

| Variant Group | Target $K$ | Frontend Energy ($\mu\text{J}$) | Backbone Energy ($\mu\text{J}$) | Total Estimated Energy ($\mu\text{J}$) | Energy Ratio vs. Phase 1 Control (`57.77 uJ`) |
|---|---|---|---|---|---|
| `control_fixed_frame_ssm` | `100` | `41.22` | `16.54` | `57.77 ± 0.03` | `1.00x` |
| `sigma_delta_ssm` | `16` | **`0.52`** | **`2.76`** | **`3.29 ± 0.02`** | **`17.54x` lower** |
| `sigma_delta_ssm` | `32` | `0.74` | `5.48` | `6.23 ± 0.01` | `9.27x` lower |
| `sigma_delta_ssm` | `64` | `0.90` | `11.14` | `12.05 ± 0.05` | `4.79x` lower |
| `sigma_delta_ssm` | `100` | `0.94` | `17.37` | `18.32 ± 0.06` | `3.15x` lower |
| `sigma_delta_ssm` | `128` | `0.95` | `23.34` | `24.30 ± 0.02` | `2.38x` lower |
| `alif_ssm` | `64` | `1.63` | `10.85` | `12.50 ± 0.07` | `4.62x` lower |
| `alif_ssm` | `100` | `1.72` | `17.20` | `18.93` | `3.05x` lower |
| `brf_ssm` | `64` | `2.24` | `14.02` | `16.28 ± 0.41` | `3.55x` lower |
| `graded_sigma_delta_8bit_ssm` | `64` | `4.54` | `11.19` | `15.74 ± 0.03` | `3.67x` lower |
| `graded_alif_8bit_ssm` | `64` | `1.99` | `12.07` | `14.08` | `4.10x` lower |

In the dense `ToFrame(100)` control, **`71.4%` (`41.22 / 57.77 uJ`)** of total inference energy is spent in the dense front-end `Linear(700, 128)` projection. `SigmaDeltaTokenizer` (`binary`) cuts front-end energy by **`43.8x–79.3x`** (`0.52–0.95 uJ`), shifting compute cleanly into the compressed downstream sequence backbone.

---

## 14. Latency, Throughput, and Memory Footprint (GPU)

Measured on `RTX 3050 Ti` (`batch_size=64` eval, `tokens_per_sec` computed over emitted tokens, single-sample timing separated into tokenizer vs. backbone):

| Variant Group | Target $K$ | Single E2E Lat (ms) | Single Tok Lat (ms) | Single Backbone Lat (ms) | Batch Throughput (samples/s) | Peak Infer VRAM (MiB) |
|---|---|---|---|---|---|---|
| `control_fixed_frame_ssm` | `100` | `6.38` | `2.76` | `3.61` | `468.3` | `233.6` |
| `sigma_delta_ssm` | `16` | `24.98` | `21.36` | `3.62` | **`1400.3`** | `761.2` |
| `sigma_delta_ssm` | `32` | `44.15` | `40.39` | `3.75` | `951.9` | `767.5` |
| `sigma_delta_ssm` | `64` | `90.27` | `85.99` | `4.24` | `438.3` | `785.0` |
| `sigma_delta_ssm` | `100` | `129.94` | `126.01` | `3.92` | `322.1` | `801.3` |
| `alif_ssm` | `64` | `55.29` | `51.29` | `3.99` | `793.3` | `667.4` |
| `brf_ssm` | `64` | `90.37` | `86.70` | `3.66` | `470.7` | `669.2` |
| `graded_sigma_delta_8bit_ssm` | `64` | `72.05` | `68.12` | `3.92` | `576.7` | `784.7` |
| `graded_alif_8bit_ssm` | `64` | `63.46` | `59.80` | `3.66` | `630.4` | `666.9` |

*Hardware caveat:* On a synchronous SIMT GPU (`CUDA`), sequential Python/PyTorch unrolls inside the front-end (`dt=500 us`, up to `2,700` steps for `SigmaDelta` or `350` steps for `ALIF/BRF`) dominate single-sample GPU wall-clock latency (`21–126 ms`), whereas batched `SigmaDelta (K=16)` reaches **`1,400.3 samples/s`** (`~3x` faster than `ToFrame(100)` batched eval at `468.3 samples/s` due to compressed backbone `K_max`!). On asynchronous neuromorphic chips (Loihi 2 / SpiNNaker2), the GPU unroll overhead disappears as events arrive directly in real time.

---

## 15. Quantization Sensitivity and QAT Analysis

Evaluated via post-training and QAT-aware quantized evaluation (`quantization.py`), quantizing linear weights, Conv1d weights, 1D tokenizer parameters (`ln_vth`, `log_tau_m`, `log_tau_a`, `omega`, `b0`, biases), and `Linear`/`Conv1d` activations, while explicitly documenting TorchScript `SDNNeuron` internal state and complex `rfft` kernels inside `SS4DBlock` as FP32-exempt:

| Variant Group | Target $K$ | FP32 Acc (%) | FP16 Acc (%) | INT16 Acc (%) | INT8 Acc (%) | INT8 Retention ($\text{INT8}/\text{FP32}$) | INT4 Acc (%) |
|---|---|---|---|---|---|---|---|
| `control_fixed_frame_ssm` | `100` | `79.87` | `79.90` | `79.84` | `79.96` | **`100.11%`** | `56.61` |
| `sigma_delta_ssm` | `16` | `82.39` | `82.38` | `82.36` | `81.98` | `99.50%` | `56.73` |
| `sigma_delta_ssm` | `64` | `81.95` | `81.86` | `81.93` | `81.82` | `99.84%` | `54.43` |
| `sigma_delta_ssm` | `100` | `86.70` | `86.69` | `86.66` | `86.23` | `99.46%` | `43.82` |
| `alif_ssm` | `64` | `83.80` | `83.86` | `83.85` | `83.58` | **`99.74%`** | `47.01` |
| `alif_ssm` | `100` | `86.75` | `86.66` | `86.62` | `86.57` | `99.80%` | `52.92` |
| `brf_ssm` | `64` | `70.51` | `70.60` | `70.17` | `68.90` | `97.72%` | `9.76` |
| `graded_sigma_delta_8bit_ssm` | `64` | `84.45` | `84.39` | `84.45` | `84.35` | **`99.88%`** | `42.51` |
| `graded_sigma_delta_16bit_ssm` | `64` | `84.54` | `84.58` | `84.50` | `84.69` | **`100.17%`** | `39.89` |
| `graded_alif_8bit_ssm` | `64` | `85.51` | `85.56` | `85.47` | `82.99` | `97.06%` | `25.88` |
| `graded_alif_16bit_ssm` | `64` | `86.00` | `86.00` | `86.00` | `84.81` | `98.61%` | `25.93` |

*Key finding (Gate G5):* All primary tokenizers easily exceed the `>= 95%` retention threshold at `INT16` (`99.52%–100.05%`) and `INT8` (`97.06%–100.17%`), while `INT4` degrades catastrophically across all models (`9.76%–56.73%`), confirming `INT8`/`INT16` as the safe deployment floor. Note that `graded_sigma_delta_16bit` provides negligible accuracy benefit over `graded_sigma_delta_8bit` (`84.54%` vs `84.45%`) while doubling payload bandwidth.

---

## 16. Neuromorphic Hardware Co-Design Assessment (Intel Loihi 2 & SpiNNaker2)

- **State Memory & Microcode Complexity:**
  - `SigmaDeltaTokenizer`: Lowest state footprint (`1` scalar/channel residual state + last reference), **integer-only threshold comparisons**, `0` front-end multipliers in binary mode (`0` MACs), ideal for **Loihi 2 SDNN microcode** and **SpiNNaker2 ARM Cortex-M4F / MAC array**.
  - `ALIFTokenizer`: `2` states/neuron (`v`, adaptive threshold `a`) across `128` units (`256` scalar states total) plus sparse event-triggered `(700 -> 128)` synaptic integration (`134.4k` front-end MACs). Fits easily within a single SpiNNaker2 core or small Loihi 2 neurocore allocation.
  - `BRFTokenizer`: `3` states/neuron (`u`, `v`, refractory `q`) plus sinusoidal/complex state updates (`268.8k` MACs), roughly `1.5x–2x` higher front-end state/compute cost than `ALIF` with lower SHD accuracy (`70.51%`).
- **Packet Rate vs. Graded Payload Bandwidth:**
  - Binary `Sigma-Delta (K=16)` compresses `~8,230` raw SHD input spikes into `16.67` multi-channel packets (`~23.4 packets/s` real-time rate equivalent over `712 ms` utterance; `25.6 ms` mean ITI).
  - Graded `8-bit` payloads add `8` payload bits per emitted channel spike (`8x` payload width per active channel) but yield `+2.50%` accuracy at `K=64` (`84.45%`) — directly supported by Loihi 2 graded spikes (`up to 32-bit`) and SpiNNaker2 hybrid packets. However, at matched *total bits/sample*, binary `Sigma-Delta (K=100)` delivers `86.70%` without requiring graded multiplier hardware in the downstream projection.

---

## 17. MLflow Reproducibility, Testing, and Code Quality

- **Generated Benchmark Exports & Pareto Figures ([scripts/compare_tokenizers.py](file:///d:/neuromorphic-representation-learning/scripts/compare_tokenizers.py)):**
  - Tables & Audits: [per_run_results.csv](file:///d:/neuromorphic-representation-learning/results/phase-2/per_run_results.csv), [aggregated_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-2/aggregated_comparison.csv), [aggregated_comparison.md](file:///d:/neuromorphic-representation-learning/results/phase-2/aggregated_comparison.md), [token_budget_curves.json](file:///d:/neuromorphic-representation-learning/results/phase-2/token_budget_curves.json), [experiment_status_audit.json](file:///d:/neuromorphic-representation-learning/results/phase-2/experiment_status_audit.json).
  - Pareto & Sensitivity Visualizations:
    - [pareto_accuracy_vs_energy.png](file:///d:/neuromorphic-representation-learning/results/phase-2/figures/pareto_accuracy_vs_energy.png)
    - [pareto_embedding_quality_vs_tokens.png](file:///d:/neuromorphic-representation-learning/results/phase-2/figures/pareto_embedding_quality_vs_tokens.png)
    - [pareto_fisher_vs_token_rate.png](file:///d:/neuromorphic-representation-learning/results/phase-2/figures/pareto_fisher_vs_token_rate.png)
    - [pareto_probe_vs_frontend_ops.png](file:///d:/neuromorphic-representation-learning/results/phase-2/figures/pareto_probe_vs_frontend_ops.png)
    - [pareto_sparsity_vs_accuracy.png](file:///d:/neuromorphic-representation-learning/results/phase-2/figures/pareto_sparsity_vs_accuracy.png)
    - [quantization_sensitivity.png](file:///d:/neuromorphic-representation-learning/results/phase-2/figures/quantization_sensitivity.png)
- **Automated Test & Linter Verification (post-final-edit):**
  - Executed `.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v` (covering Phase 0 QA & link integrity, Phase 1 readiness & baseline protection, WP0 audit invariants, WP1 raw-SHD CSR & multiprocessing workers, WP2 contracts, WP3–WP6 tokenizer unit tests, and WP7 integration).
  - Executed `.venv\Scripts\python.exe -m ruff check src tests scripts` with `0` lint violations.

---

## 18. Hypothesis Evaluation (H1–H5), Decision Gates (G1–G6), Limitations, and Phase 3 Handoff

### 18.1 Scientific Hypotheses & Decision Gates Summary

| Gate / Hypothesis | Verdict | Empirical Evidence |
|---|---|---|
| **G1 (Sigma-Delta Compute & Cost)** | **PASSED** | `0` front-end MACs (`vs 8.96M`), `3.29–24.30 uJ` (`vs 57.77 uJ`), `82.39%` even at `K=16`. |
| **G2 / H2 (Innovation Sparsity Pareto)** | **SUPPORTED** | `SigmaDeltaTokenizer` beats `ToFrame(100)` (`79.87%`) at every budget `[16..128]`, peaking at `86.70% ± 0.98%` (`K=100`, `18.32 uJ`). |
| **G3 / H1 & H2 (`ALIF` Adaptation)** | **PARTIALLY SUPPORTED** | Strongest `K=64` Fisher (`5.37`) & token probe (`72.38%–76.77%`), `+9.73%` over LIF, `500 us` jitter-invariant (`-0.57%`), but drops sharply at `K<=32` (`58.61%` at `16`). |
| **G4 (`BRF` Oscillatory Resonance)** | **REJECTED / NOT SUPPORTED** | `70.51% ± 2.32%` (`K=64`), `24.64%` `10 ms` jitter collapse, underperforms `ALIF` (`-13.29%`), `Sigma-Delta` (`-11.44%`), and hard-reset `RF` (`78.75%` vs `68.77%`). |
| **G5 / H5 (Graded Payloads & QAT)** | **PASSED (Retention) / NUANCED (Bandwidth)** | All primaries pass `>= 95%` retention at `INT16` & `INT8`; `8-bit` boosts fixed-$K=64$ accuracy (`+2.50%` SD, `+1.81%` ALIF), while binary `Sigma-Delta (K=100)` achieves `86.70%` without graded MACs. |
| **G6 (Phase 2 -> Phase 3 Selection)** | **APPROVED** | Advance **`SigmaDeltaTokenizer` (`binary` & `8-bit graded`)** and **`ALIFTokenizer` (`K>=64`)** to Stream 2 & Stream 3. |

### 18.2 Research Limitations & Phase 3 Recommendations

1. **Irregular Inter-Token Intervals ($\Delta t_k$) vs. LTI Backbone:** In Phase 2, `SpikingSSMBaseline` (`SS4DBlock`) was intentionally held fixed, so it treats variable-interval emitted tokens as discrete sequence steps ignoring $\Delta t_k$ (`D3` control). **Phase 3 Stream 2 Recommendation:** Condition S5 / Spiking-SSM continuous-time state transitions directly on `out.token_timestamps_us` ($\Delta t_k = t_k - t_{k-1}$) using **`SigmaDeltaTokenizer` (`K=16..100`)** and **`ALIFTokenizer` (`K=64..100`)**, and extend sweeps to `SSC` and `DVS128 Gesture`.
2. **Low-Budget `ALIF` Capacity & Epoch Budget:** `ALIFTokenizer` at `K<=32` suffered from aggressive token penalties under `dt=3000 us` and `12` epochs; future Stream 2 experiments should decouple time-bin resolution or pretrain `ALIF` with warm-up budgets.
3. **Unrun Secondary Seeds & Physical Silicon:** Secondary single-seed points (`ALIF K={16,32,100,128}` seeds `43–44`, `BRF K={16,32,100,128}` additional seeds, `graded_alif` seeds `43–44`) remain deferred due to sequential `4 GiB` GPU compute constraints, and physical energy measurements await Stream 3 `py-spinnaker2` / `Lava` deployment. *(**Superseded (Phase 4.1 Wave 4):** `WP3.1` completed seeds `43–44` for `ALIF K={16,32,100,128}`, `graded_alif_8bit_ssm K=64`, and `BRF K={32,100}`; `graded_alif_16bit_ssm` and the 4 single-seed controlled ablations remain `seed=42` only. Physical silicon remains unverified.)*

---

## 19. Phase 4.1 WP3.1 Addendum (Secondary-Seed Coverage, 2026-12-08)

*Note: Historical Phase 2 tables and artifacts above remain frozen. Phase 4.1 `WP3.1` executed the 14 missing secondary-seed runs (`seeds 43, 44`) under [results/phase-4.1/wp3-1-phase2-secondary-seeds/](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/reports/wp3_1_completion_report.md):*

- **`ALIF` ($K=16$):** `59.75% ± 1.85%` (`n=3`: `58.61%`, `61.88%`, `58.75%`) — confirms consistent low-$K$ collapse across all three seeds.
- **`ALIF` ($K=32$):** `71.13% ± 2.02%` (`n=3`: `71.78%`, `72.75%`, `68.86%`) — confirms consistent low-$K$ degradation across all three seeds.
- **`ALIF` ($K=100, 128$):** `86.25% ± 0.45%` (`K=100`, `n=3`) and `86.78% ± 1.65%` (`K=128`, `n=3`).
- **`Graded ALIF` (`8-bit`, $K=64$):** `84.32% ± 1.19%` (`n=3`: `85.51%`, `84.32%`, `83.13%`).
- **`BRF` ($K=32, 100$):** `69.63% ± 1.02%` (`K=32`, `n=3`) and `74.79% ± 2.15%` (`K=100`, `n=3`).

**Remaining Single-Seed (`seed=42`) Phase 2 Cells (5 of 22 Operating Points):**
`graded_alif_16bit_ssm` (`K=64`, `86.00%`), `alif_identity_adapter_ssm` (`K=64`, `82.29%`), `brf_frozen_omega_ablation_ssm` (`K=64`, `71.91%`), `lif_ablation_ssm` (`K=64`, `74.07%`), and `rf_hard_reset_ablation_ssm` (`K=64`, `78.75%`). Canonical status: [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md).
