# Phase 2 Benchmark Protocol — Spatio-Temporal Tokenizers

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 2 — Spatio-Temporal Feature Extraction and Tokenization (Protocol Definition)  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

> **Status Note:** This document defines the standardized experimental protocol and readiness prerequisites for future Phase 2 experiments. **No Phase 2 tokenizer algorithms have been implemented or executed yet.**

---

## 1. Central Research Question

Phase 2 investigates the three-way trade-off:

$$\textbf{Embedding Quality} \quad \text{vs.} \quad \textbf{Token Generation Rate} \quad \text{vs.} \quad \textbf{Computational Cost}$$

Success is **not** defined by maximizing SHD classification accuracy at any computational cost. Instead, Phase 2 evaluates whether a learned, event-driven spatio-temporal encoder generates more informative representations with fewer emitted tokens and lower front-end and end-to-end compute than fixed-window dense binning (`ToFrame(100)`).

---

## 2. Reference Baseline Hierarchy

Every Phase 2 tokenizer experiment must compare against the preserved Phase 1 reference hierarchy:

| Role | Model | Purpose in Phase 2 | Phase 1 SHD Reference (`3` Seeds) |
|---|---|---|---|
| **Primary Spiking Downstream Reference** | `SpikingSSMBaseline` (`SDN-SS4D`) | Fixed downstream spiking sequence model evaluating embeddings from candidate tokenizers | `80.68% ± 2.08%` (`76.39%` spike sparsity; `73.05%` of dense MACs in `Linear(700, 128)` front-end) |
| **ANN Reference** | `S5Baseline` | Non-spiking continuous SSM upper bound for accuracy and compute | `84.14% ± 1.61%` (`15.52M` tracked linear MACs) |
| **Sparse-Operation Reference** | `RateCodedSNN` (`snnTorch` LIF) | Pure AC-only sparse spike reference (`0` dense MACs) | `73.48% ± 1.35%` (`75.80%` spike sparsity, `1.34M` ACs, `1.21 µJ` analytical proxy) |
| **Conventional Sequence References** | `TransformerBaseline`, `GRUBaseline` | Attention and gated RNN context baselines | `Transformer`: `86.26% ± 1.54%`; `GRU`: `78.09% ± 1.80%` |

---

## 3. Primary Dataset, Split, and Control Condition

- **Primary Dataset:** **Spiking Heidelberg Digits (SHD)** (`700` cochlear channels, `20` spoken digit classes).
- **Fixed Deterministic Split:**
  - Train: `7,340` samples (stratified 90% of official train split, `seed=42`)
  - Validation: `816` samples (stratified 10% of official train split, `seed=42`)
  - Test: `2,264` samples (official speaker-held-out test split; never touched for checkpoint selection)
- **Control Condition (Preserved):** `ToFrame(sensor_size=(700, 1, 1), n_time_bins=100, normalize="binary")`.
  - **Explicit Limitation:** This Phase 1 representation collapses native microsecond spike trains into `100` uniform binary frames, discarding sub-bin spike ordering and producing a dense `(B, 100, 700)` tensor that drives `8.96M` front-end MACs/sample in `SpikingSSMBaseline`.
  - Native microsecond events (`SHDDataset.read_raw_events`) must never be silently substituted with `100`-frame `ToFrame` outputs.

---

## 4. Standardized Evaluation Conditions & Metrics

Configured in [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml):

1. **Matched Seeds & Reporting:** Minimum 3 seeds (`[42, 43, 44]`), reporting `mean ± std` for validation and test metrics separately.
2. **Matched Downstream Backbone:** Keep `SpikingSSMBaseline` (`d_model=128, d_state=64, num_layers=2, neuron_type="sdn", pooling="mean"`) fixed across tokenizer comparisons.
3. **Matched Token Budgets:** Sweep emission thresholds / budgets targeting matched mean token counts (e.g., `16, 32, 64, 100, 128` tokens/sample) using `summarize_token_budget_curve()`.
4. **Separated Computational Accounting (`synops.py`, `energy.py`):**
   - Report **front-end tokenizer ops** (`ACs`, `MACs`), **downstream backbone ops** (`ACs`, `MACs`), **head ops**, and **total ops** separately.
   - Report Horowitz 45nm CMOS energy (`0.9 pJ/AC`, `4.6 pJ/MAC`) strictly as analytical estimates (`is_estimated=True, is_measured=False`).
5. **Token Generation Metrics (`tokens.py`):** Total tokens/sample, tokens/s, emission rate per raw event, mean/median inter-token interval ($\Delta t$ in $\mu\text{s}$), token-count distribution, token sparsity, event-to-token compression ratio, tokenizer latency, and tokenizer compute.
6. **Embedding & Temporal Quality Metrics (`embeddings.py`):** Dimensionality & effective SVD rank, intra/inter-class cosine similarity, Fisher discriminant ratio, Silhouette score, class-wise spread/margins, frozen linear probe accuracy/F1, and temporal shuffle/jitter sensitivity.
7. **Latency & Quantization (`latency.py`, `quantization.py`):** CUDA-synchronized `preprocessing`, `tokenizer`, `model_inference`, and `end_to_end` timings (`5` warmup, `15` timed iters), plus `FP32`, `FP16`, `INT16 (sim)`, `INT8 (sim)`, and `INT4 (sim)` sensitivity.
8. **Experiment Naming & MLflow:** `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}_s{seed}_{timestamp}` logged to local MLflow with full dataset preprocessing config, model version, hardware metadata, `config.resolved.yaml`, and checkpoint/benchmark artifacts.

---

## 5. Readiness Assessment for Planned Phase 2 Research Directions

| Research Direction | Readiness Status | Available Infrastructure | Remaining Prerequisites (Not Yet Implemented) |
|---|---|---|---|
| **1. Raw SHD Event Pipeline** | **Partially Ready** | `SHDDataset.read_raw_events(index)` returns native `(t_us, x, p)` structured arrays; raw `.h5` files and MD5 manifest verified on `D:\`. | Variable-length sparse event batch collator `(events, event_counts, durations_us)` and raw-event YAML dataset mode. |
| **2. Sigma-Delta Event Tokenizer** | **Metrics Ready; Algorithm Pending** | `TokenizationOutput`, `TokenStatsAccumulator`, split front-end/backbone SynOps, and `tokenizer_fn` latency hook ready. | Event-driven residual/Sigma-Delta encoder module and matched-budget threshold sweep configs. |
| **3. ALIF-Based Learnable Encoder** | **Metrics Ready; Algorithm Pending** | Surrogate gradient infrastructure (`snnTorch` / `piecewise_quadratic_surrogate`), `SpikeStatsAccumulator`, `TokenStatsAccumulator`, and `evaluate_temporal_sensitivity` ready. | Learnable adaptive threshold (`ALIF`) spike-token emitter emitting `(tokens, token_lengths, token_timestamps_us)`. |
| **4. Balanced Resonate-and-Fire (BRF) Encoder** | **Metrics Ready; Algorithm Pending** | Same standardized token, spike, embedding, and split-compute interfaces ready. | Complex/oscillatory BRF neuron dynamics with reset/refractory adaptation and frequency-band initialization. |
| **5. Graded-Spike Embeddings** | **Metrics Ready; Algorithm Pending** | `TokenizationOutput(is_graded=True)`, `SpikeStatsAccumulator` (`count_nonzero` compatible with graded non-zero spikes), and `evaluate_embedding_quality` ready. | Graded-payload emitter, downstream graded-input adapter for `SpikingSSMBaseline`, and Loihi-2-compatible 8/16-bit QAT checks. |
