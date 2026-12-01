# Phase 1 Standardized Metrics & NeuroBench Methodology

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 1 — Baselines and Metrics (Updated for Phase 2 Tokenizer Readiness)  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Task Performance ([accuracy.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/accuracy.py))

- **Classification:** Top-1 accuracy, Macro/Weighted Precision, Recall, F1-score, and full confusion matrix, explicitly tagged with `evaluation_split` (`"val"` vs. `"test"`).
- **Multi-Seed Aggregation ([compare_baselines.py](file:///d:/neuromorphic-representation-learning/scripts/compare_baselines.py)):** Reports mean and standard deviation across random seeds while keeping validation and test metrics distinct.
- **Language Modelling Extension:** Cross-entropy loss and perplexity ($\exp(\mathcal{L}_{\text{CE}})$).

---

## 2. Temporal & Embedding Quality Interfaces ([embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py))

Implemented as a reusable evaluation interface (`benchmark.evaluate_embeddings: true` when enabled; disabled by default for fast baseline runs):
- **Dimensionality & Rank:** Nominal `embedding_dim`, SVD-based `effective_rank`, `pca_dim_95_variance`, and L2 norm distribution (`compute_embedding_dimensionality`).
- **Similarity & Separability:** Mean intra-class cosine similarity, inter-centroid cosine similarity, intra/inter-class Euclidean distances, Fisher discriminant ratio, and Silhouette score (`compute_embedding_separability`).
- **Class-wise Distribution:** Per-class sample count, norm mean/std, intra-class RMS spread, and nearest-other-centroid margin (`compute_classwise_embedding_stats`).
- **Frozen Linear Probe:** Deterministic `LogisticRegression` evaluation on frozen embeddings (`evaluate_frozen_linear_probe`).
- **Temporal Information Retention & Timing Sensitivity:** `evaluate_temporal_sensitivity` measures accuracy drop, cosine similarity, and L2 drift under valid-length `temporal_shuffle` and `temporal_jitter` perturbations.
- **Token-Budget Curves:** `summarize_token_budget_curve` structures Embedding Quality vs. Token Rate vs. Compute operating points for Phase 2 Pareto analysis. *(No Phase 2 tokenizer experiments have been run yet.)*

---

## 3. Token Generation Metrics Interface ([tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py))

Provides the `TokenizationOutput` contract and `TokenStatsAccumulator` for future Sigma-Delta, ALIF, BRF, and graded-spike encoders under matched conditions:
- Total and per-sample emitted tokens (`mean`, `std`, `min`, `p10/p25/median/p75/p95`, `max`).
- Average tokens per second (`average_tokens_per_sec`) and emission rate per raw event (`token_emission_rate_per_event`).
- Mean, median, and std inter-token interval ($\Delta t$ in $\mu\text{s}$).
- Token sparsity (`1 - tokens_emitted / max_possible_tokens`) and event-to-token compression ratio (`raw_events / tokens_emitted`).
- Separated token generation latency and tokenizer computational cost (`ACs`, `MACs`, analytical energy proxy).

---

## 4. Latency & Throughput ([latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py))

Measured separately for single-sample (`batch_size=1`) and batched inference with explicit hardware label, batch size, sequence length, warm-up iterations, repeated timed iterations, mean/median/std/min/max statistics, and `torch.cuda.synchronize()` bracketing every GPU interval:
- **Preprocessing latency** (`preprocessing`)
- **Tokenizer/encoder latency** (`tokenizer`, timed separately when `tokenizer_fn` is provided)
- **Backbone inference latency** (`model_inference`)
- **End-to-end latency** (`end_to_end`)
- **Throughput:** `samples_per_sec` and `tokens_per_sec`.

---

## 5. Sparse Computation Metrics ([sparsity.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/sparsity.py))

For a spiking tensor $S_l \in \mathbb{R}^{B \times T \times N_l}$:
- **Total & Mean Spikes:** $N_{\text{spk}, l} = \sum \mathbb{1}[S_l \neq 0]$ and `mean_spikes_per_sample` $= N_{\text{spk}, l} / B$.
- **Average firing rate (per neuron-step):** $r_l = \frac{N_{\text{spk}, l}}{B \cdot T \cdot N_l}$.
- **Spike sparsity:** $\sigma_l = 1 - r_l = \frac{\text{count}(S_l = 0)}{B \cdot T \cdot N_l}$.
- **Active vs. Silent Neurons:** `active_neurons`, `fraction_active_neurons`, and `fraction_silent_neurons`.
- **Component Scope Transparency:** Downstream `SpikeStatsAccumulator.compute(exclude_input=True)` explicitly sets `component_scope` and separates `input_spike_statistics` so downstream spike sparsity is never conflated with full-system compute sparsity.

ANN activation sparsity (`compute_ann_activation_sparsity`) tracks zero-valued module activations (`nn.ReLU`/`GELU`/`SiLU`/`Sigmoid`/`Tanh`) and is strictly labelled `ann_activation_sparsity_not_spike_sparsity`. Note: PyTorch `nn.TransformerEncoderLayer(activation="relu")` invokes functional `F.relu` rather than an `nn.ReLU` module, so module hooks report `available: false` on `TransformerBaseline`.

---

## 6. Synaptic Operations & Front-End vs. Backbone Separation ([synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py))

Standardizes `effective_ac_ops_per_sample`, `dense_mac_ops_per_sample`, `effective_mac_ops_per_sample`, `synops_total_per_sample`, and `cost_breakdown` separating **front-end**, **backbone**, **head**, and **total** operations:
- **`SpikingSSMBaseline` (Hybrid):** Front-end `Linear(700, 128)` accounts for `8,960,000` dense MACs (`73.05%` of total `12,264,960` dense MACs on SHD), while downstream `SS4DBlock` layers consume `3,302,400` continuous SSM MACs + `~1.55M` post-spike `Conv1d` ACs and the classifier head consumes `2,560` MACs.
- **`RateCodedSNN`:** Separates front-end input synapse `synapse_0_input_spikes` ACs from downstream hidden/readout ACs (`0` dense MACs).
- **Conventional ANNs (`S5Baseline`, `TransformerBaseline`, `GRUBaseline`):** Separates front-end linear projection MACs from downstream backbone and classifier MACs. To preserve exact Phase 1 module-level comparability while remaining transparent, `S5Layer` complex `B/C/D` projections (`3.28M`/layer on SHD) and `Transformer` `MultiheadAttention` `in_proj` + `QK^T`/`AV` matmuls (`~7.48M`/layer on SHD) are reported explicitly under `supplemental_untracked_mac_ops_per_sample`.

---

## 7. Estimated vs. Measured Energy & Memory ([energy.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/energy.py), [memory.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/memory.py))

- **Estimated Energy (`is_estimated=True, is_measured=False`):** Analytical proxy using Horowitz (2014) 45nm CMOS constants ($0.9\text{ pJ/AC}$, $4.6\text{ pJ/MAC}$), excluding SRAM/DRAM and NoC costs, with `estimate_split_operation_energy` reporting front-end vs. backbone analytical energy breakdown.
- **Measured Energy (`status="unavailable"`):** Explicitly reports unavailability of Loihi 2 / SpiNNaker2 silicon during Phase 1. Host GPU power telemetry is never claimed as neuromorphic silicon energy.
- **Memory:** Separates training peak GPU allocated/reserved memory from inference peak GPU memory, parameter/buffer bytes, saved checkpoint size, CPU RSS, and dynamic per-step state footprint.

---

## 8. Quantization Sensitivity ([quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py))

Evaluates and explicitly labels:
- **Native:** `fp32` (`native_fp32`), `fp16` (`native_cuda_amp_fp16`), `int8_dynamic_cpu` (`native_pytorch_dynamic_int8_cpu`, where supported).
- **Simulated:** `int16_simulated` (prepared for 16-bit hardware-aware experiments), `int8_simulated`, and `int4_simulated` (simulated symmetric weight quantization).
- **Unsupported:** Explicitly flagged with `quantization_tier: "unsupported"` and diagnostic reason (e.g., complex/FFT operators in `S5Baseline` / `SpikingSSMBaseline` or PyTorch dynamic quantization incompatibility on `TransformerEncoderLayer`).

---

## 9. NeuroBench 2.4.0 Integration ([neurobench_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/neurobench_adapter.py))

Integrates `neurobench 2.4.0` (`Footprint`, `ParameterCount`, `ConnectionSparsity`, `ActivationSparsity`, `SynapticOperations`, `ClassificationAccuracy`):
- `RateCodedSNN` wrapped via `SNNTorchModel(model.core)` with exact numerical parity (`measurement_source: "official_neurobench_2.4.0"`).
- `GRUBaseline` wrapped via `TorchModel`. Inspection of `neurobench 2.4.0` `single_layer_MACs` confirms it supports `Linear`, `Conv1d/2d/3d`, and single-step `RNNCellBase` (`LSTMCell`/`GRUCell`), returning `0` MACs for multi-step `nn.GRU` and reporting only the `nn.Linear` classifier (`2,560` MACs on SHD). Our analytical `estimate_theoretical_synops` (`41.63M` MACs on SHD) complements this explicitly.
- `TransformerBaseline`, `S5Baseline`, and `SpikingSSMBaseline` are transparently flagged (`neurobench_compatible: false`, `measurement_source: "custom_analytical_fallback"`) because `MultiheadAttention`, FFT convolutions, and complex SSMs lie outside NeuroBench 2.4.0 `SUPPORTED_LAYERS`.
