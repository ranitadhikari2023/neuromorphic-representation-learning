# Phase 1 Standardized Metrics & NeuroBench Methodology

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 1 — Baselines and Metrics  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Task Performance ([accuracy.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/accuracy.py))

- **Classification:** Accuracy, Macro/Weighted Precision, Recall, F1-score, and full confusion matrix.
- **Language Modelling Extension:** Cross-entropy loss and perplexity ($\exp(\mathcal{L}_{\text{CE}})$).

---

## 2. Latency & Throughput ([latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py))

Measured separately for single-sample (`batch_size=1`) and batched inference with explicit warm-up iterations, repeated timed iterations, mean/median/std/min/max statistics, and `torch.cuda.synchronize()` bracketing GPU intervals:
- **Preprocessing latency** (`preprocessing_ms`)
- **Model inference latency** (`model_inference_ms`)
- **End-to-end latency** (`end_to_end_ms`)
- **Throughput:** `samples_per_sec` and `tokens_per_sec`.

---

## 3. Spike Sparsity vs. ANN Activation Sparsity ([sparsity.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/sparsity.py))

For a spiking tensor $S_l \in \mathbb{R}^{B \times T \times N_l}$:
- **Total spikes:** $N_{\text{spk}, l} = \sum \mathbb{1}[S_l \neq 0]$
- **Average firing rate (per neuron-step):** $r_l = \frac{N_{\text{spk}, l}}{B \cdot T \cdot N_l}$
- **Spike sparsity:** $\sigma_l = 1 - r_l = \frac{\text{count}(S_l = 0)}{B \cdot T \cdot N_l}$
- **Average spikes per neuron per sample:** $\frac{1}{N_l} \sum_{n=1}^{N_l} \left(\frac{1}{B}\sum_{b,t} \mathbb{1}[S_l[b,t,n] \neq 0]\right)$
- **Fraction of silent neurons:** $\frac{1}{N_l} \sum_{n=1}^{N_l} \mathbb{1}\left[\sum_{b,t} S_l[b,t,n] = 0\right]$

ANN activation sparsity (`compute_ann_activation_sparsity`) tracks zero-valued ReLU/GELU/Sigmoid outputs and is strictly labelled `ann_activation_sparsity_not_spike_sparsity` so it is never conflated with asynchronous spike sparsity.

---

## 4. Synaptic Operations ([synops.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/synops.py))

- **RateCodedSNN:** $\text{Effective ACs} = \sum_l \frac{\text{nnz}(S_{l-1})}{B} \cdot F_{\text{out}, l}$ vs. dense equivalent $\sum_l \frac{|S_{l-1}|}{B} \cdot F_{\text{out}, l}$.
- **SpikingSSMBaseline (Hybrid):** Separately accounts for continuous linear/SSM-kernel MACs (`dense_mac_ops_per_sample`) and post-spike `Conv1d` accumulate operations (`effective_ac_ops_per_sample`).
- **Conventional ANNs:** Analytical dense MAC counts for `Linear` and `GRU` layers.

---

## 5. Estimated vs. Measured Energy ([energy.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/energy.py))

- **Estimated Energy (`is_estimated=True, is_measured=False`):** Analytical proxy using Horowitz (2014) 45nm CMOS constants ($0.9\text{ pJ/AC}$, $4.6\text{ pJ/MAC}$), excluding SRAM/DRAM and NoC costs.
- **Measured Energy (`status="unavailable"`):** Explicitly reports unavailability of Loihi 2 / SpiNNaker2 silicon during Phase 1. GPU measurements are never claimed as neuromorphic energy.

---

## 6. Memory Footprint & Quantization Sensitivity ([memory.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/memory.py), [quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py))

- **Memory:** Separates training peak GPU allocated/reserved memory from inference peak GPU memory, parameter/buffer bytes, saved checkpoint size, CPU RSS, and dynamic per-step state footprint.
- **Quantization Sensitivity:** Evaluates `fp32` (native), `fp16` (native CUDA AMP), `int8_dynamic_cpu` (native PyTorch dynamic quantization where supported), and `int8_simulated` / `int4_simulated` (explicitly labelled simulated symmetric weight quantization).

---

## 7. NeuroBench 2.4.0 Integration ([neurobench_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/neurobench_adapter.py))

Integrates `neurobench 2.4.0` (`Footprint`, `ParameterCount`, `ConnectionSparsity`, `ActivationSparsity`, `SynapticOperations`, `ClassificationAccuracy`):
- `RateCodedSNN` wrapped via `SNNTorchModel(model.core)` with spike-pooling postprocessor.
- `GRUBaseline` wrapped via `TorchModel` (`nn.Linear`, `nn.GRU` in `SUPPORTED_LAYERS`). Note: when `GRUBaseline` uses `nn.utils.rnn.pack_padded_sequence` for variable-length safety, NeuroBench 2.4.0's `single_layer_MACs` skips the `PackedSequence` input to `nn.GRU` and counts only the downstream `nn.Linear` classifier (`2,560` MACs on SHD); therefore our analytical `estimate_theoretical_synops` (`41.63M` MACs on SHD) is reported alongside NeuroBench's output to prevent undercounting recurrent ANN compute.
- `TransformerBaseline`, `S5Baseline`, and `SpikingSSMBaseline` are transparently flagged as incompatible with NeuroBench 2.4.0 `SUPPORTED_LAYERS` (which omits `MultiheadAttention`, FFT convolutions, and complex SSMs), falling back to our unified custom evaluator.
