# Phase 1 Baseline Model Architectures

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 1 — Baselines and Metrics (Audited & Formalized for Phase 2)  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Common Model Interface & Baseline Hierarchy

All Phase 1 models inherit from [BaseSequenceModel](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/base.py), accepting `(batch, seq_len, input_dim)` tensors and optional valid `lengths: (batch,)` tensors, returning `ModelOutput(logits, spike_records, aux_stats)` and exposing `extract_embeddings(x, lengths)` for frozen-representation analysis.

Every baseline is assigned an explicit `baseline_role` defining how it is used in Phase 2 tokenizer comparisons:

| Baseline Class | `baseline_role` | Formal Role |
|---|---|---|
| **`SpikingSSMBaseline`** (`SDN-SS4D`) | `primary_spiking_downstream` | **Primary Spiking Downstream Reference** — Evaluates representations emitted by Phase 2 event tokenizers under a fixed, parallel-trainable spiking sequence backbone. |
| **`S5Baseline`** | `ann_reference` | **Main Conventional ANN Reference** — Provides the non-spiking state-space accuracy and computational-cost reference. |
| **`RateCodedSNN`** (`snnTorch` LIF) | `sparse_operation_reference` | **Sparse-Operation Reference** — Pure AC-only (`0` dense MACs) spike-based reference distinguishing stochastic rate coding / direct binary frames from learned event tokenizers. |
| **`TransformerBaseline`** | `conventional_sequence_reference` | **Additional Sequence Reference** — Conventional attention baseline. |
| **`GRUBaseline`** | `conventional_sequence_reference` | **Additional Sequence Reference** — Conventional gated RNN baseline illustrating long-horizon degradation (`T=784`). |

---

## 2. Primary Spiking Downstream Reference

### `SpikingSSMBaseline` ([spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py))

Adapted from the official MIT-licensed **SpikingSSMs** repository (`shenshuaijie/SDN`; Shen et al., AAAI 2025):
- Front-end `nn.Linear(input_dim, d_model)` (e.g., `Linear(700, 128)` on SHD, responsible for `8.96M` / `73.05%` of SHD dense MACs — the exact bottleneck targeted by Phase 2 event tokenizers).
- Stacked `SS4DBlock` layers using `S4DKernel` (Vandermonde + `torch.fft.rfft`/`irfft` causal convolution) + `SDNNeuron` (parallel TorchScript membrane predictor `mem_pred_d8k8_125.pkl`) or `BPTTNeuron` (sequential reset LIF), followed by `Conv1d(D, 2D, k=1) + GLU` mixing.
- Records binary output spikes (`ssm_layer_k`) for spike sparsity and separated front-end MAC / backbone MAC+AC accounting.
- **Preserved Parameters:** `192,710` total (`192,404` trainable + `306` frozen `SDNNeuron` predictor weights) on SHD; `101,948` total (`101,642` trainable) on sMNIST.

---

## 3. ANN Reference & Additional Conventional Baselines

1. **S5 (`S5Baseline` in [s5.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py)) — ANN Reference:**
   - Pure-PyTorch diagonalized MIMO State Space Layer inspired by Smith et al. (2023), featuring HiPPO-LegS skew-symmetric eigen-initialization, ZOH discretization (`Lambda_bar = exp(Lambda * dt)`), and `O(log T)` Kogge-Stone parallel prefix scan (`parallel_linear_scan`) paired with GELU + GLU-gated residual blocks.
   - Chosen over `i404788/s5-pytorch` (MPL-2.0) for project-native license consistency while retaining pure PyTorch 2.6 CUDA execution.
2. **Transformer (`TransformerBaseline` in [transformer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/transformer.py)):**
   - Linear input projection + deterministic sinusoidal positional encoding + pre-norm `nn.TransformerEncoder` (`ReLU` FFN activation, `src_key_padding_mask` for variable lengths) + pooled linear head.
3. **GRU (`GRUBaseline` in [gru.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/gru.py)):**
   - Configurable `hidden_dim`, `num_layers`, `dropout`, `bidirectional`, `input_proj_dim`, and `pooling` (`last` / `mean`).
   - Uses `pack_padded_sequence` / `pad_packed_sequence` for variable-length batches, Xavier/orthogonal reproducible initialization, `LayerNorm`, and linear classifier head.

---

## 4. Sparse-Operation Reference (`RateCodedSNN`)

Implemented in [rate_snn.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/snn/rate_snn.py) using **snnTorch 1.0.0** (`snn.Leaky`, surrogate gradient `fast_sigmoid` / `atan` / `sigmoid`):
- **Input Encoding (Explicitly Documented; NOT an Event Tokenizer):**
  - `rate_bernoulli`: Maps continuous inputs `x` into firing probabilities `p in [0, 1]` via `sigmoid(gain * x + offset)` (or clamping) and samples binary spikes across `num_substeps` using `torch.bernoulli` / `snntorch.spikegen.rate`.
  - `direct_spikes`: Passes pre-binned binary spike frames (`{0, 1}`, e.g. SHD) directly per timestep.
- **Neuron & Readout Dynamics:**
  - Configurable hidden layers (`hidden_dims`), membrane decay `beta`, firing `threshold`, `reset_mechanism="subtract"`, and learnable `beta`/`threshold` flags.
  - Exposes `_RateSNNStepCore` with `reset()` and single-step `forward(x_t)` for native **NeuroBench 2.4.0 `SNNTorchModel`** integration.
  - Records input, hidden, and readout spike tensors at every simulation timestep for sparsity and AC-only SynOps measurement.
