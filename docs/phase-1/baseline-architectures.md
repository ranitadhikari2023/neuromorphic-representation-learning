# Phase 1 Baseline Model Architectures

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 1 — Baselines and Metrics  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Common Model Interface

All Phase 1 models inherit from [BaseSequenceModel](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/base.py), accepting `(batch, seq_len, input_dim)` tensors and optional valid `lengths: (batch,)` tensors, and returning `ModelOutput(logits, spike_records, aux_stats)`.

---

## 2. Conventional ANN Baselines

1. **GRU (`GRUBaseline` in [gru.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/gru.py)):**
   - Configurable `hidden_dim`, `num_layers`, `dropout`, `bidirectional`, `input_proj_dim`, and `pooling` (`last` / `mean`).
   - Uses `pack_padded_sequence` / `pad_packed_sequence` for variable-length batches, Xavier/orthogonal reproducible initialization, `LayerNorm`, and linear classifier head.
2. **Transformer (`TransformerBaseline` in [transformer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/transformer.py)):**
   - Linear input projection + deterministic sinusoidal positional encoding + pre-norm `nn.TransformerEncoder` (`ReLU` FFN activation, `src_key_padding_mask` for variable lengths) + pooled linear head.
3. **S5 (`S5Baseline` in [s5.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py)):**
   - Pure-PyTorch diagonalized MIMO State Space Layer inspired by Smith et al. (2023), featuring HiPPO-LegS skew-symmetric eigen-initialization, ZOH discretization (`Lambda_bar = exp(Lambda * dt)`), and `O(log T)` Kogge-Stone parallel prefix scan (`parallel_linear_scan`) paired with GELU + GLU-gated residual blocks.
   - Chosen over `i404788/s5-pytorch` (MPL-2.0) for project-native license consistency while retaining pure PyTorch 2.6 CUDA execution.

---

## 3. Rate-Coded SNN Baseline

Implemented in [rate_snn.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/snn/rate_snn.py) using **snnTorch 1.0.0** (`snn.Leaky`, surrogate gradient `fast_sigmoid` / `atan` / `sigmoid`):
- **Input Encoding (Explicitly Documented; NOT an Event Tokenizer):**
  - `rate_bernoulli`: Maps continuous inputs `x` into firing probabilities `p in [0, 1]` via `sigmoid(gain * x + offset)` (or clamping) and samples binary spikes across `num_substeps` using `torch.bernoulli` / `snntorch.spikegen.rate`.
  - `direct_spikes`: Passes pre-binned binary spike frames (`{0, 1}`, e.g. SHD) directly per timestep.
- **Neuron & Readout Dynamics:**
  - Configurable hidden layers (`hidden_dims`), membrane decay `beta`, firing `threshold`, `reset_mechanism="subtract"`, and learnable `beta`/`threshold` flags.
  - Exposes `_RateSNNStepCore` with `reset()` and single-step `forward(x_t)` for native **NeuroBench 2.4.0 `SNNTorchModel`** integration.
  - Records input, hidden, and readout spike tensors at every simulation timestep for sparsity and SynOps measurement.

---

## 4. Spiking SSM Baseline Adapter

Implemented in [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py), adapted from the official MIT-licensed **SpikingSSMs** repository (`shenshuaijie/SDN`; Shen et al., AAAI 2025):
- Uses `S4DKernel` (Vandermonde + `torch.fft.rfft`/`irfft` causal convolution) + `SS4DBlock` (`Conv1d` + `GLU` channel mixing).
- Supports both `SDNNeuron` (parallel Surrogate Dynamic Network membrane predictor loaded from official TorchScript checkpoint `mem_pred_d8k8_125.pkl`) and `BPTTNeuron` (sequential reset LIF reference), with `piecewise_quadratic_surrogate`.
- Records binary output spikes of every `SS4DBlock` (`ssm_layer_k`) for spike sparsity and hybrid AC/MAC SynOps accounting.
