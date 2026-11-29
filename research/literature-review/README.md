# Literature Review Index & Consolidated Paper Comparison

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Systematic Literature Review  

---

## 1. Organization of Literature Review

- [spiking-neuron-models.md](file:///d:/neuromorphic-representation-learning/research/literature-review/spiking-neuron-models.md) — LIF, ALIF, Resonate-and-Fire (RF), Balanced Resonate-and-Fire (BRF).
- [stream-1-spatiotemporal-embeddings.md](file:///d:/neuromorphic-representation-learning/research/literature-review/stream-1-spatiotemporal-embeddings.md) — DVS sensing, spike coding, Sigma-Delta modulation, time surfaces (HOTS), voxel grids, EST, Matrix-LSTM, and sparse Event Transformers.
- [stream-2-sequence-modelling.md](file:///d:/neuromorphic-representation-learning/research/literature-review/stream-2-sequence-modelling.md) — Spiking Transformers (Spikformer, Spike-driven Transformer, SpikeGPT, SpikeLLM), SSMs (S4, S5, Mamba), Event SSMs, and Spiking SSMs (Binary-S4D, SpikeS4, P-SpikeSSM, SpikingSSMs, SPikE-SSM, SpikMamba, SpikingMamba).
- [learning-methods.md](file:///d:/neuromorphic-representation-learning/research/literature-review/learning-methods.md) — Surrogate-gradient BPTT, STBP, SLAYER, e-prop, predictive coding, Free-Energy Principle, and Neural Generative Coding.
- [stream-3-neuromorphic-hardware.md](file:///d:/neuromorphic-representation-learning/research/literature-review/stream-3-neuromorphic-hardware.md) — Intel Loihi/Loihi 2, SpiNNaker2, Senk et al. (2025/2026) anchor benchmark race, and NIR interoperability.
- [benchmarking-and-evaluation.md](file:///d:/neuromorphic-representation-learning/research/literature-review/benchmarking-and-evaluation.md) — NeuroBench (Yik et al., 2025) anchor framework, SHD/SSC/1Mpx benchmarks, and PyTorch SNN frameworks (`snnTorch`, `SpikingJelly`, `Norse`, `Tonic`).
- [master-bibliography.bib](file:///d:/neuromorphic-representation-learning/research/literature-review/master-bibliography.bib) — Verified BibTeX bibliography (40 entries).

---

## 2. Consolidated Research Paper Comparison Table

> **Verification Scope:** Every row below reflects verified bibliographic metadata and published abstracts/summaries. Detailed full-text numerical tables are noted as unparsed where full PDFs were not retrieved.

| Paper | Year | Stream / Focus | Core Mechanism | Modalities / Datasets | Target Hardware | Key Limitation Relevant to Project |
|---|---|---|---|---|---|---|
| **Lapicque** (Brunel & van Rossum trans.) | 1907/2007 | Neuron | First-order RC leaky integrator + hard threshold | Biological nerve recordings | Native on Loihi, SpiNNaker | Single exponential decay $\tau_m$; poor long-horizon memory |
| **Maass** | 1997 | Theory / Neuron | Temporal spike-timing circuit complexity | Theoretical constructions | Conceptual neuromorphic | Idealized noiseless timing; no gradient learning rule |
| **Gerstner & Kistler** | 2002 | Neuron | Spike Response Model (SRM), coding, STDP | Computational neuroscience | General theory | Pre-deep-learning; no end-to-end gradient training |
| **Bellec et al. (LSNN / ALIF)** | 2018 | Neuron / Sequence | Slow adaptive firing threshold $\tau_a$ + SG-BPTT | sMNIST, TIMIT, delayed memory | GPU sim (adaptable to Loihi 2/SpiNNaker2) | Extra state memory per neuron; still requires BPTT |
| **Yin, Corradi & Bohté** | 2021 | Neuron / Sequence | Learnable $(\tau_m, \tau_a)$ ALIF + Multi-Gaussian SG | sMNIST, SHD, SSC, ECG, DVS | GPU sim + SynOps analysis | Relies on BPTT; heterogeneous $\tau$ complicates quantization |
| **Izhikevich (RF)** | 2001 | Neuron | 2D complex linear damped oscillator | Synthetic pulse trains | Loihi 2 resonator demos | Discretization instability and post-spike burstiness |
| **Higuchi et al. (BRF)** | 2024 | Neuron | Divergence-free RF + smooth refractory reset | sMNIST, psMNIST, SHD, ECG | GPU sim (microcode-compatible) | 3D state overhead; still uses BPTT |
| **Lichtsteiner et al. (DVS128)** | 2008 | Stream 1 (Sensor) | Asynchronous log-intensity temporal contrast AER | Hardware sensor metrics | Custom mixed-signal CMOS | Raw AER streams lack semantic token abstraction |
| **Gallego et al.** | 2022 | Stream 1 (Survey) | Taxonomy of event representations & vision pipelines | DVS128, N-MNIST, MVSEC, 1Mpx | DVS + neuromorphic chips | Predates Transformer/SSM tokenization era |
| **Auge et al.** | 2021 | Stream 1 (Encoding) | Rate, TTFS, phase, burst, BSA/delta encoding survey | Signals, ECG, audio | Software sim | Covers signal→spike, not spike→token embeddings |
| **Yoon / Nair & Indiveri** | 2017/2019 | Stream 1 (Coding) | Asynchronous pulse Sigma-Delta modulation | Continuous waveforms | Mixed-signal CMOS / Loihi 2 | Channel-wise only; no cross-channel spatio-temporal tokens |
| **Lagorce et al. (HOTS)** | 2017 | Stream 1 (Surface) | Hierarchical unsupervised exponential time surfaces | N-MNIST, POKER-DVS | Event-driven CPU sim | Hand-crafted decays; unsupervised clustering lacks task alignment |
| **Zhu et al. (Voxel Grid)** | 2019 | Stream 1 (Dense) | Fixed-$\Delta T$ bilinear temporal voxel binning | MVSEC | GPU CNN | Destroys sparsity; fixed window loses burst/slow-motion fidelity |
| **Gehrig et al. (EST)** | 2019 | Stream 1 (Learned) | End-to-end MLP temporal kernel on normalized events | N-Cars, N-Caltech101, MVSEC | GPU CNN | Outputs dense 4D fixed-window tensor; not neuromorphic |
| **Cannici et al. (Matrix-LSTM)** | 2020 | Stream 1 (Recurrent) | Per-pixel shared LSTM recurrence over event stream | N-Cars, N-Caltech101, ASL-DVS | GPU | Heavy non-spiking LSTM gates; dense 2D readout |
| **Sabater et al. (EvT / EvT+)** | 2022/2023 | Stream 1 (Tokens) | Sparse active spatio-temporal patch tokenization | DVS128, ASL-DVS, N-Cars, 1Mpx | GPU Transformer | Fixed time-slice grouping; non-spiking $O(N^2)$ attention |
| **Neftci et al.** | 2019 | Learning | Surrogate gradient BPTT formalization | MNIST, N-MNIST | GPU sim | $O(T)$ memory; non-local in space/time |
| **Zenke & Vogels** | 2021 | Learning | Empirical invariance across surrogate gradient shapes | F-MNIST, SHD, Randman | GPU sim | Does not resolve BPTT $O(T)$ bottleneck |
| **Wu et al. (STBP)** | 2018 | Learning | Spatio-temporal domain BPTT for iterative LIF | MNIST, N-MNIST | GPU sim | $O(L \cdot T)$ unrolling; offline training only |
| **Shrestha & Orchard (SLAYER)** | 2018 | Learning | Temporal credit assignment + learnable axonal delays | N-MNIST, DVS128, TIDIGITS | GPU CUDA (`lava-dl`) | Non-local offline backpropagation |
| **Bellec et al. (e-prop)** | 2020 | Learning | Causal eligibility traces × broadcast learning signal | TIMIT, delayed memory, control | Neuromorphic-friendly | Truncates cross-neuron future Jacobian; $O(N^2)$ trace memory |
| **Rao & Ballard** | 1999 | Learning (PC) | Hierarchical prediction & residual error feedback | Natural image patches | Theory / sim | Continuous rate model; iterative settling |
| **Friston** | 2010 | Learning (FEP) | Variational free-energy minimization | Theory synthesis | Conceptual | Scaling to high-dim discrete spike sequences unproven |
| **Whittington & Bogacz** | 2017 | Learning (PCN) | Local Hebbian predictive coding approximates BP | MNIST, synthetic | Software sim | Multi-step settling overhead; static tasks only |
| **Millidge et al. / Salvatori et al.** | 2022/2026 | Learning (PC Survey) | Deep/graph predictive coding scaling analysis | Classification, continual | GPU sim | Settling latency & scaling to long sequences remain open |
| **Ororbia & Kifer / Ororbia / N'dri et al.** | 2022–2026 | Learning (Spiking PC) | Neural Generative Coding & Spiking PCN | Continual MNIST-family streams | `ngc-learn` | Unproven on long-range sequence/event benchmarks |
| **Zhou et al. (Spikformer)** | 2023 | Stream 2 (Transf.) | Softmax-free Spiking Self-Attention (SSA) + SPS | ImageNet, CIFAR, DVS128, CIFAR10-DVS | GPU sim | Dense conv frame front-end (`T=4..16`); MACs in residuals |
| **Yao et al. (Spike-driven Transf. V1/V2)** | 2023/2024 | Stream 2 (Transf.) | AC-only binary-mask SDSA | ImageNet, COCO, ADE20K, DVS | GPU sim | Short timesteps (`T=4`); lacks long-sequence evaluation |
| **Zhu et al. (SpikeGPT)** | 2023 | Stream 2 (Linear Attn) | Spiking RWKV linear-complexity sequence model | Enwik8, WikiText, GLUE | GPU sim | Requires pre-tokenized BPE text; slow sequential training |
| **Xing et al. (SpikeLLM)** | 2024 | Stream 2 (LLM) | Saliency-based spiking quantization (7B–70B) | WikiText-2, C4, MMLU | GPU cluster | Post-training LLM quantization; incompatible with edge SRAM |
| **Gu, Goel & Ré (S4)** | 2022 | Stream 2 (SSM) | HiPPO DPLR SSM with $O(T\log T)$ FFT conv | LRA (incl. Path-X), Speech, WikiText | GPU | Continuous non-spiking activations; LTI dynamics |
| **Smith et al. (S5)** | 2023 | Stream 2 (SSM) | Diagonal MIMO SSM with time-domain parallel scan | LRA, Speech Commands, sMNIST | GPU / TPU | Continuous non-spiking activations; LTI |
| **Gu & Dao (Mamba)** | 2024 | Stream 2 (SSM) | Input-selective $(Δ, B, C)$ S6 scan | Pile, DNA, Audio | GPU SRAM scan | Heavy dense MACs & SiLU gates challenge neuromorphic silicon |
| **Schöne et al. / Zubić et al.** | 2024 | Stream 2 (Event SSM) | Variable-$\Delta t$ continuous S5 / Conv-SSM for events | SHD, SSC, Gen1, 1Mpx | GPU sim | Continuous states / dense CNN front-ends; not on-chip SNN |
| **Stan & Rhodes (Binary-S4D)** | 2024 | Stream 2 (Spiking SSM) | Binary spiking nonlinearity on S4D + feature mixer | LRA, sMNIST/psMNIST | GPU sim | Bypasses neuronal reset dynamics; lacks raw event tokenizer |
| **Du et al. (SpikeS4)** | 2024 | Stream 2 (Spiking SSM) | Spiking S4 encoder–decoder for speech | Monaural speech enhancement | GPU sim | Standard spectral audio front-end |
| **Bal & Sengupta (P-SpikeSSM)** | 2024 | Stream 2 (Spiking SSM) | Probabilistic spiking emission inside SSM | LRA, sequence tasks | GPU sim | Stochastic PRNG overhead; no event-camera tokenizer |
| **Shen et al. / Zhong et al. (SpikingSSMs / SPikE-SSM)** | 2024–2026 | Stream 2 (Spiking SSM) | Surrogate Dynamic Network (SDN) for parallel reset SSM | LRA (~90% sparsity), WikiText-103 | GPU sim | Auxiliary SDN approximation; no sensory tokenizer or chip validation |
| **Chen et al. / Huang et al. (SpikMamba / SpikingMamba)** | 2024/2025 | Stream 2 (Spiking SSM) | SNN + Mamba selective scan / distillation | Event action recog. / LLMs | GPU sim | Selective projections incur heavy MAC overhead on silicon |
| **Davies et al. / Orchard et al. (Loihi / Loihi 2)** | 2021/2022 | Stream 3 (Hardware) | Async NeuroCores, programmable microcode, graded spikes | Event perception, STFT resonators, QUBO | Intel Loihi / Loihi 2 | Strict on-chip SRAM limits; fixed-point only; INRC gated |
| **Gonzalez et al. (SpiNNaker2)** | 2024 | Stream 3 (Hardware) | 153 ARM M4F, 19MB SRAM, 2GB DRAM, 8/16b MAC + Exp/Log | EGRU, EventProp, hybrid SNN/ANN | SpiNNaker2 / SpiNNcloud | Fixed-point MACs; DRAM energy penalty if SRAM exceeded |
| **Senk et al. (Anchor #1)** | 2025/2026 | Stream 3 (Benchmark) | Full-density cortical microcircuit race ($q_{\text{RTF}}, E_{\text{syn}}$) | Potjans–Diesmann $1\text{ mm}^2$ cortex | SpiNNaker/2, Loihi, BrainScaleS, GPU | Biological spontaneous activity only; no ML representation tasks |
| **Yik et al. (NeuroBench, Anchor #2)** | 2025 | Benchmarking | Dual-track Algo (Footprint, Sparsity, SynOps) + System | Continual, 1Mpx, Motor, Chaotic TS | CPU, GPU, Loihi 2, SpiNNaker2 | Lacks dedicated spike-to-token embedding front-end benchmark |
| **Pedersen et al. (NIR)** | 2024 | Stream 3 (IR) | Unified continuous-time neuromorphic graph IR | Cross-platform CNN/RNN/SNN | SpiNNaker2, Loihi, Speck, Xylo | Custom SSM/ALIF/tokenizer blocks not yet standardized |
| **Eshraghian / Fang / Pehle / Lenz** | 2021–2023 | Software | PyTorch SNN libraries (`snnTorch`, `SpikingJelly`, `Norse`) & `Tonic` | Standard neuromorphic datasets | CPU/GPU/NIR | `Tonic` provides fixed frames/voxels, not learned event tokens |
