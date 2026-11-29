# Research Gap Analysis and Matrix — Phase 0

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Task 3  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Evidence Classification Taxonomy

Every gap and limitation documented below is grounded in the Phase 0 literature review ([master-bibliography.bib](file:///d:/neuromorphic-representation-learning/research/literature-review/master-bibliography.bib)) and explicitly classified into one of four epistemic categories:

1. **Established limitation** — Widely demonstrated and documented across peer-reviewed literature.
2. **Partially addressed problem** — Targeted by recent methods with measurable progress, but solved only under restrictive assumptions (e.g., dense tensors, GPU-only training, or small datasets).
3. **Open research question** — Insufficient or conflicting empirical evidence in existing literature; requires controlled experimentation.
4. **Potential novel research direction** — Unexplored or under-explored synthesis emerging directly from cross-stream literature gaps.

---

## 2. Core Structured Comparison Matrix (`Method × Task × Hardware`)

| Research Method | Task | Hardware | Strengths | Limitations | Identified Gap |
|---|---|---|---|---|---|
| **Fixed-window Event Frames / Voxel Grids** (Zhu et al., 2019; Tonic `ToFrame`/`ToVoxelGrid`) | DVS optical flow, gesture/object classification, SHD/SSC binning | GPU (dense CNN/ViT); poor fit for async Loihi 2 / SpiNNaker2 | Drop-in compatibility with standard CNNs/Transformers; simple tensor batching | Discards sub-window timing (frames) or forces dense $B \times H \times W$ tensors; degrades under variable event rates | **Gap #1, #2, #3:** Information loss from fixed temporal windows and destruction of event sparsity |
| **Time Surfaces / HOTS** (Lagorce et al., 2017) | Event digit/object recognition (N-MNIST, Poker-DVS) | Event-driven CPU simulation | Preserves local asynchronous temporal order via exponential decay | Hand-crafted decay $\tau$; unsupervised clustering fails to scale to complex sequence tasks | **Gap #1, #2:** Lack of task-aligned, end-to-end learnable sparse spike tokens |
| **Event Spike Tensor (EST)** (Gehrig et al., 2019) | Event object recognition & optical flow (N-Cars, MVSEC) | GPU (dense grid CNN) | End-to-end learnable temporal kernel outperforms hand-crafted bins | Projects back into dense 4D fixed-window grid; non-spiking MLP kernel | **Gap #1, #4, #7:** Learned front-end exists only for dense GPUs, not sparse neuromorphic tokens |
| **Matrix-LSTM** (Cannici et al., 2020) | Event classification (N-Cars, N-Caltech101, ASL-DVS) | GPU only | Captures sequential multi-event dynamics per spatial pixel | Continuous LSTM gates/tanh/sigmoid; dense 2D readout; high MAC cost | **Gap #1, #4, #7:** Stateful front-ends remain non-spiking and hardware-incompatible |
| **Sparse Event Transformer (EvT / EvT+)** (Sabater et al., 2022/2023) | Event vision classification & detection (DVS128, 1Mpx) | GPU Transformer | Drops inactive patches, cutting FLOPs significantly | Fixed time-slice patch grouping; non-spiking $O(N_{\text{tok}}^2)$ attention | **Gap #2, #3, #4:** Sparse spatial tokens still rely on fixed slices and non-spiking attention |
| **Recurrent LIF / ALIF SNNs + SG-BPTT** (Bellec et al., 2018; Yin et al., 2021) | SHD, SSC, sMNIST, TIMIT, DVS Gesture | GPU sim; adaptable to Loihi 2 / SpiNNaker2 | Sparse spiking communication; ALIF adaptation captures multi-hundred-ms memory | Sequential BPTT requires $O(T)$ memory; impractical above $T \sim 10^3$ microsecond bins | **Gap #2, #5:** Training instability and $O(T)$ bottleneck on microsecond-scale sequences |
| **Balanced Resonate-and-Fire (BRF)** (Higuchi et al., 2024) | Sequence classification (sMNIST, psMNIST, SHD, ECG) | GPU sim; microcode-compatible (Loihi 2 / SpiNNaker2) | Frequency-selective resonance + stable refractory dynamics + sparse spikes | 3D state footprint per neuron; still trained offline via BPTT | **Gap #1, #4:** Under-explored as a learnable spectral tokenizer feeding downstream SSMs |
| **Spikformer / Spike-driven Transformer V1–V2** (Zhou et al., 2023; Yao et al., 2023/2024) | ImageNet, CIFAR10-DVS, DVS128, detection | GPU sim (theoretical AC energy) | Eliminates softmax and (in V2) MACs via spike-driven attention | Uses dense conv patch-splitting (`T=4..16`); unproven on long-horizon sequences | **Gap #4, #5:** Relies on frame-based SPS front-end; untested at long temporal sequence scale |
| **SpikeGPT / SpikeLLM** (Zhu et al., 2023; Xing et al., 2024) | Text language modelling (WikiText, Enwik8, MMLU) | GPU clusters | Linear inference (SpikeGPT); scales to 70B via saliency (SpikeLLM) | Assumes pre-tokenized BPE text; multi-bit/step bursts exceed edge chip SRAM | **Gap #1, #7:** Text BPE front-end assumed; incompatible with edge sensory spike streams & SRAM |
| **Continuous Event SSMs (S5 / Event-SSM)** (Schöne et al., 2024; Zubić et al., 2024) | SHD, SSC, Prophesee Gen1 / 1Mpx | GPU simulation | Variable-$\Delta t$ time-domain scan handles irregular event timing | Continuous dense activations or dense CNN spatial front-ends; not on-chip SNNs | **Gap #4, #7:** Not spiking/quantized for Loihi 2 or SpiNNaker2 SRAM/MAC limits |
| **Spiking SSMs (Binary-S4D, SpikingSSMs, SPikE-SSM, P-SpikeSSM)** (Stan & Rhodes, 2024; Shen et al., 2025; Zhong et al., 2026; Bal & Sengupta, 2024) | LRA (to 16k steps), sMNIST, WikiText-103 | GPU simulation | Parallel $O(T \log T)$ training; ~90% spike sparsity; solves long sequences | Lacks raw microsecond spike-to-token front-ends; SDN/reset gaps; unvalidated on real silicon | **Gap #1, #4, #7:** Missing sensory front-end and physical Loihi 2 / SpiNNaker2 verification |
| **e-prop** (Bellec et al., 2020) | TIMIT, delayed working memory, control | Neuromorphic-compatible ($O(1)$ time memory) | Causal forward-only eligibility traces; hardware-friendly time complexity | Truncates future cross-neuron gradients; $O(N^2)$ per-synapse trace memory | **Gap #5, #6:** Accuracy gap on deep hierarchical long sequences; trace memory cost |
| **Predictive Coding / Free-Energy Local Learning (PCN, NGC, SpNCN)** (Whittington & Bogacz, 2017; Ororbia, 2023; N'dri et al., 2025) | MNIST-family, continual learning streams | CPU/GPU sim (`ngc-learn`); neuromorphic-aligned concept | Purely local Hebbian plasticity; strong continual learning stability | Iterative inference settling overhead; unproven on long-range sequence benchmarks | **Gap #6:** Limited evidence for free-energy local learning at sequence-modelling scale |
| **Full-Density Microcircuit & NeuroBench Baselines** (Senk et al., 2025/2026; Yik et al., 2025) | Cortical microcircuits; Motor, Continual, 1Mpx, Chaotic TS | SpiNNaker/2, Loihi 2, BrainScaleS, GPU/CPU | Exposes real NoC routing, SRAM, $q_{\text{RTF}}$, $E_{\text{syn}}$, and SynOps costs | Cortical race lacks ML tasks; NeuroBench lacks dedicated spike-tokenizer benchmark | **Gap #7, #8:** Lack of standardized end-to-end representation + hardware co-design guidelines |

---

## 3. Extended Multi-Dimensional Technical Comparison

| Dimension | Fixed-Window Encoders (`ToFrame`/`VoxelGrid`) | Learned Dense Event Front-Ends (`EST`/`Matrix-LSTM`) | Spiking Transformers (`Spikformer`/`SpikeGPT`) | Spiking SSMs (`Binary-S4D`/`SpikingSSMs`) | Local / Free-Energy Learners (`e-prop`/`SpNCN`) |
|---|---|---|---|---|---|
| **Data Modalities** | DVS vision, cochlear spikes (SHD/SSC) | Event cameras (N-Cars, MVSEC, ASL-DVS) | RGB vision, BPE text, binned DVS | LRA sequences, sMNIST, audio/text | Static images, continual streams, short TIMIT |
| **Temporal Representation** | Fixed $\Delta T$ histogram or $B$-bin voxel | Continuous timestamp MLP or pixel LSTM | Repeated static frames or discrete BPE steps | Regular discrete timesteps / variable-$\Delta t$ (S5) | Discrete timestep membrane/error states |
| **Embedding Approach** | Hand-crafted spatial rasterization | Dense 2D/4D grid feature maps | Dense conv SPS or lookup embedding table | Linear projection / conv front-end | Direct pixel or shallow spike projection |
| **Sequence Architecture** | Downstream CNN / RNN | Downstream ResNet / CNN | SSA / SDSA / Spiking RWKV | Diagonal S4D / S5 / SDN-SSM | Shallow recurrent LIF/ALIF or hierarchical PC |
| **Learning Algorithm** | Standard BP / SG-BPTT | End-to-end BP (float) | SG-BPTT / ANN-to-SNN distillation | Parallel FFT / associative scan + SG | Eligibility traces / local Hebbian error minimization |
| **Hardware Compatibility** | Poor (destroys sparsity, floods NoC) | Poor (non-spiking float MLP/LSTM) | Low–Moderate (dense residual/token MatMuls) | Moderate–High (LTI diag maps to Exp/MACs; unverified) | High conceptually (local updates); trace SRAM cost |
| **Computational Complexity** | $O(T_{\text{bins}} \cdot H \cdot W)$ dense | $O(N_{\text{ev}} + H \cdot W \cdot d)$ | $O(N_{\text{tok}}^2 d)$ (SSA) or $O(N_{\text{tok}} d)$ (SDSA/RWKV) | $O(T \log T)$ train; $O(1)$ per-step inference | $O(1)$ temporal memory (`e-prop`); $O(K)$ settle (`PCN`) |
| **Energy Efficiency** | Low (dense activation inflation) | Low (dense FP32 MACs) | Moderate–High (AC-only SDSA, short $T$) | High theoretically (~90% sparsity) | High potential on-chip (no BPTT storage) |
| **Unresolved Questions** | Optimal adaptive vs. fixed windowing | Can learned front-ends emit *sparse spike tokens*? | How do spiking attentions behave at $T > 10^3$? | How do Spiking SSMs perform on raw event tokens & real silicon? | Can free-energy learning scale to long sequences? |

---

## 4. Detailed Analysis of the Eight Core Research Gaps

### Gap 1: Lack of General-Purpose Spatio-Temporal Embedding Methods for Neuromorphic Systems
- **Classification:** **Established limitation** (with **Potential novel research direction** in unified event tokenizers).
- **Supporting Literature:** Gallego et al. (2022) and Auge et al. (2021) document the fragmentation of ad-hoc event encodings; Cramer et al. (2020) and `Tonic` (Lenz et al., 2021) rely on dataset-specific hand-tuned binning, while learned methods like EST (Gehrig et al., 2019) and Matrix-LSTM (Cannici et al., 2020) remain vision-specific dense tensor generators rather than general-purpose neuromorphic tokenizers.
- **Implication:** Neuromorphic AI lacks a universal, modality-agnostic front-end equivalent to BPE/ViT-patches/Mel-spectrograms that converts asynchronous spike events into compact representations consumable by downstream sequence models.

### Gap 2: Difficulty Translating Microsecond Spike Events into Meaningful Tokens
- **Classification:** **Open research question** / **Partially addressed problem**.
- **Supporting Literature:** DVS sensors emit events at ~15 $\mu\text{s}$ latency (Lichtsteiner et al., 2008) and cochlea models at sub-millisecond resolution (Cramer et al., 2020). Direct simulation at native resolution creates $10^4\text{–}10^5$ steps per second, causing BPTT memory blow-up and gradient decay (Neftci et al., 2019; Stan & Rhodes, 2024). EvT+ (Sabater et al., 2023) addresses spatial sparsity via active patch tokens, and Yoon (2017) models $\Sigma\Delta$ event coding, yet neither establishes how to dynamically segment irregular microsecond bursts into semantically meaningful, multi-scale tokens.
- **Implication:** Bridging microsecond physical spike arrival to higher-level semantic token timescales without losing sub-millisecond cues (e.g., inter-aural / onset timing or fast motion edges) remains unsolved.

### Gap 3: Information Loss Caused by Fixed-Window Temporal Encoding
- **Classification:** **Established limitation**.
- **Supporting Literature:** Zhu et al. (2019), Gehrig et al. (2019), Auge et al. (2021), and Schöne et al. (2024) all show that fixed-duration binning ($\Delta T$) creates motion blur/aliasing during high event-rate bursts and produces empty/redundant frames during quiescent intervals, breaking frequency generalization when temporal resolution changes.
- **Implication:** Fixed-rate windows decouple computation from physical scene dynamics—violating the core event-driven premise of neuromorphic engineering and creating an artificial ceiling on accuracy–sparsity trade-offs.

### Gap 4: Limited Integration Between Embedding Methods and Sequence Modelling
- **Classification:** **Partially addressed problem** / **Potential novel research direction**.
- **Supporting Literature:** Stream 1 learned encoders (EST, Matrix-LSTM) feed dense CNNs rather than spiking sequence models; Stream 2 sequence models (Spikformer, SpikeGPT, Binary-S4D, SpikingSSMs) rely on naive convolutional patch splitting, BPE text tokens, or pre-binned inputs. Even event-SSM works (Zubić et al., 2024; Schöne et al., 2024) either retain dense CNN spatial front-ends or non-spiking states.
- **Implication:** End-to-end co-optimization of *sparse, event-driven spatio-temporal tokenizers* jointly with *spiking sequence backbones* (especially Spiking SSMs) is largely unexplored.

### Gap 5: Challenges in Training Long-Sequence Spiking Networks
- **Classification:** **Partially addressed problem** (classical BPTT limitation is an **Established limitation**; scaling spiking SSMs to raw sensory streams remains an **Open research question**).
- **Supporting Literature:** Vanilla LIF SG-BPTT suffers $O(T)$ memory scaling and gradient decay (Neftci et al., 2019; Bellec et al., 2018). Parallel Spiking SSMs (Stan & Rhodes, 2024; Shen et al., 2025; Zhong et al., 2026) partially resolve $O(T)$ bottlenecks via FFT/associative scans (`LRA`), yet rely either on dropping neuronal reset (`Binary-S4D`) or auxiliary Surrogate Dynamic Networks (`SpikingSSMs`), and have not been systematically tested on multi-scale asynchronous event streams.
- **Implication:** Sequence length compression via meaningful front-end tokenization plus parallelizable SSM recurrence offers a synergistic path that requires controlled empirical disentanglement.

### Gap 6: Limited Evidence for Free-Energy-Based Local Learning at Sequence-Modelling Scale
- **Classification:** **Open research question** (lack of scale evidence is an **Established limitation** in current surveys).
- **Supporting Literature:** Whittington & Bogacz (2017) proved local Hebbian PC approximates BP on static MLPs; Ororbia (2023) demonstrated continual learning on MNIST-family streams; Millidge et al. (2022), Salvatori et al. (2026), and N'dri et al. (2025) explicitly note that predictive coding and spiking predictive coding face inference-settling latency bottlenecks and lack convincing results on long-range sequence benchmarks (SHD, SSC, LRA, 1Mpx) compared to SG-BPTT or SSMs.
- **Implication:** Free-energy local learning cannot be assumed competitive at sequence scale; rigorous side-by-side comparison against SG-BPTT and e-prop on tokenized sequences is required (Hypothesis H4).

### Gap 7: Differences Between Simulated and Real Hardware Performance
- **Classification:** **Established limitation**.
- **Supporting Literature:** Davies et al. (2021) demonstrated that naive SynOp/rate-coded projections overestimate Loihi gains when spike traffic or memory access saturates NoC bandwidth; Senk et al. (2025/2026) showed that realistic full-density workloads expose SRAM, routing, and real-time bottlenecks absent in downscaled simulations; Pedersen et al. (2024, NIR) documented numerical divergences from discretization (`dt`), fixed-point arithmetic (INT8/16 on SpiNNaker2; Gonzalez et al., 2024), and reset conventions.
- **Implication:** GPU-simulated accuracy and theoretical SynOp counts are necessary but insufficient; hardware-aware quantization, SRAM budgeting, and NeuroBench System-Track validation on Loihi 2 / SpiNNaker2 are mandatory.

### Gap 8: Lack of Standardised Algorithm–Hardware Design Guidelines
- **Classification:** **Open research question** / **Potential novel research direction**.
- **Supporting Literature:** While Yik et al. (2025, NeuroBench) standardize *metrics* across Algorithm and System tracks, and Senk et al. (2025/2026) formalize system benchmarking guidelines ($q_{\text{RTF}}, E_{\text{syn}}$), the field lacks prescriptive co-design rules specifying how front-end token dimensionality, spike/graded payload precision, sequence state size, and learning locality jointly trade off against SRAM limits, MAC/Exp accelerators, and NoC packet bandwidth across SpiNNaker2 and Loihi 2.
- **Implication:** Closing Gaps 1–7 within a NeuroBench-aligned co-design methodology creates a direct pathway toward actionable algorithm–hardware guidelines in later phases.
