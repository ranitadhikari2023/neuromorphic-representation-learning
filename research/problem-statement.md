# Research Problem Statement — Neuromorphic Representation Learning

**Project:** Neuromorphic Representation Learning  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Document Status:** Phase 0 Deliverable (Literature-Grounded Problem Formulation)  

---

## 1. Research Background

Modern artificial intelligence has converged on a remarkably uniform architectural pipeline across vision, language, audio, and multimodal domains:

$$\text{Raw Sensory Data} \longrightarrow \text{Tokenisation / Front-End Embedding} \longrightarrow \text{Token Sequence} \longrightarrow \text{Sequence Backbone (Transformer / SSM)}$$

In natural language processing, byte-pair encoding (BPE) and subword embeddings map discrete character streams into dense semantic tokens. In computer vision and audio, patch embeddings, learned convolutional stems, and log-Mel spectrograms transform high-dimensional continuous grids into compact, information-dense token sequences. Once raw data are compressed into meaningful tokens, downstream sequence backbones—such as Transformers and Structured State Space Models (SSMs; Gu et al., 2022; Smith et al., 2023; Gu & Dao, 2024)—can model long-range dependencies across thousands of steps with well-characterized compute and memory scaling.

Neuromorphic sensing and computing operate on a fundamentally different physical substrate. Rather than sampling dense synchronous frames at fixed intervals, neuromorphic sensors—such as Dynamic Vision Sensors (DVS; Lichtsteiner et al., 2008) and biologically inspired cochlear models (Cramer et al., 2020)—emit sparse, asynchronous address-event spikes $e_k = (c_k, p_k, t_k)$ triggered only by local signal changes, often with microsecond-scale temporal resolution. Downstream, digital neuromorphic processors such as Intel Loihi 2 (Orchard et al., 2022) and SpiNNaker2 (Gonzalez et al., 2024) execute sparse, event-driven, massively parallel computation inside tight on-chip SRAM and fixed-point arithmetic budgets to achieve ultra-low-energy edge intelligence.

Yet between asynchronous microsecond spike sensors and emerging long-range neuromorphic sequence models lies a critical structural void: **the neuromorphic computing community has not established a principled, hardware-compatible front-end representation paradigm capable of transforming raw asynchronous spike events into meaningful spatio-temporal token embeddings.**

---

## 2. Current State of Neuromorphic Computing

Over the past decade, neuromorphic computing has matured substantially across three axes:

1. **Algorithms and Neuron Dynamics:** Surrogate-gradient backpropagation through time (SG-BPTT; Neftci et al., 2019; Zenke & Vogels, 2021) enabled direct optimization of deep Spiking Neural Networks (SNNs), while Adaptive LIF (ALIF; Bellec et al., 2018; Yin et al., 2021) and Balanced Resonate-and-Fire (BRF; Higuchi et al., 2024) neurons extended temporal memory and frequency selectivity. Recently, Spiking Transformers (Zhou et al., 2023; Yao et al., 2024) and Spiking State Space Models (Stan & Rhodes, 2024; Shen et al., 2025; Zhong et al., 2026) have demonstrated that SNNs can tackle long-range sequence benchmarks.
2. **Hardware Platforms:** First-generation proof-of-concept chips have given way to programmable, scalable architectures. Intel Loihi 2 (`Intel 4` process, 128 NeuroCores, up to 1M neurons, programmable microcode, and up to 32-bit integer graded spikes; Orchard et al., 2022) and SpiNNaker2 (`22nm` FDSOI, 153 ARM Cortex-M4F cores, 19 MB SRAM, 2 GB LPDDR4, 8/16-bit MAC arrays, and Exp/Log hardware accelerators; Gonzalez et al., 2024) remove the rigid binary-LIF constraints of earlier silicon.
3. **Evaluation and Interoperability:** Standardized evaluation frameworks—exemplified by NeuroBench (Yik et al., 2025) and full-density hardware benchmarking methodologies (Senk et al., 2025/2026)—alongside the Neuromorphic Intermediate Representation (NIR; Pedersen et al., 2024) have begun replacing ad-hoc accuracy-only comparisons with dual-track algorithmic complexity and physical hardware metrics.

Despite these advances, real-world neuromorphic edge deployments remain narrow, and bridging raw sensor event streams to scalable sequence intelligence remains brittle.

---

## 3. Limitations of Existing Neuromorphic Representation Methods

Current approaches to preparing spike-event data for neural processing fall into three broad categories, each exhibiting documented structural limitations (Gallego et al., 2022; Auge et al., 2021):

- **Fixed-Window Frame and Voxel Binning:** The dominant engineering practice groups asynchronous events into fixed temporal slices $\Delta T$ to construct 2D event histograms or 3D bilinear voxel grids (Zhu et al., 2019; standard transforms in `Tonic`, Lenz et al., 2021). Fixed windows introduce an irreconcilable dilemma: coarse $\Delta T$ destroys fine sub-millisecond spike timing and causes motion/onset blur during rapid bursts, whereas fine $\Delta T$ produces sparse, overwhelmingly empty tensors of length $T \sim 10^3\text{–}10^5$ per second, destroying spatial sparsity and inflating downstream MAC/memory cost.
- **Hand-Crafted Event Surfaces:** Exponential time surfaces and hierarchical motifs such as HOTS (Lagorce et al., 2017) preserve local asynchronous timing without fixed frames, but rely on hand-tuned decay constants and unsupervised clustering rules that lack task alignment and degrade on complex real-world sequences.
- **Dense Learned GPU Front-Ends:** End-to-end differentiable event encoders such as Event Spike Tensors (EST; Gehrig et al., 2019) and Matrix-LSTM (Cannici et al., 2020) confirm that *learning* temporal representations significantly improves accuracy over hand-crafted bins. However, both project asynchronous events back into dense floating-point 2D/4D grid tensors and utilize non-spiking MLPs or dense LSTM gates—making them incompatible with sparse, fixed-point neuromorphic silicon. Sparse Event Transformers (EvT+; Sabater et al., 2023) discard inactive spatial patches, yet still group events using fixed time slices and process tokens via non-spiking attention.

---

## 4. The Missing Front-End Problem

In mainstream AI, tokenization is recognized as a first-class architectural layer that dictates downstream context length, inductive bias, and compute efficiency. In neuromorphic computing, by contrast, representation learning has largely been treated as an ad-hoc preprocessing step rather than a co-designed computational stage.

This creates **the missing front-end problem**:
- When researchers evaluate **Stream 2 sequence models** (Spiking Transformers, SpikeGPT, Binary-S4D, SpikingSSMs), they typically bypass raw asynchronous event tokenization—either operating on pre-tokenized BPE text (Zhu et al., 2023; Xing et al., 2024), static repeated image patches (Zhou et al., 2023), benchmark sequences like LRA (Stan & Rhodes, 2024; Shen et al., 2025), or coarsely binned SHD/SSC frames.
- Conversely, when hardware researchers deploy models onto **Stream 3 silicon** (Davies et al., 2021; Senk et al., 2025/2026), dense frame-based front-ends flood on-chip Network-on-Chip (NoC) routers and SRAM buffers, eroding the theoretical energy advantage of downstream sparse spiking computation.

Without a principled, spike-native, hardware-aware front-end layer, neuromorphic sequence models remain disconnected from the asynchronous physical streams they are designed to process.

---

## 5. Temporal Scale Bridging: Spikes, Tokens, and Sequences

A central scientific challenge in neuromorphic representation learning is bridging three distinct temporal scales:

1. **Level 1 — Individual Spike Events ($\mu\text{s}$ to sub-$\text{ms}$):** Raw asynchronous tuples $(c_k, p_k, t_k)$ driven by microsecond sensory contrast or cochlear zero-crossings. At this scale, individual spikes carry minimal semantic content in isolation, and dense time-step discretization produces sequence lengths too long for conventional recurrent credit assignment.
2. **Level 2 — Spatio-Temporal Token Embeddings ($\text{ms}$ to event-triggered adaptive horizons):** Compact, structured representations summarizing local spatio-temporal neighborhoods, inter-spike intervals, phase/frequency content, or prediction residuals. Crucially, tokens need not be emitted at a fixed clock rate; asynchronous delta/sigma-delta principles (Yoon, 2017) and graded event packets (Loihi 2) suggest **event-driven token emission**, where tokens are generated only when accumulated local change or surprise crosses an adaptive threshold.
3. **Level 3 — Long-Range Sequence Modelling ($\text{100 ms}$ to minutes):** Integrating streams of spatio-temporal tokens across long horizons to perform classification, detection, forecasting, or continual adaptation.

Bridging Level 1 → Level 2 → Level 3 requires preserving fine timing cues across the Level 1→2 compression boundary while reducing sequence length and spike traffic by orders of magnitude before Level 3 sequence processing.

---

## 6. Limitations of Current Sequence-Modelling Approaches

Even given intermediate tokens, existing neuromorphic sequence-modelling paradigms face sharp trade-offs across accuracy, trainability, and biological/hardware plausibility:

- **Recurrent SNNs with SG-BPTT:** Standard LIF/ALIF networks trained via SG-BPTT (Bellec et al., 2018; Yin et al., 2021) require $O(T)$ memory storage for backward unrolling and struggle to propagate credit beyond roughly $10^3$ discrete steps.
- **Spiking Transformers:** Spikformer and Spike-driven Transformer V1/V2 (Zhou et al., 2023; Yao et al., 2024) eliminate softmax and MACs in attention, yet have been validated primarily on short spatial timesteps ($T=4\text{–}16$) rather than long temporal event streams, and still incur all-to-all token mixing overheads.
- **Spiking State Space Models (SSMs):** Continuous-time SSMs (S4, S5; Gu et al., 2022; Smith et al., 2023) and their spiking counterparts—Binary-S4D (Stan & Rhodes, 2024), SpikingSSMs (Shen et al., 2025), SPikE-SSM (Zhong et al., 2026), P-SpikeSSM (Bal & Sengupta, 2024), and SpikMamba (Chen et al., 2024)—overcome $O(T)$ training bottlenecks via $O(T \log T)$ FFT/parallel scans while offering $O(1)$ per-step recurrent inference and natural variable-$\Delta t$ event handling (Schöne et al., 2024). However, open questions remain regarding neuronal reset fidelity, selective gating MAC overhead (Mamba), integration with learned sparse event tokenizers, and fixed-point hardware mappability.
- **Local and Free-Energy Learning:** Eligibility-trace methods such as e-prop (Bellec et al., 2020) provide $O(1)$ temporal memory but truncate cross-neuron future gradients and incur $O(N^2)$ synapse trace storage. Predictive coding and free-energy-based local learning (Friston, 2010; Whittington & Bogacz, 2017; Ororbia, 2023; N'dri et al., 2025) offer compelling local plasticity and continual-learning properties, yet recent surveys (Millidge et al., 2022; Salvatori et al., 2026) confirm that empirical evidence at long-range sequence-modelling scale remains scarce and constrained by iterative settling overhead.

---

## 7. Hardware Constraints and Energy Considerations

As demonstrated by Davies et al. (2021) on Loihi and Senk et al. (2025/2026) across full-density cortical benchmarks, algorithmic sparsity on GPU simulators does not automatically translate into physical energy efficiency or real-time latency ($q_{\text{RTF}} \le 1$). Real neuromorphic hardware imposes hard physical boundaries:

- **On-Chip SRAM vs. Off-Chip DRAM:** Intel Loihi 2 (~128 NeuroCores, ~120M synapses in on-chip SRAM) and SpiNNaker2 (19 MB on-chip SRAM, 2 GB external LPDDR4 DRAM) penalize oversized embedding tables, dense attention caches, or large per-synapse plasticity traces with either capacity overflow or costly DRAM energy overheads ($E_{\text{syn}}$ inflation).
- **Fixed-Point Arithmetic:** Both Loihi 2 microcode and SpiNNaker2's 64-unit 8/16-bit MAC + Exp/Log accelerators operate in integer/fixed-point arithmetic. Algorithms assuming FP32 precision, dynamic softmax normalization, or ill-conditioned state matrices risk severe accuracy collapse under quantization.
- **NoC Routing and Packet Bandwidth:** High-rate bursty representations saturate inter-core NoC links. Conversely, **graded spikes** (up to 32-bit payloads on Loihi 2) and hybrid packetized messages (SpiNNaker2) allow compact spatio-temporal tokens to transmit multi-bit semantic content in single sparse events rather than unary spike bursts.

---

## 8. Research Motivation

Uniting **Stream 1 (Spatio-temporal embeddings)**, **Stream 2 (Neuromorphic sequence modelling)**, and **Stream 3 (Hardware co-design)** addresses a high-impact bottleneck for edge AI. Edge applications—including wearable biomedical monitoring, always-on acoustic keyword/speech processing, robotic tactile/event-vision navigation, and autonomous micro-drones—demand sub-watt continuous temporal reasoning directly on sensor streams. Without solving the missing front-end problem under realistic sequence-modelling and silicon constraints, neuromorphic systems will remain either accurate only on toy/pre-binned benchmarks or energy-efficient only on narrow hand-engineered tasks.

---

## 9. Research Objectives

1. **Formalize Spike-to-Token Representation Learning (Stream 1):** Design and evaluate learnable, event-driven spatio-temporal embedding mechanisms (leveraging adaptive spiking dynamics, resonance, and sigma-delta/residual triggers) that bridge microsecond events to compact token streams without fixed-window information loss.
2. **Advance Efficient Spiking Sequence Backbones & Learning Rules (Stream 2):** Evaluate Spiking SSMs (S4D/S5-derived architectures) alongside Spiking Transformers and compare SG-BPTT, e-prop, and free-energy/predictive-coding local learning on tokenized neuromorphic sequences.
3. **Co-Design for Neuromorphic Silicon (Stream 3):** Enforce hardware constraints (fixed-point quantization, on-chip SRAM limits, graded/sparse spike communication, and NeuroBench Algorithm/System metrics) throughout algorithm design, targeting validation on SpiNNaker2 and Intel Loihi 2.

---

## 10. Research Questions

- **RQ1 (Stream 1):** How can asynchronous microsecond spike events be transformed into sparse, event-driven spatio-temporal token embeddings that preserve fine temporal structure while reducing sequence length and spike traffic?
- **RQ2 (Stream 1 → Stream 2):** How do learned event-driven token embeddings compare against conventional fixed-window frames and voxel grids when coupled end-to-end with spiking sequence backbones?
- **RQ3 (Stream 2):** Which spiking sequence architectures—specifically Spiking SSMs vs. Spiking Transformers vs. Adaptive SRNNs—achieve the strongest accuracy–complexity–sparsity trade-off across long-horizon neuromorphic token sequences?
- **RQ4 (Stream 2 — Learning):** How do free-energy-based local learning and eligibility-trace rules (`e-prop`) compare against parallel SSM / SG-BPTT optimization in accuracy, convergence stability, and memory cost at sequence-modelling scale?
- **RQ5 (Stream 3):** What quantization, state-dimension, and token-rate constraints govern faithful, energy-efficient mapping of representation + sequence-modelling pipelines onto SpiNNaker2 and Loihi 2, and where do GPU simulations diverge from physical hardware measurements ($q_{\text{RTF}}$, $E_{\text{syn}}$, latency)?

---

## 11. Proposed Research Direction

Rather than treating spike encoding, sequence modelling, and hardware compilation as isolated stages, this project proposes an integrated **three-level co-design architecture**:

1. **Event-Driven Spatio-Temporal Tokenizer Front-End:** Investigate lightweight stateful spiking/oscillatory/sigma-delta front-end blocks (e.g., heterogeneous ALIF, Balanced Resonate-and-Fire, or local residual predictive-coding units) that accumulate asynchronous spikes in continuous/fine time and emit sparse, quantized (or graded-spike) token embeddings only upon significant temporal or informational change.
2. **Spiking State Space Sequence Backbone:** Feed the resulting token sequence into diagonal/structured Spiking SSM layers (building on S5 variable-$\Delta t$ time-domain formulation and Binary-S4D / SpikingSSM insights), leveraging fixed-point exponential decay factors naturally matched to SpiNNaker2's Exp/Log + MAC accelerators and Loihi 2 microcode.
3. **Comparative Learning & Hardware Validation Loop:** Benchmark end-to-end SG-BPTT / parallel SSM training against local eligibility (`e-prop`) and free-energy predictive-coding updates (for both representation learning and sequence adaptation), evaluated continuously under NeuroBench Algorithm Track metrics and validated on physical SpiNNaker2 / Loihi 2 hardware pending access provisioning.

---

## 12. Expected Research Contributions

Grounded in the Phase 0 gap analysis, subsequent phases of this research aim to deliver:

1. **Empirical Disentanglement of Neuromorphic Front-Ends:** A rigorous, NeuroBench-standardized benchmark quantifying information loss, sparsity, and downstream sequence accuracy across fixed-window, learned dense, and novel event-driven spike tokenizers on temporal neuromorphic datasets (e.g., SHD, SSC, DVS128 Gesture, Gen1).
2. **Integrated Tokenizer + Spiking SSM Architectures:** Principled methods uniting sparse event-driven token generation with long-range Spiking State Space Models, evaluated for both accuracy and SynOps/footprint efficiency.
3. **Sequence-Scale Assessment of Free-Energy Local Learning:** Controlled experimental evidence clarifying where free-energy/predictive-coding local learning succeeds, fails, or complements gradient-based sequence training.
4. **Hardware-Validated Co-Design Guidelines:** Quantitative mapping analyses and empirical simulation-vs-silicon characterizations ($q_{\text{RTF}}$, $E_{\text{syn}}$, SRAM footprint, INT8/16 quantization sensitivity) on SpiNNaker2 and Loihi 2, contributing reproducible baselines and design principles to the neuromorphic community.
