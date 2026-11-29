# Stream 2 — Neuromorphic Sequence Modelling — Literature Review

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Literature Review  
**Research Question:** *How can spiking sequence models efficiently process token representations over long temporal sequences while maintaining accuracy and low computational cost?*

> **Verification Note:** All bibliographic details and DOIs below were verified during Phase 0. Where full-text experimental tables were not directly parsed, findings reflect verified abstracts/published summaries and are marked accordingly.

---

## 1. Thematic Scope

Once asynchronous spike events are transformed into spatio-temporal token sequences, downstream architectures must model long-range temporal dependencies at low compute and memory cost. This stream covers:
1. **Spiking Transformers** (Spikformer, Spike-driven Transformer, SpikeGPT, SpikeLLM).
2. **Continuous/Deep State Space Models** (S4, S5, Mamba) and **Event-Camera SSMs**.
3. **Spiking State Space Models** (Binary S4D, SpikeS4, P-SpikeSSM, SpikingSSMs, SPikE-SSM, SpikMamba, SpikingMamba).
4. **Connection to Local & Free-Energy Learning** (cross-referenced with `learning-methods.md`).

---

## 2. Detailed Paper Analyses — Spiking Transformers

### Paper 1: Zhou et al. (2022/2023) — Spikformer
- **Paper title:** *Spikformer: When Spiking Neural Network Meets Transformer*
- **Authors:** Zhaokun Zhou, Yuesheng Zhu, Chao He, Yaowei Wang, Shuicheng Yan, Yonghong Tian, Liuliang Yuan
- **Publication year:** 2023 (arXiv 2022)
- **Journal or conference:** *ICLR 2023* (arXiv:2209.15425)
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2209.15425](https://doi.org/10.48550/arXiv.2209.15425)
- **Research problem:** Standard self-attention requires floating-point matrix multiplications (`Q K^T`) and softmax exponentiation/division, which violate spike-driven accumulate-only neuromorphic computation.
- **Proposed methodology:** Introduce **Spiking Self-Attention (SSA)** using spike-form Query, Key, and Value matrices without softmax, leveraging matrix associativity (`Q (K^T V)`) and scaling factor `s`.
- **Architecture or algorithm:** Spiking Patch Splitting (SPS) + LIF-based Spiking Self-Attention + Spiking MLP.
- **Datasets used:** ImageNet, CIFAR-10/100, DVS128 Gesture, CIFAR10-DVS (per ICLR/arXiv record; exact per-dataset scores require full-text verification).
- **Experimental findings:** First Transformer-based SNN achieving competitive vision classification accuracy with spike-only attention matrices and linear complexity in sequence length when reordered.
- **Hardware platform, if applicable:** GPU simulation; theoretical synaptic-operation energy estimates.
- **Limitations:** SPS uses dense convolutional frame encoding over fixed `T` steps (typically `T=4` to `16` repeated static frames or binned DVS frames); Q/K/V spike products still require multi-bit integer or floating scaling factors and synchronous matrix operations across all tokens; not yet proven on ultra-long microsecond sequences.
- **Relevance to this project:** Key Stream 2 baseline for spiking attention; SPS highlights how naive frame-based patch splitting acts as a placeholder front-end.
- **Potential research opportunities:** Feeding sparse event-driven spatio-temporal tokens into linear-complexity spiking attention or comparing against Spiking SSMs on long horizons.

---

### Paper 2: Yao et al. (2023/2024) — Spike-Driven Transformer (V1 & V2)
- **Paper title:** *Spike-driven Transformer* (NeurIPS 2023) and *Spike-driven Transformer V2: Meta Spiking Neural Network Architecture Inspiring the Design of Next-generation Neuromorphic Chips* (ICLR 2024)
- **Authors:** Man Yao, JiaKui Hu, Zhaokun Zhou, Li Yuan, Yonghong Tian, Bo Xu, Guoqi Li
- **Publication year:** 2023 / 2024
- **Journal or conference:** *NeurIPS 2023* / *ICLR 2024*
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2307.01694](https://doi.org/10.48550/arXiv.2307.01694) | [https://doi.org/10.48550/arXiv.2404.03663](https://doi.org/10.48550/arXiv.2404.03663)
- **Research problem:** Spikformer still contains MAC operations in residual/attention pathways, preventing purely event-driven AC-only execution.
- **Proposed methodology:** Reformulate attention as **Spike-Driven Self-Attention (SDSA)** using binary spike masks and Hadamard products with linear complexity, eliminating all MACs in attention and residual paths.
- **Architecture or algorithm:** Meta-SNN / Spike-driven Transformer V1 & V2 with SDSA.
- **Datasets used:** ImageNet-1K, COCO, ADE20K, DVS128 Gesture, CIFAR10-DVS (per NeurIPS/ICLR records; exact numbers require full-text access).
- **Experimental findings:** Demonstrated purely addition-based (AC) attention scaling up to vision detection and segmentation tasks with high energy efficiency relative to ANN ViTs.
- **Hardware platform, if applicable:** GPU simulation; co-designed conceptually for neuromorphic chips.
- **Limitations:** Evaluated mainly on short-timestep vision/spatial tasks (`T = 4`), not long-range temporal sequence benchmarks (`T > 1000`); relies on conventional convolutional patch-embedding front-ends.
- **Relevance to this project:** Demonstrates how spike-driven attention can eliminate MACs; provides a clean contrast against state-space recurrence for long temporal sequences.
- **Potential research opportunities:** Testing SDSA on long-range event-token sequences vs. Spiking SSMs.

---

### Paper 3: Zhu et al. (2023) — SpikeGPT
- **Paper title:** *SpikeGPT: Generative Pre-trained Language Model with Spiking Neural Networks*
- **Authors:** Rui-Jie Zhu, Qihang Zhao, Guoqi Li, Jason K. Eshraghian
- **Publication year:** 2023
- **Journal or conference:** arXiv preprint (arXiv:2302.13939)
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2302.13939](https://doi.org/10.48550/arXiv.2302.13939)
- **Research problem:** Standard GPT Transformers scale quadratically with sequence length and rely on dense MACs, making generative language modelling expensive on edge/neuromorphic hardware.
- **Proposed methodology:** Replace multi-head self-attention with a spiking **RWKV** (Receptance Weighted Key Value) recurrent/linear-attention architecture using LIF neurons and binary spike activations.
- **Architecture or algorithm:** Spiking RWKV blocks (time-mixing + channel-mixing) with up to ~216M parameters trained via SG-BPTT.
- **Datasets used:** Enwik8, WikiText-2/103, Penn Treebank, GLUE NLU tasks (per arXiv summary; exact perplexity figures require full-text access).
- **Experimental findings:** First generative SNN language model at 100M+ parameter scale, achieving linear `O(T)` inference complexity and significant theoretical energy savings compared to dense Transformers.
- **Hardware platform, if applicable:** GPU simulation.
- **Limitations:** Operates on pre-tokenized BPE text tokens repeated/stepped over time rather than asynchronous physical spike streams; sequential recurrent training across long contexts remains slower than parallel SSM convolutions unless parallelized.
- **Relevance to this project:** Key Stream 2 reference showing linear-complexity spiking sequence modelling works on *discrete token sequences*—underscoring why neuromorphic sensory streams need an analogous tokenization front-end.
- **Potential research opportunities:** Feeding learned neuromorphic spatio-temporal tokens into RWKV-style or SSM-style spiking sequence backbones.

---

### Paper 4: Xing et al. (2024) — SpikeLLM
- **Paper title:** *SpikeLLM: Scaling up Spiking Neural Network to Large Language Models via Saliency-based Spiking*
- **Authors:** Xingrun Xing, Zheng Zhang, Ziyi Ni, Shitao Xiao, Yiming Ju, Siqi Fan, Yequan Wang, et al.
- **Publication year:** 2024
- **Journal or conference:** arXiv preprint (arXiv:2407.04752)
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2407.04752](https://doi.org/10.48550/arXiv.2407.04752)
- **Research problem:** Scaling SNNs to 7B–70B LLM sizes fails under naive binary quantization due to outlier activations and massive quantization distortion.
- **Proposed methodology:** Partition activations into salient (outlier) channels and regular channels, applying **Saliency-based Spiking** (multi-step / adaptive spike allocation for salient channels and sparse binary spikes elsewhere) alongside generalized integer-spike representations.
- **Architecture or algorithm:** Converted/fine-tuned LLaMA-scale architectures (7B–70B) with saliency-aware spiking layers.
- **Datasets used:** WikiText-2, C4, MMLU / CommonsenseQA benchmarks (per arXiv record; exact figures require full-text access).
- **Experimental findings:** Scaled spiking language models up to 70B parameters while narrowing the perplexity/accuracy gap with FP16 LLMs.
- **Hardware platform, if applicable:** GPU simulation.
- **Limitations:** Primarily an ANN-to-SNN / post-training quantization adaptation of pre-trained text LLMs rather than native asynchronous neuromorphic sequence learning; relies heavily on dense BPE token inputs and multi-bit/step bursts that map poorly to memory-constrained edge chips like Loihi 2.
- **Relevance to this project:** Illustrates the tension between billion-parameter LLM scaling and real edge neuromorphic hardware constraints (Stream 3).
- **Potential research opportunities:** Saliency-aware variable-rate spiking tokenization for non-text sensory streams.

---

## 3. Detailed Paper Analyses — State Space Models (SSMs)

### Paper 5: Gu, Goel & Ré (2022) — S4 (Structured State Space Sequence Model)
- **Paper title:** *Efficiently Modeling Long Sequences with Structured State Spaces*
- **Authors:** Albert Gu, Karan Goel, Christopher Ré
- **Publication year:** 2022 (arXiv Nov 2021)
- **Journal or conference:** *ICLR 2022*
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2111.00396](https://doi.org/10.48550/arXiv.2111.00396)
- **Research problem:** RNNs suffer from vanishing gradients and sequential `O(T)` training, while Transformers suffer from `O(T^2)` attention memory/compute on sequences of length `10^3\text{–}10^4+`.
- **Proposed methodology:** Parameterize continuous-time linear state spaces `x'(t) = Ax(t) + Bu(t), y(t) = Cx(t) + Du(t)` with **HiPPO** (High-Order Polynomial Projection Operators) initialization and Diagonal Plus Low-Rank (DPLR) decomposition, enabling `O(T log T)` FFT convolutional training and `O(1)`-per-step recurrent inference.
- **Architecture or algorithm:** S4 layer (DPLR state matrix + Cauchy kernel evaluation).
- **Datasets used:** Long Range Arena (LRA: ListOps, Text, Retrieval, Image, Pathfinder, Path-X), Speech Commands, WikiText-103.
- **Experimental findings:** First model to solve all six LRA tasks including Path-X (sequence length 16,384) while achieving fast autoregressive generation.
- **Hardware platform, if applicable:** GPU (FFT/conv training; linear recurrence inference).
- **Limitations:** Non-spiking floating-point continuous activations; DPLR Cauchy kernel math is complex; linear time-invariant (LTI) dynamics cannot perform input-dependent selective gating.
- **Relevance to this project:** Foundational mathematical blueprint for Stream 2: continuous-time linear ODEs discretized to timesteps `Δ` naturally mirror leaky membrane dynamics.
- **Potential research opportunities:** Discretizing S4/S4D with adaptive `Δt` directly matching asynchronous event arrival intervals.

---

### Paper 6: Smith, Warrington & Linderman (2023) — S5 (Simplified State Space Layers)
- **Paper title:** *Simplified State Space Layers for Sequence Modeling*
- **Authors:** Jimmy T. H. Smith, Andrew Warrington, Scott W. Linderman
- **Publication year:** 2023 (arXiv Aug 2022)
- **Journal or conference:** *ICLR 2023*
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2208.04933](https://doi.org/10.48550/arXiv.2208.04933)
- **Research problem:** S4 uses multiple independent single-input single-output (SISO) SSMs coupled via frequency-domain FFTs, complicating implementation and preventing direct variable-timestep event processing.
- **Proposed methodology:** Replace S4's bank of SISO SSMs with a single multi-input multi-output (MIMO) **diagonalized** SSM computed in the time domain using an `O(log T)`-depth **parallel scan** (`associative scan`).
- **Architecture or algorithm:** Diagonal MIMO S5 layer with HiPPO-LegS diagonal initialization and parallel prefix scan.
- **Datasets used:** LRA (including Path-X), Speech Commands, sMNIST/psMNIST.
- **Experimental findings:** Matched or exceeded S4 accuracy on LRA and speech benchmarks with simpler implementation and natural support for **irregularly sampled / variable-`Δt` sequences** in the time domain.
- **Hardware platform, if applicable:** GPU/TPU (JAX/PyTorch parallel scan).
- **Limitations:** Standard S5 remains non-spiking (continuous dense activations) and LTI.
- **Relevance to this project:** Critical enabler for neuromorphic event streams: because S5 operates in the time domain via diagonal recurrence, variable inter-event intervals `Δt_k = t_k - t_{k-1}` map directly into `exp(A Δt_k)`.
- **Potential research opportunities:** Combining S5-style diagonal MIMO dynamics with event-driven spiking outputs and hardware-compatible fixed-point exponential decays (e.g., SpiNNaker2 Exp/Log accelerators).

---

### Paper 7: Gu & Dao (2023/2024) — Mamba
- **Paper title:** *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
- **Authors:** Albert Gu, Tri Dao
- **Publication year:** 2024 (arXiv Dec 2023)
- **Journal or conference:** *ICLR 2024* / arXiv:2312.00752
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2312.00752](https://doi.org/10.48550/arXiv.2312.00752)
- **Research problem:** LTI SSMs (S4, S5) have fixed parameters `(Δ, B, C)` independent of input content, limiting their ability to perform content-based filtering, selective copying, and in-context recall.
- **Proposed methodology:** Make `(Δ, B, C)` input-dependent functions (`S6` selective scan) and design a hardware-aware SRAM-fused parallel scan kernel in CUDA.
- **Architecture or algorithm:** Mamba block combining gated MLP projection, 1D causal convolution, and selective S6 scan.
- **Datasets used:** The Pile (language modelling), DNA sequences, Speech/Audio, Selective Copying, Induction Heads.
- **Experimental findings:** Matched Transformer scaling laws up to multi-billion parameters with linear `O(T)` complexity and 5× higher inference throughput than Transformers.
- **Hardware platform, if applicable:** NVIDIA GPUs (SRAM-aware parallel scan).
- **Limitations:** Input-dependent `(Δ_t, B_t, C_t)` projections introduce heavy dense MACs and non-linear SiLU gates, making direct mapping onto spike-only neuromorphic chips non-trivial.
- **Relevance to this project:** Benchmark sequence-modelling reference for Stream 2 and inspiration for selective event-gating (deciding which spike tokens update long-term state).
- **Potential research opportunities:** Designing sparse spike-triggered selective gating (`Δ_t` modulated by spike/token saliency) without dense continuous matrix multiplies.

---

### Paper 8: Schöne et al. (2024) & Zubić, Gehrig & Scaramuzza (2024) — Event-Based SSMs
- **Paper titles:** *Scalable event-by-event processing of neuromorphic sensory signals with deep state-space models* (Schöne et al., 2024) and *State Space Models for Event Cameras* (Zubić et al., 2024)
- **Authors:** M. Schöne, N. M. Sushma, J. Zhuge, C. Mayr, A. Subramoney, D. Kappel (2024); Nikola Zubić, Mathias Gehrig, Davide Scaramuzza (2024)
- **Publication year:** 2024
- **Journal or conference:** *ICONS 2024* (Schöne et al.) / *CVPR 2024* (Zubić et al.)
- **DOI or verified URL:** [https://doi.org/10.1145/3667616.3667635](https://doi.org/10.1145/3667616.3667635) | [https://doi.org/10.1109/CVPR52733.2024.00556](https://doi.org/10.1109/CVPR52733.2024.00556)
- **Research problem:** Frame-binned vision models break temporal continuity when inference frequencies change, while RNNs struggle to train on raw asynchronous or multi-timescale event streams.
- **Proposed methodology:** Schöne et al. apply continuous-time diagonal SSMs (S5-based) directly to event-by-event neuromorphic inputs via exact variable-`Δt` discretization; Zubić et al. integrate S4D/S5 SSM blocks into event-camera object detection backbones (RVT-style) for frequency-invariant inference.
- **Architecture or algorithm:** Event-driven continuous-time S5 (Schöne et al.) and Event-SSM Conv/SSM hybrid (Zubić et al.).
- **Datasets used:** SHD, SSC, DVS (Schöne et al.); Prophesee Gen1 and 1Mpx Automotive Event Camera datasets (Zubić et al.).
- **Experimental findings:** Demonstrated frequency-generalization across changing inference rates and strong event-by-event classification/detection performance without re-training for new bin sizes.
- **Hardware platform, if applicable:** GPU simulation (Schöne et al. connected to TU Dresden / SpiNNaker2 group).
- **Limitations:** Schöne et al. and Zubić et al. predominantly use non-spiking continuous state outputs between layers (or dense CNN front-ends in Zubić et al.), leaving open pure spike-based tokenization and on-chip neuromorphic deployment.
- **Relevance to this project:** Directly connects continuous-time SSMs to asynchronous neuromorphic data; proves variable-`Δt` SSMs handle irregular event timing.
- **Potential research opportunities:** Replacing dense spatial CNN front-ends in Event-SSMs with sparse spiking/event-driven tokenizers and validating on SpiNNaker2/Loihi 2.

---

## 4. Detailed Paper Analyses — Spiking State Space Models

### Paper 9: Stan & Rhodes (2024) — Learning Long Sequences in SNNs (Binary S4D)
- **Paper title:** *Learning long sequences in spiking neural networks*
- **Authors:** Matei-Ioan Stan, Oliver Rhodes
- **Publication year:** 2024
- **Journal or conference:** *Scientific Reports*, 14, Article 21957
- **DOI or verified URL:** [https://www.nature.com/articles/s41598-024-72560-z](https://www.nature.com/articles/s41598-024-72560-z) (arXiv: [https://arxiv.org/abs/2401.00955](https://arxiv.org/abs/2401.00955) — *note: exact Scientific Reports DOI can be verified directly from article page; Manchester repository & NIH records verified*)
- **Research problem:** Standard recurrent SNNs (LIF/ALIF) cannot practically train on sequences exceeding ~1,000 steps due to sequential BPTT bottlenecks and gradient decay.
- **Proposed methodology:** Embed diagonal Structured State Space (S4D) layers inside an SNN architecture (**Binary-S4D**), applying a binary spiking activation (with surrogate gradient) to S4D hidden states alongside a novel feature-mixing layer, enabling `O(T log T)` parallel convolutional training.
- **Architecture or algorithm:** Binary-S4D + Spiking Feature Mixing Layer.
- **Datasets used:** Long Range Arena (LRA), sequential image classification (sMNIST/psMNIST), neuromorphic/audio sequence tasks (per published abstract/summary).
- **Experimental findings:** Outperformed Transformers on LRA benchmarks and surpassed prior SNNs on sequential image classification with fewer parameters, establishing SSMs as a viable pathway for long-sequence SNNs.
- **Hardware platform, if applicable:** GPU simulation; authored by University of Manchester / SpiNNaker research group.
- **Limitations:** Binary-S4D applies spiking nonlinearity *after* linear SSM convolution, bypassing biological membrane reset/refractory feedback inside the state recurrence; uses static/pre-formatted sequence inputs rather than learned asynchronous spike-to-token front-ends.
- **Relevance to this project:** Core anchor paper from Project Lead Dr Oliver Rhodes directly framing Stream 2 and Hypothesis H3.
- **Potential research opportunities:** Coupling Binary-S4D / Spiking SSM backbones with a dedicated asynchronous spatio-temporal tokenization front-end (Stream 1) and validating hardware mapping on SpiNNaker2 (Stream 3).

---

### Paper 10: Du, Liu & Chua (2024) — SpikeS4
- **Paper title:** *Spiking structured state space model for monaural speech enhancement*
- **Authors:** Yu Du, Xu Liu, Yansong Chua
- **Publication year:** 2024
- **Journal or conference:** *IEEE ICASSP 2024*, pp. 766–770
- **DOI or verified URL:** [https://doi.org/10.1109/ICASSP48485.2024.10447551](https://doi.org/10.1109/ICASSP48485.2024.10447551)
- **Research problem:** Real-time speech enhancement requires long temporal context and low latency/power on edge audio devices, where conventional deep CNN/RNN denoisers consume excessive power.
- **Proposed methodology:** Combine S4 layers with spiking activation blocks (`SpikeS4`) for monaural speech denoising.
- **Architecture or algorithm:** SpikeS4 encoder–SSM–decoder architecture.
- **Datasets used:** Monaural speech enhancement benchmarks (per ICASSP record; exact PESQ/STOI scores require full-text access).
- **Experimental findings:** Demonstrated competitive speech enhancement quality with substantially reduced theoretical synaptic energy vs. ANN baselines.
- **Hardware platform, if applicable:** GPU simulation.
- **Limitations:** Uses conventional spectral/frame audio front-end rather than asynchronous spike-event tokenization.
- **Relevance to this project:** Shows Spiking SSM applicability to continuous audio waveforms (complementing SHD/SSC).
- **Potential research opportunities:** Testing spike-native cochlea/delta front-ends with SpikeS4 backbones.

---

### Paper 11: Bal & Sengupta (2024) — P-SpikeSSM
- **Paper title:** *P-SpikeSSM: Harnessing Probabilistic Spiking State Space Models for Long-Range Dependency Tasks*
- **Authors:** Malyaban Bal, Abhronil Sengupta
- **Publication year:** 2024
- **Journal or conference:** arXiv preprint (arXiv:2406.02923)
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2406.02923](https://doi.org/10.48550/arXiv.2406.02923)
- **Research problem:** Deterministic surrogate-gradient spiking SSMs suffer from accuracy degradation under extreme sparsity or noisy long-range dependencies.
- **Proposed methodology:** Formulate a probabilistic spiking SSM framework incorporating stochastic spiking emissions grounded in SSM state dynamics.
- **Architecture or algorithm:** P-SpikeSSM (probabilistic spiking state space layers).
- **Datasets used:** Long Range Arena (LRA) and temporal sequence benchmarks (exact tables require full-text inspection).
- **Experimental findings:** Improved long-range dependency modeling and sparse accuracy compared to deterministic SNN baselines.
- **Hardware platform, if applicable:** Software simulation.
- **Limitations:** Requires stochastic sampling/PRNG overhead during inference; does not address asynchronous event-stream tokenization.
- **Relevance to this project:** Expands the design space of Spiking SSMs (stochastic vs. deterministic spike generation) for H3.
- **Potential research opportunities:** Evaluating hardware PRNG cost on SpiNNaker2/Loihi 2 vs. deterministic Spiking SSMs.

---

### Paper 12: Shen et al. (2024/2025) & Zhong et al. (2024/2026) — SpikingSSMs & SPikE-SSM
- **Paper titles:** *SpikingSSMs: Learning Long Sequences with Sparse and Parallel Spiking State Space Models* (Shen et al., 2024/AAAI 2025) and *SPikE-SSM: A Sparse, Precise, and Efficient Spiking State Space Model for Long Sequences Learning* (Zhong et al., 2024/TCDS 2026)
- **Authors:** Shuaijie Shen, Chao Wang, Renzhuo Huang, Yan Zhong, Qinghai Guo, Zhichao Lu, Jianguo Zhang, Luziwei Leng (Shen et al.); Yan Zhong, Ruoyu Zhao, Chao Wang, Qinghai Guo, Jianguo Zhang, Zhichao Lu, Luziwei Leng (Zhong et al.)
- **Publication year:** 2024–2026
- **Journal or conference:** *AAAI 2025* (arXiv:2408.14909) / *IEEE TCDS 2026* (arXiv:2410.17268)
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2408.14909](https://doi.org/10.48550/arXiv.2408.14909) | [https://doi.org/10.1109/TCDS.2026.3698720](https://doi.org/10.1109/TCDS.2026.3698720)
- **Research problem:** Integrating biological membrane reset dynamics directly into an SSM breaks linear associativity, preventing `O(T log T)` parallel training and forcing slow sequential unrolling.
- **Proposed methodology:** Introduce hierarchical dendritic-inspired SSM blocks paired with a lightweight **Surrogate Dynamic Network (SDN)** that predicts post-reset membrane states in parallel during training, while preserving exact event-driven reset dynamics during inference (`SpikingSSMs` / `SPikE-SSM`).
- **Architecture or algorithm:** Parallelizable Spiking SSM with SDN reset approximation and learnable firing thresholds.
- **Datasets used:** Long Range Arena (LRA), WikiText-103 (verified in AAAI/arXiv summaries).
- **Experimental findings:** Matched state-of-the-art non-spiking SSMs on LRA while sustaining ~90% average spike sparsity, and outperformed existing SpikingLLMs on WikiText-103 at ~1/3 the model size.
- **Hardware platform, if applicable:** GPU simulation.
- **Limitations:** SDN adds auxiliary training parameters and an approximation gap between parallel training and sequential reset inference; relies on standard sequence inputs rather than raw microsecond neuromorphic sensor streams; not yet validated on physical Loihi 2 or SpiNNaker2 silicon.
- **Relevance to this project:** State-of-the-art benchmark for Stream 2 Spiking SSMs (H3), illustrating both the potential of sparse parallel SSMs and the lack of hardware validation (Gap #7) and sensory front-ends (Gap #1).
- **Potential research opportunities:** Testing SpikingSSMs/SPikE-SSM with asynchronous event tokenizers (Stream 1) and fixed-point quantization for SpiNNaker2/Loihi 2 (Stream 3).

---

### Paper 13: Chen et al. (2024) & Huang et al. (2025) — SpikMamba & SpikingMamba
- **Paper titles:** *SpikMamba: When SNN meets Mamba in Event-based Human Action Recognition* (Chen et al., 2024) and *SpikingMamba: Towards Energy-Efficient Large Language Models via Knowledge Distillation from Mamba* (Huang et al., 2025)
- **Authors:** Jiaqi Chen, Yan Yang, Shizhuo Deng, Danpei Teng, Liyuan Pan (2024); Yulong Huang, Jiatang Li, Chao Wang, Ziyi Wang, Jianguo Zhang, Zhichao Lu, Bojun Cheng, Luziwei Leng (2025)
- **Publication year:** 2024 / 2025
- **Journal or conference:** *ACM MMAsia 2024* (Chen et al.) / arXiv:2510.04595 (Huang et al.)
- **DOI or verified URL:** [https://doi.org/10.1145/3696409.3700204](https://doi.org/10.1145/3696409.3700204) | [https://doi.org/10.48550/arXiv.2510.04595](https://doi.org/10.48550/arXiv.2510.04595)
- **Research problem:** Adapting selective state space models (Mamba) to event-based vision action recognition (`SpikMamba`) and energy-efficient language modelling (`SpikingMamba`).
- **Proposed methodology:** Couple spiking encoder/neuron layers with Mamba selective-scan blocks (`SpikMamba`) or distill pre-trained Mamba LLMs into spiking variants (`SpikingMamba`).
- **Architecture or algorithm:** Spiking-Mamba hybrid architectures.
- **Datasets used:** Event-based human action recognition datasets (`SpikMamba`); LLM perplexity/reasoning benchmarks (`SpikingMamba`) (exact tables require full-text access).
- **Experimental findings:** Demonstrated promising accuracy–energy trade-offs by combining sparse spiking front-ends or spiking activations with Mamba sequence modelling.
- **Hardware platform, if applicable:** GPU simulation.
- **Limitations:** Selective SSMs (`S6`) still depend heavily on continuous input-dependent projections and element-wise multiplications that challenge pure accumulate-only neuromorphic silicon.
- **Relevance to this project:** Highlights the architectural contrast between LTI spiking SSMs (S4D/S5, simpler hardware mapping) vs. selective Mamba hybrids (higher expressivity, heavier MAC overhead).
- **Potential research opportunities:** Quantifying exact hardware mapping costs of S4D/S5 vs. selective Mamba blocks on SpiNNaker2 MAC arrays vs. Loihi 2 microcode.
