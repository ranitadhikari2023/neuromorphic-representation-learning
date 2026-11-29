# Spiking Neuron Models — Literature Review

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Literature Review  
**Scope:** Foundational spiking neuron formulations (LIF, Adaptive LIF, Resonate-and-Fire) and their trade-offs for spatio-temporal representation learning and neuromorphic deployment.

> **Verification Note:** All bibliographic metadata and DOIs below were verified via academic search indices during Phase 0. Where full-text PDF numerical tables were not directly parsed, findings are restricted to verified published abstracts/summaries and explicitly noted.

---

## 1. Conceptual Overview

Spiking neuron models differ from continuous artificial neuron activations (ReLU, GELU, SiLU) in that they maintain internal continuous-time or discrete-time state variables (membrane potential, adaptation currents, or oscillatory states) and communicate via sparse discrete events (spikes, or graded payloads on newer hardware such as Loihi 2). Selecting the right neuron dynamics directly determines:
1. **Temporal receptive field & memory horizon** (fixed exponential decay vs. adaptive thresholds vs. damped oscillatory resonance).
2. **Gradient flow during training** (vanishing gradients in standard LIF vs. improved credit assignment in ALIF/RF).
3. **Hardware mappability** (register/SRAM footprint per neuron, fixed-point stability, and accelerator support on Loihi 2 and SpiNNaker2).

---

## 2. Detailed Paper Analyses

### Paper 1: Lapicque (1907 / 2007 Centenary Translation) — Leaky Integrate-and-Fire Origin
- **Paper title:** *Recherches quantitatives sur l'excitation électrique des nerfs traitée comme une polarisation* (Centenary translation: *Quantitative investigations of electrical nerve excitation treated as polarization*)
- **Authors:** Louis Lapicque (1907); translated and reviewed by Nicolas Brunel and Mark C. W. van Rossum (2007)
- **Publication year:** 1907 (centenary translation & review: 2007)
- **Journal or conference:** *Journal de Physiologie et de Pathologie Générale*, 9, 620–635 (1907); *Biological Cybernetics*, 97(5–6), 337–349 (2007)
- **DOI or verified URL:** [https://doi.org/10.1007/s00422-007-0189-6](https://doi.org/10.1007/s00422-007-0189-6)
- **Research problem:** Formulating a minimal biophysical mathematical model relating electrical stimulation duration/amplitude to nerve membrane excitation thresholds.
- **Proposed methodology:** Equivalent RC electrical circuit modelling of the cell membrane with capacitance and leak resistance, combined with a threshold-crossing spike condition.
- **Architecture or algorithm:** First-order linear leaky integrator (`τ_m dV/dt = -(V - V_rest) + R I(t)`) with hard reset upon crossing firing threshold `V_th`.
- **Datasets used:** Electrophysiological frog nerve excitation measurements (not a modern ML dataset).
- **Experimental findings:** Established the strength–duration curve and the canonical Leaky Integrate-and-Fire (LIF) abstraction that underpins virtually all modern digital neuromorphic architectures.
- **Hardware platform, if applicable:** Not applicable (biophysical circuit model; later natively implemented in Intel Loihi, SpiNNaker, BrainScaleS).
- **Limitations:** Single-timescale exponential decay limits long-range temporal credit assignment; lacks spike-frequency adaptation, resonance, or multi-compartment dendritic computation.
- **Relevance to this project:** LIF is the baseline reference neuron across snnTorch, SpiNNaker2, and Loihi 2; understanding its memory decay (`τ_m`) directly frames why raw microsecond spikes lose context over long sequences without either multi-timescale embeddings or richer dynamics.
- **Potential research opportunities:** Comparing fixed-`τ_m` LIF front-ends against heterogeneous/learnable time-constant and adaptive/oscillatory front-ends for spatio-temporal tokenization.

---

### Paper 2: Gerstner & Kistler (2002) — *Spiking Neuron Models*
- **Paper title:** *Spiking Neuron Models: Single Neurons, Populations, Plasticity*
- **Authors:** Wulfram Gerstner, Werner M. Kistler
- **Publication year:** 2002
- **Journal or conference:** Cambridge University Press (Monograph)
- **DOI or verified URL:** [https://doi.org/10.1017/CBO9780511815706](https://doi.org/10.1017/CBO9780511815706)
- **Research problem:** Establishing a unified mathematical framework spanning biophysically detailed conductance models (Hodgkin–Huxley) and computationally tractable phenomenological spiking models (LIF, Spike Response Model).
- **Proposed methodology:** Systematic derivation of threshold models, Spike Response Models (SRM), renewal theory, noise models (escape noise), and Spike-Timing-Dependent Plasticity (STDP).
- **Architecture or algorithm:** SRM0/SRM formulations, refractory kernels, and synaptic response filters.
- **Datasets used:** Theoretical and computational neuroscience benchmark simulations (not modern ML benchmarks).
- **Experimental findings:** Formalized equivalences between differential-equation LIF/adaptive models and kernel-based Spike Response Models; analyzed coding schemes (rate, temporal/time-to-first-spike, population coding).
- **Hardware platform, if applicable:** General theoretical reference.
- **Limitations:** Focuses on biological plausibility and analytical tractability rather than deep end-to-end gradient optimization or modern sequence benchmarks. *(Full-text monograph details beyond verified synopsis not parsed verbatim in this session.)*
- **Relevance to this project:** Provides rigorous mathematical definitions for spike coding schemes, refractory dynamics, and temporal kernels needed to formalize spike-to-token transformations in Stream 1.
- **Potential research opportunities:** Expressing spatio-temporal token encoders via generalized SRM temporal kernels compatible with event-driven hardware updates.

---

### Paper 3: Bellec et al. (2018) — Adaptive LIF (ALIF) & LSNNs
- **Paper title:** *Long short-term memory and learning-to-learn in networks of spiking neurons*
- **Authors:** Guillaume Bellec, Darjan Salaj, Anand Subramoney, Robert Legenstein, Wolfgang Maass
- **Publication year:** 2018
- **Journal or conference:** *Advances in Neural Information Processing Systems (NeurIPS)* 31
- **DOI or verified URL:** [https://arxiv.org/abs/1803.09574](https://arxiv.org/abs/1803.09574)
- **Research problem:** Standard recurrent LIF networks lack long-term working memory across hundreds of milliseconds to seconds, preventing them from matching LSTMs on sequential tasks.
- **Proposed methodology:** Augmenting LIF neurons with a slow spike-frequency adaptation variable (Adaptive LIF / ALIF) that dynamically raises the firing threshold after each spike and decays over longer time constants (`τ_a`).
- **Architecture or algorithm:** Long Short-Term Spiking Neural Networks (LSNN) combining recurrent LIF and ALIF populations trained via BPTT with pseudo-derivative surrogate gradients.
- **Datasets used:** Sequential MNIST (sMNIST), TIMIT speech recognition, delayed-memory / cue-accumulation tasks, and learning-to-learn control tasks (per published abstract/NeurIPS record; exact per-task tables require full-text inspection).
- **Experimental findings:** Demonstrated that slow threshold adaptation supplies an intrinsic long-timescale state memory analogous to LSTM memory cells, enabling spiking networks to solve temporal credit-assignment tasks over long delays where plain LIF networks fail.
- **Hardware platform, if applicable:** Software simulation; directly motivated hardware support for multi-state adaptive neurons.
- **Limitations:** Requires storing and updating an extra adaptation state variable per neuron (`b_j(t)`), increasing SRAM footprint and state-update operations; trained using BPTT, which incurs `O(T)` memory in simulation.
- **Relevance to this project:** Directly informs Stream 1 (temporal representation over variable timescales) and Stream 2 (sequence memory in spiking architectures).
- **Potential research opportunities:** Investigating whether ALIF front-end layers can serve as adaptive temporal pooling/tokenization modules bridging microsecond spikes to millisecond-scale tokens.

---

### Paper 4: Yin, Corradi & Bohté (2021) — Accurate & Efficient Adaptive SRNNs
- **Paper title:** *Accurate and efficient time-domain classification with adaptive spiking recurrent neural networks*
- **Authors:** Bojian Yin, Federico Corradi, Sander M. Bohté
- **Publication year:** 2021
- **Journal or conference:** *Nature Machine Intelligence*, 3, 905–913
- **DOI or verified URL:** [https://doi.org/10.1038/s42256-021-00397-w](https://doi.org/10.1038/s42256-021-00397-w)
- **Research problem:** Achieving competitive accuracy against ANNs/LSTMs on temporal classification benchmarks while preserving extreme spike sparsity and temporal efficiency.
- **Proposed methodology:** Recurrent SNNs of ALIF neurons with learnable membrane and adaptation time constants, trained with Multi-Gaussian surrogate gradients.
- **Architecture or algorithm:** Adaptive Spiking Recurrent Neural Network (SRNN) with heterogeneous learnable time constants `(τ_m, τ_a)` and Multi-Gaussian surrogate gradient shape.
- **Datasets used:** Sequential/Permuted MNIST, SHD (Spiking Heidelberg Digits), SSC (Spiking Speech Commands), ECG, DVS Gesture (verified in Nature Machine Intelligence metadata/abstract; full numerical tables require direct full-text access).
- **Experimental findings:** Demonstrated state-of-the-art SNN accuracy on temporal classification tasks alongside very low firing rates (high spike sparsity) and low theoretical synaptic operation counts compared to non-adaptive SNNs and conventional RNNs.
- **Hardware platform, if applicable:** Evaluated via simulation with theoretical synaptic operation energy analysis; compatible in principle with programmable digital neuromorphic chips (e.g., Loihi 2 / SpiNNaker2).
- **Limitations:** Still relies on BPTT for training; heterogeneous learnable time constants complicate fixed-point quantization and uniform microcode vectorization on some neuromorphic cores.
- **Relevance to this project:** Establishes strong evidence that learnable multi-timescale adaptation improves both temporal accuracy and sparsity—key metrics for H1 and H2.
- **Potential research opportunities:** Co-designing quantized, hardware-friendly adaptive time constants for Stream 1 tokenizers and Stream 3 deployment.

---

### Paper 5: Izhikevich (2001) — Resonate-and-Fire (RF) Neurons
- **Paper title:** *Resonate-and-fire neurons*
- **Authors:** Eugene M. Izhikevich
- **Publication year:** 2001
- **Journal or conference:** *Neural Networks*, 14(8), 883–894
- **DOI or verified URL:** [https://doi.org/10.1016/S0893-6080(01)00119-5](https://doi.org/10.1016/S0893-6080(01)00119-5)
- **Research problem:** Standard integrate-and-fire neurons act purely as low-pass integrators and cannot naturally exhibit subthreshold damped oscillations or frequency-selective resonance observed in biological neurons.
- **Proposed methodology:** Formulate a two-dimensional linear system in complex-valued coordinates (`dz/dt = (b + iω) z + I(t)`) that exhibits damped subthreshold oscillations at eigenfrequency `ω` and fires when the real/imaginary threshold condition is met.
- **Architecture or algorithm:** Two-state complex linear dynamical neuron (Resonate-and-Fire, RF).
- **Datasets used:** Analytical dynamical-systems analysis and synthetic pulse-train frequency-selectivity tests.
- **Experimental findings:** Showed that RF neurons selectively respond to input spike trains matching their resonant frequency `ω` (coincidence/frequency detection) and support post-inhibitory rebound and frequency-modulated communication.
- **Hardware platform, if applicable:** Theoretical model; later implemented in Intel Loihi 2 resonator demos (Orchard et al., 2021/2022).
- **Limitations:** Naive time-discretization (e.g., forward Euler) introduces numerical instability or divergence at larger timesteps; post-spike hard reset can disrupt phase tracking and induce bursty firing.
- **Relevance to this project:** Oscillatory/complex-state spiking neurons provide natural spectral/frequency-selective feature extraction directly from spike streams (Stream 1) and share mathematical structure with diagonal complex SSMs (Stream 2).
- **Potential research opportunities:** Using RF banks as learnable, spike-driven spectral front-end tokenizers for audio/vibration/event streams.

---

### Paper 6: Higuchi et al. (2024) — Balanced Resonate-and-Fire (BRF) Neurons
- **Paper title:** *Balanced Resonate-and-Fire Neurons*
- **Authors:** Saya Higuchi, Sebastian Kairat, Sander M. Bohté, Sebastian Otte
- **Publication year:** 2024
- **Journal or conference:** *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2402.14603](https://doi.org/10.48550/arXiv.2402.14603)
- **Research problem:** Classical RF neurons suffer from numerical instability, excessive spiking bursts after threshold crossing, and lack of intrinsic refractory stabilization when trained via BPTT on long sequences.
- **Proposed methodology:** Reformulate discrete-time RF integration using a divergence-free boundary and introduce a smooth refractory reset mechanism ("Balanced Resonate-and-Fire", BRF) that stabilizes phase and prevents uncontrolled spike bursts.
- **Architecture or algorithm:** Balanced Resonate-and-Fire (BRF) and recurrent BRF networks with parameterized eigenfrequencies and damping factors.
- **Datasets used:** Sequential MNIST, Permuted Sequential MNIST, SHD, ECG (per ICML 2024 abstract/summary; exact numerical scores require direct full-text inspection).
- **Experimental findings:** Demonstrated markedly lower spike counts (higher sparsity), improved stability across long sequences, and superior convergence compared to standard RF and vanilla LIF/ALIF baselines in recurrent sequence tasks.
- **Hardware platform, if applicable:** Evaluated in PyTorch simulation; inherently compatible with Loihi 2 programmable microcode and SpiNNaker2 ARM cores.
- **Limitations:** Complex-valued 2D state plus refractory variable increases state memory compared to 1D LIF; training in this paper still uses BPTT rather than online local learning.
- **Relevance to this project:** Bridges Stream 1 (spectral/phase-sensitive spike feature extraction) and Stream 2 (complex-state diagonal linear recurrences akin to S4D/S5).
- **Potential research opportunities:** Investigating BRF layers as hardware-mappable tokenizers for continuous asynchronous event streams, and comparing BRF against spiking SSM front-ends.

---

## 3. Synthesis: Neuron Model Comparison for Representation Learning

| Model | State Variables / Neuron | Temporal Inductive Bias | Training Stability (BPTT) | Hardware Support (Loihi 2 / SpiNNaker2) | Suitability for Spike-to-Token Front-End |
|---|---|---|---|---|---|
| **LIF** (Lapicque, 1907) | 1 (`V`) | Single-timescale low-pass leaky integration | Poor over long horizons (vanishing gradients) | Native / baseline in both | Limited without multi-timescale bank or pooling |
| **ALIF** (Bellec et al., 2018; Yin et al., 2021) | 2 (`V`, `b`) | Slow threshold adaptation; multi-timescale memory | Good with surrogate gradients | Supported (programmable microcode / ARM C) | Strong for adaptive event-rate normalization & working memory |
| **RF** (Izhikevich, 2001) | 2 (`u, v` or complex `z`) | Damped subthreshold resonance (`ω`) | Unstable under naive Euler discretization | Demonstrated on Loihi 2 (Orchard et al.) | Moderate (needs stabilization) |
| **BRF** (Higuchi et al., 2024) | 2 + refractory (`u, v, q`) | Stabilized frequency-selective resonance | High stability & sparse spiking | Feasible on programmable cores (SRAM overhead) | High potential for spectral/temporal spike tokenization |
