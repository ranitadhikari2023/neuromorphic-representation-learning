# Learning Methods for Neuromorphic Sequence Modelling — Literature Review

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Literature Review  
**Scope:** Surrogate-gradient BPTT, spatio-temporal credit assignment (STBP, SLAYER), biologically plausible eligibility-trace learning (e-prop), and predictive coding / free-energy local learning.

> **Verification Note:** All bibliographic metadata and DOIs below were verified during Phase 0. Where full-text tables were not directly accessed, findings are restricted to verified published abstracts/summaries and explicitly flagged.

---

## 1. Detailed Paper Analyses

### Paper 1: Neftci, Mostafa & Zenke (2019) — Surrogate Gradient Learning Review
- **Paper title:** *Surrogate Gradient Learning in Spiking Neural Networks: Bringing the Power of Gradient-based optimization to spiking neural networks*
- **Authors:** Emre O. Neftci, Hesham Mostafa, Friedemann Zenke
- **Publication year:** 2019
- **Journal or conference:** *IEEE Signal Processing Magazine*, 36(6), 51–63
- **DOI or verified URL:** [https://doi.org/10.1109/MSP.2019.2931595](https://doi.org/10.1109/MSP.2019.2931595)
- **Research problem:** The Heaviside step function governing spike emission has zero derivative everywhere except at threshold (where it is undefined/Dirac delta), preventing direct gradient-based optimization via backpropagation.
- **Proposed methodology:** Formalize SNNs as computational graphs equivalent to RNNs unrolled in time, replacing the ill-defined spike derivative in the backward pass with a smooth surrogate derivative (e.g., fast sigmoid, piecewise linear, arctangent) while keeping hard binary spikes in the forward pass.
- **Architecture or algorithm:** Surrogate-Gradient Backpropagation Through Time (SG-BPTT) and local three-factor approximations.
- **Datasets used:** Conceptual tutorial and illustrative benchmarks (e.g., MNIST/N-MNIST/synthetic temporal tasks).
- **Experimental findings:** Established SG-BPTT as the standard workhorse for deep SNN training; highlighted the memory and online-learning limitations of unrolling BPTT over long sequence lengths `T` (`O(T)` state storage) and pointed toward forward-mode / eligibility-trace alternatives.
- **Hardware platform, if applicable:** GPU simulation (PyTorch/TensorFlow); discusses hardware implications of non-local backward passes.
- **Limitations:** Non-local in time and space; suffers from vanishing/exploding gradients as `T` grows into thousands of microsecond bins; surrogate mismatch introduces gradient bias.
- **Relevance to this project:** Explains why naive end-to-end SG-BPTT breaks down on raw microsecond event streams (`T ≫ 10^3`), motivating both temporal tokenization (Stream 1) and parallelizable SSMs or local learning (Stream 2).
- **Potential research opportunities:** Investigating surrogate gradient sensitivity when front-end tokenizers compress microsecond spike trains into shorter token sequences.

---

### Paper 2: Zenke & Vogels (2021) — Robustness of Surrogate Gradient Learning
- **Paper title:** *The Remarkable Robustness of Surrogate Gradient Learning for Instilling Complex Function in Spiking Neural Networks*
- **Authors:** Friedemann Zenke, Tim P. Vogels
- **Publication year:** 2021
- **Journal or conference:** *Neural Computation*, 33(4), 899–925
- **DOI or verified URL:** [https://doi.org/10.1162/neco_a_01367](https://doi.org/10.1162/neco_a_01367)
- **Research problem:** How sensitive is surrogate-gradient SNN training to the exact functional form and steepness hyperparameter of the surrogate derivative?
- **Proposed methodology:** Systematic empirical evaluation across multiple surrogate shapes (SuperSpike, fast sigmoid, piecewise linear, exponential, boxcar), scale parameters, and regularizers.
- **Architecture or algorithm:** Feedforward and recurrent LIF networks trained with SG-BPTT.
- **Datasets used:** Fashion-MNIST, Spiking Heidelberg Digits (SHD), Randman synthetic manifold benchmark (verified in published summary; exact per-run accuracies require full-text inspection).
- **Experimental findings:** Showed that SG learning is remarkably invariant to the exact surrogate shape provided the scale/slope avoids gradient vanishing or saturation and activity regularization keeps firing rates in a healthy regime.
- **Hardware platform, if applicable:** Software simulation (PyTorch).
- **Limitations:** Robustness holds within moderate sequence lengths; does not eliminate BPTT's `O(T)` memory bottleneck or non-locality on neuromorphic chips.
- **Relevance to this project:** Reduces hyperparameter uncertainty when selecting a surrogate gradient baseline (e.g., fast sigmoid / ATan in snnTorch) for Phase 1+ ablation studies.
- **Potential research opportunities:** Testing whether surrogate-shape invariance still holds under low-bit fixed-point quantization (Stream 3) or combined with front-end tokenizers.

---

### Paper 3: Wu et al. (2018) — Spatio-Temporal Backpropagation (STBP)
- **Paper title:** *Spatio-Temporal Backpropagation for Training High-Performance Spiking Neural Networks*
- **Authors:** Yujie Wu, Lei Deng, Guoqi Li, Jun Zhu, Luping Shi
- **Publication year:** 2018
- **Journal or conference:** *Frontiers in Neuroscience*, 12, 331
- **DOI or verified URL:** [https://doi.org/10.3389/fnins.2018.00331](https://doi.org/10.3389/fnins.2018.00331)
- **Research problem:** Early SNN training either ignored temporal dynamics (ANN-to-SNN conversion) or struggled to jointly optimize spatial weights and temporal membrane trajectories.
- **Proposed methodology:** Explicitly separate spatial domain (SD) and temporal domain (TD) gradient paths in iterative LIF updates and apply differentiable approximations to the spike activation function.
- **Architecture or algorithm:** Iterative discrete-time LIF model trained with STBP.
- **Datasets used:** MNIST, N-MNIST (verified in published record; exact numerical tables require full-text access).
- **Experimental findings:** Demonstrated competitive accuracy on static and neuromorphic datasets using direct spike-based training with significantly fewer timesteps than ANN-to-SNN conversion.
- **Hardware platform, if applicable:** GPU simulation; later adopted in Tianjic/SpikingJelly workflows.
- **Limitations:** Full BPTT unrolling over spatial and temporal dimensions remains memory-intensive (`O(L·T)`) and unsuitable for on-chip online learning.
- **Relevance to this project:** Canonical formulation underlying PyTorch-based SNN libraries (SpikingJelly, snnTorch).
- **Potential research opportunities:** Replacing dense temporal unrolling in STBP with parallel scan / SSM recurrence for long event sequences.

---

### Paper 4: Shrestha & Orchard (2018) — SLAYER
- **Paper title:** *SLAYER: Spike Layer Error Reassignment in Time*
- **Authors:** Sumit Bam Shrestha, Garrick Orchard
- **Publication year:** 2018
- **Journal or conference:** *Advances in Neural Information Processing Systems (NeurIPS)* 31
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.1810.08646](https://doi.org/10.48550/arXiv.1810.08646)
- **Research problem:** Standard spatial backpropagation fails to assign credit across continuous spike timing dependencies and synaptic/axonal delays in multi-layer SNNs.
- **Proposed methodology:** Model spike probability density via an exponential escape-rate function around threshold and backpropagate error through temporal synaptic response kernels (`ε(t)`) and learnable axonal delays.
- **Architecture or algorithm:** SRM-based deep SNNs trained via SLAYER temporal error reassignment (implemented in CUDA and later integrated into Intel `lava-dl`).
- **Datasets used:** N-MNIST, DVS128 Gesture, TIDIGITS (per NeurIPS record; exact numbers require full-text verification).
- **Experimental findings:** Enabled joint learning of synaptic weights and axonal delays, achieving strong accuracy on event-based datasets with low-latency temporal processing.
- **Hardware platform, if applicable:** GPU CUDA kernels; directly connected to Intel Loihi / Loihi 2 (`lava-dl`) deployment pipelines.
- **Limitations:** Requires storing full spike/state histories across time for backward convolution; non-local and offline-only.
- **Relevance to this project:** Directly relevant both to Stream 1 (learning temporal delays for spike alignment) and Stream 3 (`lava-dl` deployment path for Loihi 2).
- **Potential research opportunities:** Using learnable temporal delays in front-end tokenization layers to align asynchronous spike events across channels before sequence modelling.

---

### Paper 5: Bellec et al. (2020) — Eligibility Propagation (e-prop)
- **Paper title:** *A solution to the learning dilemma for recurrent networks of spiking neurons*
- **Authors:** Guillaume Bellec, Franz Scherr, Anand Subramoney, Elias Hajek, Darjan Salaj, Robert Legenstein, Wolfgang Maass
- **Publication year:** 2020
- **Journal or conference:** *Nature Communications*, 11, 3625
- **DOI or verified URL:** [https://doi.org/10.1038/s41467-020-17236-y](https://doi.org/10.1038/s41467-020-17236-y)
- **Research problem:** BPTT is biologically implausible and hardware-unfriendly because it requires storing past network states and propagating errors backward through time (`O(T)` memory).
- **Proposed methodology:** Factorize the BPTT loss gradient into a strictly causal, neuron-local **eligibility trace** (tracking recent pre/post-synaptic activity and slow adaptation state) multiplied by a top-down **learning signal** (broadcast or symmetric/random feedback).
- **Architecture or algorithm:** Online three-factor learning rule (`ΔW_{ji} ∝ Σ_t L_j(t) e_{ji}(t)`) for recurrent LIF/ALIF networks (LSNNs).
- **Datasets used:** TIMIT speech recognition, delayed evidence accumulation / working-memory tasks, Atari-like continuous control (per Nature Communications record).
- **Experimental findings:** Approached BPTT accuracy on temporal speech and memory tasks while requiring `O(1)` temporal memory per synapse and operating strictly forward in time.
- **Hardware platform, if applicable:** Software simulation; directly suited to neuromorphic on-chip plasticity (Loihi / SpiNNaker2).
- **Limitations:** Drops future-time cross-neuron Jacobian dependencies (`∂L/∂z` truncation), creating a performance gap on deep hierarchical or complex spatial-temporal dependencies compared to full BPTT; eligibility traces require per-synapse trace state (`O(N^2)` synapse memory).
- **Relevance to this project:** Key local-in-time learning baseline for Stream 2 and hardware-compatible plasticity for Stream 3.
- **Potential research opportunities:** Applying e-prop to train recurrent/SSM sequence layers fed by compact spatio-temporal tokens (reducing synapse count and trace memory).

---

### Paper 6: Rao & Ballard (1999) — Predictive Coding in Visual Cortex
- **Paper title:** *Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects*
- **Authors:** Rajesh P. N. Rao, Dana H. Ballard
- **Publication year:** 1999
- **Journal or conference:** *Nature Neuroscience*, 2(1), 79–87
- **DOI or verified URL:** [https://doi.org/10.1038/4580](https://doi.org/10.1038/4580)
- **Research problem:** Explaining cortical feedback connections and extra-classical receptive field properties via a unified unsupervised hierarchical computational principle.
- **Proposed methodology:** Hierarchical generative model in which higher levels send top-down predictions to lower levels, and lower levels propagate residual prediction errors upward to update internal representations and synaptic weights locally.
- **Architecture or algorithm:** Hierarchical predictive estimator using minimum description length / Kalman-like iterative inference and local Hebbian updates.
- **Datasets used:** Natural image patches and neurophysiological receptive-field simulations.
- **Experimental findings:** Reproduced biological end-stopping and surround-suppression effects while demonstrating efficient sparse coding via residual error transmission.
- **Hardware platform, if applicable:** Theoretical / computational neuroscience simulation.
- **Limitations:** Continuous-valued rate formulation; requires iterative settling loops per static input frame.
- **Relevance to this project:** Foundational principle for Stream 2 predictive coding and for event-driven residual encoding (only transmitting surprising/unpredicted changes).
- **Potential research opportunities:** Temporal predictive coding over spike-token sequences, transmitting tokens only when prediction error exceeds threshold.

---

### Paper 7: Friston (2010) — The Free-Energy Principle
- **Paper title:** *The free-energy principle: a unified brain theory?*
- **Authors:** Karl Friston
- **Publication year:** 2010
- **Journal or conference:** *Nature Reviews Neuroscience*, 11(2), 127–138
- **DOI or verified URL:** [https://doi.org/10.1038/nrn2787](https://doi.org/10.1038/nrn2787)
- **Research problem:** Providing a unified variational formulation linking perception, learning, predictive coding, and action under uncertainty.
- **Proposed methodology:** Minimize variational free energy `F` (an upper bound on sensory surprise `-ln p(y)`) via gradient descent on internal generative model states (perception) and parameters (learning).
- **Architecture or algorithm:** Hierarchical dynamical generative models under Laplace/mean-field approximations (variational predictive coding).
- **Datasets used:** Theoretical review synthesizing neurobiological and computational models.
- **Experimental findings:** Unified predictive coding, Bayesian brain hypotheses, and active inference under a single local variational objective (`F = Complexity - Accuracy`).
- **Hardware platform, if applicable:** Conceptual theoretical framework.
- **Limitations:** High-level mathematical framework; scaling variational free-energy minimization to high-dimensional discrete spike sequences remains empirically underexplored.
- **Relevance to this project:** Theoretical foundation for free-energy-based local learning in Stream 2 (Hypothesis H4).
- **Potential research opportunities:** Formulating free-energy-minimizing local learning rules tailored to discrete spatio-temporal token representations.

---

### Paper 8: Whittington & Bogacz (2017) & Bogacz (2017) — Local Hebbian Predictive Coding
- **Paper title:** *An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity* (and companion tutorial: *A tutorial on the free-energy framework for modelling perception and learning*)
- **Authors:** James C. R. Whittington, Rafal Bogacz (companion: Rafal Bogacz)
- **Publication year:** 2017
- **Journal or conference:** *Neural Computation*, 29(5), 1229–1262 (companion: *Journal of Mathematical Psychology*, 76, 198–211)
- **DOI or verified URL:** [https://doi.org/10.1162/NECO_a_00949](https://doi.org/10.1162/NECO_a_00949) | [https://doi.org/10.1016/j.jmp.2015.11.003](https://doi.org/10.1016/j.jmp.2015.11.003)
- **Research problem:** Bridging variational free-energy predictive coding with supervised error backpropagation in multi-layer neural networks using purely local synaptic plasticity.
- **Proposed methodology:** Clamp output nodes to targets during training, allow value/error nodes to relax to equilibrium by minimizing total prediction error (free energy), and update weights locally via Hebbian product of pre-synaptic activity and post-synaptic prediction error.
- **Architecture or algorithm:** Supervised Predictive Coding Network (PCN) with separate value neurons and error neurons.
- **Datasets used:** MNIST and synthetic nonlinear function approximation.
- **Experimental findings:** Proved mathematically and demonstrated empirically that in the small-prediction-error limit, local Hebbian PCN updates converge to the same gradients as backpropagation.
- **Hardware platform, if applicable:** Software simulation.
- **Limitations:** Requires multiple iterative inference-settling steps per sample (`K` relaxation steps), raising latency and energy cost unless amortized or executed asynchronously; evaluated only on static feedforward tasks.
- **Relevance to this project:** Core mechanistic bridge for Hypothesis H4 (evaluating free-energy local learning vs. SG-BPTT).
- **Potential research opportunities:** Extending equilibrium/prospective configuration PCNs to continuous-time spiking sequences without prohibitive settling latency.

---

### Paper 9: Millidge et al. (2022) & Salvatori et al. (2026) — Scaling Predictive Coding
- **Paper title:** *Predictive Coding: Towards a Future of Deep Learning beyond Backpropagation?* (IJCAI 2022) and *A survey on neuro-mimetic deep learning via predictive coding* (2026)
- **Authors:** Beren Millidge, Tommaso Salvatori, Yuhang Song, Rafal Bogacz, Thomas Lukasiewicz (2022); Tommaso Salvatori et al. (2026)
- **Publication year:** 2022 / 2026
- **Journal or conference:** *IJCAI 2022* / *Neural Networks*, 108161
- **DOI or verified URL:** [https://doi.org/10.24963/ijcai.2022/774](https://doi.org/10.24963/ijcai.2022/774) | [https://doi.org/10.1016/j.neunet.2025.108161](https://doi.org/10.1016/j.neunet.2025.108161)
- **Research problem:** Assessing whether predictive coding can scale to deep architectures, arbitrary computation graphs, and sequential/generative tasks beyond small MLPs.
- **Proposed methodology:** Theoretical synthesis of prospective configuration, generalized graph-based predictive coding, and energy-based local learning alternatives to BP.
- **Architecture or algorithm:** Deep PCNs, temporal predictive coding, and arbitrary-topology predictive coding graphs.
- **Datasets used:** Survey synthesizes results across image classification, continual learning, and sequential tasks (exact comparative tables require full-text inspection).
- **Experimental findings:** Highlighted key strengths (local updates, continual learning robustness, associative memory, bidirectional inference) alongside major scaling bottlenecks (inference-settling overhead, instability in very deep or long-horizon sequential architectures, lack of mature hardware/GPU optimization).
- **Hardware platform, if applicable:** Primarily GPU simulation; discusses neuromorphic hardware potential.
- **Limitations:** Large-scale sequence modelling (e.g., long-context audio/event streams or language scale) remains largely unproven compared to Transformers/SSMs trained with BP/BPTT.
- **Relevance to this project:** Directly supports Gap #6—documenting why free-energy/predictive coding at sequence-modelling scale is still an open research question.
- **Potential research opportunities:** Hybridizing local predictive-coding front-end representation learning with SSM sequence backbones, or testing temporal predictive coding on tokenized event streams.

---

### Paper 10: Ororbia & Kifer (2022), Ororbia (2023), & N'dri et al. (2024/2025) — Spiking Predictive & Neural Generative Coding
- **Paper title:** *The neural coding framework for learning generative models* (2022); *Spiking Neural Predictive Coding for Continual Learning from Data Streams* (2023); *Predictive Coding with Spiking Neural Networks: a Survey* (2024/2025)
- **Authors:** Alexander Ororbia, Daniel Kifer (2022); Alexander Ororbia (2023); Antony W. N'dri, William Gebhardt, Céline Teulière, Fleur Zeldenrust, Rajesh P. N. Rao, Jochen Triesch, Alexander G. Ororbia (2024/2025)
- **Publication year:** 2022 / 2023 / 2024–2025
- **Journal or conference:** *Nature Communications*, 13, 2064 (2022); *Neurocomputing*, 544, 126292 (2023); *Neural Networks*, 196, 108371 (arXiv:2409.05386)
- **DOI or verified URL:** [https://doi.org/10.1038/s41467-022-29632-7](https://doi.org/10.1038/s41467-022-29632-7) | [https://doi.org/10.1016/j.neucom.2023.126292](https://doi.org/10.1016/j.neucom.2023.126292) | [https://doi.org/10.1016/j.neunet.2025.108371](https://doi.org/10.1016/j.neunet.2025.108371)
- **Research problem:** Adapting predictive coding and variational free-energy minimization directly to discrete spiking neurons and continual online event streams without backpropagation.
- **Proposed methodology:** Formulate Neural Generative Coding (NGC) and Spiking Neural Predictive Coding (SpNCN) where spiking state units and error units interact through local Hebbian / three-factor synaptic rules.
- **Architecture or algorithm:** NGC / SpNCN (implemented in `ngc-learn`), combining LIF-style spiking dynamics with local mismatch/error-unit plasticity.
- **Datasets used:** Split-MNIST, Fashion-MNIST, NotMNIST, continual streaming benchmarks (exact numbers require full-text inspection).
- **Experimental findings:** Demonstrated online, backprop-free continual learning with reduced catastrophic forgetting in spiking networks, while N'dri et al. (2024/2025) systematically catalogued the challenges of bridging spiking discontinuities with predictive error-minimization stability and scaling to deep/temporal tasks.
- **Hardware platform, if applicable:** Software simulation (`ngc-learn`); explicitly targets neuromorphic local-learning hardware compatibility.
- **Limitations:** Not yet demonstrated at competitive accuracy on long-range neuromorphic sequence benchmarks (e.g., SSC, 1Mpx event detection, LRA) relative to SG-BPTT or Spiking SSMs.
- **Relevance to this project:** Anchor literature for H4 (free-energy-based local learning) and directly informs how prediction errors could drive sparse event-driven tokenization.
- **Potential research opportunities:** Benchmarking Spiking Predictive Coding specifically on tokenized event streams (SHD/SSC/DVS) against SG-BPTT and e-prop.
