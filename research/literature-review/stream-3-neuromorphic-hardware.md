# Stream 3 — Neuromorphic Hardware and Co-Design — Literature Review

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Literature Review  
**Research Question:** *Which representation-learning and sequence-modelling approaches can map efficiently onto real neuromorphic hardware?*

> **Verification Note:** All hardware specifications, bibliographic metadata, and DOIs below reflect verified academic publications and official documentation retrieved during Phase 0. Where full-text experimental tables were not directly parsed, findings are explicitly scoped to verified abstracts/technical documentation.

---

## 1. Thematic Scope

Algorithms designed purely on GPUs frequently fail or lose their efficiency advantage when deployed onto neuromorphic silicon due to:
1. **Strict local on-chip SRAM limits** vs. costly off-chip DRAM fetches.
2. **Fixed-point arithmetic and quantization** (8-bit / 16-bit integer MACs or fixed-point membrane accumulators).
3. **Packetized Network-on-Chip (NoC) routing and fan-in/fan-out limits** (bandwidth saturation under dense spike bursts).
4. **Supported neuron/synapse instructions** (LIF/ALIF/resonator microcode vs. arbitrary floating-point non-linearities such as GELU/Softmax/SiLU).

This stream reviews Intel Loihi 2, SpiNNaker2, the anchor full-density cortical benchmark paper (Senk et al., 2025/2026), and interoperability via Neuromorphic Intermediate Representation (NIR).

---

## 2. Detailed Paper Analyses

### Paper 1: Maass (1997) — Third-Generation Spiking Neural Networks
- **Paper title:** *Networks of spiking neurons: The third generation of neural network models*
- **Authors:** Wolfgang Maass
- **Publication year:** 1997
- **Journal or conference:** *Neural Networks*, 10(9), 1659–1671
- **DOI or verified URL:** [https://doi.org/10.1016/S0893-6080(97)00011-7](https://doi.org/10.1016/S0893-6080(97)00011-7)
- **Research problem:** Establishing the theoretical computational power of spike-timing networks compared to threshold gates (1st generation) and sigmoidal rate neurons (2nd generation).
- **Proposed methodology:** Formal circuit-complexity proofs showing that networks of spiking neurons using temporal coding (time-to-first-spike / inter-spike timing) can compute functions with strictly fewer neurons than sigmoidal MLPs.
- **Architecture or algorithm:** Temporal-coding spiking threshold circuits.
- **Datasets used:** Theoretical computational complexity constructions.
- **Experimental findings:** Proved that temporal spike coding carries strictly greater representational efficiency per neuron than static rate coding.
- **Hardware platform, if applicable:** Conceptual foundation for spike-timing neuromorphic hardware.
- **Limitations:** Assumes noiseless exact spike timing in idealized proofs; does not provide practical gradient training or hardware memory-mapping rules.
- **Relevance to this project:** Provides theoretical justification for Hypothesis H1—preserving precise spike timing in spatio-temporal representations rather than collapsing to coarse spike counts.
- **Potential research opportunities:** Translating temporal-coding efficiency into robust quantized token representations under hardware noise/discretization.

---

### Paper 2: Davies et al. (2021) — Advancing Neuromorphic Computing With Loihi
- **Paper title:** *Advancing Neuromorphic Computing With Loihi: A Survey of Results and Outlook*
- **Authors:** Mike Davies, Andreas Wild, Garrick Orchard, Yulia Sandamirskaya, Gabriel A. F. Fonseca Guerra, Prasad Joshi, Philipp Plank, Sumedh R. Risbud
- **Publication year:** 2021
- **Journal or conference:** *Proceedings of the IEEE*, 109(5), 911–934
- **DOI or verified URL:** [https://doi.org/10.1109/JPROC.2021.3067593](https://doi.org/10.1109/JPROC.2021.3067593)
- **Research problem:** Identifying which algorithmic workloads genuinely achieve order-of-magnitude latency and energy gains on asynchronous digital neuromorphic silicon (Intel Loihi) compared to CPUs/GPUs.
- **Proposed methodology:** Multi-year cross-application benchmark synthesis spanning deep SNNs, recurrent/attractor networks, event-based vision/tactile sensing, optimization (QUBO/CSP), and on-chip learning.
- **Architecture or algorithm:** Loihi 128-core asynchronous mesh (`14nm` process, fixed-function CUBA LIF + programmable three-factor plasticity engine).
- **Datasets used:** Diverse event-based perception, keyword spotting, olfactory, SLAM, and optimization benchmarks (exact table numbers require full-text inspection).
- **Experimental findings:** Found that **recurrent, sparse, event-driven workloads** (e.g., keyword spotting, event-camera processing, constraint satisfaction, LASSO/adaptive control) achieve orders-of-magnitude energy-delay improvements over CPUs/GPUs, whereas **dense feedforward CNNs** converted to rate-coded SNNs often show weak or negative neuromorphic gains due to spike traffic and memory bottlenecks.
- **Hardware platform, if applicable:** Intel Loihi (1st generation).
- **Limitations:** Loihi 1 was restricted to fixed-function CUBA LIF neuron equations and binary 1-bit spikes, limiting complex sequence models, oscillatory neurons, and graded representations.
- **Relevance to this project:** Crucial empirical warning for Stream 3: dense frame-based embeddings or high-rate spike bursts erode neuromorphic energy gains; sparse, recurrent, event-driven representations are essential.
- **Potential research opportunities:** Designing sparse event-driven tokenizers specifically to avoid spike-traffic bottlenecks on NoC-routed chips.

---

### Paper 3: Orchard et al. (2021 / 2022) — Loihi 2 & Resonator Neurons
- **Paper title:** *Efficient Neuromorphic Signal Processing with Loihi 2* (SiPS 2021) / *Efficient Neuromorphic Signal Processing with Resonator Neurons* (JSPS 2022)
- **Authors:** Garrick Orchard, E. Paxon Frady, Daniel Ben Dayan Rubin, Sophia Sanborn, Sumit Bam Shrestha, Friedrich T. Sommer, Mike Davies
- **Publication year:** 2021 (conference) / 2022 (expanded journal)
- **Journal or conference:** *IEEE Workshop on Signal Processing Systems (SiPS 2021)* / *Journal of Signal Processing Systems* (2022)
- **DOI or verified URL:** [https://doi.org/10.1007/s11265-022-01772-5](https://doi.org/10.1007/s11265-022-01772-5)
- **Research problem:** Overcoming Loihi 1's rigid LIF neuron equations and 1-bit spike payloads to support richer signal processing (such as STFT/spectral filtering, resonate-and-fire neurons, and graded event messages).
- **Proposed methodology:** Introduce **Intel Loihi 2** (`Intel 4` process, ~31 mm² die, 128 asynchronous NeuroCores + 6 Lakemont x86 cores, up to 1M neurons and ~120M synapses via on-chip SRAM) featuring **programmable microcode neuron pipelines** and **graded spikes** (up to 32-bit integer payloads). Demonstrate spike-based Short-Time Fourier Transform (STFT) and resonant signal processing.
- **Architecture or algorithm:** Programmable microcode Resonate-and-Fire / STFT resonator circuits with graded event messaging on Loihi 2.
- **Datasets used:** Audio/signal spectral decomposition benchmarks and Loihi 2 vs. CPU/Loihi 1 power/latency profiling.
- **Experimental findings:** Showed that programmable microcode + graded spikes enable efficient oscillatory/spectral signal transforms directly on asynchronous silicon, bridging signal-processing front-ends and spiking computation.
- **Hardware platform, if applicable:** Intel Loihi 2 (`Intel 4` process, on-chip SRAM, Lava software framework).
- **Limitations:** Strictly constrained by on-chip SRAM capacity (no external high-bandwidth DRAM per NeuroCore like GPUs); microcode arithmetic uses integer/fixed-point operations without native FP32/softmax hardware; physical chip access requires INRC membership.
- **Relevance to this project:** Directly informs Stream 1 & Stream 3 co-design: Loihi 2's **graded spikes** and **microcode programmability** mean spatio-temporal tokens can be transmitted as sparse graded event packets rather than only binary bursts, while resonator microcode can implement spectral or diagonal SSM recurrences!
- **Potential research opportunities:** Mapping quantized spiking SSMs or resonator-based spatio-temporal tokenizers onto Loihi 2 graded-spike microcode.

---

### Paper 4: Gonzalez et al. (2024) — SpiNNaker2 Architecture
- **Paper title:** *SpiNNaker2: A Large-Scale Neuromorphic System for Event-Based and Asynchronous Machine Learning*
- **Authors:** Hector A. Gonzalez, Jiaxin Huang, Florian Kelber, Khaleelulla Khan Nazeer, Tim Langer, Chen Liu, Matthias Lohrmann, Amirhossein Rostami, Mark Schöne, Bernhard Vogginger, Timo C. Wunderlich, Yexin Yan, Mahmoud Akl, Christian Mayr
- **Publication year:** 2024
- **Journal or conference:** arXiv preprint (`arXiv:2401.04491`)
- **DOI or verified URL:** [https://arxiv.org/abs/2401.04491](https://arxiv.org/abs/2401.04491)
- **Research problem:** Traditional neuromorphic chips restrict users to rigid spiking models, while GPUs waste energy on dense synchronous execution for sparse event-based workloads.
- **Proposed methodology:** Architect **SpiNNaker2** in 22nm FDSOI (`22FDX`) with Adaptive Body Biasing (ABB) and per-core Dynamic Voltage and Frequency Scaling (DVFS): **153 ARM Cortex-M4F cores** per chip connected via a Globally Asynchronous Locally Synchronous (GALS) Network-on-Chip, **19 MB on-chip SRAM**, **2 GB external LPDDR4 DRAM**, **64-unit 8-bit/16-bit fixed-point MAC accelerators** per core (with 29-bit accumulator, hardware ReLU/quantization), and dedicated **fixed-point Exp/Log accelerators**.
- **Architecture or algorithm:** Hybrid event-based SNN + sparse/quantized ANN many-core architecture programmed via `py-spinnaker2`.
- **Datasets used:** Event-based language/sequence models (EGRU), EventProp sparse backpropagation, CNNs, and spiking benchmarks (exact tables require full-text verification).
- **Experimental findings:** Demonstrated flexible execution of both SNNs and hybrid event-based ML workloads (e.g., EGRU language models and EventProp) with fine-grained DVFS power scaling and substantial energy savings over GPU execution.
- **Hardware platform, if applicable:** SpiNNaker2 (`22nm FDSOI`), SpiNNcloud multi-chip systems.
- **Limitations:** Per-core SRAM is modest (necessitating careful weight/state partitioning or slower LPDDR4 DRAM accesses); MAC accelerators operate on 8-bit/16-bit fixed-point integers, requiring quantization-aware design for SSMs or embeddings; remote/cloud access requires institutional allocation (`SpiNNcloud`).
- **Relevance to this project:** Core Stream 3 hardware target alongside Loihi 2 (and natively connected to Project Lead Dr Oliver Rhodes's SpiNNaker research lineage). SpiNNaker2's **MAC arrays + Exp/Log accelerators** are uniquely well-matched to hybrid **front-end tokenizers + diagonal spiking SSMs**.
- **Potential research opportunities:** Co-designing fixed-point INT8/INT16 quantized spatio-temporal tokenizers + diagonal SSM layers targeting SpiNNaker2's MAC and Exp/Log hardware units.

---

### Paper 5: Senk et al. (2025 / 2026) — Anchor Paper: Full-Density Cortical Microcircuit Race
- **Paper title:** *Constructive community race: full-density spiking neural network model drives neuromorphic computing*
- **Authors:** Johanna Senk, Anno C. Kurth, Markus Diesmann, Steve Furber, Tobias Gemmeke, Bruno Golosio, Arne Heittmann, James C. Knight, Eric Müller, Tobias Noll, Thomas Nowotny, Gorka Peraza Coppola, Luca Peres, Oliver Rhodes, Andrew Rowley, Johannes Schemmel, Tim Stadtmann, Gianmarco Tiddia, Sacha J. van Albada, José Villamar
- **Publication year:** 2025 (arXiv May 2025) / 2026 (journal publication Feb 2026)
- **Journal or conference:** *Neuromorphic Computing and Engineering*, Vol. 6, No. 1, 012001 (preprint: `arXiv:2505.21185`)
- **DOI or verified URL:** [https://doi.org/10.1088/2634-4386/ae379a](https://doi.org/10.1088/2634-4386/ae379a) | [https://doi.org/10.48550/arXiv.2505.21185](https://doi.org/10.48550/arXiv.2505.21185)
- **Research problem:** Evaluating and comparing neuromorphic hardware (SpiNNaker, SpiNNaker2, BrainScaleS, Loihi, FPGAs) and HPC simulators (NEST, GeNN on GPUs) requires a biologically realistic, unscaled benchmark that avoids artificial network thinning/downscaling artifacts.
- **Proposed methodology:** Trace the decade-long community benchmark race centered on the full-density Potjans–Diesmann cortical microcircuit (~$1\text{ mm}^2$ cortex, $\sim 10^5$ neurons, $\sim 10^9$ synapses), establishing standardized system performance metrics: **real-time factor ($q_{\text{RTF}}$)** and **energy per synaptic event ($E_{\text{syn}}$)**, alongside benchmark design guidelines.
- **Architecture or algorithm:** Comparative cross-platform execution of full-density recurrent LIF microcircuits across HPC CPU clusters, GPU simulators (GeNN), and neuromorphic hardware (SpiNNaker/SpiNNaker2, BrainScaleS, etc.).
- **Datasets used:** Full-density Potjans–Diesmann cortical microcircuit simulation model (spontaneous asynchronous irregular spiking dynamics).
- **Experimental findings:** Showed that hardware–software co-design pushed execution to and beyond real-time ($q_{\text{RTF}} \le 1$) while achieving orders-of-magnitude reductions in energy per synaptic event ($E_{\text{syn}}$) on neuromorphic systems compared to conventional von Neumann architectures. Demonstrated that preserving full connectivity density exposes real NoC routing, memory-bandwidth, and synaptic-lookup bottlenecks hidden by toy/downscaled networks.
- **Hardware platform, if applicable:** Cross-platform: SpiNNaker / SpiNNaker2, BrainScaleS, FPGAs, GPUs (GeNN), HPC CPUs (NEST).
- **Limitations:** Focuses on canonical spontaneous microcircuit dynamics (biologically grounded computational neuroscience benchmark) rather than task-driven representation learning, sensory event tokenization, or long-range ML sequence tasks.
- **Relevance to this project:** **Anchor Paper #1** (co-authored by both Research Leads, Dr Oliver Rhodes and Dr Luca Peres). Establishes the rigor required for Stream 3 hardware evaluation: never rely solely on downscaled toy metrics or optimistic FLOP/SynOp estimates—measure true routing, memory-access, real-time factor ($q_{\text{RTF}}$), and energy per synaptic event ($E_{\text{syn}}$) without hiding hardware bottlenecks.
- **Potential research opportunities:** Extending Senk et al.'s rigorous full-scale hardware-benchmarking methodology (real-time factor, memory footprint, spike-routing load, $E_{\text{syn}}$) from biological microcircuits to task-driven spatio-temporal representation + Spiking SSM pipelines on SpiNNaker2 and Loihi 2.

---

### Paper 6: Pedersen et al. (2024) — Neuromorphic Intermediate Representation (NIR)
- **Paper title:** *Neuromorphic intermediate representation: A unified instruction set for interoperable brain-inspired computing*
- **Authors:** Jens Egholm Pedersen, Steven Abreu, Matthias Jobst, Gregor Lenz, Vittorio Fra, Felix Christian Bauer, Dylan Richard Muir, Peng Zhou, Bernhard Vogginger, Kade Heckel, Gianvito Urgese, Sadasivan Shankar, Terrence C. Stewart, Sadique Sheik, Jason K. Eshraghian
- **Publication year:** 2024
- **Journal or conference:** *Nature Communications*, 15, 8122
- **DOI or verified URL:** [https://doi.org/10.1038/s41467-024-52259-9](https://doi.org/10.1038/s41467-024-52259-9)
- **Research problem:** Fragmentation across SNN software frameworks (snnTorch, Norse, SpikingJelly, Rockpool) and hardware platforms (Loihi 2, SpiNNaker2, Speck, Xylo, BrainScaleS-2) prevents portable model deployment and fair cross-hardware comparison.
- **Proposed methodology:** Define a continuous-time computational graph intermediate representation (**NIR**) capturing canonical neuromorphic primitives (LIF, CubaLIF, integrators, affine/conv operators, delays) that decouples model specification from simulator/hardware backends (`nirtorch`).
- **Architecture or algorithm:** Graph-based continuous-time IR (`nir`, `nirtorch`) bridging 7+ simulators and 4+ neuromorphic hardware targets including SpiNNaker2 (`py-spinnaker2`) and Intel Loihi (via Lava/extensions).
- **Datasets used:** Cross-platform CNN/RNN/LIF deployment tasks (e.g., speech/vision classification benchmarks; exact numbers require full-text access).
- **Experimental findings:** Demonstrated model portability across diverse simulators and physical neuromorphic hardware platforms while exposing subtle simulation-vs-hardware discrepancies (discretization step `dt`, fixed-point quantization, reset conventions).
- **Hardware platform, if applicable:** Cross-hardware (SpiNNaker2, Loihi 2 / Lava, BrainScaleS-2, SynSense Speck/Xylo).
- **Limitations:** Currently emphasizes standard feedforward/recurrent LIF primitives; custom adaptive (ALIF/BRF), SSM, or complex front-end tokenization blocks are not yet uniformly standardized across all hardware compilers.
- **Relevance to this project:** Directly addresses Gap #7 (simulation-to-hardware discrepancy) and provides an architectural bridge from PyTorch/`snnTorch` training (Phase 1+) to `py-spinnaker2` and Loihi 2 deployment (Stream 3).
- **Potential research opportunities:** Defining NIR-compatible primitives for spatio-temporal tokenizers and diagonal spiking SSM layers.

---

## 3. Hardware Constraint Comparison: Loihi 2 vs. SpiNNaker2

| Architectural Dimension | Intel Loihi 2 | SpiNNaker2 | Implications for Representation & Sequence Models |
|---|---|---|---|
| **Process Node** | Intel 4 (~31 mm²) | 22nm FDSOI (`22FDX`) with ABB & DVFS | Both offer ultra-low static/dynamic edge power |
| **Compute Cores** | 128 asynchronous NeuroCores + 6 Lakemont x86 | 153 ARM Cortex-M4F cores (GALS NoC) | Loihi 2 excels at fine-grained async events; SpiNNaker2 excels at flexible hybrid SNN+ANN math |
| **On-Chip Memory** | Dense distributed on-chip SRAM (~1M neurons, ~120M synapses/chip) | 19 MB distributed on-chip SRAM | Large dense embedding matrices or KV caches will spill/overflow SRAM |
| **Off-Chip Memory** | Host/chip interface (no per-core high-BW DRAM) | 2 GB external LPDDR4 DRAM per chip | SpiNNaker2 tolerates larger weights/tables at DRAM energy cost; Loihi 2 demands strict SRAM compactness |
| **Arithmetic & Accelerators** | Fixed-point integer pipeline + programmable microcode | 64× 8/16-bit fixed-point MAC array + Exp/Log accelerators per core | Softmax/FP32 MatMuls are unsupported or costly; fixed-point linear recurrences (`exp(AΔt)`) map naturally |
| **Spike Messaging** | Binary AND **graded spikes** (up to 32-bit integer payload) | Packetized multicast/point-to-point event packets (hybrid SNN/ANN payloads) | Graded/quantized spatio-temporal tokens map cleanly onto both platforms without unary burst explosion |
| **Primary Software Stack** | Lava (`lava-nc`, `lava-dl`) | `py-spinnaker2` (PyNN-like, Brian2 sim, NIR, Docker) | Both require Linux/remote cloud access for physical silicon |
