# Stream 1 — Spatio-Temporal Feature Extraction and Spike Embeddings — Literature Review

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Literature Review  
**Research Question:** *How can raw asynchronous spike events be transformed into meaningful spatio-temporal token embeddings while preserving important temporal information?*

> **Verification Note:** All bibliographic details and DOIs below were verified during Phase 0. Where full-text tables were not directly parsed, findings reflect verified abstracts/published summaries and are marked accordingly.

---

## 1. Thematic Scope

Mainstream AI pipelines rely on well-established tokenization front-ends (e.g., BPE subword tokens for text, ViT patch embeddings for images, STFT/Mel-spectrograms + convolutional front-ends for audio). In contrast, neuromorphic sensors (Dynamic Vision Sensors, silicon cochleas) and upstream spiking layers emit sparse, asynchronous event tuples $e_k = (x_k, y_k, p_k, t_k)$ at microsecond resolution. Current approaches either:
- Collapse events into **fixed-window dense frames** (destroying microsecond temporal order and re-introducing frame redundancy), or
- Feed **raw microsecond bins** directly into deep SNNs (producing prohibitive sequence lengths $T \sim 10^3\text{–}10^5$ and vanishing gradients).

This review examines event sensing, spike encoding/decoding, time-surfaces, differentiable event representations, delta/sigma-delta coding, and event-based tokenization.

---

## 2. Detailed Paper Analyses

### Paper 1: Lichtsteiner, Posch & Delbrück (2008) — The Dynamic Vision Sensor (DVS)
- **Paper title:** *A 128 × 128 120 dB 15 μs Latency Asynchronous Temporal Contrast Vision Sensor*
- **Authors:** Patrick Lichtsteiner, Christoph Posch, Tobi Delbrück
- **Publication year:** 2008
- **Journal or conference:** *IEEE Journal of Solid-State Circuits*, 43(2), 566–576
- **DOI or verified URL:** [https://doi.org/10.1109/JSSC.2007.914337](https://doi.org/10.1109/JSSC.2007.914337)
- **Research problem:** Frame-based CMOS cameras sample scenes synchronously at fixed frame rates, causing motion blur, temporal aliasing, high redundant bandwidth, and limited dynamic range.
- **Proposed methodology:** Design an asynchronous pixel circuit that responds solely to logarithmic relative intensity changes (`Δ ln I > ±θ`), emitting address-event representation (AER) spikes.
- **Architecture or algorithm:** 128×128 asynchronous temporal-contrast pixel array with AER readout.
- **Datasets used:** Hardware sensor characterization (latency, dynamic range, temporal contrast sensitivity).
- **Experimental findings:** Achieved 120 dB dynamic range, ~15 μs minimum latency, and sparse event-driven output proportional to scene dynamics rather than fixed frame rate.
- **Hardware platform, if applicable:** Custom mixed-signal CMOS neuromorphic vision sensor (DVS128).
- **Limitations:** Sensitive to background junction-leakage noise and refractory/arbitration saturation under high scene clutter; outputs unaligned asynchronous spike streams incompatible with synchronous dense tensor architectures without front-end conversion.
- **Relevance to this project:** Defines the physical origin of asynchronous microsecond-scale spatio-temporal spike events that Stream 1 must tokenize.
- **Potential research opportunities:** Designing hardware-friendly spike tokenizers that directly exploit AER polarity and inter-spike interval statistics rather than rasterizing into dense frames.

---

### Paper 2: Gallego et al. (2020/2022) — Event-Based Vision Survey
- **Paper title:** *Event-Based Vision: A Survey*
- **Authors:** Guillermo Gallego, Tobi Delbrück, Garrick Orchard, Chiara Bartolozzi, Brian Taba, Andrea Censi, Stefan Leutenegger, Andrew J. Davison, Jörg Conradt, Kostas Daniilidis, Davide Scaramuzza
- **Publication year:** 2022 (Early Access 2020)
- **Journal or conference:** *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 44(1), 154–180
- **DOI or verified URL:** [https://doi.org/10.1109/TPAMI.2020.3008413](https://doi.org/10.1109/TPAMI.2020.3008413)
- **Research problem:** Consolidating event-camera hardware principles, event representations, and algorithmic paradigms across vision, robotics, and neuromorphic computing.
- **Proposed methodology:** Comprehensive taxonomy comparing individual-event processing (filters, SNNs) vs. event-packet representations (event frames, time surfaces, voxel grids, point sets, graphs).
- **Architecture or algorithm:** Comparative survey across representation methods and processing backbones (SNNs, CNNs, RNNs, geometric estimators).
- **Datasets used:** Synthesizes benchmarks across DVS128 Gesture, N-MNIST, MVSEC, Prophesee automotive datasets, etc.
- **Experimental findings:** Highlighted a fundamental trade-off: packet/frame representations unlock mature deep learning backbones at the cost of fine temporal resolution and sparsity, whereas pure event-by-event SNN processing preserves microsecond fidelity but struggles with deep feature learning and spatial hierarchy.
- **Hardware platform, if applicable:** Surveys DVS/ATIS/DAVIS sensors and neuromorphic processors (SpiNNaker, Loihi, TrueNorth).
- **Limitations:** Predates Transformer/SSM-era event tokenization; lacks unified representation guidelines connecting neuromorphic front-ends to long-range sequence models.
- **Relevance to this project:** Establishes the canonical taxonomy of naive event representations (fixed frames, time surfaces, voxel grids) and motivates the search for learned spatio-temporal tokens.
- **Potential research opportunities:** Formalizing token quality metrics (mutual information / temporal fidelity vs. token rate / sparsity) across event representations.

---

### Paper 3: Auge et al. (2021) — Survey of Spike Encoding Techniques
- **Paper title:** *A Survey of Encoding Techniques for Signal Processing in Spiking Neural Networks*
- **Authors:** Daniel Auge, Julian Hille, Etienne Mueller, Alois Knoll
- **Publication year:** 2021
- **Journal or conference:** *Neural Processing Letters*, 53, 4693–4710
- **DOI or verified URL:** [https://doi.org/10.1007/s11063-021-10562-2](https://doi.org/10.1007/s11063-021-10562-2)
- **Research problem:** Continuous sensory signals must be encoded into spikes for SNN computation, yet no systematic comparison existed across rate, temporal, and delta/ben's spiker algorithms.
- **Proposed methodology:** Categorize and benchmark rate coding, time-to-first-spike (TTFS), phase coding, burst coding, and temporal-contrast / step-forward (SF) / Ben's Spiker Algorithm (BSA) / delta modulation.
- **Architecture or algorithm:** Analytical and empirical evaluation of spike encoders coupled with signal reconstruction and SNN classification.
- **Datasets used:** Synthetic signals, ECG/audio waveforms, and classification benchmarks (per published summary; exact figures require full-text access).
- **Experimental findings:** Temporal and delta-modulation encoders achieve substantially higher information efficiency (bits per spike) and lower spike counts than rate coding, though rate coding remains more noise-tolerant. Fixed-window rate binning blurs sub-window spike timing.
- **Hardware platform, if applicable:** Software simulation with hardware-efficiency discussion.
- **Limitations:** Focuses on sensor-to-spike encoding (raw signal → spikes) rather than spike-to-token representation learning (spikes → intermediate spatio-temporal embeddings for sequence models).
- **Relevance to this project:** Directly informs Stream 1's analysis of delta coding, fixed-window encoding, and the sparsity–information trade-off (H1, H2).
- **Potential research opportunities:** Combining adaptive delta/sigma-delta front-end encoders with downstream learnable spatio-temporal tokenizers.

---

### Paper 4: Yoon (2017) & Nair & Indiveri (2019) — Sigma-Delta Spike Coding
- **Paper title:** *LIF and Simplified SRM Neurons Encode Signals Into Spikes via a Form of Asynchronous Pulse Sigma-Delta Modulation* (Yoon, 2017) and *An Ultra-Low Power Sigma-Delta Neuron Circuit* (Nair & Indiveri, 2019)
- **Authors:** Young-Chul Yoon (2017); Manu V. Nair, Giacomo Indiveri (2019)
- **Publication year:** 2017 / 2019
- **Journal or conference:** *IEEE Transactions on Neural Networks and Learning Systems* (Yoon, 2017; arXiv:1609.00523) / *IEEE International Symposium on Circuits and Systems (ISCAS)* 2019 (Nair & Indiveri)
- **DOI or verified URL:** [https://arxiv.org/abs/1609.00523](https://arxiv.org/abs/1609.00523) (exact IEEE TNNLS/ISCAS DOIs require direct IEEE Xplore lookup; marked partially verified at preprint/index level)
- **Research problem:** Providing a rigorous signal-processing interpretation of how spiking neurons encode continuous time-varying signals into asynchronous spike trains with minimal quantization error.
- **Proposed methodology:** Prove mathematical equivalence between LIF membrane integration-reset dynamics and asynchronous pulse Sigma-Delta Modulation (ΣΔM), where feedback reset acts as quantization error shaping; Nair & Indiveri realize ultra-low-power mixed-signal ΣΔ neuron circuits.
- **Architecture or algorithm:** Asynchronous ΣΔ spiking encoder / neuron with error-feedback integration.
- **Datasets used:** Bandlimited continuous signals and synthetic temporal waveforms.
- **Experimental findings:** Showed that ΣΔ spiking coding pushes quantization noise out of band and only transmits updates when accumulated residual exceeds threshold—achieving high signal reconstruction fidelity at sparse spike rates.
- **Hardware platform, if applicable:** Mixed-signal neuromorphic CMOS (Nair & Indiveri); conceptually supported via graded/delta messages on Loihi 2 (Sigma-Delta Neural Networks, SDNN).
- **Limitations:** Classical ΣΔ coding encodes 1D/local channels independently without learning cross-channel spatio-temporal semantic tokens.
- **Relevance to this project:** Provides a mathematically principled foundation for event-driven delta/sigma-delta tokenization (H2) where tokens are emitted only upon significant state innovation.
- **Potential research opportunities:** Multi-channel learnable sigma-delta tokenizers that aggregate spatial context before emitting quantized/graded event tokens.

---

### Paper 5: Lagorce et al. (2017) — HOTS: Hierarchy of Event-Based Time-Surfaces
- **Paper title:** *HOTS: A Hierarchy of Event-Based Time-Surfaces for Pattern Recognition*
- **Authors:** Xavier Lagorce, Garrick Orchard, Francesco Galluppi, Bertram E. Shi, Ryad B. Benosman
- **Publication year:** 2017
- **Journal or conference:** *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 39(7), 1346–1359
- **DOI or verified URL:** [https://doi.org/10.1109/TPAMI.2016.2574707](https://doi.org/10.1109/TPAMI.2016.2574707)
- **Research problem:** Learning hierarchical spatio-temporal features directly from asynchronous event streams without collapsing events into artificial fixed-rate frames.
- **Proposed methodology:** Define an exponentially decaying local **time surface** centered on each incoming event, cluster recurring spatio-temporal motifs via online unsupervised learning (cosine similarity), and pass cluster-assignment events to higher hierarchy layers with longer decay constants `τ`.
- **Architecture or algorithm:** Multi-layer unsupervised Time-Surface hierarchy (HOTS).
- **Datasets used:** N-MNIST, POKER-DVS, visual digit/letter/car datasets (per TPAMI abstract; exact tables require full-text access).
- **Experimental findings:** Demonstrated purely event-driven hierarchical feature extraction with progressively wider spatial receptive fields and longer temporal decay constants across layers.
- **Hardware platform, if applicable:** CPU/event-driven simulation; memory-access patterns map naturally to local event-triggered updates.
- **Limitations:** Unsupervised clustering prototypes lack end-to-end task alignment, struggle on complex high-resolution dynamic scenes, and rely on hand-crafted exponential time-surface decay constants.
- **Relevance to this project:** Early proof-of-concept of **event-driven hierarchical temporal abstraction** (spikes → intermediate motif events → higher-level representations) directly aligned with Stream 1.
- **Potential research opportunities:** Modernizing HOTS-style multi-timescale event surfaces with differentiable/learnable prototypes or spiking state-space front-ends.

---

### Paper 6: Zhu et al. (2019) — Event Voxel Grid Representation
- **Paper title:** *Unsupervised Event-based Learning of Optical Flow, Depth, and Egomotion*
- **Authors:** Alex Zihao Zhu, Liangzhe Yuan, Kenneth Chaney, Kostas Daniilidis
- **Publication year:** 2019
- **Journal or conference:** *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 989–997
- **DOI or verified URL:** [https://doi.org/10.1109/CVPR.2019.00108](https://doi.org/10.1109/CVPR.2019.00108)
- **Research problem:** Standard 2D event histograms discard within-window temporal ordering, making velocity and motion estimation ambiguous for standard CNNs.
- **Proposed methodology:** Discretize a fixed event window `ΔT` into `B` temporal bins via bilinear temporal interpolation into a 3D spatio-temporal **Voxel Grid** tensor (`B × H × W`).
- **Architecture or algorithm:** Differentiable bilinear temporal binning into voxel grids feeding U-Net-like CNNs.
- **Datasets used:** MVSEC (Multi Vehicle Stereo Event Camera).
- **Experimental findings:** Preserving intra-window temporal ordering across `B` bins markedly improved optical flow and depth estimation over collapsed 2D event frames.
- **Hardware platform, if applicable:** Standard GPU (dense tensor CNN).
- **Limitations:** Re-introduces fixed-window synchronization (`ΔT`) and dense `B × H × W` tensors, destroying event sparsity and causing information loss when event rates vary widely (fast vs. slow motion).
- **Relevance to this project:** Canonical baseline for Gap #3 (limitations of fixed-window temporal encoding) against which adaptive/event-driven tokenizers must be compared.
- **Potential research opportunities:** Replacing fixed `ΔT` voxel grids with adaptive event-count or entropy-triggered spatio-temporal tokens.

---

### Paper 7: Gehrig et al. (2019) — Event Spike Tensor (EST)
- **Paper title:** *End-to-End Learning of Representations for Asynchronous Event-Based Data*
- **Authors:** Daniel Gehrig, Antonio Loquercio, Konstantinos G. Derpanis, Davide Scaramuzza
- **Publication year:** 2019
- **Journal or conference:** *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 5633–5643
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.1904.08245](https://doi.org/10.48550/arXiv.1904.08245)
- **Research problem:** Hand-crafted event representations (histograms, voxel grids, fixed time surfaces) are suboptimal because they fix the temporal kernel and measurement statistic prior to task training.
- **Proposed methodology:** Formulate a general Event Field framework and replace fixed bilinear temporal kernels with a shared **learnable MLP temporal kernel** applied to normalized event timestamps before grid aggregation—the Event Spike Tensor (EST).
- **Architecture or algorithm:** Learnable point-wise MLP measurement/kernel function + grid projection + ResNet backbone.
- **Datasets used:** N-Cars, N-Caltech101, MVSEC (verified in ICCV/arXiv record; exact table values require full-text access).
- **Experimental findings:** Outperformed hand-crafted representations (two-channel histograms, time surfaces, voxel grids) across classification and optical-flow tasks by tailoring temporal weighting end-to-end.
- **Hardware platform, if applicable:** GPU (dense tensor after grid projection).
- **Limitations:** Converts asynchronous events back into dense 4D grid tensors over fixed time windows, sacrificing sparsity and asynchronous neuromorphic hardware compatibility.
- **Relevance to this project:** Demonstrates the clear benefit of **learnable spike-to-representation front-ends** over fixed binning, while highlighting the remaining gap of producing *sparse, event-driven tokens* rather than dense frames.
- **Potential research opportunities:** Adapting learnable temporal kernels into sparse, neuromorphic-compatible spiking/event-driven token embeddings.

---

### Paper 8: Cannici et al. (2020) — Matrix-LSTM
- **Paper title:** *Matrix-LSTM: A Differentiable Recurrent Surface for Asynchronous Event-Based Data*
- **Authors:** Marco Cannici, Marco Ciccone, Andrea Romanoni, Matteo Matteucci
- **Publication year:** 2020
- **Journal or conference:** *European Conference on Computer Vision (ECCV)* 2020
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2001.03455](https://doi.org/10.48550/arXiv.2001.03455)
- **Research problem:** Fixed temporal kernels (even learnable point-wise MLPs like EST) cannot capture ordered multi-event temporal dynamics occurring at a given spatial location.
- **Proposed methodology:** Maintain a grid of recurrent LSTM cells (Matrix-LSTM) where each spatial pixel/patch processes incoming asynchronous events sequentially as an event-driven recurrence, producing a learned 2D representation surface.
- **Architecture or algorithm:** Spatially arranged shared-weight LSTM cells over `(x, y, Δt, p)` event streams feeding a CNN classifier.
- **Datasets used:** N-Cars, N-Caltech101, ASL-DVS (per ECCV/arXiv record).
- **Experimental findings:** Outperformed hand-crafted and point-wise EST representations by capturing local temporal dependencies across consecutive events at each pixel.
- **Hardware platform, if applicable:** GPU simulation; LSTM gates/tanh/sigmoid are expensive and non-spiking on neuromorphic chips.
- **Limitations:** Standard dense LSTM cells use floating-point multiplications and continuous activations rather than sparse spikes; still outputs a dense 2D feature map at readout intervals.
- **Relevance to this project:** Strong architectural precedent for **recurrent stateful front-ends** transforming raw `(x, y, p, t)` events into learned embeddings; suggests replacing expensive LSTMs with spiking/SSM front-end cells.
- **Potential research opportunities:** Replacing Matrix-LSTM pixel cells with lightweight ALIF, BRF, or spiking SSM cells to yield sparse spatio-temporal token streams.

---

### Paper 9: Sabater, Montesano & Murillo (2022/2023) — Event Transformer (EvT / EvT+)
- **Paper title:** *Event Transformer. A sparse-aware solution for efficient event data processing* (2022) / *Event Transformer+. A Multi-Purpose Solution for Efficient Event Data Processing* (2023)
- **Authors:** Alberto Sabater, Luis Montesano, Ana C. Murillo
- **Publication year:** 2022 / 2023
- **Journal or conference:** arXiv:2204.03355 (2022) / *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 45(12), 16013–16020 (2023)
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2204.03355](https://doi.org/10.48550/arXiv.2204.03355) | [https://doi.org/10.1109/TPAMI.2023.3311336](https://doi.org/10.1109/TPAMI.2023.3311336)
- **Research problem:** Dense patch tokenization in Vision Transformers wastes computation processing empty spatial patches where no DVS events occurred.
- **Proposed methodology:** Group events into sparse spatio-temporal patch tokens, discard inactive/empty patches completely, and process only active patch tokens through a Transformer backbone.
- **Architecture or algorithm:** Sparse patch-based event tokenizer + multi-scale Transformer encoder (`EvT` / `EvT+`).
- **Datasets used:** DVS128 Gesture, SL-Animals-DVS, ASL-DVS, N-Cars, N-Caltech101, Prophesee 1Mpx (per TPAMI/arXiv summaries; exact numbers require full-text access).
- **Experimental findings:** Achieved high accuracy with substantial FLOP and parameter reductions by eliminating computation on empty spatial regions.
- **Hardware platform, if applicable:** GPU/CPU (non-spiking Transformer).
- **Limitations:** Still relies on fixed time-slice grouping to form patches, uses non-spiking self-attention (`O(N_tok^2)` in token count), and is not directly neuromorphic-hardware native.
- **Relevance to this project:** Directly demonstrates the power of **sparse event tokenization**—bridging raw events to sequence models—while leaving open how to make token formation *event-driven* and *neuromorphic-compatible* (Streams 1–3).
- **Potential research opportunities:** Combining sparse active-patch tokenization with event-triggered token emission and spiking SSM backbones.
