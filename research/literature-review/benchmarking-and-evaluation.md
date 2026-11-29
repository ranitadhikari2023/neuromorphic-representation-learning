# Benchmarking, Datasets, and Software Frameworks — Literature Review

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Literature Review  
**Scope:** NeuroBench benchmarking methodology (Yik et al., 2025), core neuromorphic sequence datasets, and SNN/event-data software ecosystems.

> **Verification Note:** All bibliographic metadata and DOIs below were verified during Phase 0. Where full-text experimental tables were not directly parsed, findings reflect verified abstracts and official documentation.

---

## 1. Anchor Benchmarking Paper: NeuroBench (Yik et al., 2025)

### Paper 1: Yik et al. (2025) — The NeuroBench Framework
- **Paper title:** *The NeuroBench framework for benchmarking neuromorphic computing algorithms and systems*
- **Authors:** Jason Yik, Korneel Van den Berghe, Douwe den Blanken, Younes Bouhadjar, Maxime Fabre, Paul Hueber, Weijie Ke, Mina A. Khoei, Denis Kleyko, Noah Pacik-Nelson, Alessandro Pierro, Philipp Stratmann, Pao-Sheng Vincent Sun, Guangzhi Tang, Shenqi Wang, Biyan Zhou, Soikat Hasan Ahmed, George V. Alamanos, et al. (broad multi-institution consortium across Harvard, TU Delft, Intel Labs, etc.)
- **Publication year:** 2025 (February 2025; open preprints from 2023)
- **Journal or conference:** *Nature Communications*, 16, 1545
- **DOI or verified URL:** [https://doi.org/10.1038/s41467-025-56739-4](https://doi.org/10.1038/s41467-025-56739-4)
- **Research problem:** Neuromorphic computing lacked standardized benchmarks, datasets, and unified complexity/system metrics, making fair comparison between SNNs, conventional ANNs, and different neuromorphic chips nearly impossible.
- **Proposed methodology:** Establish an open-source, dual-track benchmark harness separating hardware-independent algorithmic evaluation from physical hardware deployment:
  - **Algorithm Track (Hardware-Independent):** Measures task accuracy alongside **footprint** (bytes for parameters + states + buffers), **connection sparsity**, **activation sparsity**, and **SynOps** partitioned into dense ops, effective MACs, and sparse/binary ACs.
  - **System Track (Hardware-Dependent):** Measures **latency**, **energy consumption** (mW / Joules per inference), and **throughput** on physical hardware (e.g., Intel Loihi 2, SpiNNaker2, CPUs/GPUs).
- **Architecture or algorithm:** Standardized harness supporting PyTorch/snnTorch/Norse models (`neurobench` Python package) and hardware system baselines.
- **Datasets used:** Four inaugural domain tasks: (1) Few-Shot Continual Learning, (2) Event Camera Object Detection (1Mpx Automotive Detection), (3) Motor Cortical Decoding, and (4) Chaotic Time Series Prediction (Mackey–Glass / Lorenz).
- **Experimental findings:** Provided standardized baselines across CPUs, GPUs, Loihi 2, and SpiNNaker2; demonstrated that naive SynOp counting without accounting for dense front-ends or activation sparsity misrepresents true hardware efficiency, and showed order-of-magnitude power advantages on Loihi 2 for sparse constraint-satisfaction/event workloads.
- **Hardware platform, if applicable:** Cross-platform (CPU, GPU, Intel Loihi 2, SpiNNaker2, etc.).
- **Limitations:** Inaugural suite includes event vision and continuous motor/time-series decoding, but does not yet provide a standardized benchmark specifically isolating **spike-to-token front-end embeddings** across long-range asynchronous audio/vision sequence tasks; system-track hardware evaluations remain sparse across newer Spiking SSMs.
- **Relevance to this project:** **Anchor Paper #2.** NeuroBench provides the exact standardized metric vocabulary (Footprint, Connection Sparsity, Activation Sparsity, Effective MACs vs. ACs, Latency, Energy) required to evaluate Hypotheses H1–H5 rigorously and avoid inflated efficiency claims.
- **Potential research opportunities:** Integrating NeuroBench complexity hooks into Phase 1+ pipelines and contributing standardized front-end tokenization ablations to the NeuroBench methodology.

---

## 2. Core Neuromorphic Sequence Benchmarks

### Paper 2: Cramer et al. (2020) — SHD & SSC Datasets
- **Paper title:** *The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks*
- **Authors:** Benjamin Cramer, Yannik Stradmann, Johannes Schemmel, Friedemann Zenke
- **Publication year:** 2020
- **Journal or conference:** *IEEE Transactions on Neural Networks and Learning Systems (TNNLS)*, 33(7), 2744–2757
- **DOI or verified URL:** [https://doi.org/10.1109/TNNLS.2020.3044364](https://doi.org/10.1109/TNNLS.2020.3044364)
- **Research problem:** Early neuromorphic datasets (e.g., N-MNIST) lacked rich temporal dependencies—often solvable via simple spatial pooling over collapsed event frames—failing to test genuine spatio-temporal sequence learning.
- **Proposed methodology:** Convert audio speech recordings (spoken digits 0–9 in English and German, and 35-class Speech Commands) through a biologically realistic hydrodynamic basilar-membrane + hair-cell cochlear model (`700` frequency channels) to emit spike trains: **Spiking Heidelberg Digits (SHD)** (~10k samples, 20 classes) and **Spiking Speech Commands (SSC)** (~100k samples, 35 classes).
- **Architecture or algorithm:** Dataset benchmark evaluated with feedforward and recurrent LIF/ALIF SNNs trained via surrogate gradients.
- **Datasets used:** SHD and SSC.
- **Experimental findings:** Demonstrated that recurrent SNNs preserving temporal structure significantly outperform feedforward SNNs on SHD/SSC, establishing SHD/SSC as the *de facto* standard neuromorphic sequence benchmarks.
- **Hardware platform, if applicable:** Software/neuromorphic benchmark standard.
- **Limitations:** Most subsequent works bin SHD/SSC into coarse fixed frames (e.g., `10 ms`–`20 ms` bins, reducing ~1s clips to 50–100 steps), partially masking the microsecond asynchronous tokenization challenge; SHD is relatively small (~10k samples), risking overfitting without careful regularization.
- **Relevance to this project:** Primary audio-domain spike-sequence benchmarks planned for Phase 1+ hypothesis testing (H1–H4), specifically comparing microsecond-preserving tokenizers against coarse fixed-window binning.
- **Potential research opportunities:** Benchmarking at native sub-millisecond resolution vs. learned event-driven tokens on SHD and SSC.

---

### Paper 3: Perot et al. (2020) — 1 Megapixel Automotive Event Dataset
- **Paper title:** *Learning to Detect Objects with a 1 Megapixel Event Camera*
- **Authors:** Etienne Perot, Pierre de Tournemire, Davide Nitti, Jonathan Masci, Amos Sironi
- **Publication year:** 2020
- **Journal or conference:** *Advances in Neural Information Processing Systems (NeurIPS)* 33
- **DOI or verified URL:** [https://doi.org/10.48550/arXiv.2009.13436](https://doi.org/10.48550/arXiv.2009.13436)
- **Research problem:** Existing event-camera datasets had low spatial resolution (`128×128` to `304×240`) and short sequences, preventing evaluation of real-world high-resolution streaming perception.
- **Proposed methodology:** Release a large-scale (`1280×720`) automotive event-camera dataset (Prophesee 1Mpx) alongside Recurrent Event-based Detector (**RED**), combining dense convolutional feature extraction with ConvLSTM temporal memory and temporal-consistency loss.
- **Architecture or algorithm:** Dense event-tensor encoding + ConvLSTM recurrent detector (RED).
- **Datasets used:** Prophesee Gen1 (`304×240`) and 1Mpx (`1280×720`) Automotive Detection datasets.
- **Experimental findings:** Showed that recurrent temporal memory is critical for detecting stationary or slowly moving objects in event streams (where static scenes generate zero new events).
- **Hardware platform, if applicable:** GPU (dense ConvLSTM; later adopted as a NeuroBench Algorithm Track task).
- **Limitations:** Dense ConvLSTM over rasterized time bins discards event sparsity and exceeds edge neuromorphic SRAM budgets.
- **Relevance to this project:** Connects NeuroBench's event-vision task to the temporal persistence problem (stationary objects vanish without stateful token/sequence memory).
- **Potential research opportunities:** Event-driven sparse tokenization + SSM memory for streaming event vision at smaller scale (e.g., DVS128 Gesture / Gen1).

---

## 3. Neuromorphic Software Frameworks

### Paper 4: Eshraghian et al. (2023) — snnTorch
- **Paper title:** *Training Spiking Neural Networks Using Lessons From Deep Learning*
- **Authors:** Jason K. Eshraghian, Max Ward, Emre O. Neftci, Xinxin Wang, Gregor Lenz, Girish Dwivedi, Mohammed Bennamoun, Doo Seok Jeong, Wei D. Lu
- **Publication year:** 2023
- **Journal or conference:** *Proceedings of the IEEE*, 111(9), 1016–1054
- **DOI or verified URL:** [https://doi.org/10.1109/JPROC.2023.3308088](https://doi.org/10.1109/JPROC.2023.3308088)
- **Research problem:** Steep barrier to entry connecting computational neuroscience spike dynamics with PyTorch automatic differentiation, gradient-based optimization, and hardware deployment.
- **Proposed methodology:** Provide `snnTorch`, a PyTorch-native SNN library exposing stateful spiking layers (`Leaky`, `Synaptic`, `Alpha`, `RLeaky`, `RSynaptic`) as modular `torch.nn.Module` components supporting arbitrary surrogate gradients, spike-rate/latency coding utilities, and NIR export (`nirtorch`).
- **Architecture or algorithm:** PyTorch-integrated SNN library with surrogate gradients and temporal-loss primitives.
- **Datasets used:** Tutorials and benchmarks across MNIST, N-MNIST, SHD, DVS128 Gesture.
- **Experimental findings:** Demonstrated clean PyTorch interoperability, strong tutorial clarity, and compatibility with both `Tonic` and `NIR` (including `py-spinnaker2` workflows).
- **Hardware platform, if applicable:** PyTorch CPU/GPU; exports via NIR to SpiNNaker2/Loihi ecosystems.
- **Limitations:** Pure-PyTorch Python loop over `T` timesteps is slower than custom fused CUDA/Triton kernels (`SpikingJelly`) when `T` is very large (`>1000`); less focused on custom parallel SSM scans out of the box (though easily extended in pure PyTorch).
- **Relevance to this project:** Primary candidate SNN framework for Phase 1+ due to clean `PyTorch 2.x` + `Python 3.11/3.12` compatibility on Windows, first-class `Tonic` and `NIR` integration, and direct `py-spinnaker2` ecosystem alignment.

---

### Paper 5: Fang et al. (2023) — SpikingJelly
- **Paper title:** *SpikingJelly: An open-source machine learning infrastructure platform for spiking neural networks*
- **Authors:** Wei Fang, Yanqi Chen, Jianhao Ding, Zhaofei Yu, Timothée Masquelier, Ding Chen, Liwei Huang, Huihui Zhou, Guoqi Li, Yonghong Tian
- **Publication year:** 2023
- **Journal or conference:** *Science Advances*, 9(40), eadi1480
- **DOI or verified URL:** [https://doi.org/10.1126/sciadv.adi1480](https://doi.org/10.1126/sciadv.adi1480)
- **Research problem:** Training deep SNNs (e.g., Spiking ResNets, Spikformer) in pure Python over `T` steps incurs severe kernel-launch overhead.
- **Proposed methodology:** Build a PyTorch SNN framework offering both step-by-step (`s`) and multi-step (`m`) execution modes with optional CuPy/CUDA/Triton acceleration and integrated neuromorphic dataset loaders.
- **Architecture or algorithm:** Multi-backend PyTorch + CUDA/Triton SNN engine.
- **Datasets used:** ImageNet, CIFAR10-DVS, DVS128 Gesture, N-Caltech101, SHD.
- **Experimental findings:** Multi-step fused kernels deliver substantial training speedups for deep convolutional and Transformer SNNs on NVIDIA GPUs.
- **Hardware platform, if applicable:** NVIDIA GPUs (optional CUDA/Triton backends).
- **Limitations:** Custom CUDA/CuPy/Triton extensions can be fragile on Windows without matching system `nvcc` CUDA Toolkit (recall our audit found `nvcc` is not installed on the local Windows host); less tightly integrated with `py-spinnaker2`/NIR compared to `snnTorch`.
- **Relevance to this project:** Strong secondary/optional framework if high-throughput GPU multi-step training is required later on Linux/HPC.

---

### Paper 6: Pehle & Pedersen (2021) — Norse
- **Paper title:** *Norse - A deep learning library for spiking neural networks*
- **Authors:** Christian-Gernot Pehle, Jens Egholm Pedersen
- **Publication year:** 2021
- **Journal or conference:** Zenodo Software Release
- **DOI or verified URL:** [https://doi.org/10.5281/zenodo.4422025](https://doi.org/10.5281/zenodo.4422025)
- **Research problem:** Bridging continuous-time differential neuron equations and event-driven sparse PyTorch computation.
- **Proposed methodology:** Provide functional and stateful PyTorch spiking primitives (`LIF`, `LIFAdEx`, `CUBA`, `SuperSpike`) with clean ODE-aligned state tuples and NIR support.
- **Architecture or algorithm:** PyTorch functional/module SNN primitives with optional C++/CUDA extensions.
- **Datasets used:** MNIST, CIFAR, DVS benchmarks in examples.
- **Experimental findings:** Clean functional design suitable for custom ODE/differential equation prototyping and NIR interoperability.
- **Hardware platform, if applicable:** CPU/GPU PyTorch (optional native C++ extensions).
- **Limitations:** Smaller community and slower release cadence than `snnTorch`/`SpikingJelly`; native C++ extensions require build tools on Windows if compiled from source.
- **Relevance to this project:** Useful reference for functional continuous-time neuron state formulations and NIR compatibility.

---

### Paper 7: Lenz et al. (2021) — Tonic
- **Paper title:** *Tonic: event-based datasets and transformations*
- **Authors:** Gregor Lenz, Kenneth Chaney, Sumit Bam Shrestha, Omar Oubari, Serge Picaud, Giulia D'Angelo
- **Publication year:** 2021
- **Journal or conference:** Zenodo Software Release
- **DOI or verified URL:** [https://doi.org/10.5281/zenodo.5079802](https://doi.org/10.5281/zenodo.5079802)
- **Research problem:** Fragmented, inconsistent loading and preprocessing pipelines for neuromorphic event datasets (SHD, SSC, N-MNIST, DVS128 Gesture, Poker-DVS, etc.).
- **Proposed methodology:** Provide a PyTorch-Vision-inspired, framework-agnostic event dataset and transform library (`ToFrame`, `ToVoxelGrid`, `ToTimesurface`, `Denoise`, `Downsample`, disk caching) returning structured NumPy event arrays `(x, y, p, t)` / `(t, x, p)` compatible with `torch.utils.data.DataLoader`.
- **Architecture or algorithm:** Event-stream dataset loader & transform pipeline.
- **Datasets used:** Supports SHD, SSC, N-MNIST, DVS128 Gesture, ASL-DVS, N-Caltech101, Prophesee N-Cars, etc.
- **Experimental findings:** Standardized neuromorphic preprocessing and deterministic caching across PyTorch, snnTorch, Norse, and NeuroBench.
- **Hardware platform, if applicable:** CPU data preprocessing pipeline.
- **Limitations:** Built-in transforms primarily implement conventional fixed-window frames, voxel grids, and fixed time surfaces—highlighting the exact gap Stream 1 aims to fill with learnable/event-driven spatio-temporal tokenizers!
- **Relevance to this project:** Essential data-loading and baseline-transform dependency (`Python 3.10–3.12` supported) for Phase 1+.
