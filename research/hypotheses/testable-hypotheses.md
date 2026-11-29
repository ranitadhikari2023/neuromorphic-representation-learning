# Testable Research Hypotheses — Phase 0

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Task 5  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

> **Epistemic Status:** All five hypotheses below are preliminary, falsifiable propositions refined using the Phase 0 literature review and NeuroBench evaluation standards (Yik et al., 2025; Senk et al., 2025/2026). None are claimed as established findings prior to controlled experimentation in Phase 1+.

---

## Hypothesis H1 — Temporal Representation Fidelity

**Statement:**  
*Spatio-temporal token embeddings that preserve fine spike-timing structure (via learnable temporal kernels, adaptive multi-timescale states, or oscillatory phase/resonance) achieve higher downstream sequence classification/prediction accuracy than conventional fixed-window frame or voxel-grid representations at matched token budgets, particularly on tasks requiring sub-window temporal discrimination.*

### Specification
- **Research motivation:** Fixed-window binning discards intra-window spike ordering and introduces aliasing across variable event rates (Zhu et al., 2019; Auge et al., 2021; Schöne et al., 2024), whereas temporal coding carries strictly higher theoretical capacity (Maass, 1997) and learned temporal kernels (Gehrig et al., 2019; Higuchi et al., 2024) outperform hand-crafted bins.
- **Independent variables:**
  - Front-end representation method: (a) Fixed-window binary/count frame (`ToFrame`), (b) Fixed-window bilinear voxel grid (`ToVoxelGrid`), (c) Exponential time surface (`ToTimesurface`), (d) Learnable spiking/adaptive/resonator spatio-temporal embedding (ALIF / BRF / learnable temporal kernel).
  - Fixed window / token emission budget ($N_{\text{tokens}}$ per second or temporal compression ratio).
- **Dependent variables:** Downstream task accuracy / mAP / MSE; mutual-information retention or temporal jitter sensitivity under controlled spike-time perturbation tests.
- **Control conditions:** Identical downstream sequence backbone (e.g., fixed-architecture LIF/ALIF SRNN or Binary-S4D), identical parameter budget, matched number of output tokens per sequence, identical optimizer/schedule and random seeds ($\ge 3$ seeds).
- **Evaluation methodology:** Train downstream sequence models with frozen vs. end-to-end fine-tuned representations across matched token budgets; additionally perform temporal-order shuffling ablations within windows to verify whether accuracy gains genuinely depend on preserved spike timing.
- **Required datasets:**
  - Audio/Cochlear: Spiking Heidelberg Digits (SHD), Spiking Speech Commands (SSC; Cramer et al., 2020).
  - Event Vision: DVS128 Gesture, Prophesee Gen1 (if compute allows).
  - Synthetic control: Controlled temporal-XOR / latency-jitter synthetic spike benchmarks.
- **Relevant metrics:** Top-1 accuracy (%), F1-score, NeuroBench Footprint (bytes), Effective MACs / ACs, and performance degradation under temporal-order permutation.
- **Expected challenges:** Separating gains caused by increased parameter count in learnable front-ends from genuine temporal-order preservation; GPU memory cost when processing high-resolution native timestamps prior to token formation.
- **Evidence needed to support or reject:**
  - *Support:* Statistically significant accuracy gain ($\ge 1\text{–}2\%$ absolute across $\ge 3$ seeds, or non-overlapping 95% CI) over all fixed-window controls at equal/lower token count and comparable total parameter footprint, coupled with measurable sensitivity to intra-window spike-time shuffling.
  - *Reject:* No statistically significant gain over well-tuned voxel-grid/time-surface baselines at matched token budgets, or gains disappearing once parameter counts are equalized.

---

## Hypothesis H2 — Event-Driven Tokenisation and Sparsity–Accuracy Trade-off

**Statement:**  
*Asynchronous, event-driven token generation (emitting tokens only when accumulated membrane residual, sigma-delta innovation, or predictive-coding mismatch exceeds an adaptive threshold) yields a superior Pareto frontier of task accuracy versus activation sparsity, token transmission rate, and theoretical SynOps compared to fixed-rate synchronous tokenisation.*

### Specification
- **Research motivation:** Fixed-rate tokenizers emit dense updates during quiescent input intervals and under-sample rapid bursts (Davies et al., 2021; Sabater et al., 2023). Asynchronous $\Sigma\Delta$ modulation (Yoon, 2017) and graded event packets on Loihi 2 (Orchard et al., 2022) offer a natural mechanism for sparse, change-driven token emission.
- **Independent variables:**
  - Token trigger policy: Fixed-rate clock vs. event-count trigger vs. $\Sigma\Delta$ / adaptive-threshold innovation trigger.
  - Firing/emission threshold $\theta$ and sparsity regularization penalty $\lambda_{\text{sparse}}$.
- **Dependent variables:** Task accuracy; token emission rate (tokens/s); NeuroBench Activation Sparsity; Effective ACs vs. MACs; worst-case burst token rate.
- **Control conditions:** Identical front-end receptive-field structure and identical downstream sequence backbone (e.g., variable-$\Delta t$ S5 / Spiking SSM) capable of handling irregular token timestamps.
- **Evaluation methodology:** Sweep emission threshold $\theta$ and fixed-rate frequency $f_{\text{tok}}$ to trace full **Accuracy vs. SynOps** and **Accuracy vs. Token Rate** Pareto curves; evaluate robustness under dynamic input rate shifts (e.g., speed-scaled DVS/SHD sequences).
- **Required datasets:** SHD, SSC, DVS128 Gesture, and variable-rate/speed-augmented event streams.
- **Relevant metrics:** Pareto hypervolume / Area Under Accuracy–Sparsity Curve, NeuroBench Activation Sparsity (%), Effective MACs & ACs, inter-token interval ($\Delta t$) distribution, peak instantaneous token bandwidth.
- **Expected challenges:** Variable-length token sequences per batch element complicate GPU tensor padding and batch parallelization during training; bursty scenes could temporarily spike peak bandwidth even if mean sparsity is high.
- **Evidence needed to support or reject:**
  - *Support:* Event-driven tokenization strictly dominates fixed-rate tokenization across the mid-to-high sparsity regime (achieving equal or higher accuracy at $\ge 30\text{–}50\%$ lower token rate or SynOps).
  - *Reject:* Fixed-rate tokenization matches or outperforms event-driven triggers along the Pareto curve once simple silence/empty-patch masking (as in EvT) is applied.

---

## Hypothesis H3 — Spiking State Space Models for Long-Range Sequences

**Statement:**  
*Diagonal or structured Spiking State Space Models (e.g., Binary-S4D, variable-$\Delta t$ S5-derived spiking layers, or SDN-assisted Spiking SSMs) achieve superior accuracy-per-SynOp and memory-scaling efficiency over recurrent LIF/ALIF SNNs and Spiking Transformers on long-horizon neuromorphic token sequences ($L \ge 10^3$ steps).*

### Specification
- **Research motivation:** Recurrent SNNs degrade beyond $\sim 10^3$ steps under BPTT (Stan & Rhodes, 2024; Bellec et al., 2018), and self-attention incurs quadratic token scaling or lacks long-range continuous-time inductive bias (Zhou et al., 2023; Gu et al., 2022). Spiking SSMs (Stan & Rhodes, 2024; Shen et al., 2025; Zhong et al., 2026) achieve $O(T \log T)$ parallel training, $O(1)$ per-step inference, and high activation sparsity (~90% reported on LRA).
- **Independent variables:** Sequence backbone family: (a) LIF/ALIF SRNN, (b) Spiking Transformer / Spike-driven Transformer, (c) Spiking SSM (Binary-S4D / variable-$\Delta t$ Spiking S5 / SDN-SpikingSSM), (d) Non-spiking S4D/S5 upper-bound control; sequence length $L \in \{10^2, 10^3, 10^4\}$.
- **Dependent variables:** Task accuracy across sequence lengths; training wall-clock time and peak GPU VRAM; inference NeuroBench Footprint, Activation Sparsity, and SynOps (MACs/ACs).
- **Control conditions:** Identical front-end tokenization pipeline, matched parameter count ($\pm 5\%$), matched training epochs/compute budget, and matched data augmentation.
- **Evaluation methodology:** Length-scaling ablation ($L = 250 \to 1000 \to 4000+$) on both tokenized neuromorphic streams and standard long-range benchmarks; isolate impact of variable-$\Delta t$ discretization for irregular event tokens (H2 integration).
- **Required datasets:** SHD, SSC (at fine temporal resolution), DVS128 Gesture / continuous action streams, and Long Range Arena (LRA) / sequential MNIST controls.
- **Relevant metrics:** Accuracy vs. sequence length slope, peak training VRAM (GB), inference SynOps (ACs, MACs), parameter & state footprint (bytes).
- **Expected challenges:** Resolving whether post-convolution binary spiking (`Binary-S4D`) vs. surrogate reset (`SpikingSSMs`) behaves identically during sequential hardware inference vs. parallel FFT/scan training.
- **Evidence needed to support or reject:**
  - *Support:* Spiking SSMs maintain accuracy degradation $< 5\%$ as $L$ scales past $10^3$ where recurrent LIF/ALIF degrades sharply or OOMs, while beating or matching Spiking Transformers at lower footprint and SynOps.
  - *Reject:* ALIF/BRF recurrent SNNs or linear-attention Spiking Transformers match Spiking SSM accuracy, scaling, and SynOps across $L \ge 10^3$ when fed compact H1/H2 tokens (which compress raw length).

---

## Hypothesis H4 — Free-Energy-Based Local Learning at Sequence Scale

**Statement:**  
*Free-energy-based local learning (predictive coding / Neural Generative Coding) provides advantages in online continual adaptation and local memory footprint ($O(1)$ temporal backpropagation storage), but exhibits an accuracy and convergence-speed deficit relative to surrogate-gradient BPTT / parallel SSM training on supervised long-range sequence classification unless paired with compact front-end temporal tokenization or hybrid local/global modulation.*

### Specification
- **Research motivation:** Whittington & Bogacz (2017) proved local Hebbian PC approximates backpropagation on static tasks, and Ororbia (2023) showed continual-learning benefits in spiking PCNs; however, Millidge et al. (2022), Salvatori et al. (2026), and N'dri et al. (2025) document severe settling-latency and scaling gaps on deep/long temporal benchmarks. Meanwhile, `e-prop` (Bellec et al., 2020) offers a middle-ground causal eligibility baseline.
- **Independent variables:**
  - Learning algorithm: (a) End-to-end SG-BPTT / parallel SSM scan, (b) Causal eligibility traces (`e-prop`), (c) Spiking Predictive Coding / Free-Energy local learning (varying settling iterations $K$), (d) Hybrid (local unsupervised free-energy front-end tokenizer + supervised/e-prop sequence readout).
- **Dependent variables:** Test accuracy; continual-learning backward transfer / forgetting on class-incremental splits; training wall-clock time; peak activation/synapse memory footprint.
- **Control conditions:** Identical network topology (or controlled equivalent feedforward/recurrent capacity), identical tokenized inputs, matched hyperparameter tuning budget.
- **Evaluation methodology:** Two evaluation regimes: (1) Stationary long-range sequence classification (testing scaling limits), and (2) Streaming class-incremental / continual learning (testing catastrophic forgetting and online plasticity).
- **Required datasets:** SHD (stationary and Split-SHD continual setup), SSC, sMNIST / Split-sMNIST, DVS128 Gesture.
- **Relevant metrics:** Final accuracy, average continual accuracy & forgetting metric (BWT), convergence epochs, settling steps $K$ per timestep, memory complexity (activation storage + synapse trace overhead).
- **Expected challenges:** Predictive coding inference settling ($K$ iterations per timestep) can multiply simulation runtime by $K\times$ on GPUs; fair comparison requires normalizing by compute or total synaptic updates.
- **Evidence needed to support or reject:**
  - *Support (nuanced hypothesis):* Pure spiking PC/free-energy learning trails SG-BPTT on stationary long sequences ($>5\%$ accuracy gap or $>5\times$ runtime cost), while outperforming SG-BPTT on continual forgetting or enabling competitive hybrid local front-end representation learning.
  - *Reject (either extreme):* Either spiking PC unexpectedly matches SG-BPTT on stationary long sequences with low $K$, OR fails to converge/generalize even on compact tokenized sequences and continual splits.

---

## Hypothesis H5 — Hardware-Aware Representation Co-Design

**Statement:**  
*Representations and sequence layers co-designed around explicit neuromorphic hardware constraints—specifically 8/16-bit fixed-point quantization, on-chip SRAM state budgets, and sparse/graded event communication—preserve $>95\%$ of full-precision simulated task accuracy while achieving substantially lower measured energy per inference ($E_{\text{syn}}$) and real-time latency ($q_{\text{RTF}} \le 1$) on SpiNNaker2 and Intel Loihi 2 compared to unconstrained GPU-designed baselines.*

### Specification
- **Research motivation:** Davies et al. (2021), Pedersen et al. (2024), and Senk et al. (2025/2026) demonstrate that unconstrained floating-point or bursty SNN designs suffer severe simulation-to-hardware accuracy drops, SRAM spills (to LPDDR4 DRAM on SpiNNaker2), or NoC routing saturation. Hardware-aware quantization (INT8/INT16) and graded spikes (Loihi 2) directly match hardware accelerators (Gonzalez et al., 2024; Orchard et al., 2022).
- **Independent variables:**
  - Training & quantization regime: FP32 unconstrained baseline vs. Quantization-Aware Training (QAT, INT8 weights / INT16 states) + SRAM/fan-in-bounded sparsity regularization + graded-vs-binary spike payload encoding.
  - Deployment backend: PyTorch FP32 GPU simulation vs. fixed-point hardware simulator (`Brian2`/Lava loihi2-sim) vs. physical SpiNNaker2 / Loihi 2 silicon (subject to Phase 1+ hardware access).
- **Dependent variables:** Simulation-to-hardware accuracy drop ($\Delta \text{Acc}$); NeuroBench System Track metrics: latency (ms), real-time factor ($q_{\text{RTF}}$), energy per inference (mJ) and per synaptic event ($E_{\text{syn}}$), on-chip SRAM utilization (%), NoC packet rate.
- **Control conditions:** Identical task, dataset split, and functional architecture topology between unconstrained and hardware-aware variants.
- **Evaluation methodology:** First validate quantization and fixed-point bit-exactness in local simulators (Phase 1–2); then deploy NIR/native-compiled models onto SpiNNaker2 (`py-spinnaker2`) and Loihi 2 (`lava`) once access is granted, profiling both accuracy fidelity and physical power/latency per Senk et al. (2025/2026) and NeuroBench System Track protocols.
- **Required datasets:** SHD, DVS128 Gesture, NeuroBench streaming/keyword workloads sized within single-chip / single-board SRAM budgets.
- **Relevant metrics:** $\Delta \text{Acc} = \text{Acc}_{\text{FP32}} - \text{Acc}_{\text{HW}}$ (%), $q_{\text{RTF}}$, $E_{\text{syn}}$ (pJ/SynOp), energy per sample (mJ), SRAM occupancy (MB), DRAM accesses (on SpiNNaker2).
- **Expected challenges:** Physical hardware access lead times (INRC / SpiNNcloud); compiler/NIR gaps for custom SSM or BRF microcode; cleanly isolating chip power vs. board/host I/O power.
- **Evidence needed to support or reject:**
  - *Support:* Co-designed QAT + sparse/graded models retain $\ge 95\%$ of FP32 accuracy on hardware while fitting inside on-chip SRAM, meeting $q_{\text{RTF}} \le 1$, and reducing measured energy per inference relative to unconstrained or dense-frame baselines.
  - *Reject:* Fixed-point quantization or SRAM constraints cause $>10\%$ irrecoverable accuracy collapse on long-sequence SSM/tokenizer states, or hardware communication overhead negates energy gains over low-power embedded CPUs/MCUs.
