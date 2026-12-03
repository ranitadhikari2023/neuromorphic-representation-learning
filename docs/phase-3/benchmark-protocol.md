# Phase 3 Benchmark Protocol — Variable-$\Delta t$ Spiking Sequence Modelling, Learning Rules & Neuromorphic Hardware Validation

## 1. Document Information and Status

| Field | Value |
|---|---|
| **Project** | Neuromorphic Representation Learning |
| **Research Leads** | Dr Oliver Rhodes and Dr Luca Peres |
| **Repository** | `neuromorphic-representation-learning` (`D:\neuromorphic-representation-learning`) |
| **Phase** | Phase 3 — Sequence Modelling, Learning Rules & Neuromorphic Hardware Co-Design |
| **Primary Research Streams** | Stream 2 — Sequence Modelling & Learning Rules; Stream 3 — Neuromorphic Hardware Co-Design |
| **Supporting Stream** | Stream 1 — Spatio-Temporal Embeddings & Tokenization (Phase 2 Handoff) |
| **Companion Configuration** | [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-3/benchmark_protocol.yaml) |
| **Document Date** | 2026-12-03 |
| **Execution Status** | **Protocol Design & Repository Audit Only** — No Phase 3 models, learning rules, or hardware deployments have been implemented or executed yet. |

> [!IMPORTANT]
> **Epistemic & Source Precedence Notice:** Early planning documents (such as [docs/phase-2/benchmark-protocol.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/benchmark-protocol.md) and [docs/phase-2/phase-2-implementation-plan.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-implementation-plan.md)) were authored prior to Phase 2 implementation and state that Phase 2 tokenizers had not yet been implemented. Per direct repository inspection and [docs/phase-2/phase-2-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-completion-report.md), Phase 2 (`42` completed runs across `22` operating points) is **complete and verified**. This Phase 3 protocol builds strictly on verified Phase 0–2 artifacts and distinguishes completed empirical findings from proposed Phase 3 experiments, analytical estimates, software simulations, and physical silicon measurements.

---

## 2. Executive Summary

Phase 2 solved the Level 1 → Level 2 transition (**microsecond spike events → asynchronous spatio-temporal tokens**) on Spiking Heidelberg Digits (SHD), demonstrating that `SigmaDeltaTokenizer` (`86.70% ± 0.98%` at `K=100`, `0` front-end MACs, `18.32 µJ` est.; `82.39% ± 1.47%` at `K=16`, `3.29 µJ` est.) and `ALIFTokenizer` (`83.80% ± 0.22%` at `K=64`, `5.37` Fisher ratio) strictly dominate fixed-window dense binning (`ToFrame(100)`: `79.87% ± 1.22%`, `57.77 µJ` est.).

However, Phase 2 locked the downstream backbone to `SpikingSSMBaseline` (`SS4DBlock`), a linear time-invariant (LTI) FFT-convolutional model that ignores `TokenizationOutput.token_timestamps_us` and treats irregularly spaced tokens as uniform discrete steps. Phase 3 addresses the subsequent **Level 2 → Level 3 → Hardware** transitions:

$$\text{Asynchronous Tokens } (x_k, t_k) \xrightarrow{\text{Stream 2}} \text{Variable-}\Delta t \text{ Spiking SSM + Local Learning} \xrightarrow{\text{Stream 3}} \text{Intel Loihi 2 / SpiNNaker2}$$

Specifically, this protocol establishes:
1. **Controlled Variable-$\Delta t$ Sequence Modelling (WP1–WP3):** Compares existing discrete-step controls (`SpikingSSMBaseline`, `S5Baseline`) against explicit time-aware continuous-time discretizations (`TimeConditionedS5`, `VariableDtSpikingSSM` using $\exp(A\Delta t_k)$ via parallel prefix scan) and $\log(\Delta t_k)$ time-feature controls, isolating whether state-transition conditioning outperforms simple feature augmentation.
2. **Risk-Ordered Learning-Rule Benchmark (WP4):** Evaluates surrogate-gradient BPTT / parallel scan (reference), truncated BPTT, causal eligibility traces (`e-prop`), and spiking predictive coding / free-energy learning on frozen Phase 2 tokenizers under a formal **Month-8 Decision Gate (G3)** with BPTT fallback.
3. **Multi-Dataset Generalization (WP5):** Extends evaluation from SHD (`700` cochlear channels) to **Spiking Speech Commands (SSC)** (`35` classes, `105,829` samples) and **DVS128 Gesture** (`11` classes, `128×128×2` event vision requiring explicit spatial-polarity tokenizer adaptation), plus a conditional, non-blocking character/WikiText-style scaling probe.
4. **Two-Stage Neuromorphic Hardware Validation (WP6–WP7):** Enforces a strict **5-tier validation ladder** separating analytical proxies, software simulation (`Brian2`/`Lava` CPU), target compilation/mapping (`NIR`/`py-spinnaker2`/`lava`), physical silicon execution, and physical energy/real-time measurements ($q_{\text{RTF}}$, $E_{\text{syn}}$) on **Intel Loihi 2** and **SpiNNaker2**—starting with an early Month 4–5 hardware probe and culminating in Months 12–16 hardware-aware design guidelines (WP8).

---

## 3. Research Background and Phase 3 Motivation

As formalized in [research/problem-statement.md](file:///d:/neuromorphic-representation-learning/research/problem-statement.md), neuromorphic sensing and sequence processing span three distinct temporal scales:

1. **Level 1 — Individual Spike Events ($\mu\text{s}$ to sub-$\text{ms}$):** Raw asynchronous tuples $(c_k, p_k, t_k)$ generated by silicon cochleae or Dynamic Vision Sensors (DVS).
2. **Level 2 — Event-Driven Spatio-Temporal Tokens ($\text{ms}$ to adaptive horizons):** Sparse, innovation-triggered packets emitted only when local change or adaptation crosses threshold, carrying explicit microsecond timestamps `token_timestamps_us`.
3. **Level 3 — Long-Range Sequence Modelling ($100\text{ ms}$ to seconds/minutes):** State-space and recurrent spiking dynamics integrating irregular token streams across long horizons under tight edge SRAM and fixed-point constraints.

**Why Phase 2 Left an Open Architectural Gap:**
Direct inspection of [tokenized_pipeline.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/tokenized_pipeline.py#L71-L102) and [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py#L119-L193) reveals two concrete technical bottlenecks inherited from Phase 2:
- `TokenizedSequenceClassifier.forward_with_stats()` passes `tok_out.tokens` and `lengths=safe_lengths` into `self.backbone.forward_with_stats()`, **discarding `tok_out.token_timestamps_us` and `tok_out.sample_durations_us`**.
- `SpikingSSMBaseline` relies on `S4DKernel` + `torch.fft.rfft`/`irfft` (`SS4DBlock`), which mathematically assumes **uniform time steps** (LTI convolution) and cannot condition state decay $\exp(A \Delta t_k)$ on per-sample, per-step variable intervals $\Delta t_k = t_k - t_{k-1}$. Moreover, its parallel `SDNNeuron` relies on a TorchScript predictor (`mem_pred_d8k8_125.pkl`) calibrated for uniform-step membrane prediction and left FP32-exempt during Phase 2 simulated quantization ([quantization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/quantization.py#L42)).
- Conversely, [s5.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py#L48-L82) already implements `parallel_linear_scan(a_bar, b_u)` in pure PyTorch with explicit support for time-varying transition tensors `a_bar` of shape `(B, T, P)`—providing a direct, repository-native foundation for variable-$\Delta t$ time-domain SSMs.

Furthermore, Phase 2 relied exclusively on end-to-end SG-BPTT / parallel convolution, single-dataset SHD evaluation, and analytical CMOS proxies (`Horowitz 2014`). Resolving **Gaps #4–#8** ([research-gap-matrix.md](file:///d:/neuromorphic-representation-learning/research/gap-analysis/research-gap-matrix.md)) requires testing whether variable-$\Delta t$ spiking dynamics, local learning rules (`e-prop`, predictive coding), cross-modal datasets (`SSC`, `DVS128 Gesture`), and physical/simulated mapping onto **Intel Loihi 2** and **SpiNNaker2** hold together as a unified co-designed system.

---

## 4. Relationship to the Overall Research Project

The project integrates three interdependent streams across a 16-month research programme:

```mermaid
flowchart LR
    P1["Phase 1 (Completed): Dense Baselines & Harness"] --> P2["Phase 2 (Completed): Stream 1 Event Tokenizers on SHD"]
    P2 -->|"Approved: SigmaDelta (bin/8b), ALIF (K>=64)"| S2["Phase 3 — Stream 2: Variable-Δt SSMs & Local Learning"]
    P2 -->|"8/16-bit QAT & Sparse Packet Specs"| S3["Phase 3 — Stream 3: Loihi 2 & SpiNNaker2 Validation"]
    S2 <-->|"SRAM, Fixed-Point Exp/MAC, Fan-in Constraints"| S3
    S2 -->|"Cross-Modal: SHD, SSC, DVS128, Optional LM"| WP8["WP8 (Months 14–16): Hardware-Aware Co-Design Guidelines"]
    S3 -->|"Physical / Sim q_RTF, E_syn, Latency, Mapping"| WP8
```

| Phase | Primary Focus | Repository Status | Key Evidence |
|---|---|---|---|
| **Phase 0** | Literature review (`40` refs), Gap Matrix (`8` gaps), Hypotheses `H1–H5`, `.venv`, Hardware dossiers | **Completed** | [phase-0-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-0/phase-0-completion-report.md) |
| **Phase 1** | Datasets (`SHD`, `sMNIST`), 5 baselines (`Transformer`, `S5`, `SpikingSSM`, `GRU`, `RateCodedSNN`), NeuroBench 2.4.0, MLflow | **Completed** | [phase-1-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/phase-1-completion-report.md) |
| **Phase 2** | Stream 1 Tokenizers (`SigmaDelta`, `ALIF`, `BRF`, `GradedSpike`) on raw microsecond SHD (`42` completed runs) | **Completed** | [phase-2-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-completion-report.md) |
| **Phase 3** | Stream 2 (Variable-$\Delta t$ Sequence Models & Learning Rules) + Stream 3 (Loihi 2 & SpiNNaker2 Hardware Validation) | **Protocol Design (This Document)** | [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-3/benchmark_protocol.yaml) |

---

## 5. Phase 2 Scientific Findings and Handoff

All Phase 3 baselines and tokenizer selections preserve the verified Phase 2 experimental record ([per_run_results.csv](file:///d:/neuromorphic-representation-learning/results/phase-2/per_run_results.csv), [aggregated_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-2/aggregated_comparison.csv)) without altering historical checkpoints or promoting single-seed exploratory runs to multi-seed claims.

### 5.1 Verified Phase 2 SHD Quantitative Handoff (`N_test = 2,264`)

| Variant / Reference | Tokenizer | Target $K$ | Seeds ($n$) | Mean Tokens | Mean $\Delta t$ ($\mu\text{s}$) | Test Acc (`mean ± std`) | Test F1 | FE MACs | Est. Energy ($\mu\text{J}$) | Epistemic Status |
|---|---|---|---|---|---|---|---|---|---|---|
| Phase 1 `TransformerBaseline` | `ToFrame(100)` | 100 | 3 | 100.00 | 7,119 (fixed) | `86.26% ± 1.54%` | 0.8546 | — | 116.59 | Verified 3-seed |
| Phase 1 `S5Baseline` | `ToFrame(100)` | 100 | 3 | 100.00 | 7,119 (fixed) | `84.14% ± 1.61%` | 0.8376 | — | 71.37 | Verified 3-seed |
| Phase 1 `SpikingSSMBaseline` | `ToFrame(100)` | 100 | 3 | 100.00 | 7,119 (fixed) | `80.68% ± 2.08%` | 0.8020 | 8.96M | 57.81 | Verified 3-seed |
| Phase 2 `control_fixed_frame_ssm` | `fixed_frame_control` | 100 | 3 | 100.00 | 7,119 | `79.87% ± 1.22%` | 0.7958 | 8.96M | 57.77 ± 0.03 | Verified 3-seed |
| `sigma_delta_ssm` (`K=16`) | `sigma_delta` (bin) | 16 | 3 | 16.67 | 25,621 | `82.39% ± 1.47%` | 0.8189 | **0** | **3.29 ± 0.02** | Verified 3-seed |
| `sigma_delta_ssm` (`K=32`) | `sigma_delta` (bin) | 32 | 3 | 33.05 | 14,426 | `83.42% ± 2.45%` | 0.8316 | **0** | 6.23 ± 0.01 | Verified 3-seed |
| `sigma_delta_ssm` (`K=64`) | `sigma_delta` (bin) | 64 | 3 | 67.29 | 7,996 | `81.95% ± 1.80%` | 0.8143 | **0** | 12.05 ± 0.05 | Verified 3-seed |
| `sigma_delta_ssm` (`K=100`) | `sigma_delta` (bin) | 100 | 3 | 104.55 | 5,569 | **`86.70% ± 0.98%`** | **0.8637** | **0** | 18.32 ± 0.06 | Verified 3-seed |
| `sigma_delta_ssm` (`K=128`) | `sigma_delta` (bin) | 128 | 3 | 140.75 | 4,352 | `83.97% ± 1.04%` | 0.8358 | **0** | 24.30 ± 0.02 | Verified 3-seed |
| `alif_ssm` (`K=64`) | `alif` (bin) | 64 | 3 | 66.36 | 7,995 | `83.80% ± 0.22%` | 0.8341 | 134.4k | 12.50 ± 0.07 | Verified 3-seed |
| `alif_ssm` (`K=100`) | `alif` (bin) | 100 | **1 (`s42`)** | 104.69 | 5,363 | `86.75%` | 0.8648 | 134.4k | 18.93 | **Exploratory (1 seed)** |
| `alif_ssm` (`K=16, 32`) | `alif` (bin) | 16 / 32 | **1 (`s42`)** | 17.20 / 34.41 | — | `58.61%` / `71.78%` | 0.5802 / 0.7171 | 134.4k | 4.42 / 7.23 | **Negative / Exploratory** |
| `graded_sigma_delta_8bit_ssm` | `graded_spike` (SD 8b) | 64 | 3 | 67.29 | 7,996 | `84.45% ± 1.14%` | 0.8399 | 983.7k | 15.74 ± 0.03 | Verified 3-seed |
| `graded_sigma_delta_16bit_ssm` | `graded_spike` (SD 16b) | 64 | 3 | 67.29 | 7,996 | `84.54% ± 3.06%` | 0.8415 | 983.7k | 15.72 ± 0.01 | Verified 3-seed |
| `graded_alif_8bit_ssm` | `graded_spike` (ALIF 8b) | 64 | **1 (`s42`)** | 73.43 | 7,370 | `85.51%` | 0.8484 | 227.4k | 14.08 | **Exploratory (1 seed)** |
| `brf_ssm` (`K=64`, negative ref.) | `brf` (bin) | 64 | 3 | 83.90 | 6,262 | `70.51% ± 2.32%` | 0.6983 | 268.8k | 16.28 ± 0.41 | Verified 3-seed (Rejected) |

### 5.2 Experimental Limitations Carried Forward into Phase 3

1. **Unmodelled Irregular Inter-Token Intervals ($\Delta t_k$):** Mean ITIs in Phase 2 span **`4,352 µs` to `25,621 µs`** with wide per-sample variance, yet `SpikingSSMBaseline` treated all steps as uniform discrete ticks.
2. **ALIF Low-Budget Collapse (`K <= 32`):** Under `dt_us = 3000.0` and `12` epochs, `ALIFTokenizer` dropped to `58.61%` (`K=16`) and `71.78%` (`K=32`).
3. **Deferred Multi-Seed Cells:** `ALIF` (`K=16, 32, 100, 128` seeds `43, 44`), `graded_alif_{8,16}bit` (`seeds 43, 44`), and secondary `BRF` seeds remain unrun due to sequential `4 GiB` RTX 3050 Ti compute bounds (`~14–83 min/run`).
4. **Simulated Quantization vs. Physical Silicon:** Phase 2 `INT8`/`INT16` retention (`97.06%–100.17%`) kept `SDNNeuron.predictor` and `SS4DBlock` complex `rfft` kernels in FP32 and did **not** measure physical Loihi 2 or SpiNNaker2 energy (`status="unavailable"`).
5. **GPU Sequential Latency Artefact:** Single-sample GPU tokenizer latency (`21.4–126.0 ms`) reflects synchronous PyTorch unrolling of `350–2,700` micro-steps on CUDA, **not** asynchronous neuromorphic hardware latency.

---

## 6. Phase 3 Research Objectives

Phase 3 executes three core objectives across Streams 2 and 3:

### Objective A — Stream 2: Variable-$\Delta t$ Sequence Modelling
Design, mathematically formulate, and empirically evaluate spiking and continuous-time sequence backbones (`TimeConditionedS5`, `VariableDtSpikingSSM`) that condition continuous-time state transitions directly on irregular inter-token intervals $\Delta t_k = t_k - t_{k-1}$ from `TokenizationOutput`. Determine whether explicit time-aware transitions improve accuracy, temporal-jitter/speed-scaling invariance, and long-range dependency retention over discrete-step SSMs and $\log(\Delta t_k)$ input-feature controls.

### Objective B — Stream 2: Local and Energy-Efficient Learning Rules
Systematically compare surrogate-gradient BPTT / parallel scan against truncated BPTT, causal eligibility-trace learning (`e-prop`), and spiking predictive coding / free-energy learning on frozen Phase 2 token representations (and secondary end-to-end fine-tuning). Quantify accuracy–memory–convergence–stability trade-offs on stationary and continual splits under a formal **Month-8 Decision Gate (G3)**.

### Objective C — Stream 3: Neuromorphic Hardware Co-Design & Validation
Map, quantize, partition, and benchmark selected Phase 2+3 architectures targeting **Intel Loihi 2** and **SpiNNaker2**. Execute an early **Months 4–5 hardware probe** to expose real neuron/memory/compiler constraints, followed by **Months 10–14 full deployment** (subject to INRC / SpiNNcloud access) and **Months 14–16 synthesis** of evidence-based hardware-aware algorithm design guidelines.

---

## 7. Research Questions and Existing Hypotheses

Phase 3 preserves the five falsifiable hypotheses in [testable-hypotheses.md](file:///d:/neuromorphic-representation-learning/research/hypotheses/testable-hypotheses.md) without silent redefinition, linking them to Phase 3-specific operational questions:

| Hypothesis (Phase 0) | Phase 3 Operational Research Questions | Primary Work Packages |
|---|---|---|
| **H1 (Temporal Representation Fidelity)** & **H2 (Event-Driven Sparsity Pareto)** | **RQ-P3.1:** Does conditioning downstream SSM state decay on exact `token_timestamps_us` ($\Delta t_k$) recover sub-window/burst timing information lost by LTI discrete-step backbones, particularly under time-dilation (`0.5×–2.0×`) and ultra-low token budgets (`K=16–32`)? | WP1, WP2, WP3 |
| **H3 (Spiking SSMs at $L \ge 10^3$)** | **RQ-P3.2:** How do variable-$\Delta t$ diagonal Spiking SSMs (with parallel post-scan spiking vs. sequential reset vs. graded outputs) compare against `TimeConditionedS5`, `SpikingSSMBaseline`, `GRUBaseline`, and `TransformerBaseline` across state dimensions, depth, and multi-dataset sequence lengths (`SHD`, `SSC`, `DVS128`)? | WP2, WP3, WP5 |
| **H4 (Free-Energy Local Learning at Sequence Scale)** | **RQ-P3.3:** Can truncated BPTT, `e-prop`, or spiking predictive coding / free-energy learning approach SG-BPTT accuracy ($\le 3.0\%$ gap) on compact Phase 2 tokens while cutting peak training memory ($\ge 2\times$) or improving continual class-incremental retention? | WP4 |
| **H5 (Hardware-Aware Co-Design)** | **RQ-P3.4:** Which algorithmic choices (binary vs. 8-bit graded packets, ZOH vs. fixed-point Euler decay, state dim $P$, reset mechanism, fan-in) govern `INT8/16` fidelity ($\ge 95\%$ of FP32), on-chip SRAM fit ($\le 19\text{ MB}$ SpiNNaker2 / $\le 128$ NeuroCores Loihi 2), real-time execution ($q_{\text{RTF}} \le 1$), and $E_{\text{syn}}$? | WP6, WP7, WP8 |

---

## 8. Scope and Non-Goals

### In Scope
1. Implementing variable-$\Delta t$ sequence-model infrastructure (`TimeConditionedS5`, `VariableDtSpikingSSM`, $\log(\Delta t_k)$ controls) consuming `TokenizationOutput`.
2. Completing deferred Phase 2 `ALIF` multi-seed controls (`K=100`, `graded_alif_8bit` seeds `43, 44`) strictly as clearly tagged baseline completions where required for 3-seed Phase 3 parity.
3. Benchmarking SG-BPTT, truncated BPTT, `e-prop`, and predictive coding / free-energy learning on frozen Phase 2 tokenizers (and secondary fine-tuning).
4. Extending `raw_events` CSR pipelines and tokenizer adapters to **SSC** and **DVS128 Gesture**, plus a bounded optional character/WikiText-style scaling probe.
5. Executing Tier 1–3 hardware readiness (`Brian2` via `py-spinnaker2`, `lava-nc`/`lava-dl` CPU sim, `NIR` export, SRAM/NoC profiling) and Tier 4–5 silicon validation pending PI/institutional access.

### Explicit Non-Goals (Out of Scope for Phase 3 Protocol)
1. **No alteration of Phase 0–2 preserved baselines:** Phase 1 `ToFrame(100)` defaults, Phase 1/2 checkpoints, and historical `results/phase-1/` and `results/phase-2/` exports remain immutable.
2. **No promotion of `BRFTokenizer` into the primary matrix:** Retained solely as a historical negative reference (`70.51% ± 2.32%`, `24.64%` `10 ms` jitter collapse).
3. **No unverified silicon claims:** Analytical Horowitz 45nm proxies or GPU board readings will never be reported as measured Loihi 2 or SpiNNaker2 silicon energy.
4. **No billion-parameter LLM training:** Any language probe is restricted to small-scale character/WikiText next-token perplexity strictly after core neuromorphic gates pass.

---

## 9. Phase 2 Tokenizer Selection

Based on Phase 2 empirical evidence ([phase-2-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-completion-report.md#L354-L361)), Phase 3 promotes the following tokenizers:

| Selection Tier | Tokenizer | Operating Points | Verified Phase 2 Anchor Evidence | Role in Phase 3 |
|---|---|---|---|---|
| **Primary Candidate A** | `SigmaDeltaTokenizer` (`binary`, `soft_reset`, `l1`, `step_us=500`) | `K ∈ {16, 32, 64, 100, 128}` (`θ` from [sigma_delta_calibrated.json](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/sigma_delta_calibrated.json)) | `86.70% ± 0.98%` (`K=100`), `82.39% ± 1.47%` (`K=16`, `3.29 µJ`), `0` front-end MACs | Primary asynchronous sparse testbed for variable-$\Delta t$ SSMs, learning rules, & hardware probe |
| **Primary Candidate B** | `ALIFTokenizer` (`binary`, `dt_us=3000`, `min_active_spikes=3`) | `K ∈ {64, 100}` (complete `s43,44` at `K=100` before 3-seed comparisons) | `83.80% ± 0.22%` (`K=64`, Fisher `5.37`, tok probe `72.38%`), `86.75%` (`K=100 s42`) | Primary learned adaptive-timescale tokenizer; tests multi-timescale front-end + variable-$\Delta t$ synergy |
| **Primary Co-Design Candidate C** | `GradedSpikeTokenizer` (`SigmaDelta 8-bit`, `symmetric=true`) | `K = 64` (primary), `{16, 32, 100}` (secondary) | `84.45% ± 1.14%`, `99.88%` INT8 retention, `+0.05%` `10 ms` shuffle drop | Primary graded-packet hardware co-design candidate for Loihi 2 (`32-bit` graded) & SpiNNaker2 (`8/16-bit` MAC) |
| **Controlled Precision Reference** | `GradedSpikeTokenizer` (`SigmaDelta 16-bit`, `ALIF 8-bit`) | `K = 64` | SD 16b: `84.54% ± 3.06%`; ALIF 8b (`s42`): `85.51%` | Controlled bandwidth-vs-accuracy comparison (verify whether 16-bit ever justifies `2×` packet payload) |
| **Negative / Historical Reference** | `BRFTokenizer` | Excluded from primary matrix | `70.51% ± 2.32%` (`K=64`), `+24.64%` `10 ms` jitter drop | Preserved negative literature/empirical reference only |

---

## 10. Variable-$\Delta t$ Sequence-Modelling Methodology

### 10.1 Temporal Input Representation from `TokenizationOutput`

Every Phase 3 sequence model consumes the standardized Phase 2 `TokenizationOutput` dataclass ([tokens.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/tokens.py#L22-L36)) containing:
- `tokens`: `(B, K_max, D_tok)` — padded token tensor (zero-masked for $k \ge \text{token\_lengths}[b]$).
- `token_lengths`: `(B,)` — valid token count $K_b \in [0, K_{\max}]$.
- `token_timestamps_us`: `(B, K_max)` — monotonically non-decreasing emission timestamps $t_{b,k}$ in microseconds.
- `raw_event_counts`: `(B,)` — total raw events $N_b$.
- `sample_durations_us`: `(B,)` — recording duration $T^{\text{dur}}_b$ in microseconds.
- `is_graded`: `bool` — distinguishes binary `{0, 1}` AC-triggering tokens from multi-bit MAC-triggering graded tokens.

### 10.2 Exact $\Delta t_k$ Computation, Edge Cases, and Normalization

Given valid timestamps $t_{b,k} = \text{token\_timestamps\_us}[b, k]$ for $k \in \{0, \dots, K_b - 1\}$:

1. **Inter-token intervals ($\mu\text{s}$):**
   $$\Delta t_{b,0}^{\mu\text{s}} = \max(t_{b,0},\ \Delta t_{\min}^{\mu\text{s}}), \qquad \Delta t_{b,k}^{\mu\text{s}} = t_{b,k} - t_{b,k-1} \quad \forall\, k \in \{1, \dots, K_b - 1\}$$
   *Note on $\Delta t_{b,0}$:* Setting $\Delta t_{b,0}$ to $t_{b,0}$ (clamped below at $\Delta t_{\min}^{\mu\text{s}}$) accurately reflects silent onset latency before the first emitted token, whereas fixed-step zero-init assumes immediate emission at $t=0$. (An ablation comparing $\Delta t_{b,0} = t_{b,0}$ vs. $\Delta t_{b,0} = \Delta t_{\text{ref}}$ will be recorded in WP1.)
2. **Zero or repeated timestamps ($\Delta t = 0$):** Although `BaseEventTokenizer._finalize_output()` enforces monotonicity, burst emissions or step quantization can produce $t_{b,k} == t_{b,k-1}$ ($\Delta t = 0$). To prevent degenerate zero-decay steps ($\exp(0)=1$ causing zero-width ZOH division $0/0$) and maintain causal separation, intervals are clamped before discretization:
   $$\Delta t_{b,k}^{\text{clamped}} = \text{clip}\!\left(\Delta t_{b,k}^{\mu\text{s}},\ \Delta t_{\min}^{\mu\text{s}} = 1.0\ \mu\text{s},\ \Delta t_{\max}^{\mu\text{s}} = 2.0 \times 10^6\ \mu\text{s}\right)$$
   *(Proposed bounds: $1\ \mu\text{s}$ minimum sensor resolution; $2.0\text{ s}$ maximum silent-gap guard covering SHD max `1.37 s` and DVS/SSC pauses.)*
3. **Time normalization & numerical stability:** Convert microseconds to seconds ($\Delta t_{b,k}^{(s)} = 10^{-6}\,\Delta t_{b,k}^{\text{clamped}}$) or dimensionless normalized units relative to a reference step $\Delta t_{\text{ref}} = 0.01\text{ s}$ ($10\text{ ms}$, matching Phase 1 `S5Layer` `dt_min=0.001..dt_max=0.1` and SHD `100`-bin `~7–10 ms` average bin width):
   $$\tilde{\Delta t}_{b,k} = \frac{\Delta t_{b,k}^{(s)}}{\Delta t_{\text{ref}}}$$
   Compute all exponential decays in `float32`/`float64` (never `float16` inside `exp`) with negative real eigenvalues parameterized as $\text{Re}(\lambda_p) = -\exp(\text{log\_lambda\_neg\_real}_p) < 0$ so $|\exp(\lambda_p \Delta t)| < 1$ is strictly contractive and BIBO-stable for arbitrary $\Delta t_{b,k} > 0$.
4. **Variable-duration padding, masking, and state freeze:** Let $m_{b,k} = \mathbb{I}[k < K_b]$ be the validity mask (`step_idx < token_lengths.unsqueeze(1)`). On padded positions ($m_{b,k} = 0$):
   $$\bar{A}_{b,k,p} = 1.0 + 0j, \qquad (\bar{B}u)_{b,k,p} = 0.0 + 0j$$
   This **identity-freeze rule** guarantees that during a parallel prefix scan, $h_{b,k} = 1\cdot h_{b,k-1} + 0 = h_{b,K_b-1}$ for all $k \ge K_b$, preventing padded zeros from decaying valid final states while `pool_sequence(..., lengths=safe_lengths, mode="mean")` pools strictly over $k < K_b$.
5. **State initialization and sample resets:** Initialize $h_{b,-1} = \mathbf{0} \in \mathbb{C}^P$ independently for every sample in every batch; no hidden state leaks across samples (except in explicit streaming continual-learning probes in WP4 where resets occur at utterance boundaries).
6. **Zero-token sample guard:** Preserve Phase 2's `safe_lengths = token_lengths.clamp(min=1, max=k_max)` safety guard with explicit logging of `zero_token_samples`.

---

## 11. Spiking SSM and S5 Architecture Comparison

Phase 3 evaluates four controlled architectural groups using locked Phase 1/2 backbone capacity (`d_model=128`, `state_dim=64`, `num_layers=2`, `dropout=0.1`, `pooling="mean"`) as the primary reference configuration:

| Group | Model ID | State Transition $\bar{A}_k$ | Input Time Feature | Spiking Nonlinearity | Purpose / Hypothesis Link |
|---|---|---|---|---|---|
| **Group 1 — Discrete Controls** | `SpikingSSMBaseline` (`sdn` & `bptt`) | Fixed LTI (`S4DKernel` FFT conv) | None | `SDNNeuron` / `BPTTNeuron` | Preserved Phase 1/2 discrete-step spiking control (**H3**) |
| | `S5Baseline` (discrete) | Fixed uniform ZOH (`lam_bar` `(T, P)`) | None | None (ANN) | Preserved Phase 1 continuous LTI upper bound (**H3**) |
| | `TransformerBaseline`, `GRUBaseline` | Attention / Gated RNN | Positional / None | None (ANN) | Conventional sequence context controls (**H3**) |
| **Group 2 — Explicit Time-Aware** | `TimeConditionedS5` *(New)* | Variable-$\Delta t$ ZOH (`a_bar` `(B, K, P)` via `parallel_linear_scan`) | None (native $\Delta t_k$ in dynamics) | None (ANN) | Continuous variable-$\Delta t$ upper bound (**H1, H3**; Schöne et al., 2024) |
| | `VariableDtSpikingSSM` *(New)* | Variable-$\Delta t$ ZOH / Euler (`a_bar` `(B, K, P)`) | None (native $\Delta t_k$ in dynamics) | Post-SSM surrogate LIF (parallel), sequential reset LIF, or 8-bit graded | **Primary Phase 3 spiking backbone** (**H1, H3, H5**) |
| **Group 3 — Time-Feature Controls** | `S5Baseline + log_dt` *(New)* | Fixed uniform ZOH | Concat/project $\log(1 + \Delta t_k^{\text{ms}})$ into token features | None (ANN) | **Isolates feature-level timing from explicit time-aware transitions** |
| | `SpikingSSMBaseline + log_dt` *(New)* | Fixed LTI (`S4DKernel` FFT conv) | Concat/project $\log(1 + \Delta t_k^{\text{ms}})$ into token features | `SDNNeuron` | Same isolation check for spiking FFT backbone |
| **Group 4 — Spiking & Graded State** | `VariableDtSpikingSSM` (Binary vs. 8-bit Graded) | Variable-$\Delta t$ ZOH | Binary `{0,1}` vs. 8-bit STE tokens | Binary spike vs. 8-bit quantized graded state/output | Isolates binary AC-only vs. graded MAC/packet co-design (**H5**) |

> [!NOTE]
> **Why Group 3 Controls Are Essential:** If `VariableDtSpikingSSM` beats `SpikingSSMBaseline`, an immediate reviewer critique is that the improvement came merely from knowing *how long* the gap was rather than *modelling continuous-time decay*. Group 3 (`backbone + log_dt` with fixed LTI transitions) falsifies or confirms whether explicit $\exp(A \Delta t_k)$ dynamics are strictly necessary.

---

## 12. State Dynamics and Temporal Discretization

### 12.1 Continuous-Time Formulation and Discretization Variants

Consider a diagonalized MIMO state-space layer ([s5.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py#L85-L148)) with complex diagonal state matrix $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_P)$, $\text{Re}(\lambda_p) < 0$, input projection $B \in \mathbb{C}^{P \times H}$, output projection $C \in \mathbb{C}^{H \times P}$, and skip $D \in \mathbb{R}^H$:

$$\dot{h}(t) = \Lambda h(t) + B u(t), \qquad y(t) = \text{Re}(C h(t)) + D u(t)$$

For an irregular token interval $\Delta t_k = \Delta t_{b,k}^{\text{clamped}} \cdot s_p$ (where $s_p = \exp(\text{log\_dt}_p)$ is a learnable per-state timescale multiplier), Phase 3 evaluates four discretization schemes:

1. **Zero-Order Hold (ZOH — Primary):** Assumes piecewise-constant input over $[t_{k-1}, t_k)$:
   $$h_k = \bar{A}_k h_{k-1} + \bar{B}(\Delta t_k) x_k, \qquad \bar{A}_{k,p} = \exp(\lambda_p \Delta t_{k,p}), \qquad \bar{B}_{k,p} = \frac{\exp(\lambda_p \Delta t_{k,p}) - 1}{\lambda_p} B_p$$
   *Numerical stability:* When $|\lambda_p \Delta t_{k,p}| < 10^{-5}$, replace $(\bar{A}_{k,p} - 1)/\lambda_p$ with its first-order Taylor expansion $\Delta t_{k,p}(1 + \frac{1}{2}\lambda_p \Delta t_{k,p})$ (extending [s5.py#L131-L135](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py#L131-L135)).
2. **Dirac Impulse Input (Event-SSM / Asynchronous Delta Coding; Schöne et al., 2024):** Treats each incoming spike token $x_k$ as an instantaneous Dirac impulse $u(t) = \sum_k x_k \delta(t - t_k)$:
   $$h_k = \exp(\Lambda \Delta t_k) h_{k-1} + B x_k$$
   *Hardware advantage:* Eliminates the division $(\bar{A}-1)/\lambda$ and $\Delta t$-dependent $\bar{B}$ scaling completely—reducing event updates on Loihi 2 / SpiNNaker2 to pure exponential state decay plus constant synaptic accumulation $B x_k$!
3. **Bilinear (Tustin) Discretization (Ablation):**
   $$\bar{A}_{k,p} = \frac{1 + \frac{1}{2}\lambda_p \Delta t_{k,p}}{1 - \frac{1}{2}\lambda_p \Delta t_{k,p}}, \qquad \bar{B}_{k,p} = \frac{\Delta t_{k,p}}{1 - \frac{1}{2}\lambda_p \Delta t_{k,p}} B_p$$
   Preserves $A$-stability without `exp` calls (useful if hardware lacks `Exp` accelerators, though prone to phase warping at large $\Delta t_k$).
4. **Fixed-Point Hardware Euler / Piecewise Decay (Ablation):**
   $$\bar{A}_{k,p} \approx \text{clip}(1 + \lambda_p \Delta t_{k,p},\ 0,\ 1) \quad \text{or} \quad 2^{-\lfloor -\lambda_p \Delta t_{k,p} / \ln 2 \rfloor}$$
   Evaluates bit-shift / LUT decay compatibility for fixed-point microcode.

### 12.2 Spiking State-Space Transitions & Reset Variants

To produce sparse spiking layer outputs compatible with downstream event-driven hardware while preserving parallel training where possible, `VariableDtSpikingSSM` compares three internal spiking dynamics:

1. **Parallel Post-Scan Surrogate Spiking (`parallel_no_reset`, Binary-S4D style; Stan & Rhodes, 2024):**
   Computes $y_k = \text{Re}(C h_k) + D x_k$ in $O(\log K)$ parallel prefix scan (`parallel_linear_scan` with `(B, K, P)` transitions), normalizes by learnable threshold $\theta_c = \exp(\text{ln\_vth}_c)$, and emits surrogate-gradient spikes $s_k = \Theta_{\text{SG}}(y_k / \theta - 1)$ (or 8-bit quantized graded spikes via `GradedQuantizer`).
2. **Event-Driven Sequential Reset (`sequential_reset_bptt`, Ground-Truth Hardware Semantics):**
   Applies explicit membrane integration and threshold reset ($u_k = \alpha(\Delta t_k) u_{k-1} + y_k - \theta s_{k-1}$) sequentially over $K \le 128$ tokens. Because Phase 2 compressed raw SHD streams from `~2,700` micro-steps down to `K = 16–100` tokens, **sequential reset over $K \le 100$ tokens is computationally feasible on GPU** (`~16–100×` fewer steps than raw events), directly resolving the Binary-S4D / SDN train-vs-inference reset mismatch (Gap #5).
3. **Recurrence Implementation Check (Parallel Scan vs. Sequential Event-Driven Equivalence):**
   WP1 must verify floating-point parity ($\text{max\_abs\_diff} < 10^{-4}$) between parallel prefix scan (`parallel_linear_scan`) and step-by-step event recurrence $h_k = \bar{A}_k h_{k-1} + \bar{B}_k x_k$ before launching sweeps (**Gate G1**).

---

## 13. Alternative Learning-Rule Benchmark

### 13.1 Controlled Learning-Rule Matrix (WP4)

To answer **RQ4 / Hypothesis H4** without confounding front-end representation changes with learning-rule effects, **primary WP4 experiments freeze the best Phase 2 tokenizer checkpoints** (`SigmaDelta K=16, 100` and `ALIF K=64`) and train only the downstream sequence backbone (`VariableDtSpikingSSM` and compact recurrent LIF/ALIF baseline where needed for e-prop/PC baselines) across seeds `[42, 43, 44]`. End-to-end tokenizer + backbone fine-tuning is isolated as a secondary experiment.

| Method | Algorithm Variant | Temporal Credit Horizon | Memory Scaling | Key Implementation Mechanism | Research Risk |
|---|---|---|---|---|---|
| **Method A (Reference)** | **Surrogate-Gradient BPTT / Parallel Scan** | Full sequence ($K$) | $O(K)$ states (BPTT) or $O(K \log K)$ scan | Exact end-to-end surrogate gradients (`piecewise_quadratic_surrogate` / `fast_sigmoid`) | Low (Verified) |
| **Method B** | **Truncated BPTT (TBPTT)** | Window $W \in \{8, 16, 32, 64\}$ tokens *(Proposed)* | $O(W)$ | Detach recurrent state $h_k$ and membrane $u_k$ every $W$ tokens; accumulate gradients per chunk | Low–Moderate |
| **Method C** | **Online / `e-prop`-Style Learning** (Bellec et al., 2020) | Strictly causal forward-only | $O(1)$ in time; $O(P \cdot H)$ / $O(N_{\text{syn}})$ trace state | Factorized three-factor update $\Delta W_{ji} = \sum_k L_j(k)\, e_{ji}(k)$ using local eligibility trace $e_{ji}(k) = \frac{\partial s_j(k)}{\partial u_j(k)} \epsilon_{ji}(k)$ (with symmetric feedback and random broadcast `L_j` variants) | Moderate–High |
| **Method D** | **Predictive Coding / Free-Energy Learning** (Whittington & Bogacz, 2017; Ororbia, 2023; N'dri et al., 2025) | Local temporal/hierarchical settling | $O(1)$ BPTT storage; $K_{\text{settle}} \in \{5, 10, 20\}$ relaxation steps | Two distinct variants (never conflated with e-prop): **(D1) Temporal Spiking PCN:** local prediction-error neurons $e_l = x_l - f(\mu_{l+1})$ minimized via variational free energy $F$ with Hebbian weight updates; **(D2) Hybrid Local-PC Front-End + Supervised Readout:** unsupervised free-energy token/feature adaptation paired with local error or e-prop classifier | **High** (Known scaling gap; Gap #6) |

*Algorithmic distinction:* `e-prop` computes causal approximations to *supervised* loss gradients via forward-mode eligibility traces modulated by top-down learning signals, whereas **predictive coding / free-energy learning** minimizes a local variational free-energy objective $F = \sum_l \frac{1}{2} \|e_l\|^2$ via iterative state relaxation ($K_{\text{settle}}$ steps) and local Hebbian updates without backpropagation of task error through recurrent Jacobians.

### 13.2 Learning-Rule Evaluation & Month-8 Decision Gate (G3)

Alongside test accuracy and F1, WP4 measures:
1. **Training Convergence & Stability:** Loss/accuracy curves per epoch, gradient norm or eligibility-trace norm statistics, divergence/NaN rate.
2. **Memory & Compute Footprint:** Peak training GPU VRAM (`torch.cuda.max_memory_allocated`), wall-clock time per epoch, and sequence-length memory scaling across $K \in \{16, 64, 128, 512\}$.
3. **Continual-Learning Probe *(Proposed)*:** **Split-SHD** (`4` sequential tasks of `5` digit classes each, `20` total classes) measuring average incremental accuracy and Backward Transfer (BWT) to test Hypothesis **H4**'s continual-learning prediction.
4. **Month-8 Decision Gate (G3) Criteria:**
   - **Competitive:** A local rule (`e-prop` or PC/Free-Energy) is promoted as a hardware-training candidate if it achieves **$\le 3.0\%$ absolute test accuracy drop vs. SG-BPTT** on SHD (`seeds [42, 43, 44]`) **AND** achieves either **$\ge 2.0\times$ peak training state-memory reduction** on long sequences ($K \ge 128$) or **statistically significant positive BWT gain** on Split-SHD.
   - **Fallback Strategy:** If local learning fails G3 (e.g., $>3\%$ accuracy deficit or $>5\times$ settling slowdown), **SG-BPTT / parallel scan remains the mandatory deployment training rule for Stream 3**, and the negative scaling evidence is published/preserved as a primary scientific outcome resolving Gap #6 / Hypothesis H4.

---

## 14. Multi-Dataset Evaluation Protocol

Phase 3 enforces a strict three-tier dataset hierarchy preventing data leakage across speaker/subject boundaries:

| Tier | Dataset | Modality & Geometry | Official Splits & Leakage Policy | Repo Verification Status | Required Phase 3 Prep |
|---|---|---|---|---|---|
| **Tier 1 (Primary Anchor)** | **SHD** (Cramer et al., 2020) | Cochlear Audio (`700 × 1 × 1`, `20` classes) | `7,340` train / `816` val (stratified `seed=42`) / `2,264` **official speaker-held-out test** | **Downloaded, Verified & CSR-cached** (`data/processed/shd_raw_events_csr/`) | None (ready) |
| **Tier 2A (Secondary Audio)** | **SSC** (Cramer et al., 2020) | Cochlear Audio (`700 × 1 × 1`, `35` classes) | **Official Tonic splits:** `75,466` train / `9,981` valid / `20,382` test (`105,829` total; speaker-disjoint) | `SSCDataset` implemented in [lra.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/lra.py#L277-L366) for `ToFrame` **only**; **archive NOT downloaded on `D:\`** | Add `representation_mode="raw_events"` + CSR cache + `sparse_event_collate`; verify MD5s; run on institutional GPU (or documented subset pilot if local 4 GB VRAM) |
| **Tier 2B (Secondary Event Vision)** | **DVS128 Gesture** (Amir et al., 2017) | Event Vision (`128 × 128 × 2`, `11` classes) | `29` subjects (`1,176`–`~1,460` clips; Tonic `train=True` / `train=False` subject-isolated split; `~1,076 / ~120 / 264` with `val_fraction=0.1`) | `DVSGestureDataset` implemented in [dvs_gesture.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/dvs_gesture.py#L26-L164) for `ToFrame` **only**; **archive NOT downloaded on `D:\`** (~3 GB) | Add `raw_events` mode; preserve `spatial_factor=0.25` (`32×32×2`) spatial-polarity mapping; adapt tokenizer input interface (see below) |

### 14.1 Adapting the Tokenizer Interface for DVS128 Gesture (2D + Polarity)

SHD/SSC cochlear events are 1D (`700` channels, polarity `p=1`). DVS128 Gesture emits 2D spatial-polarity events $(t_{\mu\text{s}}, x, y, p)$ with $x, y \in [0, 127]$ and $p \in \{0, 1\}$. To preserve the unified `TokenizationOutput` contract without silently altering SHD assumptions:
1. **Spatial Downsampling & Coordinate Serialization:** Apply `tonic.transforms.Downsample(spatial_factor=0.25)` → `(32, 32, 2)` (`2,048` total spatial-polarity channels) using `channel_id = (y * 32 + x) * 2 + p` and signed polarity weight $+1$ (or unsigned channel index `0..2047` with `p=1` so ON/OFF channels remain distinct).
2. **Two Controlled DVS Tokenizer Variants *(Proposed)*:**
   - **Flattened Channel Tokenizer:** `SigmaDeltaTokenizer(input_channels=2048, token_dim=2048)` or `ALIFTokenizer(input_channels=2048, token_dim=128)` directly testing cross-modal transfer of the Phase 2 architecture.
   - **Spatial-Patch Event Tokenizer (`4×4×2` patches → `8×8 = 64` spatial patches, `32` channels/patch):** Emits patch-level spatio-temporal tokens compatible with `TokenizationOutput` while preventing 2,048-channel parameter inflation.

---

## 15. Optional Language Scaling Evaluation

Because the broader research programme aims toward neuromorphic language-understanding capabilities, Phase 3 includes an **optional, conditional scaling probe** building on the existing [CharLevelLanguageDataset](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/language.py#L27-L76) stub (or a small-scale WikiText-2 / Penn Treebank character/subword benchmark).

> [!WARNING]
> **Epistemic Boundary on Text Tokenization:** Standard text character IDs or BPE subwords occur on a **synchronous discrete index grid** ($\Delta t_k \equiv 1$ step), **not** as asynchronous microsecond physical sensor spikes. This probe must **never** be equated with native neuromorphic sensory tokenization or treated as a primary Phase 3 acceptance criterion.

- **Precondition:** Executed **only after Gates G2 and G4 pass** on SHD, SSC, and DVS128 Gesture.
- **Input Encoding Definition:** Compare (i) direct discrete character/subword embeddings (`seq_len = 256`–`512`) as a Level-3 sequence-backbone scaling test (`VariableDtSpikingSSM` vs. `SpikingSSMBaseline` vs. `S5Baseline`), and (ii) a synthetic event-compatible **burst/delta-encoded text stream** (mapping token transitions across $T_{\text{sub}}$ sub-steps with event-driven emission on embedding change) to explicitly test sparse spiking sequence generation.
- **Task & Metrics:** Causal autoregressive next-token prediction (cross-entropy loss over shifted targets, strictly distinct from pooled utterance classification), reporting **Perplexity ($\text{PPL} = \exp(\mathcal{L}_{\text{CE}})$)**, **Bits-Per-Character (BPC)**, **Next-Token Top-1 Accuracy (%)**, and backbone spike sparsity / SynOps per generated token.

---

## 16. Neuromorphic Hardware Validation Methodology

Following Senk et al. (2026) and NeuroBench (Yik et al., 2025), Phase 3 enforces a **strict 5-Tier Validation Ladder** in both documentation and JSON/MLflow schemas so estimates and simulations are never conflated with physical silicon measurements:

```mermaid
flowchart TB
    T1["Tier 1: Analytical Estimates (Horowitz 45nm 0.9 pJ/AC, 4.6 pJ/MAC; Byte Footprint)"] --> T2["Tier 2: Software Simulation (PyTorch FP32/Fake-Quant, Brian2 via py-spinnaker2, Lava CPU)"]
    T2 --> T3["Tier 3: Hardware-Target Compilation & Mapping (NIR, SRAM/Core Partitioning, Fixed-Point IR)"]
    T3 --> T4["Tier 4: Physical Silicon Execution (Intel Loihi 2 INRC / SpiNNaker2 Board — Access-Dependent)"]
    T4 --> T5["Tier 5: Physical Power & Timing Measurement (E_syn, mJ/sample, q_RTF — Access-Dependent)"]
```

### 16.1 Current Verified Hardware Readiness Audit

| Component / Platform | Verified Status in Repository (2026-12-03) | Classification |
|---|---|---|
| `nir 1.0.8`, `nirtorch 2.6`, `snntorch 1.0.0`, `neurobench 2.4.0` | Installed & verified in `.venv` (`check_environment.py`) | **Implemented & Verified** (software stack) |
| Analytical SynOps (`synops.py`) & Energy (`energy.py`) | Verified in Phase 1 & 2 (`Horowitz 45nm`, `is_estimated=True, is_measured=False`) | **Implemented & Verified** (Tier 1 only) |
| Simulated `INT16`/`INT8`/`INT4` (`quantization.py`) | Verified in Phase 2 (`SDN` & `rfft` FP32-exempt) | **Simulated Only** (Tier 2 only) |
| `docker 29.9.3` & `wsl.exe` on Windows host | Detected in Phase 0; WSL2/Docker daemon execution unverified in sandbox | **Technically Supported / Unverified Locally** |
| `py-spinnaker2` + `Brian2` fallback | Documented in [spinnaker2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/spinnaker2-access-requirements.md); **not installed locally** | **Pending Local Linux/Docker Setup** |
| `lava-nc`, `lava-dl` (SLAYER) | Documented in [loihi2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/loihi2-access-requirements.md); **not installed locally** | **Pending Linux/WSL2 Setup** |
| `lava-loihi` / Physical Loihi 2 (INRC) | Not requested; requires PI sponsorship (Dr Rhodes / Dr Peres) & INRC approval | **Blocked by External Hardware Access** |
| Physical SpiNNaker2 / SpiNNcloud Board | Not requested; requires PI coordination (Manchester / SpiNNcloud) | **Blocked by External Hardware Access** |

### 16.2 Early Hardware Deployment Probe (Months 4–5, WP6)

To discover real compiler, quantization, and memory bottlenecks *before* locking the full Phase 3 architecture, WP6 runs an early probe in Months 4–5 using:
- **Front-End:** `SigmaDeltaTokenizer` (`binary`, `K=32` or `K=64`, `step_us=500.0`, integer threshold accumulation, `0` front-end MACs). *(Secondary probe: compact `ALIFTokenizer` `700→64` or `128` via `snnTorch`→`NIR`.)*
- **Compact Sequence Layer:** 1-layer small recurrent/spiking layer (`d_model=64`, `state_dim=32`, or `64`-unit `RateCodedSNN`/LIF recurrent layer as NIR parity control) + compact `64 → 20` linear readout head on SHD.
- **Dimensions & Memory Check:** Weights $\approx 700\times 64 + 64\times 32\times 4 + 64\times 20 \approx 54\text{k}$ params (`~54–108 KB` at `INT8/16`), fitting comfortably inside single-chip SpiNNaker2 SRAM (`19 MB`) and a small subset of Loihi 2 NeuroCores (`128` cores).
- **Functional & Failure Criteria:**
  - Verify bit/spike-count divergence ($\Delta \text{Acc} \le 3.0\%$ vs. PyTorch fixed-point reference; spike-count correlation $r \ge 0.95$).
  - Expose failure conditions explicitly: unsupported NIR operators (`S5`/complex eigenvalues, `ALIF` adaptive state, variable-$\Delta t$ `exp`), integer accumulator overflow, packet drop under bursty SHD onset, or compiler partitioning errors.

### 16.3 Full Hardware Deployment & Fallback Policy (Months 10–14, WP7)

Full deployment maps the winning G2/G3 models (`SigmaDelta`/`ALIF` + `VariableDtSpikingSSM` quantized to `INT8/16`) across Tiers 1–5. **If physical Loihi 2 or SpiNNaker2 board access remains unavailable by Month 12:** execute the strongest valid Tier 2–3 fallback—(a) `py-spinnaker2` (`Brian2` backend + static SRAM/core/packet-rate mapper), (b) `lava-nc`/`lava-dl` fixed-point bit-accurate simulation, and (c) analytical SRAM/DRAM/NoC traffic modelling—while marking Tier 4–5 physical silicon metrics explicitly `status: "pending_physical_hardware_access"`.

---

## 17. Loihi 2 Deployment Protocol

Grounded in Orchard et al. (2022), Davies et al. (2021), and [loihi2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/loihi2-access-requirements.md):

1. **Software Stack & Environment:** Isolated Linux/WSL2 environment (`lava-nc`, `lava-dl` for SLAYER/Loihi quantization; `lava-loihi` conditional on INRC access). Do not mix `lava` dependencies into the Windows `.venv`.
2. **Native vs. Custom Microcode Mapping:**
   - **Native / Near-Native:** `SigmaDeltaTokenizer` (`binary` or `8-bit` graded spikes; integer residual accumulation + threshold comparison) and standard CUBA LIF / `snnTorch` LIF layers (`RateCodedSNN`, `ALIF` via programmable 2-state microcode).
   - **Custom Microcode Required:** `VariableDtSpikingSSM` requires programmable Loihi 2 microcode per compartment to compute variable-$\Delta t$ exponential decay (`exp(λ Δt_k)` via fixed-point LUT or piecewise shift-add) and complex/2-state real-imag oscillatory updates ($h_{\text{re}}, h_{\text{im}}$), plus `up to 32-bit` graded spike payloads for `GradedSpikeTokenizer`.
3. **Hardware Resource & Constraint Checks:**
   - **On-Chip SRAM Partitioning:** Verify total neurons $\le 1\text{M}$, synapses $\le 120\text{M}$, and per-NeuroCore fan-in/synapse SRAM tables fit across `128` NeuroCores without overflow (Loihi 2 lacks per-core off-chip DRAM).
   - **Fixed-Point Arithmetic:** Quantize weights (`INT8`), compartment states (`INT16`–`INT24` fixed-point), graded spike payloads (`8-bit` integer), and decay LUTs.
   - **NoC Packet Overhead:** Profile inter-NeuroCore graded vs. binary packet rates during SHD/DVS burst windows (`p95` and peak instantaneous tokens/ms).
4. **Verification & Profiling (Tier 4–5 when INRC active):** Compare Loihi 2 compartment traces/logits against `lava-dl` bit-exact simulator; measure wall-clock inference latency, real-time factor $q_{\text{RTF}}$, chip/board active vs. static power, and $E_{\text{syn}}$ via Loihi 2 energy probes.

---

## 18. SpiNNaker2 Deployment Protocol

Grounded in Gonzalez et al. (2024), Senk et al. (2026), Pedersen et al. (2024), and [spinnaker2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/spinnaker2-access-requirements.md):

1. **Software Stack & Simulation Path:** Official `spinnaker2/py-spinnaker2` Docker container on WSL2/Linux (`Brian2` local simulation backend verified first; `SPINNAKER_CONFIG_PATH` / `spinnaker2_network_config.yml` configured strictly via gitignored local overrides for physical SpiNNcloud boards).
2. **Hardware Accelerator Mapping (`153` ARM Cortex-M4F cores/chip):**
   - **8/16-bit MAC Arrays (`64` MACs/core, `29-bit` accumulator):** Map `ALIFTokenizer` input projections (`700 → 128`), `VariableDtSpikingSSM` input/output projections ($B, C$), and GLU mixing layers directly onto fixed-point `INT8`/`INT16` MAC arrays with `29-bit` accumulator saturation checks.
   - **Dedicated Exp/Log Accelerators:** Map continuous-time variable-$\Delta t$ SSM decay factors $\exp(\lambda_p \Delta t_k)$ and `ALIF` membrane/adaptation decays ($\alpha_m, \alpha_a$) onto SpiNNaker2's hardware `Exp/Log` units inside custom ARM C neuron kernels (or `py-spinnaker2` `NIR` pipeline for standard LIF baselines).
   - **Packetized Event Communication:** Map `SigmaDelta` / `ALIF` token emissions to SpiNNaker2 multicast/hybrid packets carrying graded `8-bit`/`16-bit` payloads.
3. **SRAM vs. LPDDR4 DRAM Budgeting:**
   - Enforce a hard **$\le 19\text{ MB}$ on-chip SRAM** target across the `153` cores (`~124 KB` usable SRAM per core) for all model weights, SSM states, and routing tables so inference avoids high-latency/high-energy **2 GB external LPDDR4 DRAM** spills.
4. **Verification & Profiling:** Validate `snnTorch`/`PyTorch → NIR → py-spinnaker2 (Brian2)` before booking board time; on physical silicon (when provisioned), profile Senk et al. (2026) metrics: **$q_{\text{RTF}} = T_{\text{wall}} / T_{\text{bio}}$**, **$E_{\text{syn}}$ (pJ/synaptic event)**, DRAM read/write count, core utilization, and ABB/DVFS power modes.

---

## 19. Benchmark Metrics and Measurement Methodology

All Phase 3 runs extend `evaluate_full_benchmark()` ([benchmark_runner.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/benchmark_runner.py)) with the following eight standardized metric groups:

1. **Task Performance (`accuracy.py`):** Top-1 classification accuracy (%), Macro-F1, full confusion matrix, per-class accuracy (and speaker/subject generalization gap `val_acc - test_acc`). For optional LM probe: Perplexity, BPC, next-token accuracy.
2. **Temporal Sequence Metrics (`tokens.py` + Phase 3 $\Delta t$ extension):** Mean/median/p95 tokens per sample, tokens/s, $\Delta t_k$ distribution (`min, median, mean, p95, max` in $\mu\text{s}$), variable sequence-length stats, raw-event jitter drop (`500, 2000, 10000 µs`), speed-scaling invariance (`0.5×–2.0×`), and long-range retention across sequence length.
3. **Computational Metrics (`synops.py`, `neurobench_adapter.py`):** Strictly separated **Front-End (Tokenizer)**, **Backbone (SSM/RNN)**, **Head (Classifier)**, and **End-to-End Total** ACs and MACs per sample, masked strictly over valid `token_lengths` (`mask_spike_records()`). Update `neurobench_adapter.py` to support tokenized pipelines where applicable and flag unsupported SSM operators transparently.
4. **Sparsity Metrics (`sparsity.py`, `tokens.py`):** Input spike sparsity, token sparsity (`1 - K_mean / K_max_slots`), backbone spike sparsity, graded-payload non-zero element count & bits/sample, and event-to-token compression ratio ($N_{\text{events}} / K_{\text{tokens}}$).
5. **Latency and Throughput (`latency.py`):** Separated `preprocessing_ms`, `tokenizer_ms`, `model_inference_ms`, and `end_to_end_ms` (CUDA-synchronized on GPU, `warmup=5`, `timed=15`), both single-sample (`B=1`) and batched (`B=64`), plus hardware real-time factor $q_{\text{RTF}}$ (distinguishing batched throughput from single-stream real-time capability).
6. **Memory Metrics (`memory.py` + hardware estimator):** Parameter count, parameter footprint (bytes), activation memory, recurrent SSM/neuron state bytes, peak training & inference GPU VRAM, estimated hardware SRAM occupancy (KB/MB), and external DRAM traffic (SpiNNaker2).
7. **Energy Metrics (`energy.py`):** Strictly tagged by tier: (a) Analytical Horowitz 45nm (`0.9 pJ/AC`, `4.6 pJ/MAC`, `is_estimated=True, is_measured=False`), (b) Simulated hardware power/energy (`Brian2`/`Lava` models), (c) GPU host telemetry (`nvidia-smi`, excluded from silicon claims), and (d) Measured neuromorphic silicon energy ($E_{\text{syn}}$, mJ/inference, `is_measured=True`).
8. **Quantization Metrics (`quantization.py`):** `FP32` native reference, `FP16` CUDA AMP, `INT16` (simulated/hardware), `INT8` (simulated/hardware), and `INT4` (stress-test ablation only), reporting absolute accuracy and retention ratio ($\text{Acc}_Q / \text{Acc}_{\text{FP32}}$).

---

## 20. Quantization and Precision Evaluation

Phase 2 proved that simulated `INT8` (`97.06%–100.17%` retention) and `INT16` (`99.52%–100.05%`) are viable, whereas `INT4` causes catastrophic collapse (`9.76%–56.73%`). However, Phase 2 kept `SDNNeuron.predictor` and `S4DKernel` complex `rfft` ops in FP32. Phase 3 eliminates that blind spot:

1. **Precision Tiers Evaluated:**
   - `FP32` (native reference) & `FP16` (GPU training/AMP check; note `exp` decays stay FP32).
   - `INT16` (target floor for recurrent SSM states, thresholds, and decay factors $\bar{A}_k$).
   - `INT8` (primary edge target for weight matrices, `GradedSpikeTokenizer` payloads, and activations).
   - `INT4` (**stress-test ablation only**, explicitly not a deployment target).
2. **Comprehensive Tensor Scope (Zero Unquantized Hidden SSM States):**
   Evaluate simulated fixed-point quantization jointly and individually across:
   - Weight matrices ($W_{\text{in}}, B, C, D$, GLU mixing, classifier head).
   - Linear/Conv activations and **graded-spike payloads** (`8-bit` vs `16-bit`).
   - **Membrane states & SSM complex recurrent states** ($h_{\text{re}}, h_{\text{im}}$) and **$\exp(\lambda \Delta t_k)$ transition multipliers**.
   - **Thresholds & time constants** ($v_{\text{th}}, \tau_m, \tau_a, \beta_a$).
   - **Accumulator bit-width** (`29-bit` SpiNNaker2 MAC accumulator simulation vs. `16/32-bit` overflow checks).
3. **Quantization-Aware Training (QAT):** Whenever Post-Training Quantization (PTQ) retention drops below **`95.0%` of FP32**, apply Straight-Through Estimator (STE) QAT during training (`INT8` weights/activations + `INT16` SSM states/decays) and re-verify retention.

---

## 21. Computational and Energy Accounting

To prevent double-counting or misleading efficiency claims across heterogeneous models:

1. **Valid-Length Masking Rule:** All token, spike, and SynOp counts are computed strictly over valid unpadded indices $k < \text{token\_lengths}[b]$. Padding zeros are never counted as active spikes or zero-cost skips.
2. **Binary vs. Graded Operation Rule:**
   - Binary `{0, 1}` tokens feeding `Linear(D_tok, D_model)` or event-indexed `weight_table` trigger **Accumulates (`ACs`)** proportional to `nnz(tokens) * D_model / B` (`0` front-end MACs).
   - Multi-bit `GradedSpikeTokenizer` tokens (`8-bit`/`16-bit`) trigger **sparse `MACs`** proportional to `nnz(tokens) * D_model / B` (zero-valued channels remain skipped).
   - `FixedFrameControlTokenizer` (`ToFrame(100)`) triggers **dense `MACs`** (`100 * 700 * 128 = 8.96M`).
3. **SSM Recurrence Operation Accounting:**
   For `VariableDtSpikingSSM` (`P` complex state dims, `H = d_model`, valid mean length $\bar{K}$):
   - Input forcing $B u_k$: `sparse` or `dense` depending on whether $u_k$ is binary/graded/continuous; for dense $H \to 2P$ real+imag ops: $\bar{K} \cdot 2 P H$ (or sparse `ACs` if input is binary spikes).
   - Diagonal variable-$\Delta t$ state update $\bar{A}_k h_{k-1} + \bar{B}_k u_k$: $\bar{K} \cdot (6P\text{–}8P)$ real MACs plus $P$ `exp` evaluations per valid token step $\bar{K}$ (explicitly tracking `exp_ops_per_sample`).
   - Post-SSM spiking output $C h_k$ & GLU/mixing: post-spike `Conv1d`/`Linear` counted as **sparse `ACs`** (`nnz(spikes) * fan_out / B`), continuous `C` projection as MACs.
4. **Energy Tier Tagging:** Every JSON report and MLflow run logs `energy_estimated` (Tier 1), `energy_simulated` (Tier 2), `gpu_host_telemetry` (excluded from silicon comparisons), and `energy_measured` (Tier 5, `status="unavailable"` until physical hardware runs).

---

## 22. Experimental Matrix

All primary comparisons use **3 seeds (`[42, 43, 44]`)**, validation-only checkpoint selection, and locked `d_model=128, state_dim=64, num_layers=2` unless explicitly varied in Section 23.

### 22.1 Stream 2 — Variable-$\Delta t$ Sequence Modelling Matrix (Primary, SHD)

| Exp ID | Tokenizer (Phase 2) | Token Budgets $K$ | Sequence Backbone | Group | $\Delta t_k$ Handling | Seeds | Est. Runs |
|---|---|---|---|---|---|---|---|
| **E1 (Ref)** | `FixedFrameControl` / `SigmaDelta` | `100` / `{16,32,64,100,128}` | `SpikingSSMBaseline` (`sdn`) | Grp 1 | Discrete (Phase 2 preserved) | `42,43,44` | `0` *(Reused)* |
| **E2** | `SigmaDelta` (`bin`), `ALIF` (`bin` `K=64,100`) | `{16, 64, 100}` (SD), `{64, 100}` (ALIF) | `S5Baseline` (discrete) | Grp 1 | Uniform ZOH | `42,43,44` | `15` |
| **E3** | `SigmaDelta` (`bin`), `ALIF` (`bin`) | `{16, 32, 64, 100, 128}` (SD), `{64, 100}` (ALIF) | `TimeConditionedS5` | Grp 2 | Explicit ZOH $\exp(\lambda \Delta t_k)$ | `42,43,44` | `21` |
| **E4** | `SigmaDelta` (`bin`), `ALIF` (`bin`) | `{16, 32, 64, 100, 128}` (SD), `{64, 100}` (ALIF) | `VariableDtSpikingSSM` (parallel + seq reset) | Grp 2 | Explicit ZOH $\exp(\lambda \Delta t_k)$ | `42,43,44` | `21` *(+`9` seq reset)* |
| **E5** | `SigmaDelta` (`bin`), `ALIF` (`bin`) | `{16, 64, 100}` (SD), `{64}` (ALIF) | `S5 + log_dt`, `SpikingSSM + log_dt` | Grp 3 | Feature concat $\log(1+\Delta t_k^{\text{ms}})$ | `42,43,44` | `24` |
| **E6** | `GradedSigmaDelta 8b`, `GradedALIF 8b` | `{64}` (primary), `{16, 100}` (SD 8b) | `VariableDtSpikingSSM` (binary vs. 8-bit out) | Grp 4 | Explicit ZOH $\exp(\lambda \Delta t_k)$ | `42,43,44` | `18` |

### 22.2 Stream 2 — Learning-Rule Matrix (WP4, Frozen Tokenizers on SHD + Split-SHD)

| Exp ID | Learning Rule | Frozen Tokenizer | Backbone | Variants / Windows | Seeds | Est. Runs |
|---|---|---|---|---|---|---|
| **L1 (Ref)** | `SG-BPTT / Parallel Scan` | `SigmaDelta (K=16, 100)`, `ALIF (K=64)` | `VariableDtSpikingSSM` (+ compact SRNN) | Full sequence | `42,43,44` | `9` |
| **L2** | `Truncated BPTT` | `SigmaDelta (K=64, 100)`, `ALIF (K=64)` | `VariableDtSpikingSSM` (seq reset) | $W \in \{8, 16, 32, 64\}$ | `42,43,44` | `24`–`36` |
| **L3** | `e-prop` (Eligibility Traces) | `SigmaDelta (K=16, 100)`, `ALIF (K=64)` | `VariableDtSpikingSSM` / Recurrent ALIF | Symmetric vs. Random Feedback | `42,43,44` | `18` |
| **L4** | `Predictive Coding / Free Energy` | `SigmaDelta (K=64, 100)`, `ALIF (K=64)` | Temporal Spiking PCN + Hybrid PC+Readout | $K_{\text{settle}} \in \{5, 10, 20\}$ | `42,43,44` | `18`–`27` |
| **L5** | Continual (`Split-SHD`, 4 tasks × 5 cls) | `SigmaDelta (K=64)` | Best `SG-BPTT` vs. `e-prop` vs. `PCN` | Class-incremental streaming | `42,43,44` | `9` |
| **L6 (Sec.)** | End-to-End Fine-Tuning | `ALIF (K=64)` | `VariableDtSpikingSSM` | Joint `SG-BPTT` vs. `e-prop` | `42,43,44` | `6` |

### 22.3 Multi-Dataset & Hardware Matrix (WP5–WP7)

| Exp ID | Dataset / Platform | Scope | Target Conditions | Seeds |
|---|---|---|---|---|
| **M1** | **SSC** (`35` classes, `105,829` samples) | `FixedFrame`, `SigmaDelta (K=32, 100)`, `ALIF (K=64)` × (`SpikingSSMBaseline` vs. `VariableDtSpikingSSM` vs. `TimeConditionedS5`) | Institutional GPU recommended | `42,43,44` |
| **M2** | **DVS128 Gesture** (`11` classes, `32×32×2`) | `ToFrame(60)`, `SigmaDelta (2048ch & 4×4 patch)`, `ALIF` × (`SpikingSSMBaseline` vs. `VariableDtSpikingSSM`) | Cross-modal event vision | `42,43,44` |
| **M3 (Opt.)** | **Char-LM / WikiText Probe** (`seq_len=256`) | Conditional on G2 & G4; `VariableDtSpikingSSM` vs. `SpikingSSMBaseline` vs. `S5Baseline` | Perplexity, BPC, SynOps/tok | `42,43,44` |
| **H1 (Early)** | **Early Probe (Months 4–5)** | `SigmaDelta (K=32/64)` + compact `d=64, P=32` 1-layer recurrent model on SHD | `Brian2` (`py-spinnaker2`), `lava-nc` CPU sim | `42` |
| **H2 (Full)** | **Loihi 2 & SpiNNaker2 (Months 10–14)** | Winning `SigmaDelta` (`bin` & `8-bit`) + `ALIF` + quantized `VariableDtSpikingSSM` on SHD + DVS128/SSC | Tiers 2–3 mandatory; Tiers 4–5 pending physical access | `42,43,44` (sim); `42`+ (silicon) |

---

## 23. Ablation Studies

Each ablation modifies **one axis at a time** relative to the Phase 1/2 locked anchor (`SigmaDelta K=100` / `K=64` and `ALIF K=64`, `d_model=128`, `state_dim=64`, `num_layers=2`):

| Ablation Axis | Parameter Values (Bold = Phase 1/2 Control) | Computational Feasibility & Justification |
|---|---|---|
| **1. Token Rate** | `SigmaDelta` $K \in \{16, 32, 64, \mathbf{100}, 128\}$; `ALIF` $K \in \{\mathbf{64}, 100\}$ | Tests whether variable-$\Delta t$ rescues sparse low-rate regimes (`K=16, 32`, `mean_iti = 14.4–25.6 ms`) |
| **2. State Dimension** | `state_dim` $P \in \{32, \mathbf{64}, 128\}$; `d_model` $H \in \{64, \mathbf{128}, 256\}$ *(Proposed)* | Fits easily inside RTX 3050 Ti `4 GiB` VRAM (`~220–450 MiB` on SHD) and sweeps SpiNNaker2 `19 MB` SRAM boundary |
| **3. Recurrence Depth** | `num_layers` $L \in \{1, \mathbf{2}, 4\}$ *(Proposed)* | Tests depth-vs-VRAM/SRAM and whether single-layer ($L=1$) maps cleanly to early Loihi 2 / SpiNNaker2 probes |
| **4. Time Awareness & $\Delta t$ Stress** | Discrete step vs. `log_dt` feature vs. explicit $\Delta t_k$; plus `true_delta_t` vs. `shuffled_delta_t` vs. `constant_mean_delta_t`, and speed-scaling `0.5×–2.0×` | Shuffling $\Delta t_k$ while keeping tokens fixed proves causality of continuous-time dynamics; speed scaling tests rate invariance |
| **5. Discretization Method** | **ZOH** vs. Dirac Impulse vs. Bilinear vs. Fixed-Point Euler | Weighs accuracy against `Exp`/`div` cost on Loihi 2 microcode and SpiNNaker2 Exp/Log units |
| **6. Output & Payload Precision** | Binary `{0,1}` vs. `8-bit` Graded (`GradedSpikeTokenizer`) vs. `16-bit` Graded | Quantifies AC-only vs. sparse-MAC/NoC payload bandwidth trade-off |
| **7. State & Weight Precision** | `FP32` vs. `FP16` vs. `INT16` vs. `INT8` vs. `INT4` (stress test); `PTQ` vs. `QAT` | Eliminates Phase 2 FP32 exemptions on SSM complex/SDN kernels; establishes true hardware precision floor |
| **8. Recurrence Execution** | Parallel associative scan vs. sequential event-driven reset (`BPTT`) | Verifies exact train-vs-hardware equivalence (**Gate G1**) |

---

## 24. Reproducibility and Experiment Tracking

All Phase 3 code and sweeps preserve Phase 1/2 standards ([reproducibility.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/utils/reproducibility.py), [docs/reproducibility.md](file:///d:/neuromorphic-representation-learning/docs/reproducibility.md)):

1. **Random Seeds:** Primary seed set **`[42, 43, 44]`** (`seed_sweep_minimum: 3`). Any 1-seed pilot (e.g., rapid prototyping or hardware debug) must be explicitly tagged `exploratory: true` and never reported as a multi-seed result.
2. **Dataset Leakage Protection:** Official test splits (`SHD=2,264`, `SSC=20,382`, `DVS128≈264`) are strictly quarantined from threshold calibration, hyperparameter tuning, linear-probe fitting (`StandardScaler` + `LogisticRegression` fit on `train`, `C` tuned on `val`), and checkpoint selection. Speaker/subject group isolation is preserved across all datasets.
3. **Benchmark Fairness Controls:** Maintain parameter parity (`±5%` where feasible; otherwise report exact parameter delta), matched `AdamW(lr=1e-3, weight_decay=1e-4, grad_clip=1.0)`, matched `epochs=12` on SHD core runs, and matched achieved `mean_tokens` curves (`summarize_token_budget_curve()`).
4. **Local MLflow Tracking (`MLFLOW_ALLOW_FILE_STORE=true`, `file:///D:/neuromorphic-representation-learning/mlruns`):**
   - **Run ID Pattern:** `{phase}_{stream}_{dataset}_{tokenizer}-{backbone}-{learning_rule}_s{seed}_{timestamp}`.
   - **Mandatory Logged Parameters:** `phase`, `stream`, `dataset`, `dataset_split_policy`, `tokenizer`, `tokenizer_checkpoint`, `sequence_model_architecture`, `delta_t_mode`, `discretization_method`, `learning_rule`, `d_model`, `state_dim`, `num_layers`, `quantization_mode`, `seed`, `git_commit`, `git_dirty`, `hardware_metadata`, and `package_versions`.
   - **Mandatory Artifacts:** `config.resolved.yaml`, `requirements-lock.txt`, `training_summary.json`, `benchmark_report.json`, `run_status.json`, and `best_model.pt` / quantized export artifacts.

---

## 25. Work Packages and Dependencies

Phase 3 is organized into nine dependency-ordered work packages (**WP0–WP8**):

```mermaid
flowchart LR
    WP0["WP0: Repo Audit & Readiness"] --> WP1["WP1: Variable-Δt Infrastructure"]
    WP0 --> WP6["WP6: Early HW Probe (Mo 4–5)"]
    WP1 --> WP2["WP2: Variable-Δt Spiking SSM & S5"]
    WP1 --> WP4["WP4: Alternative Learning Rules"]
    WP2 --> WP3["WP3: Dynamics & Quantization Ablations"]
    WP2 --> WP4
    WP2 --> WP5["WP5: Multi-Dataset & Optional LM"]
    WP3 --> WP5
    WP2 --> WP7["WP7: Full HW Co-Design & Validation"]
    WP3 --> WP7
    WP4 --> WP7
    WP6 --> WP7
    WP3 --> WP8["WP8: Unified Phase 3 Synthesis"]
    WP4 --> WP8
    WP5 --> WP8
    WP7 --> WP8
```

### WP0 — Repository Audit and Phase 3 Protocol Readiness
1. **Scientific Objective:** Verify all Phase 2 tokenizer checkpoints, dataset manifests, and software/hardware interfaces prior to Phase 3 code development.
2. **Research Questions:** Are Phase 2 artifacts reproducible and uncorrupted, and which Phase 2 deferred cells (`ALIF K=100` `s43,44`) or dataset loaders (`SSC`, `DVS128`) are missing?
3. **Prerequisites:** Completed Phase 2 (`results/phase-2/`, `docs/phase-2/phase-2-completion-report.md`).
4. **Inputs:** Phase 2 checkpoints, `configs/phase-2/`, [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-3/benchmark_protocol.yaml).
5. **Methods:** Audit `unittest` suite (`python -m unittest discover`), `ruff`, MLflow store integrity, SHD CSR checksums, and hardware SDK checklists.
6. **Experimental Matrix:** Optional completion of deferred 3-seed `ALIF K=100` & `graded_alif_8bit` baselines on SHD (`4` runs).
7. **Metrics:** Test pass rate, checksum parity, MLflow artifact completeness.
8. **Expected Artifacts:** WP0 readiness checklist & verified Phase 2 checkpoint registry.
9. **Engineering Acceptance Criteria:** `100%` existing unit/integration tests pass; `0` modifications to Phase 0–2 preserved baselines.
10. **Scientific Decision Gate:** **Gate G0 (Month 4).**
11. **Potential Failure Modes:** Corrupted MLflow paths; missing raw archives for SSC/DVS.
12. **Dependencies:** None (root package).

### WP1 — Variable-$\Delta t$ Sequence-Modelling Infrastructure
1. **Scientific Objective:** Extend model and evaluation contracts so `token_timestamps_us` ($\Delta t_k$) flows cleanly from `TokenizationOutput` into sequence backbones without breaking Phase 1/2 backward compatibility.
2. **Research Questions:** How should $\Delta t_k$, clamping, padding-state freeze, and time normalization be standardized across parallel scans and sequential recurrence?
3. **Prerequisites:** WP0.
4. **Inputs:** `TokenizationOutput`, `TokenizedSequenceClassifier`, `S5Layer` (`parallel_linear_scan`).
5. **Methods:** Update `BaseSequenceModel` / pipeline wrapper to pass `timestamps_us` & `durations_us` optionally; implement $\Delta t_k$ extractor, clamping (`[1 us, 2e6 us]`), identity-freeze padding mask, $\log(1 + \Delta t_k^{\text{ms}})$ feature projector, and `synops.py` variable-$\Delta t$ op accounting.
6. **Experimental Matrix:** Unit-test parity suite comparing parallel prefix scan `(B, K, P)` against exact sequential step-by-step recurrence on synthetic variable-$\Delta t$ batches.
7. **Metrics:** Numerical max-abs error ($< 10^{-4}$), gradient norm stability, backward compatibility with Phase 1/2 tests.
8. **Expected Artifacts:** Timestamp-aware sequence interface, $\Delta t$ utilities, unit tests.
9. **Engineering Acceptance Criteria:** All Phase 0–2 tests plus new WP1 $\Delta t$ parity, padding-invariance, and zero-dt-clamp tests pass.
10. **Scientific Decision Gate:** **Gate G1 (Months 5–6).**
11. **Potential Failure Modes:** `float16` overflow in `exp`, non-zero state drift on padded tails, silent timestamp discard.
12. **Dependencies:** WP0.

### WP2 — Variable-$\Delta t$ Spiking SSM and S5 Baselines
1. **Scientific Objective:** Implement and benchmark `TimeConditionedS5` (Group 2 ANN), `VariableDtSpikingSSM` (Group 2 Spiking), and Group 3 $\log(\Delta t_k)$ controls against Group 1 discrete baselines on SHD.
2. **Research Questions:** Does explicit $\exp(A\Delta t_k)$ state evolution outperform discrete-step SSMs and $\log(\Delta t_k)$ feature controls on asynchronous SHD tokens?
3. **Prerequisites:** WP1 (Gate G1 passed).
4. **Inputs:** Frozen & end-to-end `SigmaDelta` (`K=16..128`) and `ALIF` (`K=64, 100`) on SHD (`7,340 / 816 / 2,264`).
5. **Methods:** Train Groups 1–3 under locked `d_model=128, state_dim=64, num_layers=2`, `epochs=12`, `seeds=[42, 43, 44]`.
6. **Experimental Matrix:** Matrix E2–E5 (Section 22.1).
7. **Metrics:** Test Acc, F1, `val-test` gap, `jitter` & `speed-scaling` sensitivity, SynOps (AC/MAC/Exp), latency, peak VRAM.
8. **Expected Artifacts:** Checkpoints, MLflow logs, SHD variable-$\Delta t$ comparison tables/Pareto plots.
9. **Engineering Acceptance Criteria:** Reproducible 3-seed runs logged to MLflow with valid-token SynOps and no NaNs.
10. **Scientific Decision Gate:** **Gate G2 (Months 6–7).**
11. **Potential Failure Modes:** Under-trained complex `B/C` projections in `12` epochs; parallel vs. sequential reset discrepancy.
12. **Dependencies:** WP1.

### WP3 — State Dynamics, Graded Variants, and Quantization Ablations
1. **Scientific Objective:** Disentangle architectural, discretization, graded-payload, and fixed-point quantization effects on accuracy, sparsity, and hardware feasibility.
2. **Research Questions:** Which combination of $(P, L)$, discretization (`ZOH` vs. `Dirac` vs. `Euler`), binary/graded output, and `INT8`/`INT16` QAT preserves $\ge 95\%$ FP32 accuracy while minimizing state footprint?
3. **Prerequisites:** WP2.
4. **Inputs:** Top Group 2 models from WP2 + `GradedSpikeTokenizer` (`8-bit` / `16-bit`).
5. **Methods:** Single-axis ablations (Section 23) + full-model STE QAT covering weights, activations, graded payloads, SSM states, thresholds, and `29-bit` accumulators.
6. **Experimental Matrix:** Ablation axes 1–8 + Matrix E6.
7. **Metrics:** Retention ratio vs. FP32, SRAM byte footprint, AC/MAC/Exp counts, speed-scaling slope (`0.5×–2.0×`).
8. **Expected Artifacts:** Quantization & dynamics ablation report, QAT-hardened candidate checkpoints for WP7.
9. **Engineering Acceptance Criteria:** Zero FP32-exempt recurrent state layers in hardware-targeted candidates.
10. **Scientific Decision Gate:** Feeds **Gate G5 (Month 10)**.
11. **Potential Failure Modes:** `INT8` SSM state oscillation; `Euler` instability at large $\Delta t_k$.
12. **Dependencies:** WP2.

### WP4 — Alternative Learning-Rule Benchmark
1. **Scientific Objective:** Compare SG-BPTT / parallel scan against truncated BPTT, `e-prop`, and predictive coding / free-energy learning under controlled frozen-tokenizer conditions.
2. **Research Questions:** Can local learning achieve competitive accuracy ($\le 3\%$ gap) with lower training memory ($\ge 2\times$) or superior continual learning?
3. **Prerequisites:** WP1, WP2.
4. **Inputs:** Frozen Phase 2 `SigmaDelta (K=16, 100)` and `ALIF (K=64)` representations on SHD and `Split-SHD`.
5. **Methods:** Implement TBPTT ($W \in \{8, 16, 32, 64\}$), causal `e-prop` (symmetric & random feedback), and Temporal Spiking PCN / Hybrid PC ($K_{\text{settle}} \in \{5, 10, 20\}$). Run secondary end-to-end fine-tuning on `ALIF`.
6. **Experimental Matrix:** Matrix L1–L6 (Section 22.2).
7. **Metrics:** Test Acc, convergence epochs, peak training VRAM, wall-clock time/epoch, gradient/trace norms, Split-SHD BWT.
8. **Expected Artifacts:** Learning-rule comparative benchmark report & Month-8 gate decision memo.
9. **Engineering Acceptance Criteria:** Causal trace correctness verified against finite-difference / unrolled BPTT on short sequences; memory profiling verified.
10. **Scientific Decision Gate:** **Gate G3 (Month 8)** — explicit BPTT fallback if local rules fail competitiveness threshold.
11. **Potential Failure Modes:** PCN settling latency explosion; `e-prop` trace memory exceeding $O(N^2)$ budget; divergence on deep SSMs.
12. **Dependencies:** WP1, WP2.

### WP5 — Multi-Dataset Generalization and Scaling Probe
1. **Scientific Objective:** Test cross-domain generalization to large-scale spiking speech (**SSC**) and event vision (**DVS128 Gesture**), plus a conditional language scaling probe.
2. **Research Questions:** Do `SigmaDelta` / `ALIF` + `VariableDtSpikingSSM` generalize across 35-class cochlear speech and 2D spatial-polarity gesture events?
3. **Prerequisites:** WP2, WP3 (Gate G2 passed).
4. **Inputs:** Official SSC (`75,466 / 9,981 / 20,382`) and DVS128 Gesture (`~1,076 / ~120 / 264`), plus optional Char-LM / WikiText stub.
5. **Methods:** Implement `raw_events` CSR caches for SSC and DVS128 (`32×32×2`), adapt DVS tokenizer (`2,048` channels & `4×4×2` patch variant), and run 3-seed comparisons (escalating SSC to institutional GPU if local `4 GiB` VRAM / runtime prohibits full sweeps).
6. **Experimental Matrix:** Matrix M1–M3 (Section 22.3).
7. **Metrics:** Test Acc, F1, compression ratio, SynOps, speaker/subject generalization gap; Perplexity/BPC for optional LM.
8. **Expected Artifacts:** Multi-dataset benchmark tables, SSC/DVS CSR manifests, optional LM probe note.
9. **Engineering Acceptance Criteria:** Zero subject/speaker leakage; verified checksum manifests for SSC & DVS128.
10. **Scientific Decision Gate:** **Gate G4 (Month 11).**
11. **Potential Failure Modes:** DVS spatial channel explosion (`2048` ch) inflating front-end SRAM; SSC download/storage/compute bottlenecks.
12. **Dependencies:** WP2, WP3.

### WP6 — Early Hardware Deployment Probe (Months 4–5)
1. **Scientific Objective:** Execute an early compact prototype on SpiNNaker2 (`py-spinnaker2` / `Brian2`) and Loihi 2 (`lava-nc` / `lava-loihi`) paths to uncover real hardware constraints early.
2. **Research Questions:** Which Phase 2/3 operators fail NIR export, fixed-point compilation, SRAM allocation, or real-time packet routing?
3. **Prerequisites:** WP0 (parallel with WP1).
4. **Inputs:** `SigmaDelta (K=32/64)` + compact 1-layer recurrent/SSM (`d=64, P=32`) trained on SHD.
5. **Methods:** Set up isolated WSL2/Docker containers (`spinnaker2/py-spinnaker2`, `lava-nc`); verify `NIR` export & `Brian2`/`Lava` sim; submit PI-approved INRC / SpiNNcloud access requests in parallel.
6. **Experimental Matrix:** Matrix H1 (Section 22.3).
7. **Metrics:** Sim-vs-PyTorch $\Delta \text{Acc}$, spike-count correlation, compiled core/NeuroCore count, SRAM bytes, failure taxonomy.
8. **Expected Artifacts:** Early Hardware Constraint Audit Report informing WP3 & WP7.
9. **Engineering Acceptance Criteria:** Reproducible Tier 2–3 compilation & functional parity test in isolated Linux/Docker environment.
10. **Scientific Decision Gate:** Feeds **Gate G5 (Month 10)**; early constraint feedback delivered by **Month 5**.
11. **Potential Failure Modes:** Docker/WSL2 driver mismatch; NIR missing custom SSM/ALIF primitives; delayed INRC/SpiNNcloud onboarding.
12. **Dependencies:** WP0.

### WP7 — Full Hardware Co-Design and Validation
1. **Scientific Objective:** Compile, partition, deploy, and benchmark QAT-hardened Phase 3 pipelines onto **Intel Loihi 2** and **SpiNNaker2** (or Tier 2–3 bit-exact fallback if silicon access is unavailable).
2. **Research Questions:** What are the measured (or Tier 2–3 simulated) latency, $q_{\text{RTF}}$, $E_{\text{syn}}$, SRAM occupancy, and $\Delta \text{Acc}$ on target silicon?
3. **Prerequisites:** WP2, WP3, WP4 (G3 decision), WP6.
4. **Inputs:** Winning QAT-trained models from WP3 (`SigmaDelta` binary & `8-bit` graded, `ALIF K=64`, quantized `VariableDtSpikingSSM`).
5. **Methods:** Platform-specific conversion (Sections 17–18), core/NeuroCore partitioning, packet-rate stress testing, and Senk et al. (2026) / NeuroBench System Track profiling.
6. **Experimental Matrix:** Matrix H2 (Section 22.3).
7. **Metrics:** $\Delta \text{Acc}$ vs. FP32, single-sample & streaming latency, $q_{\text{RTF}}$, SRAM/DRAM bytes, NoC packet rate, $E_{\text{syn}}$ (pJ), energy/sample (mJ).
8. **Expected Artifacts:** Platform mapping reports (`loihi2`, `spinnaker2`) with explicit Tier 1–5 measurement labels.
9. **Engineering Acceptance Criteria:** Zero conflation of simulated vs. physical energy; bit-exactness / spike-fidelity audit logged.
10. **Scientific Decision Gate:** **Gate G5 (Month 10)** & **Gate G6 (Month 14)**.
11. **Potential Failure Modes:** Microcode complexity exceeding NeuroCore instruction limits; SpiNNaker2 SRAM spill to LPDDR4; pending physical board access.
12. **Dependencies:** WP2, WP3, WP4, WP6.

### WP8 — Unified Phase 3 Benchmark and Synthesis
1. **Scientific Objective:** Consolidate multi-seed, multi-dataset, learning-rule, and hardware validation findings into evidence-based neuromorphic co-design guidelines and project conclusions.
2. **Research Questions:** Which combinations of event tokenization, variable-$\Delta t$ sequence modelling, learning rules, and fixed-point constraints define the optimal neuromorphic Pareto frontier?
3. **Prerequisites:** WP3, WP4, WP5, WP7.
4. **Inputs:** All Phase 1–3 MLflow runs, CSV/JSON summaries, and hardware logs.
5. **Methods:** Statistical significance testing (paired tests / 95% CIs across 3+ seeds), Pareto hypervolume analysis (Accuracy vs. Token Rate vs. Energy/Latency), and co-design guideline synthesis.
6. **Experimental Matrix:** Cross-phase meta-analysis (no new unverified sweeps).
7. **Metrics:** Aggregated `mean ± std`, Wilcoxon/paired t-test p-values, Pareto dominance tables, $q_{\text{RTF}}$ & $E_{\text{syn}}$ summaries.
8. **Expected Artifacts:** Phase 3 Completion Report, Hardware-Aware Co-Design Guidelines, Phase 4 / final project recommendations.
9. **Engineering Acceptance Criteria:** Complete provenance audit (`git SHA`, MLflow IDs, test suite pass).
10. **Scientific Decision Gate:** **Gate G7 (Month 16)**.
11. **Potential Failure Modes:** Unresolved missing multi-seed cells or ambiguous Tier labels.
12. **Dependencies:** WP3, WP4, WP5, WP7.

---

## 26. Milestones and Decision Gates

### 26.1 Master Schedule Alignment (Months 4–16)

| Milestone | Target Period | Work Packages | Expected Evidence |
|---|---|---|---|
| **Early Hardware Probe** | Months 4–5 | WP6 | Compact `SigmaDelta` + small recurrent model tested in `Brian2`/`Lava` sim; constraint audit |
| **Variable-$\Delta t$ Architecture Ready** | Months 5–6 | WP1 | Timestamp-aware `TokenizationOutput` pipeline, `TimeConditionedS5`, `VariableDtSpikingSSM`, G1 parity |
| **First Time-Aware Results** | Months 6–7 | WP2 | Matched 3-seed SHD comparison across Groups 1–3 (`SigmaDelta` & `ALIF`) |
| **Local-Learning Decision Gate** | ~Month 8 | WP4 | 3-seed comparison of SG-BPTT, TBPTT, `e-prop`, and PC/Free-Energy on SHD & Split-SHD |
| **First End-to-End Hardware Model** | ~Month 10 | WP3, WP7 | Functional QAT-quantized tokenizer-to-SSM compilation on `py-spinnaker2` / `Lava` |
| **Multi-Dataset Evaluation Complete** | Month 11 | WP5 | Generalization results on SHD, SSC, and DVS128 Gesture (+ optional LM probe if gated) |
| **Full Hardware Evaluation** | Months 12–14 | WP7 | Accuracy retention, latency, throughput, SRAM, $q_{\text{RTF}}$, and physical energy (where accessible) |
| **Final Synthesis** | Months 14–16 | WP8 | Evidence-based hardware-aware algorithm design guidelines & Phase 3 completion report |

### 26.2 Formal Decision Gates (G0–G7)

| Gate | Target | Entry Conditions | Required Experiments | Acceptance Criteria | Failure Conditions | Fallback Strategy | Required Documentation |
|---|---|---|---|---|---|---|---|
| **G0 — Phase 3 Readiness** | Mo 4 | Phase 2 closed | `unittest` suite, SHD CSR audit, HW checklist review | All existing tests pass; Phase 2 anchors verified; HW access paths scoped | Broken tests, corrupted caches, missing Phase 2 checkpoints | Repair audit issues / complete missing `ALIF K=100` `s43,44` before WP2 | WP0 Readiness Sign-off |
| **G1 — Variable-$\Delta t$ Validity** | Mo 6 | WP1 code complete | Parallel scan vs. sequential step parity; $\Delta t=0$ & padding tests | Max state diff $< 10^{-4}$; padding invariance $= 0$ drift; gradients finite | Scan/sequential mismatch or `exp` NaNs | Fall back to float64 scan or Euler stabilization before WP2 | WP1 Verification Report |
| **G2 — Sequence-Modelling Performance** | Mo 7 | G1 passed | Matrix E2–E5 (3 seeds on SHD) | `VariableDtSpikingSSM` outperforms or matches discrete `SpikingSSMBaseline` (`p < 0.05` or non-overlapping CI) OR demonstrates clear advantage under `0.5×–2.0×` speed scaling / `K=16–32` | No accuracy, jitter, or speed-scaling gain over discrete/feature controls | Retain best Group 1/3 spiking backbone for WP4/WP7; publish negative $\Delta t$ result | WP2 Gate Memo |
| **G3 — Learning-Rule Competitiveness** | Mo 8 | WP1, WP2 ready | Matrix L1–L5 (3 seeds on SHD & Split-SHD) | Local rule achieves $\le 3.0\%$ acc drop vs. SG-BPTT **AND** $\ge 2\times$ peak training memory reduction (or positive Split-SHD BWT) | $> 3.0\%$ acc deficit, instability, or prohibitive settling runtime | **Mandate SG-BPTT / parallel scan for Stream 3 deployment; preserve negative local-learning findings** | Month-8 Learning Gate Memo |
| **G4 — Multi-Dataset Generalization** | Mo 11 | G2 passed | Matrix M1 (SSC) & M2 (DVS128 Gesture) | Pipeline runs end-to-end with zero speaker/subject leakage and beats `ToFrame` control on at least one efficiency/accuracy axis | OOM / prohibitively slow training or severe cross-modal collapse | Escalate SSC to institutional cluster; focus HW deployment on SHD + DVS128 Gesture | WP5 Cross-Modal Report |
| **G5 — Hardware Mapping Feasibility** | Mo 10 | WP3 QAT + WP6 probe | QAT `INT8/16` eval + Tier 3 `py-spinnaker2` / `Lava` compilation | $\ge 95\%$ FP32 accuracy retention in `INT8/16`; fits $\le 19\text{ MB}$ SpiNNaker2 SRAM & $\le 128$ Loihi 2 NeuroCores | $> 5\%$ quantization loss or unmappable custom SSM op / SRAM overflow | Simplify to NIR-native `LIF`/1-layer diagonal recurrent topology or `8-bit` hybrid MAC path | WP6/WP7 Mapping Audit |
| **G6 — Physical Hardware Validation** | Mo 14 | G5 passed | Matrix H2 on physical boards (if provisioned) or Tier 2–3 fallback | $\Delta \text{Acc} \le 5\%$ silicon-vs-sim; measured $q_{\text{RTF}}$, $E_{\text{syn}}$, SRAM logged | Access unavailable, board timeout, or severe NoC packet drop | Execute Tier 2–3 bit-accurate simulation + static SRAM/NoC profiling; mark Tier 4–5 explicitly pending | Stream 3 Hardware Validation Report |
| **G7 — Research Synthesis** | Mo 16 | WP3, WP4, WP5, WP7 done | Cross-phase aggregation (WP8) | Complete 3-seed statistical & Pareto tables; strict Tier 1–5 separation; actionable design guidelines | Missing seeds, inconsistent YAML/report numbers, or unlabeled estimates | Flag any incomplete secondary runs as exploratory; finalize guidelines with explicit scope bounds | Phase 3 Completion Report |

---

## 27. Hardware-Aware Design Considerations

Synthesizing Stream 1–3 constraints ([stream-3-neuromorphic-hardware.md](file:///d:/neuromorphic-representation-learning/research/literature-review/stream-3-neuromorphic-hardware.md), [phase-2-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-completion-report.md#L321-L330)), Phase 3 explicitly evaluates how algorithmic parameters translate to hardware bottlenecks:

| Design Dimension | Intel Loihi 2 Considerations | SpiNNaker2 Considerations | Future Neuromorphic Chip Requirements to Investigate |
|---|---|---|---|
| **Neuron Dynamics** | Native CUBA LIF + programmable microcode for `ALIF` (2 states) and complex SSM oscillators | Flexible ARM Cortex-M4F C kernels for `ALIF`, `VariableDtSpikingSSM`, and reset dynamics | Native multi-timescale adaptation & complex resonator primitives without microcode overhead |
| **State Precision** | Fixed-point integer compartments (`16–24 bit`); no native FP32 | `16-bit` fixed-point states + `29-bit` MAC accumulators | Dedicated saturating fixed-point complex state registers |
| **Recurrence & Variable-$\Delta t$** | Asynchronous event-driven state updates; custom microcode needed for $\exp(\lambda \Delta t_k)$ | Dedicated **`Exp/Log` accelerators** directly support $\exp(\lambda \Delta t_k)$ and `ALIF` decays | Hardware-accelerated event-triggered $\exp(A \Delta t_k)$ decay units |
| **Tokenization & Payloads** | `SigmaDelta` integer threshold = `0` MACs; native **graded spikes (`up to 32-bit`)** avoid unary bursts | Hybrid packetized messages + `64× 8/16-bit` MAC arrays handle sparse graded tokens | Native on-sensor or front-end $\Sigma\Delta$ / innovation packetizers with timestamp deltas |
| **Synaptic Fan-In & Memory** | Strict **on-chip SRAM** (`128` NeuroCores, `~120M` synapses); oversized `700→128` or `2048→128` fan-in fragments cores | **`19 MB` on-chip SRAM** (`~124 KB/core`); spills to `2 GB` LPDDR4 DRAM inflate $E_{\text{syn}}$ | Structured/low-rank sparse connectivity ($B, C$) to prevent DRAM spills |
| **Quantization** | `INT8` weights + `8-bit` graded spikes match Phase 2 `99.88%` retention (`SD 8b`) | `INT8`/`INT16` aligns natively with `64×` MAC array | Mixed-precision (`INT8` weights/payloads, `INT16` states) compiler automation |
| **Communication / NoC** | `SigmaDelta K=16` (`~23.4 packets/s`) keeps NoC traffic sparse; bursty `K=128` risks congestion | GALS NoC multicast routing scales with active spike-packet fan-out | Low-overhead timestamped packet headers for $\Delta t_k$ without inflating packet width |
| **Local Learning** | On-chip three-factor plasticity engine aligns with `e-prop` if trace SRAM is bounded | ARM local memory limits per-synapse $O(N^2)$ `e-prop` traces | Factorized/diagonal eligibility traces ($O(N)$ vs. $O(N^2)$) for SSM plasticity |

---

## 28. Risk Assessment and Mitigation

| Risk | Likelihood | Impact | Mitigation & Contingency |
|---|---|---|---|
| **R1: Physical Loihi 2 / SpiNNaker2 access delayed past Month 12** | High | High (Tier 4–5 blocked) | Submit PI-approved INRC & SpiNNcloud requests during WP6 (Month 4); execute Tier 2–3 (`Brian2`, `lava-nc`, SRAM/NoC estimators) as rigorous fallback; label Tier 4–5 pending. |
| **R2: Local `4 GiB` RTX 3050 Ti VRAM / runtime bottleneck on SSC & DVS128** | High | Medium–High | Use gradient checkpointing (`ALIFTokenizer`), compact batch sizes (`16–32`), CSR caches on `D:\`, and escalate full SSC sweeps to institutional GPU cluster (flagging any local pilot subset explicitly). |
| **R3: Variable-$\Delta t$ ZOH offers minimal gain over discrete `SpikingSSM` on SHD** | Medium | Medium | Test speed-scaled (`0.5×–2.0×`) and ultra-low-budget (`K=16, 32`) regimes where uniform-step LTI assumptions fail; preserve negative findings under Gate G2. |
| **R4: Local learning (`e-prop`, PCN) fails to converge or trails BPTT by $>3\%$** | High (for PCN) | Medium | Ordered risk ladder (TBPTT → e-prop → PCN); enforce Month-8 Gate G3 with SG-BPTT hardware deployment fallback; preserve continual-learning (`Split-SHD`) insights. |
| **R5: `VariableDtSpikingSSM` cannot compile cleanly via `NIR` onto hardware** | Medium | High | Expose constraint early in Months 4–5 probe (WP6); implement native `py-spinnaker2` C/ARM or `lava-nc` custom process models instead of relying solely on `NIR` auto-lowering. |
| **R6: `INT8` SSM state quantization causes instability over long sequences** | Medium | Medium | Enforce mixed precision (`INT8` weights/graded payloads + `INT16` recurrent states/decays) and STE QAT per Phase 2 findings (`>97%` retention). |

---

## 29. Expected Research Contributions

1. **Disentangled Assessment of Variable-$\Delta t$ Spiking SSMs:** Controlled empirical evidence isolating explicit continuous-time transitions ($\exp(A\Delta t_k)$) from $\log(\Delta t_k)$ input features and discrete LTI steps across asynchronous event tokens.
2. **Sequence-Scale Benchmark of Local Learning on Compact Event Tokens:** Rigorous comparison of SG-BPTT, TBPTT, `e-prop`, and predictive coding / free-energy learning on both stationary and continual (`Split-SHD`) neuromorphic token streams.
3. **Cross-Modal Event Tokenization & Sequence Transfer:** Standardized `raw_events` evaluation spanning cochlear audio (`SHD`, `SSC`) and 2D event vision (`DVS128 Gesture`).
4. **Hardware-Validated (or Tier 2–3 Bounded) Co-Design Guidelines:** Actionable quantitative rules mapping token rates, graded-spike bit-widths (`8-bit` vs `binary`), state dimensions, and fixed-point precision onto Loihi 2 and SpiNNaker2 SRAM, MAC/Exp, and NoC budgets.

---

## 30. Phase 3 Completion Criteria

Phase 3 is complete when:
1. All primary Stream 2 experiments (WP1–WP4) are executed across $\ge 3$ seeds (`[42, 43, 44]`), logged to MLflow, and verified with `unittest` + `ruff`.
2. Gates **G0–G5** and **G7** have documented pass/fail/fallback records (and **G6** is completed on silicon if accessible, or completed via Tier 2–3 fallback with physical metrics explicitly pending).
3. Cross-modal evaluation covers SHD, SSC, and DVS128 Gesture without test leakage.
4. All Phase 0–2 artifacts remain untouched and backward-compatible.
5. `docs/phase-3/phase-3-completion-report.md` (at completion) and hardware-aware design guidelines are audited against raw MLflow/CSV outputs.

---

## 31. Phase 3 Deliverables

| Deliverable | Target Path / Location | Category |
|---|---|---|
| Phase 3 Benchmark Protocol *(This Document)* | [docs/phase-3/benchmark-protocol.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/benchmark-protocol.md) | Protocol (Created) |
| Machine-Readable Protocol Config | [configs/phase-3/benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-3/benchmark_protocol.yaml) | Config (Created) |
| Variable-$\Delta t$ Sequence Models & Pipeline | `src/neuromorphic_learning/models/spiking_ssm/` & `models/ann/` | Future WP1–WP2 Code |
| Learning-Rule Trainers (`TBPTT`, `e-prop`, `PCN`) | `src/neuromorphic_learning/training/` | Future WP4 Code |
| SSC & DVS128 `raw_events` Loaders & Configs | `src/neuromorphic_learning/data/datasets/` & `configs/phase-3/` | Future WP5 Code |
| Early & Full Hardware Mapping Scripts | `scripts/hardware/` & isolated WSL2/Docker recipes | Future WP6–WP7 |
| Phase 3 Results, Pareto Figures & Completion Report | `results/phase-3/` & `docs/phase-3/phase-3-completion-report.md` | Future WP8 |

---

## 32. Open Scientific and Technical Decisions

The following decisions are intentionally left explicit for resolution during WP0/WP1/WP6 execution rather than hardcoded prematurely:

1. **Initial Timestamp Interval $\Delta t_0$:** Whether $\Delta t_{b,0}$ should equal raw onset $t_{b,0}$ (preserving pre-speech silence duration) or a fixed $\Delta t_{\text{ref}}$ (preventing initial decay bias if recordings have variable leading silence) — to be ablated in WP1.
2. **Parallel Post-Scan Spiking vs. Sequential Reset in `VariableDtSpikingSSM`:** Quantify whether the `K <= 100` token compression from Phase 2 makes exact sequential reset fast enough to replace `SDNNeuron` altogether without $O(T)$ bottlenecks.
3. **`ALIF` Low-Budget Recovery (`K=16, 32`):** Determine whether decoupling `ALIFTokenizer`'s `dt_us` (`3000 -> 1000 us`) or warm-up budget scheduling recovers `ALIF` accuracy at `K <= 32` (deferred from Phase 2), or whether `SigmaDelta` remains the sole low-budget front-end.
4. **DVS128 Gesture Spatial Interface:** Choose between flattened `2,048`-channel tokenization vs. `4×4×2` spatial-patch tokenization based on WP5 validation accuracy and SRAM footprint.
5. **Institutional GPU & Physical Silicon Scheduling:** Confirm University of Manchester / SpiNNcloud and Intel INRC access timelines with Dr Oliver Rhodes and Dr Luca Peres during Month 4 (WP6), and confirm institutional GPU allocation for full `SSC` (`105,829` samples) sweeps.

---

## 33. References

All internal bibliography entries follow [master-bibliography.bib](file:///d:/neuromorphic-representation-learning/research/literature-review/master-bibliography.bib), supplemented by verified dataset and hardware specifications:

1. **Senk, J., Kurth, A. C., Diesmann, M., Furber, S., Peres, L., Rhodes, O., et al. (2026).** *Constructive community race: full-density spiking neural network model drives neuromorphic computing.* Neuromorphic Computing and Engineering, 6(1), 012001. DOI: `10.1088/2634-4386/ae379a` (arXiv:2505.21185). *(Peer-reviewed journal; Anchor Paper #1 supporting Stream 3 $q_{\text{RTF}}$, $E_{\text{syn}}$, and full-density hardware methodology.)*
2. **Yik, J., Van den Berghe, K., den Blanken, D., et al. (2025).** *The NeuroBench framework for benchmarking neuromorphic computing algorithms and systems.* Nature Communications, 16, 1545. DOI: `10.1038/s41467-025-56739-4`. *(Peer-reviewed journal; Anchor Paper #2 supporting dual-track Algorithm/System metrics.)*
3. **Pedersen, J. E., Abreu, S., Jobst, M., et al. (2024).** *Neuromorphic intermediate representation: A unified instruction set for interoperable brain-inspired computing.* Nature Communications, 15, 8122. DOI: `10.1038/s41467-024-52259-9`. *(Peer-reviewed journal; supports WP6/WP7 NIR cross-platform deployment.)*
4. **Orchard, G., Frady, E. P., Rubin, D. B. D., Sanborn, S., Shrestha, S. B., Sommer, F. T., & Davies, M. (2022).** *Efficient Neuromorphic Signal Processing with Resonator Neurons.* Journal of Signal Processing Systems (expanded from IEEE SiPS 2021). DOI: `10.1007/s11265-022-01772-5`. *(Peer-reviewed journal; supports Section 17 Loihi 2 microcode, graded spikes, and SRAM constraints.)*
5. **Davies, M., Wild, A., Orchard, G., et al. (2021).** *Advancing Neuromorphic Computing With Loihi: A Survey of Results and Outlook.* Proceedings of the IEEE, 109(5), 911–934. DOI: `10.1109/JPROC.2021.3067593`. *(Peer-reviewed journal; supports sparse recurrent hardware guidelines in Section 27.)*
6. **Gonzalez, H. A., Huang, J., Kelber, F., et al. (2024).** *SpiNNaker2: A Large-Scale Neuromorphic System for Event-Based and Asynchronous Machine Learning.* arXiv:2401.04491. URL: `https://arxiv.org/abs/2401.04491`. *(Preprint/Technical architecture report; supports Section 18 SpiNNaker2 Cortex-M4F, 19 MB SRAM, MAC array, and Exp/Log accelerators.)*
7. **Smith, J. T. H., Warrington, A., & Linderman, S. W. (2023).** *Simplified State Space Layers for Sequence Modeling (S5).* ICLR 2023. DOI: `10.48550/arXiv.2208.04933`. *(Peer-reviewed conference; supports Sections 10–12 diagonal MIMO parallel prefix scan and `S5Baseline`.)*
8. **Gu, A., Goel, K., & Ré, C. (2022).** *Efficiently Modeling Long Sequences with Structured State Spaces (S4).* ICLR 2022. DOI: `10.48550/arXiv.2111.00396`. *(Peer-reviewed conference; supports continuous-time SSM discretization.)*
9. **Gu, A., & Dao, T. (2024).** *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* ICLR 2024. DOI: `10.48550/arXiv.2312.00752`. *(Peer-reviewed conference; contextualizes selective vs. LTI SSM hardware trade-offs.)*
10. **Schöne, M., Sushma, N. M., Zhuge, J., Mayr, C., Subramoney, A., & Kappel, D. (2024).** *Scalable event-by-event processing of neuromorphic sensory signals with deep state-space models.* IEEE/ACM ICONS 2024. DOI: `10.1145/3667616.3667635` (arXiv:2404.18508). *(Peer-reviewed conference; supports Sections 11–12 variable-$\Delta t$ event SSMs on SHD, SSC, and DVS128.)*
11. **Zubić, N., Gehrig, M., & Scaramuzza, D. (2024).** *State Space Models for Event Cameras.* CVPR 2024. DOI: `10.1109/CVPR52733.2024.00556`. *(Peer-reviewed conference; supports frequency-invariant event-vision SSM design.)*
12. **Stan, M.-I., & Rhodes, O. (2024).** *Learning long sequences in spiking neural networks.* Scientific Reports, 14, 21957. URL: `https://www.nature.com/articles/s41598-024-72560-z` (arXiv:2401.00955). *(Peer-reviewed journal; supports Binary-S4D / parallel Spiking SSMs in Hypothesis H3.)*
13. **Shen, S., Wang, C., Huang, R., et al. (2025).** *SpikingSSMs: Learning Long Sequences with Sparse and Parallel Spiking State Space Models.* AAAI 2025. DOI: `10.48550/arXiv.2408.14909`. *(Peer-reviewed conference; basis for `SpikingSSMBaseline` control.)*
14. **Zhong, Y., Zhao, R., Wang, C., et al. (2026).** *SPikE-SSM: A Sparse, Precise, and Efficient Spiking State Space Model for Long Sequences Learning.* IEEE TCDS 2026. DOI: `10.1109/TCDS.2026.3698720`. *(Peer-reviewed journal; supports parallel Spiking SSM design.)*
15. **Bal, M., & Sengupta, A. (2024).** *P-SpikeSSM: Harnessing Probabilistic Spiking State Space Models for Long-Range Dependency Tasks.* arXiv:2406.02923. DOI: `10.48550/arXiv.2406.02923`. *(Preprint; documented reproduction reference in Phase 1/3.)*
16. **Neftci, E. O., Mostafa, H., & Zenke, F. (2019).** *Surrogate Gradient Learning in Spiking Neural Networks.* IEEE Signal Processing Magazine, 36(6), 51–63. DOI: `10.1109/MSP.2019.2931595`. *(Peer-reviewed journal; supports SG-BPTT Method A in WP4.)*
17. **Zenke, F., & Vogels, T. P. (2021).** *The Remarkable Robustness of Surrogate Gradient Learning.* Neural Computation, 33(4), 899–925. DOI: `10.1162/neco_a_01367`. *(Peer-reviewed journal; supports surrogate-gradient robustness in WP4.)*
18. **Bellec, G., Scherr, F., Subramoney, A., Hajek, E., Salaj, D., Legenstein, R., & Maass, W. (2020).** *A solution to the learning dilemma for recurrent networks of spiking neurons.* Nature Communications, 11, 3625. DOI: `10.1038/s41467-020-17236-y`. *(Peer-reviewed journal; supports `e-prop` Method C in WP4.)*
19. **Whittington, J. C. R., & Bogacz, R. (2017).** *An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity.* Neural Computation, 29(5), 1229–1262. DOI: `10.1162/NECO_a_00949`. *(Peer-reviewed journal; supports predictive coding Method D in WP4.)*
20. **Friston, K. (2010).** *The free-energy principle: a unified brain theory?* Nature Reviews Neuroscience, 11(2), 127–138. DOI: `10.1038/nrn2787`. *(Peer-reviewed review; theoretical foundation for Method D.)*
21. **Ororbia, A. (2023).** *Spiking Neural Predictive Coding for Continual Learning from Data Streams.* Neurocomputing, 544, 126292. DOI: `10.1016/j.neucom.2023.126292`. *(Peer-reviewed journal; supports Split-SHD continual learning probe in WP4.)*
22. **N'dri, A. W., Gebhardt, W., Teulière, C., Zeldenrust, F., Rao, R. P. N., Triesch, J., & Ororbia, A. G. (2026).** *Predictive Coding with Spiking Neural Networks: a Survey.* Neural Networks, 196, 108371. DOI: `10.1016/j.neunet.2025.108371` (arXiv:2409.05386). *(Peer-reviewed survey; supports Gap #6 and Gate G3 risk framing.)*
23. **Millidge, B., Salvatori, T., Song, Y., Bogacz, R., & Lukasiewicz, T. (2022).** *Predictive Coding: Towards a Future of Deep Learning beyond Backpropagation?* IJCAI 2022. DOI: `10.24963/ijcai.2022/774`. *(Peer-reviewed conference; supports PC scaling limits.)*
24. **Salvatori, T., et al. (2026).** *A survey on neuro-mimetic deep learning via predictive coding.* Neural Networks, 108161. DOI: `10.1016/j.neunet.2025.108161`. *(Peer-reviewed survey; supports PC settling bottlenecks.)*
25. **Cramer, B., Stradmann, Y., Schemmel, J., & Zenke, F. (2020/2022).** *The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks.* IEEE TNNLS, 33(7), 2744–2757. DOI: `10.1109/TNNLS.2020.3044364`. *(Peer-reviewed journal; defines SHD and SSC `75,466 / 9,981 / 20,382` splits.)*
26. **Amir, A., Taba, B., Berg, D. J., et al. (2017).** *A Low Power, Fully Event-Based Gesture Recognition System.* CVPR 2017, pp. 7388–7397. DOI: `10.1109/CVPR.2017.781`. *(Peer-reviewed conference; defines DVS128 Gesture dataset.)*
27. **Zhu, R.-J., Zhao, Q., Li, G., & Eshraghian, J. K. (2023).** *SpikeGPT: Generative Pre-trained Language Model with Spiking Neural Networks.* arXiv:2302.13939. DOI: `10.48550/arXiv.2302.13939`. *(Preprint; supports Section 15 language probe framing.)*
28. **Horowitz, M. (2014).** *Computing's energy problem (and what we can do about it).* IEEE ISSCC 2014, pp. 10–14. DOI: `10.1109/ISSCC.2014.6757323`. *(Peer-reviewed conference; source of `0.9 pJ/AC` and `4.6 pJ/MAC` 45nm CMOS analytical proxy in `energy.py`.)*
29. **Yoon, Y.-C. (2017).** *LIF and Simplified SRM Neurons Encode Signals Into Spikes via a Form of Asynchronous Pulse Sigma-Delta Modulation.* IEEE TNNLS. URL: `https://arxiv.org/abs/1609.00523`. *(Peer-reviewed journal; supports `SigmaDeltaTokenizer` theoretical framing.)*
30. **Bellec, G., Salaj, D., Subramoney, A., Legenstein, R., & Maass, W. (2018).** *Long short-term memory and learning-to-learn in networks of spiking neurons.* NeurIPS 31. URL: `https://arxiv.org/abs/1803.09574`. *(Peer-reviewed conference; supports `ALIFTokenizer`.)*
