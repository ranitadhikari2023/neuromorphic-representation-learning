# Phase 3 Completion Report — Variable-$\Delta t$ Spiking Sequence Modelling & Neuromorphic Representations

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 3 (Stream 2 — Sequence Modelling & Learning Rules, Co-Design for Stream 3)  
**Date:** 2026-12-03 *(Historical Phase 3 close snapshot; annotation added 2026-12-22)*  
**Total Executed Full-Dataset Phase 3 Runs:** **175** (`132` WP2/WP3 across `44` 3-seed groups + `31` WP4 supervised + `12` WP4 Split-SHD)  
**Historical Preservation:** Zero modifications to Phase 0–2 checkpoints, code baselines, `results/phase-1/`, `results/phase-2/`, or legacy configs.

> **Superseded (Phase 4.1 Wave 4):** Statements below describing `SSC` and `DVS128 Gesture` archives as absent reflect Phase 3 close (2026-12-03). Both archives (plus `N-MNIST`) are now verified locally and used in Phase 4.1 Wave 4 3-seed software and fixed-point emulation ([wave-4-final-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-final-report.md)). For current status, see [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md). Hardware Levels 4–6 remain unverified.

---

## 1. Executive Summary & Scientific Answers

Phase 3 resolved the central architectural limitation of Phase 2 (`SpikingSSMBaseline` discarding asynchronous `token_timestamps_us`) by deriving, mathematically verifying, and experimentally evaluating continuous-time variable-$\Delta t$ state-space dynamics and local learning rules on asynchronous neuromorphic tokens.

### Summary of Core Experimental Breakthroughs

1. **Continuous-Time $\bar{A}(\Delta t_k)$ Conditioning Beats Discrete Baselines & Scalar `logΔt` Controls:**
   - With identical parameter budgets (`225,300` params on SHD), `TimeConditionedS5` (ZOH) outperforms uniform `S5Baseline` and scalar feature injection (`S5 + logΔt`) at every token budget: **`84.45%`** vs `81.85%`/`82.35%` (`K=16`), **`86.84%`** vs `84.53%`/`85.38%` (`K=64`), and **`87.82% ± 0.85%`** vs `84.97%`/`84.92%` (`K=100`), surpassing the best Phase 2 anchor (`86.70%` at `K=100`).
2. **Causal Timing Proof (`-30.2` to `-46.4 pp` Intervention vs. `< 0.2 pp` Control):**
   - Shuffling inter-token intervals $\Delta t_k$ collapses `TimeConditionedS5` (`85.73% → 39.38%`) and `VariableDtSpikingSSM` (`80.05% → 38.12%`), whereas scalar `S5 + logΔt` (`83.23% → 83.23%`) and `SpikingSSM + logΔt` (`83.44% → 83.28%`) completely ignore $\Delta t_k$ features.
3. **Dirac Impulse Discretization & 8-Bit Graded Payloads Solve Spiking Information Bottlenecks:**
   - Binary ZOH spiking compresses amplitude dynamics (`82.92%` at `K=64`, falling to `80.26%` at `K=128`).
   - Switching to **Dirac impulse discretization** (matching instantaneous event-token emission rather than piecewise-constant ZOH hold) raises `VariableDtSpikingSSM` (`SigmaDelta K=64`) to **`87.59% ± 2.29%`** (seed 42: **`89.71%`**).
   - Pairing `GradedSigmaDelta 8-bit K=64` with **`graded_8bit` spike payloads** lifts `VariableDtSpikingSSM` to **`87.66% ± 0.11%`** at **`31.30 uJ`** estimated energy (vs `48.05–74.63 uJ` for `TimeConditionedS5`).
   - Scaling depth/width (`L4` seed 44: **`89.89%`**; `H256` mean: **`86.59%`**) further improves accuracy.
4. **Hardware Precision Co-Design (`INT8` Weights + `INT16` SSM States/Decays):**
   - Under strict zero-FP32-exemption PTQ, `INT8` uniform collapses continuous-time complex poles (`9–17%` retention), while **`INT8 weights + INT16 SSM states/decays`** retains **`99.58%–100.31%`** across every continuous-time architecture (`~221 KiB` SRAM). STE QAT achieves **`84.23% ± 0.54%`** (`K=64`) and **`82.76% ± 1.54%`** (`K=100`), matching or beating FP32 ZOH baselines.
5. **Local Learning Rules & Gate G3 Decision:**
   - `e-prop` (`66.53% ± 0.67%` on `ALIF K=64`, **`50.1 MiB`** VRAM; `59.81%` on `SigmaDelta K=16`) and `PCN D1/D2` (`5.34–7.67%`) cut `K=512` peak memory by `4.92×` (`e-prop`) and `8.53×` (`PCN D1`), and reduce forgetting? No — neither prevents catastrophic forgetting on `Split-SHD` (`BWT = -0.733` for `e-prop`, `-0.898` for `SG-BPTT`, `-0.046` for non-convergent `PCN D2`).
   - **Gate G3 Fallback:** Retain **`SG-BPTT`** as primary training rule and **`TBPTT (W=64)`** (`83.13% ± 2.80%` at `K=64`, indistinguishable from full `SG-BPTT` `82.92%`, with `6.99×` long-sequence memory reduction at `K=512, W=16`) for long horizons.

---

## 2. Phase 3 Research Questions & Hypothesis Verdict Matrix

| Question / Hypothesis | Empirical Verdict | Supporting Reports & Results |
|---|---|---|
| **H1 / RQ-P3.1:** Explicit $\Delta t_k$ conditioning recovers temporal precision lost by discrete steps | **SUPPORTED** | `TimeConditionedS5` (`87.82%` K=100, `84.45%` K=16) > `S5Baseline` (`84.97%`, `81.85%`); causal shuffle drop `-30` to `-46 pp` ([WP2](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp2-variable-dt-sequence-modelling-report.md), [WP3](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp3-dynamics-quantization-report.md)) |
| **H2 / RQ-P3.1:** Event-driven temporal robustness & ultra-low budgets | **SUPPORTED (with speed-scale caveat)** | At `K=16` (~16.7 tokens/sample), Mode B `VariableDtSpikingSSM` reaches `84.03%` at `5.93 uJ` and `Dirac` tolerates `2–10 ms` jitter (`87.14% / 83.54%`); zero-shot `0.5×/2.0×` speed scaling reveals continuous physical timescale lock-in (`35–50%`) |
| **H3 / RQ-P3.2:** Long-range spiking sequence modelling | **PARTIALLY VERIFIED (SHD + L=512 stability; SSC blocked by missing archive)** | Numerical stability verified up to `K=512` (`wp4_memory_scaling.json`, `test_variable_dt_scan.py`); `SSC` & `DVS128` code/synthetic tests complete, full archives queued in [execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/execution_queue.json) ([WP5](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp5-cross-modal-generalization-report.md)) |
| **H4 / RQ-P3.3:** Local learning vs. SG-BPTT (`e-prop`, `PCN`) | **REFUTED FOR FULL-SUPERVISED PARITY / SUPPORTED FOR MEMORY (Confirmed by WP2.3 Matched Controls)** | Historical unmatched: `e-prop` (`66.53%` ALIF K=64) & `PCN` (`5.3–7.7%`) vs `VariableDtSpikingSSM` (`80.0–87.7%`). **WP2.3 matched-architecture control (`35,476`-param 1-layer ALIF RNN):** `SG-BPTT` reaches **`77.44% ± 2.03%`** vs `e-prop` **`66.53% ± 0.67%`** (`delta_pp = 10.91 pp > 2.0 pp`), confirming the learning-rule parity gap persists when architecture is held constant; `TBPTT W=64` (`83.13%`) remains the recommended memory-bounded alternative ([WP4](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp4-learning-rules-report.md), [G3](file:///d:/neuromorphic-representation-learning/docs/phase-3/month-8-learning-decision-g3.md), [WP2.3](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP2.3/wp2.3_matched_architecture_report.md)) |
| **H5 / RQ-P3.4:** Hardware-friendly architecture & precision co-design | **SUPPORTED** | `221 KiB` SRAM fits single Loihi 2/SpiNNaker2 core cluster; `INT8` weights + `INT16` states retain `≥ 99.58%` across all models; `8-bit` graded spikes match ANN accuracy (`87.66%`) at `31.30 uJ` |

---

## 3. Verification, Gates & Artifact Index

### Gate Summary

| Gate | Status | Notes |
|---|---|---|
| **G0 — Readiness** | **PASSED** | [phase-3-readiness-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/phase-3-readiness-report.md) |
| **G1 — Scan & $\Delta t$ Math Equivalence** | **PASSED** | CPU & CUDA `max_abs_diff_c64 <= 2.25e-6`, `max_padding_drift_seq == 0.0` ([wp1_gate_g1_equivalence.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/wp1_gate_g1_equivalence.json)) |
| **G2 — Variable-$\Delta t$ Sequence Modelling** | **PASSED** | Multi-seed SHD improvements confirmed across `K ∈ {16, 32, 64, 100, 128}`, `ALIF K=64`, `Graded SD 8b K=64` |
| **G3 — Month-8 Local Learning** | **TRIGGERED FALLBACK** | Fallback to `SG-BPTT` + `TBPTT (W=64)` ([month-8-learning-decision-g3.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/month-8-learning-decision-g3.md)) |
| **G4 — Cross-Modal (`SSC` / `DVS128`)** | **CODE READY / ARCHIVES ABSENT** | Loaders, spatial-patch tokenizer & synthetic tests passing; raw archives queued ([execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/execution_queue.json)) |

### Deliverables & Visual Figures

- Aggregated Data: [wp2_wp3_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp2_wp3_aggregated.csv), [wp4_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp4_aggregated.csv), [wp4_split_shd_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp4_split_shd_aggregated.csv)
- Figures: [wp2_token_budget_pareto.png](file:///d:/neuromorphic-representation-learning/results/phase-3/figures/wp2_token_budget_pareto.png), [wp3_discretization_ablation.png](file:///d:/neuromorphic-representation-learning/results/phase-3/figures/wp3_discretization_ablation.png), [wp3_temporal_perturbations.png](file:///d:/neuromorphic-representation-learning/results/phase-3/figures/wp3_temporal_perturbations.png), [wp4_learning_rule_pareto.png](file:///d:/neuromorphic-representation-learning/results/phase-3/figures/wp4_learning_rule_pareto.png)
- Reports: [wp1-variable-dt-infrastructure-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp1-variable-dt-infrastructure-report.md), [wp2-variable-dt-sequence-modelling-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp2-variable-dt-sequence-modelling-report.md), [wp3-dynamics-quantization-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp3-dynamics-quantization-report.md), [wp4-learning-rules-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp4-learning-rules-report.md), [wp5-cross-modal-generalization-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp5-cross-modal-generalization-report.md)

---

## 4. Stream 3 Hardware Co-Design Recommendations (Intel Loihi 2 & SpiNNaker2)

1. **Primary Architecture for Silicon Deployment:** `VariableDtSpikingSSM` using **Dirac impulse discretization** and **8-bit graded spike payloads**, mapped onto `SigmaDelta (K=64)` tokens (`~221 KiB` total model SRAM; `~12.9k` frontend AC + `~5.8M` backbone MAC/AC ops depending on binary vs graded payload mode).
2. **State & Decay Precision Contract:** Allocate `≥ 16-bit` fixed-point mantissa (`INT16` on SpiNNaker2 / `24-bit` compartments on Loihi 2) for recurrent complex states $\mathrm{Re}(x_k), \mathrm{Im}(x_k)$ and exponential LUT tables $\exp(A \Delta t_k)$, paired with **`INT8` synaptic weights** trained via STE QAT.
3. **$\exp(\cdot)$ Co-Design Note:** Continuous-time decay requires `P × L` (`128` per step for `P=64, L=2`) exponential evaluations per token arrival; piecewise-linear or radix-2 lookup tables indexed by quantized $\log(1+\Delta t_k)$ will eliminate transcendental ALU overhead on SpiNNaker2 and Loihi 2 microcode.

---

## 5. Phase 4.1 WP3.2 Addendum — Speed Invariance & Updated H2 Caveat (2026-12-08)

*Historical Phase 3 tables above remain frozen. Phase 4.1 `WP3.2` ([wp3_2_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-2-speed-invariance/reports/wp3_2_completion_report.md)) evaluated `VariableDtSpikingSSM (Dirac)` + `SigmaDelta (K=64)` across `4 settings × 2 tokenizer policies × 5 speeds (0.50×–2.00×) × 3 seeds` (`120` conditions on full `N=2,264` SHD test):*

- **Updated H2 Caveat:** Zero-shot `S0` (`87.59% ± 2.29%` at `1.00×`) collapses to `35.09%` (`0.50×`) and `37.38%` (`2.00×`) under fixed tokenization (`T0`) and `33.63%` / `37.41%` under adapted tokenization (`T1`), proving timescale lock-in originates in continuous-time SSM eigenvalues rather than tokenizer bin width. Speed robustness is **recoverable** via `LogUniform(0.5, 2.0)` augmentation (`S1-T0`: `77.66%–82.54%`), `per_sample_median` $\Delta t$ normalization (`S2-T1`: exact `80.74%–80.77%` invariance), or their combination (`S3-T0`: `80.15%–81.96%`), at a `5.05–6.85 pp` `1.00×` accuracy cost (confirming H1 that absolute timescale carries discriminative signal on SHD).

---

## 6. Phase 4.1 WP3.3 Addendum — Real Long-Sequence Evidence (2026-12-10)

*Phase 4.1 `WP3.3` ([wp3_3_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-3-real-long-sequence/reports/wp3_3_completion_report.md)) established real-data long-sequence task accuracy and software fixed-point retention across 3 seeds:*

- **Full Sequential MNIST (`60k/10k`, `T=784`):** `VariableDtSpikingSSM (Dirac)` achieved **`95.42% ± 1.18%`** (`96.60%`, `94.25%`, `95.40%`).
- **Real SHD `K=512` (`theta=8.7734`, `max_tokens=1024`, `N=2,264` test):** `mean = 565.52` tokens/sample (`1,394 / 2,264` = `61.57%` with $L \ge 512$), **`83.58%`** FP32 full test (**`79.39%`** on $L \ge 512$), and **`99.57%` / `99.56%`** (`spinnaker2_int16` / `loihi2_24bit`) fixed-point retention (**`99.34%` / `99.27%`** on $L \ge 512$).
