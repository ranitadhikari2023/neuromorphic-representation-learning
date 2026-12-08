# WP3 Report — Continuous-Time State Dynamics, Temporal Robustness & Quantization

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 3 — Stream 2  
**Date:** 2026-12-03  
**Primary Hypotheses:** H1, H2, H5 (**RQ-P3.1**, **RQ-P3.4**)

---

## 1. Causal Interventional $\Delta t_k$ & Temporal Robustness Ablations

All ablations are evaluated on the shared stratified `10%` test probe / robustness subset (`512` samples × 3 seeds `42, 43, 44`) recorded in [wp2_wp3_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp2_wp3_aggregated.csv) and plotted in [wp3_temporal_perturbations.png](file:///d:/neuromorphic-representation-learning/results/phase-3/figures/wp3_temporal_perturbations.png).

### 1.1 Causal $\Delta t_k$ Interventions (`SigmaDelta K=100` & `K=64`)

| Budget & Model | True $\Delta t_k$ | Shuffled $\Delta t_k$ | Constant Mean $\Delta t$ | Uniform $\Delta t_{\text{ref}}$ | Causal Drop ($\Delta_{\text{shuf}}$) |
|---|---:|---:|---:|---:|---:|
| `K=100` `S5 + logΔt` (Control) | 83.23% | 83.23% | 83.59% | 82.86% | `0.00 pp` (Ignores $\Delta t$) |
| `K=100` `SpikingSSM + logΔt` (Control) | 83.44% | 83.28% | 82.76% | 81.46% | `-0.16 pp` (Ignores $\Delta t$) |
| `K=100` `TimeConditionedS5` (ZOH) | **85.73%** | 39.38% | 37.81% | 26.56% | **`-46.35 pp` (Causal)** |
| `K=100` `VariableDtSpikingSSM` (ZOH) | 80.05% | 38.12% | 39.64% | 35.16% | **`-41.93 pp` (Causal)** |
| `K=64` `VariableDtSpikingSSM` (**Dirac**) | **87.19%** | 56.98% | 33.75% | 25.94% | **`-30.21 pp` (Causal)** |

**Scientific Finding:** Feature-only `logΔt` controls exhibit near-zero sensitivity to shuffling or replacing $\Delta t_k$ (`≤ 0.16 pp` drop), proving that standard discrete models learn to ignore scalar time features appended to token embeddings. Conversely, continuous-time SSMs suffer a `30–46 pp` accuracy collapse when $\Delta t_k$ is shuffled or replaced by uniform steps, providing direct causal evidence that `TimeConditionedS5` and `VariableDtSpikingSSM` rely fundamentally on physical inter-token timing inside $\bar{A}_k = \exp(A \Delta t_k)$.

### 1.2 Speed Scaling (`0.5×`, `2.0×`) & Timestamp Jitter (`2 ms`, `10 ms`)

| Budget & Model | Baseline | `0.5×` Speed | `2.0×` Speed | `2 ms` Jitter | `10 ms` Jitter |
|---|---:|---:|---:|---:|---:|
| `K=64` `S5Baseline` (Uniform) | 83.28% | 83.18% | 83.12% | 81.09% | 73.54% |
| `K=64` `SpikingSSM + logΔt` | 83.80% | 83.23% | 82.50% | 81.46% | 76.72% |
| `K=64` `TimeConditionedS5` (ZOH) | **85.26%** | 38.59% | 45.83% | 82.71% | 78.07% |
| `K=64` `VariableDtSpikingSSM` (ZOH) | 81.67% | 49.79% | 41.41% | 82.50% | 78.28% |
| `K=64` `VariableDtSpikingSSM` (Dirac) | **87.19%** | 34.79% | 34.58% | **87.14%** | **83.54%** |

**Interpretation:** Continuous-time models degrade gracefully under physical clock noise (`2 ms` jitter costs `< 0.1 pp` on Dirac and `~2.5 pp` on ZOH; `10 ms` jitter preserves `78.1–83.5%`, higher than uniform `S5` `73.54%`). However, zero-shot `0.5×`/`2.0×` playback speed scaling without rate adaptation drops continuous-time accuracy to `35–50%` because continuous-time eigenvalues learn absolute physical millisecond phoneme timescales, whereas step-index discrete models are time-scale invariant (`82.5–83.2%`).

---

## 2. Discretization & Initial $\Delta t_0$ Method Ablations

### 2.1 Continuous-Time Discretization (`VariableDtSpikingSSM`, `SigmaDelta K=64`, 3 Seeds)

| Method | Equation Regime | Test Acc (%) | Val Acc (%) | Causal $\Delta_{\text{shuf}}$ |
|---|---|---:|---:|---:|
| **`dirac`** | Impulse token ($\bar{B}_k = B$) | **87.59% ± 2.29%** *(seed 42: 89.71%)* | 93.59% | -30.21 pp |
| `bilinear` | Tustin trapezoidal | 84.29% ± 3.11% | 92.16% | — |
| `euler` | Forward Euler | 83.89% ± 5.18% | 93.59% | — |
| `zoh` | Piecewise-constant hold | 83.83% ± 2.50% | 94.16% | -41.57 pp |

**Key Discovery:** Asynchronous neuromorphic event tokens represent **instantaneous Dirac delta impulses** emitted when Sigma-Delta accumulators cross threshold, not piecewise-constant waveforms held across $\Delta t_k$. Replacing ZOH with **Dirac impulse discretization** delivers **`+3.76 pp`** mean SHD accuracy gain (`87.59%` vs `83.83%`, reaching `89.71%` on seed 42) at identical parameter count (`225,556`) and lower std than `bilinear` or `euler`. See [wp3_discretization_ablation.png](file:///d:/neuromorphic-representation-learning/results/phase-3/figures/wp3_discretization_ablation.png).

### 2.2 Initial Interval Mode ($\Delta t_0$: `onset` vs `reference`)

| Condition | Test Acc (%) | Val Acc (%) | Seed Std |
|---|---:|---:|---:|
| `K=16` `onset` ($\Delta t_0 = t_0 / \Delta t_{\text{ref}}$) | **83.30%** | 90.32% | **± 1.33%** |
| `K=16` `reference` ($\Delta t_0 = 1.0$) | 82.89% | 90.65% | ± 3.86% |
| `K=64` `onset` | **84.64%** | 94.04% | ± 1.09% |
| `K=64` `reference` | 84.57% | 93.38% | ± 0.64% |

---

## 3. Single-Axis Capacity Scaling (`SigmaDelta K=64`, Reference: `H=128, P=64, L=2`)

| Axis Variant | Params | SHD Test Acc (%) | Est. Energy (uJ) | SRAM (KiB) | Mode C Agree |
|---|---:|---:|---:|---:|---:|
| `P32` | 192,596 | 82.70% ± 1.07% | 12.33 | 188.83 | 84.38% |
| Ref (`P64, H128, L2`) | 225,556 | 82.92% ± 1.45% | 22.55 | 221.27 | 87.50% |
| `P128` | 291,476 | 84.01% ± 2.47% | 43.16 | 286.14 | 83.33% |
| `H64` | 96,596 | 84.11% ± 2.15% | 11.18 | **95.08** | 85.94% |
| `H256` | 581,780 | **86.59% ± 2.29%** | 46.53 | 569.64 | 86.98% |
| `L1` | 158,932 | 83.20% ± 1.53% | 11.78 | 155.71 | 89.06% |
| `L4` | 358,804 | 85.54% ± 4.08% *(s44: 89.89%)* | 44.07 | 352.39 | 83.33% |

---

## 4. Quantization & Hardware Precision Co-Design (Zero FP32 Exemptions)

Under strict whole-model post-training quantization (PTQ) quantizing complex SSM states $x_k$, decays $\bar{A}_k$, thresholds $\theta$, and weights without FP32 state bypasses:

| Model / Regime (`SigmaDelta`) | FP32 Probe | `INT16` Uniform Ret. | `INT8w / INT16s` Mixed Ret. | `INT8` Uniform Ret. | `INT4` Ret. |
|---|---:|---:|---:|---:|---:|
| `K=64` `SpikingSSM + logΔt` (FFT) | 83.80% | 99.81% | 100.00% | **100.43%** | 56.05% |
| `K=64` `TimeConditionedS5` | 85.26% | 100.30% | 100.18% | 8.97% | 8.12% |
| `K=64` `VariableDtSpikingSSM` (ZOH) | 81.67% | 99.87% | **100.12%** | 16.87% | 9.48% |
| `K=64` `VariableDtSpikingSSM` (Dirac) | **87.19%** | 100.71% | **100.29%** | 17.36% | 11.68% |
| `K=64` `Graded SD 8b` (`graded_8bit`) | **86.51%** | 99.88% | **99.58%** | 17.12% | 6.81% |
| **`K=64` STE QAT (`INT8w / INT16s`)** | **84.23%** *(full test)* | 100.19% | **100.31%** | 14.06% | 13.69% |
| **`K=100` STE QAT (`INT8w / INT16s`)** | **82.76%** *(full test)* | 100.19% | **99.99%** | 12.00% | 8.50% |

**Hardware Precision Conclusion (H5):** Continuous-time complex SSMs require **`≥ 16`-bit precision on recurrent state accumulators and exponential decays $\bar{A}_k$** (matching Intel Loihi 2 `24-bit` mantissa compartments and SpiNNaker2 `INT16/FP16` state registers), while projections tolerate `INT8` weights (`> 99.5%` retention across every configuration, and STE QAT improves `K=64` full test accuracy from `82.92%` FP32 to **`84.23% ± 0.54%`** and `K=100` from `81.11%` to **`82.76% ± 1.54%`**). Uniform `INT8` fails on continuous complex poles (`9–17%` retention) due to exponential decay quantization collapse, whereas uniform FFT `SpikingSSM` retains `>100%` at `INT8`.

---

## 5. Phase 4.1 WP3.2 Addendum — Speed Invariance (2026-12-08)

*Historical Phase 3 tables above remain frozen. Phase 4.1 `WP3.2` ([wp3_2_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-2-speed-invariance/reports/wp3_2_completion_report.md)) resolved the zero-shot speed-scaling caveat on `VariableDtSpikingSSM (Dirac)` (`SigmaDelta K=64`, `N=2,264` full SHD test, `3` seeds): `S1-T0` (`77.66%–82.54%`), `S2-T1` (`80.74%–80.77%`, exact speed invariance), and `S3-T0` (`80.15%–81.96%`) eliminate the `33.6%–37.4%` collapse at `0.50×`/`2.00×`, with a `5.05–6.85 pp` `1.00×` trade-off relative to `S0` (`87.59%`).*
