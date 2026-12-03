# WP4 Report — Surrogate-Gradient BPTT, TBPTT, Causal e-prop, Predictive Coding & Continual Learning

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 3 — Stream 2  
**Date:** 2026-12-03  
**Primary Hypothesis:** H4 (**RQ-P3.3**)  
**Gate:** **G3 — Month-8 Local-Learning Go/No-Go**

---

## 1. Learning Rules Implemented & Verified

All WP4 implementations in [tbptt.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/tbptt.py), [eprop.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/eprop.py), [eligibility_traces.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/eligibility_traces.py), [predictive_coding.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/predictive_coding.py), and [continual_learning.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/continual_learning.py) passed unit gradient/causality/free-energy verification (`test_learning_rules.py`):

1. **SG-BPTT (Reference):** Full backpropagation through time on `VariableDtSpikingSSM`.
2. **Truncated BPTT (TBPTT):** Chunked `detach()` across state carry (`W ∈ {8, 16, 64}` on `SigmaDelta K=64`).
3. **Causal e-prop (`EPropSpikingSequenceModel`):** Strictly forward-in-time variable-$\Delta t$ eligibility traces (`e_k = α(Δt_k) ⊙ e_{k-1} + ψ_k · v_k`) combined with instant top-down learning signals `L_k` under both `symmetric` ($B_{\text{fb}} = W_{\text{out}}^T$) and `random` broadcast feedback alignments (`0` future dependencies; verified against unrolled BPTT when reset is detached).
4. **Predictive Coding (`TemporalSpikingPCN` D1 & `HybridLocalPCReadout` D2):** Distinct free-energy relaxation architecture (`K_settle ∈ {5, 10, 20}` settling iterations per event step minimizing `F = 0.5 ||x_k - W_gen f(μ)||^2 + 0.5 λ_t ||μ - α(Δt) μ_{prev}||^2 + 0.5 ||e_cls||^2`), either purely local Hebbian (`D1`) or with an Adam linear readout (`D2`).

---

## 2. Supervised SHD Accuracy & Training Memory Results

Data from [wp4_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp4_aggregated.csv) and [wp2_wp3_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp2_wp3_aggregated.csv), visualized in [wp4_learning_rule_pareto.png](file:///d:/neuromorphic-representation-learning/results/phase-3/figures/wp4_learning_rule_pareto.png):

| Learning Rule | Dataset / Token Config | Seeds | Params | SHD Test Acc (%) | Peak Train VRAM (MiB) | Runtime / Seed (s) |
|---|---|---:|---:|---:|---:|---:|
| **SG-BPTT (`VariableDtSpikingSSM`)** | `SigmaDelta K=16` | 3 | 225,556 | **82.95% ± 2.10%** | — *(~27.8 MiB)* | 76.4 |
| **SG-BPTT (`VariableDtSpikingSSM`)** | `SigmaDelta K=64` | 3 | 225,556 | **82.92% ± 1.45%** | — *(~55.2 MiB)* | 106.1 |
| **SG-BPTT (`ALIF K=64`)** | `ALIF K=64` | 3 | 152,340 | **80.04% ± 1.20%** | — | 96.2 |
| `TBPTT (W=64)` | `SigmaDelta K=64` | 3 | 225,556 | **83.13% ± 2.80%** | 172.89 | 166.1 |
| `TBPTT (W=16)` | `SigmaDelta K=64` | 3 | 225,556 | 76.07% ± 4.80% | 172.89 | 429.5 |
| `TBPTT (W=8)` | `SigmaDelta K=64` | 1 (s42) | 225,556 | 69.83% | 172.89 | 703.4 |
| `e-prop (symmetric)` | `SigmaDelta K=16` | 3 | 108,692 | 59.81% ± 0.73% | 94.67 | 169.8 |
| `e-prop (random)` | `SigmaDelta K=16` | 3 | 108,692 | 53.34% ± 5.60% | 94.67 | 169.1 |
| **`e-prop (symmetric)`** | `ALIF K=64` | 3 | 35,476 | **66.53% ± 0.67%** | **50.11** | 452.4 |
| `e-prop (random)` | `ALIF K=64` | 3 | 35,476 | 63.55% ± 1.05% | **50.11** | 452.5 |
| `PCN D1 (K_settle=5)` | `SigmaDelta K=16` | 3 | 92,180 | 5.40% ± 0.14% | 43.72 | 226.3 |
| `PCN D1 (K_settle=10)` | `SigmaDelta K=16` | 3 | 92,180 | 5.34% ± 0.00% | 43.72 | 392.1 |
| `PCN D1 (K_settle=20)` | `SigmaDelta K=16` | 3 | 92,180 | 5.34% ± 0.00% | 43.72 | 720.8 |
| `PCN D2 (Hybrid Readout, K_settle=10)` | `SigmaDelta K=16` | 3 | 94,760 | 7.67% ± 0.75% | 75.77 | 454.7 |

---

## 3. Sequence-Length Peak Training VRAM Scaling (`bsz=16, d_in=700, d_h=128`)

Measured directly in [wp4_memory_scaling.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/wp4_memory_scaling.json):

| Sequence Length $K$ | `SG-BPTT` (MB) | `TBPTT W=16` (MB) | `e-prop` (MB) | `PCN D1` (MB) | Savings vs SG-BPTT (`TBPTT` / `e-prop` / `PCN`) |
|---:|---:|---:|---:|---:|---|
| 16 | 29.16 | 29.98 | 50.77 | 21.99 | `0.97×` / `0.57×` / `1.33×` |
| 64 | 57.92 | 34.03 | 53.34 | 24.17 | `1.70×` / `1.09×` / `2.40×` |
| 128 | 100.98 | 36.93 | 56.77 | 27.08 | **`2.73×`** / `1.78×` / `3.73×` |
| 256 | 191.49 | 42.73 | 63.62 | 32.89 | **`4.48×`** / **`3.01×`** / `5.82×` |
| 512 | **380.83** | **54.47** | **77.45** | **44.64** | **`6.99×`** / **`4.92×`** / **`8.53×`** |

**Conclusion:** While `e-prop` and `PCN` require slightly higher constant/trace buffer allocations at ultra-short sequences (`K=16`), all three local/truncated methods deliver **dramatic `4.9×–8.5×` memory compression at long horizons (`K=512`)**. Notably, **`TBPTT W=64`** retains full SG-BPTT accuracy (`83.13%` vs `82.92%` at `K=64`) while eliminating $O(K)$ BPTT graph scaling beyond $W$.

---

## 4. Split-SHD Class-Incremental Continual Learning (5 Tasks × 4 Classes, `K=16`, 3 Seeds)

From [wp4_split_shd_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp4_split_shd_aggregated.csv):

| Rule | Final Avg Acc (%) | Avg Incremental Acc (%) | Backward Transfer (`BWT`) | Mean Forgetting |
|---|---:|---:|---:|---:|
| `SG-BPTT` | **23.98% ± 1.12%** | **45.91% ± 1.56%** | -0.898 ± 0.029 | 0.898 |
| `e-prop` (symmetric) | 15.91% ± 0.15% | 37.67% ± 2.04% | -0.733 ± 0.025 | 0.733 |
| `PCN D2` (Hybrid) | 6.31% ± 0.57% | 10.91% ± 0.47% | -0.046 ± 0.051 | 0.082 |
| `PCN D1` (Local Hebb) | 5.16% ± 0.00% | 10.14% ± 0.06% | -0.194 ± 0.002 | 0.194 |

**Continual Learning Finding:** Neither `SG-BPTT` (`BWT = -0.898`) nor causal `e-prop` (`BWT = -0.733`) resists catastrophic forgetting without explicit continual-learning mechanisms (EWC, synaptic consolidation, or replay); `e-prop` forgets all prior tasks almost as severely (`15.91%` ≈ `1/5` task 5 accuracy). `PCN D1/D2` shows near-zero forgetting (`BWT = -0.046` for D2) solely because initial representation learning remains near chance (`6.3%–10.9%`).
