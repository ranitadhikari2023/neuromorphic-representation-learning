# WP2.3 Matched-Architecture Gate G3 Report

**Work Package:** WP2.3 (Wave 2 — High-Value Engineering)  
**Status:** COMPLETE  
**Date:** 2026-12-08  
**Manifest:** [wp2.3_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP2.3/wp2.3_manifest.json)

---

## 1. Original Gate G3 Confound

Historical Gate G3 ([month-8-learning-decision-g3.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/month-8-learning-decision-g3.md)) compared causal `e-prop` (`EPropSpikingSequenceModel`, 1-layer ALIF RNN, `35,476` params, `66.53% ± 0.67%`) and local `TemporalSpikingPCN` (`92,180` params, `5.34%`) against `SG-BPTT` on `VariableDtSpikingSSM` (2-layer complex diagonal SSM, `225,556` params, `80.04%–87.66%`). That comparison confounded learning rules with neural architecture and activation functions.

## 2. Matched-Architecture Results (Seeds 42, 43, 44)

| Architecture | Learning Rule | Params | Seed 42 | Seed 43 | Seed 44 | Mean Accuracy | Std |
|---|---|---:|---:|---:|---:|---:|---:|
| ALIF RNN (1-layer, K=64) | e-prop (symmetric) | 35,476 | 66.83% | 65.77% | 67.01% | **66.53%** | 0.67% |
| ALIF RNN (1-layer, K=64) | SG-BPTT | 35,476 | 75.22% | 77.92% | 79.20% | **77.44%** | 2.03% |
| TemporalSpikingPCN (ReLU, SD K=16) | SG-BPTT | 92,180 | 43.68% | 39.93% | 42.36% | **41.99%** | 1.90% |
| BinarySpikingPCN (`vth=0.5`, SD K=16) | SG-BPTT | 92,180 | 12.54% | 17.18% | 9.10% | **12.94%** | 4.06% |

- **Paired Control A differences (`SG-BPTT − e-prop`):** `+8.39 pp` (seed 42), `+12.15 pp` (seed 43), `+12.19 pp` (seed 44).
- **Absolute Mean Gap (`delta_pp`):** **`10.91 pp`** (`> 2.0 pp` pre-registered threshold).

## 3. Gate G3 Decision & H4 Interpretation

- **Pre-Registered Rule Outcome:** **Case 2 (`delta_pp > 2.0 pp`)**. Controlling for architecture narrows the ALIF K=64 gap from `13.51 pp` (unmatched `VariableDtSpikingSSM` `80.04%` vs `e-prop` `66.53%`) to `10.91 pp` (`SG-BPTT` `77.44%` vs `e-prop` `66.53%`), showing ~`2.6 pp` was architectural while **`10.91 pp` persists as a genuine learning-rule gap**.
- **Control B Findings:** Training `TemporalSpikingPCN` with SG-BPTT lifts accuracy from `5.34%` (local Hebbian D1) to `41.99% ± 1.90%`, confirming that local Hebbian settling was the primary failure mode; replacing ReLU with binary spikes (`BinarySpikingPCN`, `vth=0.5`) drops SG-BPTT accuracy to `12.94% ± 4.06%`.
- **Optional Diagonal SSM e-prop Experiment:** Deferred (not required for WP2.3 acceptance; `EPropSpikingSequenceModel` already isolates the matched ALIF RNN comparison).
