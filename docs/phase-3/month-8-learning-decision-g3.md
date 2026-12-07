# Month-8 Learning Decision & Gate G3 Sign-Off

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 3 — Stream 2  
**Date:** 2026-12-03  
**Gate:** **G3 — Local-Learning Go/No-Go Decision**

---

## 1. Gate G3 Decision Criteria Evaluation

Per [benchmark-protocol.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/benchmark-protocol.md), Gate G3 evaluates whether biologically plausible local learning (`e-prop`, `PCN D1/D2`) meets operational accuracy parity while improving training memory or continual learning:

| Gate G3 Criterion | Threshold / Rule | Measured Result | Verdict |
|---|---|---|---|
| **SHD Accuracy Gap vs SG-BPTT** | Gap `≤ 5 pp` on `SigmaDelta K=16` (`82.95%`) or `ALIF K=64` (`80.04%`) | `e-prop sym`: `59.81%` (`-23.14 pp` on SD K=16), `66.53%` (`-13.51 pp` on ALIF K=64); `PCN D1/D2`: `5.40–7.67%` (`> 75 pp` gap) | **TRIGGERED FALLBACK** |
| **Training Memory Advantage (`K=512`)** | Strictly `< SG-BPTT` peak VRAM at long $K$ | `SG-BPTT 380.8 MB` vs **`TBPTT W=16 54.5 MB` (`6.99×`)**, **`e-prop 77.5 MB` (`4.92×`)**, `PCN 44.6 MB` (`8.53×`) | **PASS (Memory)** |
| **Split-SHD Continual Learning (`BWT`)** | Improved retention vs SG-BPTT (`-0.898`) at usable task accuracy | `e-prop`: `-0.733` (`15.91%` final avg); `PCN D2`: `-0.046` (`6.31%` final avg — non-convergent) | **NOT MET** |

---

## 2. Formal Engineering Decision

**Gate G3 Outcome: LOCAL-LEARNING ACCURACY PARITY NOT MET → FALL BACK TO `SG-BPTT` (PRIMARY) + `TBPTT (W=64)` FOR LONG-HORIZON MEMORY EFFICIENCY.**

1. **Pure Predictive Coding (`D1` & `D2`) Stopped:** Both `TemporalSpikingPCN` (`5.34–5.40%`) and `HybridLocalPCReadout` (`7.67%`) fail to learn discriminative spatio-temporal SHD representations on 700-channel asynchronous spike tokens within `12` epochs (`> 75 pp` behind `SG-BPTT`). Per the Phase 3 early-stop criterion (`> 15 pp` deficit), no further large-budget PCN runs are warranted.
2. **Causal `e-prop` Retained as Hardware/On-Chip Online-Adaptation Option:** `e-prop` scales cleanly to `ALIF K=64` at **`66.53% ± 0.67%`** (`50.1 MiB` peak VRAM, `~83%` of `VariableDtSpikingSSM` binary `80.04%` on ALIF) and provides **`4.92×` memory savings** at `K=512`, making it viable for low-memory on-chip continual fine-tuning, but it leaves a `13.5–23.1 pp` accuracy gap compared to `SG-BPTT` (`80.04–87.66%`).
3. **`TBPTT (W=64)` Recommended Memory-Bounded Alternative:** At `SigmaDelta K=64`, **`TBPTT (W=64)` achieves `83.13% ± 2.80%`** — statistically indistinguishable from full `SG-BPTT` (`82.92% ± 1.45%`) while bounding BPTT graph depth and achieving **`6.99×` memory reduction** at `K=512` (`W=16` profile).

Supporting artifact: [wp4-learning-rules-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp4-learning-rules-report.md).

---

## 3. Matched-Architecture Control Addendum (Phase 4.1 — WP2.3)

The original Phase 3 Gate G3 comparison above compared `e-prop` (`EPropSpikingSequenceModel`, 1-layer ALIF RNN, `35,476` params) and `TemporalSpikingPCN` (`92,180` params) against `SG-BPTT` on `VariableDtSpikingSSM` (2-layer complex diagonal SSM, `225,556` params). To isolate learning rules from architecture and activation confounds, **WP2.3** evaluated matched-architecture controls over seeds `42, 43, 44` ([wp2.3_matched_architecture_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP2.3/wp2.3_matched_architecture_report.md)):

| Architecture | Learning Rule | Params | Mean Accuracy ± Std | Notes |
|---|---|---:|---:|---|
| ALIF RNN (1-layer, K=64) | e-prop (symmetric) | 35,476 | `66.53% ± 0.67%` | Historical Phase 3 reference |
| ALIF RNN (1-layer, K=64) | SG-BPTT (Control A) | 35,476 | **`77.44% ± 2.03%`** | Matched topology, `+10.91 pp` (`delta_pp > 2.0 pp`) |
| TemporalSpikingPCN (ReLU, SD K=16) | SG-BPTT (Control B1) | 92,180 | `41.99% ± 1.90%` | vs `5.34%` local Hebbian D1 |
| BinarySpikingPCN (`vth=0.5`, SD K=16) | SG-BPTT (Control B2) | 92,180 | `12.94% ± 4.06%` | Isolates ReLU vs binary spike settling |

**Revised Gate G3 Conclusion (WP2.3):** Under the pre-registered `2.0 pp` decision rule (**Case 2: `delta_pp = 10.91 pp > 2.0 pp`**), the SG-BPTT advantage persists on the exact matched 1-layer ALIF RNN (`~2.6 pp` of the original `13.51 pp` gap was architectural; `10.91 pp` is attributable to the learning rule). The original Gate G3 fallback to `SG-BPTT` + `TBPTT (W=64)` remains supported.
