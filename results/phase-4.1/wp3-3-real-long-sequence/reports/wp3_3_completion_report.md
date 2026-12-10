# WP3.3 Completion Report — Real Long-Sequence Evidence

**Work Package:** WP3.3 — Real Long-Sequence Evidence (Phase 4.1 Remediation Plan, Wave 3)  
**Status:** COMPLETE  
**Date:** 2026-12-10  
**Git Source Commit:** `275eef93a219e5075655d1bfd158331fb5470eb9`  
**Hardware:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4.29 GB` VRAM), Windows, Python `3.11.9`, PyTorch `2.6.0+cu124`

---

## 1. Executive Summary

WP3.3 is **COMPLETE**. Synthetic `K=512` numerical-drift evidence has been explicitly relabeled as **Numerical Drift Test (Synthetic)** while preserving all historical measurements, and replaced as real-data long-sequence evidence by:
1. **Full Sequential MNIST (`60,000` train pool / `10,000` official test, `T = 784`):** `VariableDtSpikingSSM (Dirac)` achieved **`95.42% ± 1.18%`** across 3 seeds (`96.60%`, `94.25%`, `95.40%`).
2. **Real SHD Long-Sequence Evaluation (`N = 2,264` official test):** Calibrating `SigmaDeltaTokenizer` on `816` validation samples (`theta = 8.7734`, `max_tokens = 1024`) produced `mean = 565.52` real tokens/sample, with **`1,394 / 2,264` (`61.57%`)** samples genuinely reaching `L >= 512`. FP32 test accuracy reached **`83.58%`** on full test and **`79.39%`** on the `L >= 512` cohort.
3. **Real-Data Fixed-Point Emulation (`FixedPointVariableDtSpikingSSM`, `log1p_lut(256)`):**
   - At `K=128` (`N=2,264`): **`99.81%`** retention (`spinnaker2_int16`) and **`99.89%`** retention (`loihi2_24bit`).
   - At `K=512` (`N=2,264`): **`99.57%`** retention (`spinnaker2_int16`) and **`99.56%`** retention (`loihi2_24bit`).
   - On the **`L >= 512` cohort (`N=1,394`)**: **`99.34%`** retention (`78.86%` vs `79.39%`, `spinnaker2_int16`) and **`99.27%`** retention (`78.81%` vs `79.39%`, `loihi2_24bit`).

---

## 2. Full Sequential MNIST (`T = 784`, `60k / 10k`)

Dataset verified: `54,001` train + `5,999` val (`60,000` pool), `10,000` official test, `(784, 1)` z-scored pixel sequences ([dataset_audit.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-3-real-long-sequence/sequential_mnist/dataset_audit.json)).

| Seed | Best Val Acc | Official Test Acc (`N=10,000`) | Test F1 Macro | Runtime (s) |
|---:|---:|---:|---:|---:|
| 42 | 96.25% | **96.60%** | 0.9657 | 3805.5 |
| 43 | 93.73% | **94.25%** | 0.9419 | 3808.2 |
| 44 | 95.52% | **95.40%** | 0.9535 | 3796.5 |
| **Mean ± Std (`ddof=1`)** | **95.17% ± 1.30%** | **95.42% ± 1.18%** | **0.9537** | — |

---

## 3. SHD Tokenization & Effective Sequence-Length Statistics (`N = 2,264` Test)

| Budget | Threshold ($\theta$) | `max_tokens` | Mean | Median | Std | Min | Max | p25 | p75 | p90 | p95 | $L \ge 128$ | $L \ge 512$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `K=128` | 51.7578 | 256 | 140.75 | 138.0 | 39.17 | 45 | 256 | 114.0 | 166.0 | 193.0 | 210.0 | 1,356 (59.89%) | 0 (0.00%) |
| `K=512` | 8.7734 | 1024 | 565.52 | 555.0 | 165.78 | 169 | 1024 | 455.0 | 675.25 | 786.0 | 850.85 | 2,264 (100.0%) | **1,394 (61.57%)** |

---

## 4. Real-Data FP32 vs. Fixed-Point Emulation (3-Seed Mean, `N = 2,264`)

| Budget | Platform | Cohort | $N$ | $A_{\text{FP}}$ | $A_{\text{FXP}}$ | Retention (%) | Agreement (%) | Total Saturations (3 seeds) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `K=128` | `spinnaker2_int16` | Full Test | 2,264 | 80.26% | 80.11% | **99.81%** | 98.32% | 1 |
| `K=128` | `loihi2_24bit` | Full Test | 2,264 | 80.26% | 80.17% | **99.89%** | 98.44% | 2 |
| `K=128` | `spinnaker2_int16` | $L \ge 128$ | 1,356 | 73.25% | 73.23% | **99.96%** | 97.74% | 1 |
| `K=128` | `loihi2_24bit` | $L \ge 128$ | 1,356 | 73.25% | 73.28% | **100.02%** | 97.89% | 2 |
| `K=512` | `spinnaker2_int16` | Full Test | 2,264 | 83.58% | 83.23% | **99.57%** | 98.37% | 4 |
| `K=512` | `loihi2_24bit` | Full Test | 2,264 | 83.58% | 83.22% | **99.56%** | 98.37% | 8 |
| `K=512` | `spinnaker2_int16` | **$L \ge 512$** | **1,394** | **79.39%** | **78.86%** | **99.34%** | 98.21% | 4 |
| `K=512` | `loihi2_24bit` | **$L \ge 512$** | **1,394** | **79.39%** | **78.81%** | **99.27%** | 98.21% | 8 |

---

## 5. Research Claim Boundaries

- WP3.3 establishes **real-data long-sequence task accuracy and software fixed-point retention** at `T=784` (sMNIST) and `L >= 512` (SHD `K=512`).
- Fixed-point emulation is **software-level validation**, not physical Loihi 2 or SpiNNaker2 silicon execution.
