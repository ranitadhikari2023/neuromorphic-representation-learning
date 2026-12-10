# WP3.4 Completion Report — LayerNorm and GLU Alternatives

**Work Package:** WP3.4 — LayerNorm and GLU Alternatives (Phase 4.1 Remediation Plan, Wave 3)  
**Status:** COMPLETE  
**Date:** 2026-12-10  
**Git Source Commit:** `2b3b632`  
**Hardware:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4.29 GB` VRAM), Windows, Python `3.11.9`, PyTorch `2.6.0+cu124`

---

## 1. Executive Summary

WP3.4 is **COMPLETE**. All `5 × 3 = 15` QAT training and evaluation runs (`B0`, `A1`, `A2`, `A3`, `A4` across seeds `[42, 43, 44]` on `GradedSigmaDelta K=64` SHD) completed on CUDA.

- **Pareto-Efficient Alternatives:** **`A1` (Norm-Free Learned Scaling)** achieves **`87.09% ± 1.52%`** (`+3.19 pp` vs `B0` `83.89% ± 1.22%`) while eliminating all `LayerNorm` `mean`/`var`/`rsqrt` operations (`2,564 -> 1,792` off-NeuroCore ops/token, `-30.1%`). **`A4` (ReLU replacing GLU)** achieves **`85.25% ± 1.39%`** (`+1.35 pp` vs `B0`) with the lowest off-NeuroCore complexity (`1,540` ops/token, `-39.9%`) and `33,024` fewer parameters (`192,532` vs `225,556`).
- **QAT Folded BatchNorm (`A2`) vs. Historical `27.47%`:** When trained QAT-aware (`A2`), folded BatchNorm achieves **`84.08% ± 2.05%`** (`+0.19 pp` vs `B0`) with `max_logit_abs_diff = 0.0` between unfurled and folded models—demonstrating that the historical Phase 4 `27.47%` result was caused by post-training folding without training adaptation, not an inherent failure of static affine scaling.
- **Hard-Sigmoid (`A3`):** Achieves **`86.65% ± 1.31%`** (`+2.75 pp` vs `B0`) with `0` transcendental `exp` gating calls (`2,308` off-NeuroCore ops/token).

---

## 2. Primary Comparison Table (SHD Official Test Set, `N=2,264`, Sample Std `ddof=1`)

| Variant | Seed 42 | Seed 43 | Seed 44 | Mean Accuracy | Std | Δ vs `B0` (pp) | Off-NeuroCore Ops/Tok | Parameters | Pareto Efficient |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B0`: Original QAT (`LayerNorm + GLU`) | 85.07% | 83.97% | 82.64% | **83.89%** | 1.22% | 0.00 | 2,564 | 225,556 | No |
| `A1`: Norm-Free Learned Scaling | 87.10% | 88.60% | 85.56% | **87.09%** | 1.52% | **+3.19** | 1,792 | 225,556 | **Yes** |
| `A2`: QAT Folded BatchNorm | 81.85% | 85.87% | 84.54% | **84.08%** | 2.05% | **+0.19** | 1,792 | 225,556 | No (dominated by `A1`) |
| `A3`: Hard-Sigmoid | 86.75% | 87.90% | 85.29% | **86.65%** | 1.31% | **+2.75** | 2,308 | 225,556 | No (dominated by `A1`) |
| `A4`: ReLU | 84.23% | 86.84% | 84.67% | **85.25%** | 1.39% | **+1.35** | **1,540** | **192,532** | **Yes** |

---

## 3. Operation Accounting Summary (`ops / token`)

| Variant | NeuroCore Ops/Tok | Off-NeuroCore Norm Ops | Off-NeuroCore Gating Ops | Total Off-NeuroCore Ops | `rsqrt` Calls/Tok | `exp` Gating Calls/Tok |
|---|---:|---:|---:|---:|---:|---:|
| `B0` | 222,464 | 1,284 | 1,280 | 2,564 | 2 | 256 |
| `A1` | 222,464 | 512 | 1,280 | 1,792 | **0** | 256 |
| `A2` | 222,464 | 512 | 1,280 | 1,792 | **0** | 256 |
| `A3` | 222,464 | 1,284 | 1,024 | 2,308 | 2 | **0** |
| `A4` | **189,696** | 1,284 | **256** | **1,540** | 2 | **0** |

---

## 4. Adoption Decisions & Limitations

- All four variants meet the predeclared `>= -1.0 pp` threshold relative to `B0`. **`A1`** (highest accuracy `87.09%`, eliminates `LayerNorm`) and **`A4`** (lowest off-NeuroCore ops `1,540/tok` and fewest parameters `192,532`, eliminates `GLU`) are the two Pareto-efficient candidates.
- **Limitations:** Three seeds (`n=3`) quantify inter-seed variance but do not establish formal statistical significance; operation counts are analytical software-graph estimates (not physical Loihi 2 / SpiNNaker2 silicon telemetry); `A1` and `A4` were evaluated independently rather than combined.
