# WP3.2 Completion Report — Speed Invariance

**Work Package:** WP3.2 — Speed Invariance (Phase 4.1 Remediation Plan, Wave 3)  
**Status:** COMPLETE  
**Date:** 2026-12-08  
**Git Source Commit:** `1ea1e9fda32007b80603581e94de6dc73914a156`  
**Hardware:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4.29 GB` VRAM), Windows, Python `3.11.9`, PyTorch `2.6.0+cu124`

---

## 1. Executive Summary

WP3.2 is **COMPLETE**. All 15 new training runs (`S1_T0`, `S1_T1`, `S2`, `S3_T0`, `S3_T1` × 3 seeds `[42, 43, 44]`) and all **120 evaluation conditions** (`4 settings × 2 tokenizer policies × 5 playback speeds × 3 seeds`) completed successfully on CUDA, alongside the preserved 3-seed Phase 3 `S0` baseline (`87.59% ± 2.29%` at `1.00×`).

**Central Finding:** Both training-time `LogUniform(0.5, 2.0)` time-warp augmentation (`S1`) and per-sample median $\Delta t$ normalization (`S2`), as well as their combination (`S3`), eliminate the `50–54 pp` speed-scaling collapse observed in `S0` (`35.09%` at `0.50×`, `37.38%` at `2.00×`), lifting `0.50×–2.00×` accuracy to **`77.66%–82.21%`** (`S1-T0`), **`80.74%–80.77%`** (`S2-T1`, exact speed invariance), and **`80.15%–81.96%`** (`S3-T0`). However, both interventions incur a **`5.05–6.85 pp`** in-distribution accuracy cost at `1.00×` relative to `S0` (`87.59%`), directly supporting **H1** that absolute physical timescale carries discriminative information on SHD.

---

## 2. Accuracy-versus-Speed Matrix (SHD Official Test Set, `N=2,264`)

Metric: **Test Classification Accuracy** (`%`, `mean ± sample std` with `ddof=1`).

| Setting | Tokenizer Policy | Speed | Seed 42 | Seed 43 | Seed 44 | Mean | Std | n | Δ vs 1.00× (pp) | Mean Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` (Baseline) | `T0` (Fixed) | 0.50× | 43.33% | 31.27% | 30.65% | 35.09% | 7.15% | 3 | -52.50 | 69.03 |
| `S0` (Baseline) | `T0` (Fixed) | 0.75× | 80.43% | 71.16% | 73.14% | 74.91% | 4.88% | 3 | -12.68 | 68.10 |
| `S0` (Baseline) | `T0` (Fixed) | 1.00× | 89.71% | 85.16% | 87.90% | **87.59%** | 2.29% | 3 | 0.00 | 67.29 |
| `S0` (Baseline) | `T0` (Fixed) | 1.50× | 67.49% | 64.84% | 60.91% | 64.41% | 3.31% | 3 | -23.17 | 65.60 |
| `S0` (Baseline) | `T0` (Fixed) | 2.00× | 38.03% | 37.54% | 36.57% | 37.38% | 0.74% | 3 | -50.21 | 64.00 |
| `S0` (Baseline) | `T1` (Adapted) | 0.50× | 41.52% | 29.51% | 29.86% | 33.63% | 6.84% | 3 | -53.96 | 67.29 |
| `S0` (Baseline) | `T1` (Adapted) | 0.75× | 80.43% | 69.66% | 72.13% | 74.07% | 5.65% | 3 | -13.52 | 67.29 |
| `S0` (Baseline) | `T1` (Adapted) | 1.00× | 89.71% | 85.16% | 87.90% | **87.59%** | 2.29% | 3 | 0.00 | 67.29 |
| `S0` (Baseline) | `T1` (Adapted) | 1.50× | 68.20% | 64.44% | 60.73% | 64.46% | 3.73% | 3 | -23.13 | 67.29 |
| `S0` (Baseline) | `T1` (Adapted) | 2.00× | 39.31% | 37.06% | 35.87% | 37.41% | 1.75% | 3 | -50.18 | 67.29 |
| `S1` (Augmentation) | `T0` (Fixed) | 0.50× | 82.95% | 77.87% | 79.64% | 80.15% | 2.58% | 3 | -2.39 | 69.03 |
| `S1` (Augmentation) | `T0` (Fixed) | 0.75× | 83.92% | 80.57% | 82.16% | 82.21% | 1.68% | 3 | -0.32 | 68.10 |
| `S1` (Augmentation) | `T0` (Fixed) | 1.00× | 83.35% | 81.01% | 83.26% | **82.54%** | 1.33% | 3 | 0.00 | 67.29 |
| `S1` (Augmentation) | `T0` (Fixed) | 1.50× | 81.05% | 79.55% | 82.91% | 81.17% | 1.68% | 3 | -1.37 | 65.60 |
| `S1` (Augmentation) | `T0` (Fixed) | 2.00× | 76.50% | 75.93% | 80.57% | 77.66% | 2.53% | 3 | -4.87 | 64.00 |
| `S1` (Augmentation) | `T1` (Adapted) | 0.50× | 79.15% | 77.83% | 71.47% | 76.15% | 4.11% | 3 | -3.21 | 67.29 |
| `S1` (Augmentation) | `T1` (Adapted) | 0.75× | 80.26% | 80.83% | 75.22% | 78.77% | 3.09% | 3 | -0.59 | 67.29 |
| `S1` (Augmentation) | `T1` (Adapted) | 1.00× | 80.57% | 81.18% | 76.33% | **79.36%** | 2.64% | 3 | 0.00 | 67.29 |
| `S1` (Augmentation) | `T1` (Adapted) | 1.50× | 79.24% | 79.99% | 77.03% | 78.75% | 1.54% | 3 | -0.60 | 67.29 |
| `S1` (Augmentation) | `T1` (Adapted) | 2.00× | 77.69% | 76.86% | 76.90% | 77.15% | 0.47% | 3 | -2.21 | 67.29 |
| `S2` ($\Delta t$ Norm) | `T0` (Fixed) | 0.50× | 82.16% | 80.12% | 79.28% | 80.52% | 1.48% | 3 | -0.22 | 69.03 |
| `S2` ($\Delta t$ Norm) | `T0` (Fixed) | 0.75× | 81.10% | 81.10% | 79.24% | 80.48% | 1.07% | 3 | -0.27 | 68.10 |
| `S2` ($\Delta t$ Norm) | `T0` (Fixed) | 1.00× | 81.93% | 81.93% | 78.36% | **80.74%** | 2.07% | 3 | 0.00 | 67.29 |
| `S2` ($\Delta t$ Norm) | `T0` (Fixed) | 1.50× | 79.95% | 81.10% | 77.83% | 79.62% | 1.66% | 3 | -1.12 | 65.60 |
| `S2` ($\Delta t$ Norm) | `T0` (Fixed) | 2.00× | 78.05% | 80.43% | 75.04% | 77.84% | 2.70% | 3 | -2.90 | 64.00 |
| `S2` ($\Delta t$ Norm) | `T1` (Adapted) | 0.50× | 81.93% | 81.93% | 78.36% | 80.74% | 2.07% | 3 | 0.00 | 67.29 |
| `S2` ($\Delta t$ Norm) | `T1` (Adapted) | 0.75× | 81.93% | 81.98% | 78.40% | 80.77% | 2.05% | 3 | +0.03 | 67.29 |
| `S2` ($\Delta t$ Norm) | `T1` (Adapted) | 1.00× | 81.93% | 81.93% | 78.36% | **80.74%** | 2.07% | 3 | 0.00 | 67.29 |
| `S2` ($\Delta t$ Norm) | `T1` (Adapted) | 1.50× | 81.93% | 81.98% | 78.40% | 80.77% | 2.05% | 3 | +0.03 | 67.29 |
| `S2` ($\Delta t$ Norm) | `T1` (Adapted) | 2.00× | 81.93% | 81.93% | 78.36% | 80.74% | 2.07% | 3 | 0.00 | 67.29 |
| `S3` (Combined) | `T0` (Fixed) | 0.50× | 85.03% | 83.61% | 76.68% | 81.77% | 4.47% | 3 | -0.15 | 69.03 |
| `S3` (Combined) | `T0` (Fixed) | 0.75× | 84.72% | 83.88% | 77.30% | 81.96% | 4.06% | 3 | +0.04 | 68.10 |
| `S3` (Combined) | `T0` (Fixed) | 1.00× | 83.83% | 84.23% | 77.69% | **81.92%** | 3.66% | 3 | 0.00 | 67.29 |
| `S3` (Combined) | `T0` (Fixed) | 1.50× | 83.35% | 84.58% | 77.74% | 81.89% | 3.65% | 3 | -0.03 | 65.60 |
| `S3` (Combined) | `T0` (Fixed) | 2.00× | 81.76% | 82.64% | 76.06% | 80.15% | 3.57% | 3 | -1.77 | 64.00 |
| `S3` (Combined) | `T1` (Adapted) | 0.50× | 81.93% | 81.93% | 78.36% | 80.74% | 2.07% | 3 | 0.00 | 67.29 |
| `S3` (Combined) | `T1` (Adapted) | 0.75× | 81.93% | 81.98% | 78.40% | 80.77% | 2.05% | 3 | +0.03 | 67.29 |
| `S3` (Combined) | `T1` (Adapted) | 1.00× | 81.93% | 81.93% | 78.36% | **80.74%** | 2.07% | 3 | 0.00 | 67.29 |
| `S3` (Combined) | `T1` (Adapted) | 1.50× | 81.93% | 81.98% | 78.40% | 80.77% | 2.05% | 3 | +0.03 | 67.29 |
| `S3` (Combined) | `T1` (Adapted) | 2.00× | 81.93% | 81.93% | 78.36% | 80.74% | 2.07% | 3 | 0.00 | 67.29 |

---

## 3. Key Scientific Conclusions (H1 & H2)

1. **Root Cause of `S0` Collapse:** `S0` collapses nearly identically under `T0` (`35.09%` at `0.50×`, `37.38%` at `2.00×`) and `T1` (`33.63%` at `0.50×`, `37.41%` at `2.00×`). Thus, tokenizer bin mismatch is not the primary cause; continuous-time SSM eigenvalues lock onto physical millisecond timescales.
2. **Fixed (`T0`) vs. Warp-Adapted (`T1`) Tokenizer:** Under `T0`, mean token count drifts slightly (`69.03` at `0.50×` to `64.00` at `2.00×`), explaining the residual `2.90 pp` drop in `S2-T0` at `2.00×`. Under `T1`, mean token count is locked at `67.29` across all speeds, making `S2-T1` and `S3-T1` mathematically speed-invariant (`80.74%–80.77%`).
3. **H1 Implication (Absolute Timing Carries Signal):** Removing absolute timescale via `per_sample_median` (`S2`) or training across `[0.5, 2.0]` warps (`S1`) lowers `1.00×` accuracy by `5.05–6.85 pp` (`87.59% -> 80.74–82.54%`). Absolute timing is genuinely informative for SHD spoken digits.
4. **Updated H2 Conclusion:** Event-driven `SigmaDelta (K=64)` + `VariableDtSpikingSSM (Dirac)` is **not** inherently speed-invariant (`33.6%–37.4%` at `0.5×`/`2.0×`), **but** speed robustness is **recoverable** (`77.7%–82.0%` across `0.50×–2.00×`) via `LogUniform(0.5, 2.0)` augmentation (`S1-T0`), `per_sample_median` $\Delta t$ normalization (`S2-T1`), or their combination (`S3-T0`), at a `5.0–6.9 pp` in-distribution trade-off.
