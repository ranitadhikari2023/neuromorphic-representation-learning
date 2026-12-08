# WP3.1 Completion Report — Phase 2 Secondary Seeds

**Work Package:** WP3.1 — Phase 2 Secondary Seeds (Phase 4.1 Remediation Plan, Wave 3)  
**Status:** COMPLETE  
**Date:** 2026-12-08  
**Git Commit:** `e8ef9353ab1963c7b8ef1b2d362c29b12a7133dc`  
**Hardware:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4.29 GB` VRAM), Windows, Python `3.11.9`, PyTorch `2.6.0+cu124`

---

## 1. Executive Summary

WP3.1 is **COMPLETE**. All 14 missing secondary-seed training and evaluation runs (7 Phase 2 experimental cells × 2 secondary seeds `[43, 44]`) completed successfully on CUDA, producing valid checkpoints (`best_model.pt`), training summaries, and full Phase 2 benchmark reports under [results/phase-4.1/wp3-1-phase2-secondary-seeds/](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/manifest.json) without modifying any historical Phase 0–4 artifacts.

Every target Phase 2 cell now has `n = 3` valid seeds (`42, 43, 44`).

---

## 2. Baseline Audit & Graded ALIF Configuration Note

All seven historical `seed=42` baselines under `experiments/phase-2/` were verified prior to execution ([baseline_audit.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/baseline_audit.json)):

- **ALIF (`K=16, 32, 100, 128`):** Verified `COMPLETED`, `lambda_tok=0.5`, `epochs=12`, `configs/phase-2/experiments/shd_alif_ssm.yaml`.
- **Graded ALIF (`K=64`):** The primary Phase 2 Graded ALIF config ([shd_graded_ssm.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/experiments/shd_graded_ssm.yaml)) defines `payload_bits=8`, `target_tokens=64.0`, `lambda_tok=0.1` (`graded_alif_8bit_ssm`), matching the missing secondary-seed entry recorded in [execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/execution_queue.json). A separate `--payload-bits 16` override (`graded_alif_16bit_ssm`, `seed=42` only) exists in Phase 2 and remains preserved as an out-of-scope single-seed variant.
- **BRF (`K=32, 100`):** Verified `COMPLETED`, `lambda_tok=0.4`, `epochs=12`, `configs/phase-2/experiments/shd_brf_ssm.yaml`.

---

## 3. Three-Seed Results (SHD Official Test Set, `N=2,264`)

Metric reported: **Test Classification Accuracy** (`%`, `mean ± sample std` with `ddof=1`, matching `pandas.DataFrame.std()` in [compare_tokenizers.py](file:///d:/neuromorphic-representation-learning/scripts/compare_tokenizers.py)).

| Encoder | $K$ | Seed 42 | Seed 43 | Seed 44 | Mean | Sample Std (`ddof=1`) | Valid $n$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `alif` | 16 | 58.61% | 61.88% | 58.75% | **59.75%** | 1.85% | 3 |
| `alif` | 32 | 71.78% | 72.75% | 68.86% | **71.13%** | 2.02% | 3 |
| `alif` | 100 | 86.75% | 85.87% | 86.13% | **86.25%** | 0.45% | 3 |
| `alif` | 128 | 85.29% | 86.48% | 88.56% | **86.78%** | 1.65% | 3 |
| `graded_spike` (`ALIF 8b`) | 64 | 85.51% | 84.32% | 83.13% | **84.32%** | 1.19% | 3 |
| `brf` | 32 | 68.68% | 70.72% | 69.48% | **69.63%** | 1.02% | 3 |
| `brf` | 100 | 72.57% | 74.96% | 76.86% | **74.79%** | 2.15% | 3 |

*(Reference Phase 2 3-seed anchors for context: `alif K=64` = `83.80% ± 0.22%`; `brf K=64` = `70.51% ± 2.32%`; `sigma_delta K=16` = `82.39% ± 1.47%`; `sigma_delta K=32` = `83.42% ± 2.45%`; `sigma_delta K=100` = `86.70% ± 0.98%`.)*

---

## 4. ALIF Low-$K$ Collapse & Secondary-Seed Analysis

1. **ALIF Collapse at $K \le 32$ is Consistent Across All Three Seeds:**
   - At $K=16$, all three seeds collapse to `58.61%–61.88%` (`59.75% ± 1.85%`), which is `-24.05 pp` below `ALIF K=64` (`83.80% ± 0.22%`) and `-22.64 pp` below `SigmaDelta K=16` (`82.39% ± 1.47%`).
   - At $K=32$, all three seeds drop to `68.86%–72.75%` (`71.13% ± 2.02%`), which is `-12.67 pp` below `ALIF K=64` and `-12.29 pp` below `SigmaDelta K=32` (`83.42% ± 2.45%`).
   - Inter-seed standard deviation at $K \le 32$ (`1.85%–2.02%`) is small relative to the `12.7–24.1 pp` performance drop, ruling out a single-seed outlier as the cause.
2. **ALIF at $K \ge 100$:** `ALIF K=100` (`86.25% ± 0.45%`) and `ALIF K=128` (`86.78% ± 1.65%`) remain consistently high across all three seeds, matching `SigmaDelta K=100` (`86.70% ± 0.98%`).
3. **Graded ALIF 8-bit (`K=64`):** Three-seed mean is `84.32% ± 1.19%` (vs. `85.51%` on seed 42 alone), a modest `+0.52 pp` mean gain over binary `ALIF K=64` (`83.80% ± 0.22%`) with larger inter-seed spread.
4. **BRF (`K=32, 100`):** Across all three seeds, `BRF K=32` (`69.63% ± 1.02%`) and `BRF K=100` (`74.79% ± 2.15%`) remain consistently below `SigmaDelta` and `ALIF` ($K \ge 64$), confirming the Phase 2 negative finding is not seed-specific.

*Epistemic note:* Three seeds (`n=3`) quantify inter-seed variance but do not establish formal statistical hypothesis-test significance.

---

## 5. Artifacts

- Manifest: [manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/manifest.json)
- Baseline Audit: [baseline_audit.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/baseline_audit.json)
- Execution Queue: [execution_queue_wp3_1.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/execution_queue_wp3_1.json)
- Three-Seed Aggregated CSV: [aggregated_comparison_wp3_1.csv](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/aggregated_comparison_wp3_1.csv)
- Three-Seed Detailed JSON: [three_seed_summary_wp3_1.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/three_seed_summary_wp3_1.json)
- Per-Seed Outputs & Checkpoints: `results/phase-4.1/wp3-1-phase2-secondary-seeds/per_seed_results/<cell_id>/seed_{43,44}/`
- Per-Run Logs: `results/phase-4.1/wp3-1-phase2-secondary-seeds/logs/`
