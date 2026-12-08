# WP3.1: Phase 2 Secondary Seeds (Wave 3)

**Status:** COMPLETE (14/14 secondary-seed runs completed; 7/7 cells at `n=3` seeds `[42, 43, 44]`)  
**Completion Report:** [wp3_1_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/reports/wp3_1_completion_report.md)  
**Aggregated CSV:** [aggregated_comparison_wp3_1.csv](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/aggregated_comparison_wp3_1.csv)  
**Manifest:** [manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/manifest.json)  
**Runner Script:** [run_wp3_1_secondary_seeds.py](file:///d:/neuromorphic-representation-learning/scripts/phase4_1/run_wp3_1_secondary_seeds.py)

## Summary of 3-Seed Findings (SHD Official Test Set, `N=2,264`, `mean ± sample std`)

- **`alif` ($K=16$):** `59.75% ± 1.85%` (`58.61%`, `61.88%`, `58.75%`) — confirms consistent low-$K$ collapse across all 3 seeds.
- **`alif` ($K=32$):** `71.13% ± 2.02%` (`71.78%`, `72.75%`, `68.86%`) — confirms consistent low-$K$ degradation across all 3 seeds.
- **`alif` ($K=100$):** `86.25% ± 0.45%` (`86.75%`, `85.87%`, `86.13%`).
- **`alif` ($K=128$):** `86.78% ± 1.65%` (`85.29%`, `86.48%`, `88.56%`).
- **`graded_spike` (`ALIF 8-bit`, $K=64$):** `84.32% ± 1.19%` (`85.51%`, `84.32%`, `83.13%`).
- **`brf` ($K=32$):** `69.63% ± 1.02%` (`68.68%`, `70.72%`, `69.48%`).
- **`brf` ($K=100$):** `74.79% ± 2.15%` (`72.57%`, `74.96%`, `76.86%`).
