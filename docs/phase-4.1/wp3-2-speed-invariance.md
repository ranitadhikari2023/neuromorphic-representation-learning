# WP3.2: Speed Invariance (Wave 3)

**Status:** COMPLETE (`15` new training runs + `3` preserved Phase 3 `S0` baselines; `120/120` evaluation conditions completed)  
**Completion Report:** [wp3_2_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-2-speed-invariance/reports/wp3_2_completion_report.md)  
**Protocol:** [experimental_protocol.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-2-speed-invariance/experimental_protocol.md)  
**Results CSV:** [speed_invariance_results.csv](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-2-speed-invariance/speed_invariance_results.csv)  
**Manifest:** [manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-2-speed-invariance/manifest.json)  
**Runner Script:** [run_wp3_2_speed_invariance.py](file:///d:/neuromorphic-representation-learning/scripts/phase4_1/run_wp3_2_speed_invariance.py)

## Key 3-Seed Findings (`SHD` Test Set, `N=2,264`, `mean ± sample std`)

- **`S0` (Baseline):** `87.59% ± 2.29%` at `1.00×`, collapsing to `35.09%` (`0.50×`) / `37.38%` (`2.00×`) under `T0` and `33.63%` / `37.41%` under `T1`.
- **`S1-T0` (Time-Warp Aug, Fixed Tokenizer):** `82.54% ± 1.33%` at `1.00×`, `80.15%` at `0.50×`, `77.66%` at `2.00×`.
- **`S2-T1` (Median $\Delta t$ Norm, Adapted Tokenizer):** `80.74% ± 2.07%` at `0.50×, 1.00×, 2.00×` and `80.77% ± 2.05%` at `0.75×, 1.50×` (exact speed invariance).
- **`S3-T0` (Combined, Fixed Tokenizer):** `81.92% ± 3.66%` at `1.00×`, `81.77%` at `0.50×`, `80.15%` at `2.00×` (strongest worst-case `T0` robustness).
- **H1/H2 Trade-off:** Speed robustness is recoverable (`+40–47 pp` at `0.5×`/`2.0×`) at a `5.05–6.85 pp` `1.00×` accuracy cost, confirming that absolute physical timescale carries discriminative information on SHD.
