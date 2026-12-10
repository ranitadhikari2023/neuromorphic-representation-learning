# WP3.4: LayerNorm and GLU Alternatives (Wave 3)

**Status:** COMPLETE (`5` QAT configurations × `3` seeds = `15` runs)  
**Completion Report:** [wp3_4_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-4-layernorm-glu-alternatives/reports/wp3_4_completion_report.md)  
**Comparison CSV:** [wp3_4_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-4-layernorm-glu-alternatives/comparisons/wp3_4_comparison.csv)  
**Manifest:** [manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-4-layernorm-glu-alternatives/manifest.json)  
**Runner Script:** [run_wp3_4_layernorm_glu.py](file:///d:/neuromorphic-representation-learning/scripts/phase4_1/run_wp3_4_layernorm_glu.py)

## Key 3-Seed Findings (`ARCH-01` QAT on SHD `GradedSigmaDelta K=64`)

- **`B0` (Original QAT Reference):** `83.89% ± 1.22%`, `2,564` off-NeuroCore ops/token, `225,556` params.
- **`A1` (Norm-Free Learned Scaling, Pareto-efficient):** **`87.09% ± 1.52%`** (`+3.19 pp`), `1,792` off-NeuroCore ops/token (`0` `rsqrt`).
- **`A2` (QAT Folded BatchNorm):** **`84.08% ± 2.05%`** (`+0.19 pp`), `1,792` off-NeuroCore ops/token (`max_logit_abs_diff = 0.0` vs unfurled), overturning the post-training `27.47%` failure when trained QAT-aware.
- **`A3` (Hard-Sigmoid):** **`86.65% ± 1.31%`** (`+2.75 pp`), `2,308` off-NeuroCore ops/token (`0` `exp`).
- **`A4` (ReLU, Pareto-efficient):** **`85.25% ± 1.39%`** (`+1.35 pp`), **`1,540`** off-NeuroCore ops/token (`0` `exp`, `0` gating mul), `192,532` params.
