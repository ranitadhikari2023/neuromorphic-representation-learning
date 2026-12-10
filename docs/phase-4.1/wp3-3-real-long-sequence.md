# WP3.3: Real Long-Sequence Evidence (Wave 3)

**Status:** COMPLETE  
**Completion Report:** [wp3_3_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-3-real-long-sequence/reports/wp3_3_completion_report.md)  
**Manifest:** [manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-3-real-long-sequence/manifest.json)  
**Runner Script:** [run_wp3_3_real_long_sequence.py](file:///d:/neuromorphic-representation-learning/scripts/phase4_1/run_wp3_3_real_long_sequence.py)

## Key 3-Seed Findings

1. **Full Sequential MNIST (`60k/10k`, `T=784`):** `95.42% ± 1.18%` (`96.60%`, `94.25%`, `95.40%`).
2. **Real SHD `K=512` (`theta=8.7734`, `max_tokens=1024`):** `mean = 565.52` tokens/sample; `1,394 / 2,264` (`61.57%`) test samples reach `L >= 512`.
3. **Real-Data Fixed-Point Retention (`spinnaker2_int16` / `loihi2_24bit`):**
   - `K=128` Full Test: `99.81%` / `99.89%`.
   - `K=512` Full Test: `99.57%` / `99.56%` (`83.23%` / `83.22%` vs `83.58%` FP32).
   - `K=512` `L >= 512` Cohort (`N=1,394`): `99.34%` / `99.27%` (`78.86%` / `78.81%` vs `79.39%` FP32).
4. **Synthetic Test Relabeling:** Phase 4 `HV-10` `K=512` synthetic test (`16` samples) is explicitly labeled **Numerical Drift Test (Synthetic)** and preserved as a regression check.
