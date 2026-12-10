# WP3.3 Experimental Protocol — Real Long-Sequence Evidence

**Work Package:** WP3.3 — Real Long-Sequence Evidence (Phase 4.1 Remediation, Wave 3)  
**Status:** Frozen prior to execution  
**Date:** 2026-12-09  

---

## 1. Synthetic vs. Real-Data Distinction

- The Phase 4 `HV-10` `K=512` experiment (`results/phase-4/aggregated/hv10_hv12_stress_report.json`) is explicitly labeled **Numerical Drift Test (Synthetic)** (`16` synthetic random sparse sequences). Its historical measurements are preserved intact as a numerical regression test and are **not** used as real-data task evidence.

---

## 2. Objective A — Full Sequential MNIST (`T = 784`)

- **Dataset:** Standard MNIST via `build_sequential_mnist_datamodule(data_root="data", val_fraction=0.1, seed=42, permuted=False, window_size=None)`:
  - Training pool: `60,000` samples (`54,001` train / `5,999` stratified val).
  - Official test split: `10,000` samples (never used for training or checkpoint selection).
  - Input shape: `(784, 1)` (`T = 784`, row-major z-scored pixel intensities).
- **Model:** `VariableDtSpikingSSM` (`input_dim=1`, `d_model=128`, `state_dim=64`, `num_layers=2`, `dropout=0.1`, `pooling="mean"`, `discretization="dirac"`, `spiking_mode="parallel_no_reset"`, `output_mode="binary"`, `timestamps_us=None`, `reference_dt_sec=0.01`).
- **Training:** `AdamW(lr=1e-3, weight_decay=1e-4)`, `epochs=12`, `batch_size=64`, `grad_clip_norm=1.0`, best checkpoint selected by `best_val_accuracy`, seeds `[42, 43, 44]`.

---

## 3. Objective B — Real SHD Long-Sequence Tokenization (`K=128`, `K=512`)

- **Dataset:** Official SHD raw events (`7,340` train / `816` val / `2,264` speaker-held-out official test).
- **`K = 128`:** Preserved Phase 3 `sigma_delta_k128` configuration (`threshold=51.7578125`, `step_us=500.0`, `norm_type="l1"`, `reset_mode="soft_reset"`, `binary_output=True`, `max_tokens=256`) and verified Phase 3 `VariableDtSpikingSSM` checkpoints (`seed=42, 43, 44`).
- **`K = 512`:** Validation-only threshold calibration (`val_dataset`, `816` samples, zero test leakage) targeting `target_tokens=512.0` with `max_tokens=1024` so real sequences can exceed `L >= 512` without artificial truncation at `512`. Train `VariableDtSpikingSSM` (`discretization="dirac"`, `d_model=128`, `state_dim=64`, `num_layers=2`, `epochs=12`, `batch_size=16`, `AdamW lr=1e-3`) for seeds `[42, 43, 44]`.
- **Effective Length Verification:** Padding positions are excluded via `token_lengths`. Report full distribution (`mean, median, std, min, max, p25, p75, p90, p95`) and exact counts/percentages for `L >= 128` and `L >= 512`.

---

## 4. Objective C — Fixed-Point Emulation on Real SHD Data

- **Emulator:** Phase 4 `FixedPointVariableDtSpikingSSM` with `PlatformPrecisionContract.spinnaker2_int16()` (`INT8w/INT16s`) and `PlatformPrecisionContract.loihi2_24bit()` (`INT8w/24-bit`), `DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16)`, calibrated on `6` `val_loader` batches.
- **Evaluation Cohorts (`K=128` and `K=512`):**
  1. Full SHD official test set (`N = 2,264`).
  2. `L >= 128` cohort.
  3. `L >= 512` cohort.
- **Metrics:** `A_FP`, `A_FXP`, `Retention (%) = 100 * A_FXP / A_FP`, `Δaccuracy (pp)`, `prediction_agreement_pct`, `changed_predictions`, `saturation_events`, `max_a_bar_abs`, `logit_mae`, `logit_cosine_similarity_mean`.
