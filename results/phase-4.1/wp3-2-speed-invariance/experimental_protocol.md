# WP3.2 Experimental Protocol — Speed Invariance

**Work Package:** WP3.2 — Speed Invariance (Phase 4.1 Remediation, Wave 3)  
**Status:** Frozen prior to GPU execution  
**Date:** 2026-12-09  

---

## 1. Hypotheses Audited (H1 & H2)

- **H1 (Temporal Representation Fidelity):** Spatio-temporal token embeddings preserving fine spike-timing structure outperform fixed-window binning at matched token budgets, with accuracy gains depending on preserved spike timing.
- **H2 (Event-Driven Tokenization & Sparsity–Accuracy Trade-off) & Existing Caveat:** Phase 3 [phase-3-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/phase-3-completion-report.md) marked H2 as:
  > **SUPPORTED (with speed-scale caveat)** — *At `K=16`, Mode B `VariableDtSpikingSSM` reaches `84.03%` at `5.93 uJ` and `Dirac` tolerates `2–10 ms` jitter (`87.14% / 83.54%`); zero-shot `0.5×/2.0×` speed scaling reveals continuous physical timescale lock-in (`35–50%`).*

---

## 2. Target Architecture, Tokenizer, and Dataset Baseline

- **Model:** `VariableDtSpikingSSM` (`discretization="dirac"`, `d_model=128`, `state_dim=64`, `num_layers=2`, `dropout=0.1`, `pooling="mean"`, `spiking_mode="parallel_no_reset"`, `output_mode="binary"`, `recurrence_mode="parallel"`, `initial_dt_mode="onset"`, `reference_dt_sec=0.01`, `225,556` params).
- **Tokenizer:** `SigmaDeltaTokenizer` (`K=64` calibrated: `threshold=114.1016`, `norm_type="l1"`, `step_us=500.0`, `reset_mode="soft_reset"`, `binary_output=True`, `max_tokens=256`).
- **Dataset:** `SHD` (`7,340` train / `816` val stratified `seed=42` / `2,264` speaker-held-out official test).
- **Training Protocol:** `AdamW(lr=1e-3, weight_decay=1e-4)`, `epochs=12`, `batch_size=32`, `eval_batch_size=64`, `grad_clip_norm=1.0`, best checkpoint selected by `best_val_accuracy`.
- **Seeds:** `[42, 43, 44]`.
- **Preserved `S0` Baseline Checkpoints:** `results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_{42,43,44}/checkpoints/best_model.pt` (`89.71%`, `85.16%`, `87.90%` -> `87.59% ± 2.29%` full SHD test).

---

## 3. Time-Warp Transformation

- **Training Augmentation (`S1`, `S3`):** For each training sample presentation in epoch `e` (seeded reproducibly from `seed` and `epoch`), draw `α ~ LogUniform(0.5, 2.0)` (`exp(Uniform(ln(0.5), ln(2.0)))`) and transform:
  - `t'_us = α * t_us`
  - `duration'_us = max(1.0, α * duration_us)`
  - Event ordering, channel indices `x`, polarities `p`, and labels are strictly preserved. Validation and test sets are never augmented during training.
- **Evaluation Playback Speed (`v ∈ {0.50, 0.75, 1.00, 1.50, 2.00}`):**
  - `α = 1.0 / v`, so `t'_us = t_us / v` and `duration'_us = max(1.0, duration_us / v)`.
  - At `v = 1.00×`, `α = 1.0` (exact identity).

---

## 4. Per-Sample Δt Normalization (`S2`, `S3`)

Implemented as `delta_t_mode = "per_sample_median"` inside `extract_inter_token_intervals()`:
- Given valid (non-padding) clamped intervals `eff_dt_us[b, :K_b]` (`>= dt_min_us = 1.0`):
  - Compute `med_b = median({eff_dt_us[b, k] : k < K_b and eff_dt_us[b, k] > 0})`, falling back to `reference_dt_sec * 1e6 = 10,000.0` if no positive valid intervals exist (e.g., empty/zero-onset single-event sequence).
  - Clamp `med_b >= dt_min_us = 1.0` to prevent division by zero.
  - Set `delta_t_norm[b, k] = (eff_dt_us[b, k] / med_b).float()` on valid positions and `0.0` on padded positions.
- **Invariance:** For any global positive time scale `α > 0`, `(α * Δt) / median(α * Δt_pos) == Δt / median(Δt_pos)`.
- **Temporal Information Retained vs. Removed:** Removes global sample timescale / playback speed `α` while retaining relative inter-token rhythm ratios `Δt_k / median(Δt)`.

---

## 5. Tokenizer Policy: Fixed (`T0`) vs. Warp-Adapted (`T1`)

- **Dimensional Analysis of `SigmaDeltaTokenizer`:**
  - `step_us = 500.0` has units of **microseconds (`μs`)** (micro-slice integration bin width).
  - `threshold = 114.1016` (`theta`) is a **dimensionless** L1 spike-count threshold (`||delta||_1 >= theta`). Therefore `theta` is **not** scaled under temporal warping.
- **Policy `T0` (Fixed):** `step_us = 500.0`, `theta = 114.1016` remain fixed at all speeds `v` and augmentation factors `α`.
- **Policy `T1` (Warp-Adapted):** `step_us' = α * 500.0 = 500.0 / v`, `theta' = 114.1016`. At `α = 1.0` (`v = 1.00×`), `T1` reduces identically to `T0`.
- **Training/Evaluation Parity:**
  - `S0` and `S2` have no training augmentation (`α = 1.0`), so `T0` and `T1` share the same trained checkpoints and are evaluated under both `T0` and `T1` tokenization at test time.
  - `S1` and `S3` have separate training branches for `T0` (`S1-T0`, `S3-T0`: warped raw events tokenized with fixed `step_us = 500.0`) and `T1` (`S1-T1`, `S3-T1`: warped raw events tokenized with adapted `step_us' = α * 500.0`, which preserves unwarped `(tokens, token_lengths)` and scales `token_timestamps_us' = α * token_timestamps_us`).

---

## 6. Evaluation Matrix

- **4 settings** (`S0, S1, S2, S3`) × **2 tokenizer policies** (`T0, T1`) × **5 speeds** (`0.50×, 0.75×, 1.00×, 1.50×, 2.00×`) × **3 seeds** (`42, 43, 44`) = **120 evaluation conditions**.
- Statistical convention: `mean` and **sample standard deviation (`ddof=1`)** across the 3 seeds.
