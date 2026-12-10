# WP3.4 Experimental Protocol — LayerNorm and GLU Alternatives

**Work Package:** WP3.4 — LayerNorm and GLU Alternatives (Phase 4.1 Remediation, Wave 3)  
**Status:** Frozen prior to execution  
**Date:** 2026-12-10  

---

## 1. Target Deployment Architecture & QAT Contract

- **Architecture:** `VariableDtSpikingSSM` (`ARCH-01`: `input_dim=700`, `d_model=128`, `num_classes=20`, `state_dim=64`, `num_layers=2`, `dropout=0.1`, `pooling="mean"`, `discretization="dirac"`, `spiking_mode="parallel_no_reset"`, `output_mode="binary"`, `initial_dt_mode="onset"`, `delta_t_mode="true_delta_t"`, `reference_dt_sec=0.01`).
- **QAT Contract:** `qat_enabled=True`, `qat_weight_bits=8` (symmetric STE fake quantization on `encoder`, `B`, `C`, `D`, `Conv1d`, `classifier`, and affine norm params), `qat_state_bits=16` (symmetric STE complex fake quantization on `a_bar`, `b_scale`, and recurrent `states`).
- **Tokenizer & Dataset:** `GradedSigmaDelta` (`SigmaDeltaTokenizer` `K=64`, `threshold=114.1015625`, `step_us=500.0`, `soft_reset`, `binary_output=False` + `GradedQuantizer(bits=8, symmetric=True)`), `SHD` (`7,340` train / `816` val / `2,264` official speaker-held-out test).
- **Training:** `AdamW(lr=1e-3, weight_decay=1e-4)`, `epochs=12`, `batch_size=32`, `grad_clip_norm=1.0`, best checkpoint selected by `best_val_accuracy`, seeds `[42, 43, 44]`.

---

## 2. Historical `27.47%` Folding Result Context

- In Phase 4 `HV-07` (`docs/phase-4/numerical-fidelity-report.md`), post-training replacement of `LayerNorm(128)` with `static_affine_folded` on an `ARCH-01` checkpoint trained **with** dynamic `LayerNorm` dropped accuracy from `87.36%` to `27.47%` (`-59.89 pp`).
- WP3.4 evaluates QAT-aware training (`A1` norm-free learned scaling, `A2` QAT-trained folded BatchNorm) so the model adapts to static affine scaling during training rather than post-training substitution.

---

## 3. Configurations Evaluated (`5 × 3 = 15` Runs)

| ID | Variant | `norm_mode` | `glu_mode` | Params | Off-NeuroCore Norm/Gating Ops/Token |
|---|---|---|---|---:|---:|
| `B0` | Original QAT Reference | `layernorm` | `glu` | 225,556 | 2,564 (`1,284` LayerNorm + `1,280` GLU) |
| `A1` | Norm-Free Learned Scaling | `learned_scale` | `glu` | 225,556 | 1,792 (`512` affine scale/bias + `1,280` GLU; `0` mean/var/rsqrt) |
| `A2` | QAT Folded BatchNorm | `folded_batchnorm` | `glu` | 225,556 | 1,792 (`512` folded affine + `1,280` GLU; `0` mean/var/rsqrt) |
| `A3` | Hard-Sigmoid | `layernorm` | `hard_sigmoid` | 225,556 | 2,308 (`1,284` LayerNorm + `1,024` PWL hard-sigmoid; `0` exp) |
| `A4` | ReLU | `layernorm` | `relu` | 192,532 | 1,540 (`1,284` LayerNorm + `256` ReLU; `0` exp/gating mul) |

---

## 4. Adoption Criterion

- Predeclared threshold: **within `~1.0 pp` of `B0` QAT reference mean accuracy** (`Δ accuracy = Variant − B0 >= -1.0 pp`) with genuine, reproducible reduction in off-NeuroCore operations.
