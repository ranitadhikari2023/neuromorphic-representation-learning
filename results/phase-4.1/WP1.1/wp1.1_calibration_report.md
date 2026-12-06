# WP1.1 Calibration Report — Validation-Calibrated Static GradedQuantizer Scales

**Work Package:** Wave 1, WP1.1 | **Calibration Split:** `shd_val_stratified_s42_816` (`N = 816`) | **Test Split Excluded:** `N = 2,264` (`0` test samples used)

---

## 1. Calibration Methodology

1. **Validation-Only Split:** Uses the stratified SHD validation split (`val_fraction = 0.1`, `seed = 42`, `816` samples) from `build_shd_datamodule(..., representation_mode="raw_events")`. The `2,264`-sample official speaker-held-out test split is completely excluded.
2. **Stage-by-Stage Topological Calibration:** `calibrate_graded_quantizers` discovers all `GradedQuantizer` modules in forward execution order:
   - `module_0.quantizer` (`GradedSpikeTokenizer.quantizer` on `SigmaDelta K=64` residuals)
   - `module_1.blocks.0.neuron.graded_quantizer` (Layer 0 post-SSM graded spike payload quantizer)
   - `module_1.blocks.1.neuron.graded_quantizer` (Layer 1 post-SSM graded spike payload quantizer)
   Upstream quantizers are calibrated and frozen to static `eval()` mode before downstream quantizers collect their global `amax` across all `816` validation samples (`13` batches at `batch_size=64`), preventing upstream per-batch dynamic scales from leaking batch boundaries downstream.
3. **No Gradient Updates / Exact Weight Preservation:** Executed under `@torch.no_grad()` in `eval()` mode. Every non-quantizer tensor in `model_state_dict` is verified bit-for-bit equal (`torch.equal`) to the original Phase 4 checkpoint before saving.
4. **Persistent Checkpoint Buffers:** Calibrated values are stored as registered PyTorch buffers (`static_amax`, `static_x_min`, `static_x_max`, `static_calibrated`) inside `GradedQuantizer` and persisted in both `model_state_dict` and `tokenizer_state_dict` of `best_model_calibrated.pt`.

---

## 2. Calibrated `static_amax` and `static_scale` Values (`8-bit Symmetric`, `qmax = 127`)

| Seed | Quantizer Module | `static_amax` | `static_scale` (`static_amax / 127`) | Post-Eval `static_amax` Unchanged |
|---:|---|---:|---:|:---:|
| 42 | `module_0.quantizer` (`GradedSpikeTokenizer`) | `7.000000` | `0.055118110` | Yes (`7.000000`) |
| 42 | `module_1.blocks.0.neuron.graded_quantizer` | `127.335884` | `1.002644757` | Yes (`127.335884`) |
| 42 | `module_1.blocks.1.neuron.graded_quantizer` | `78.405418` | `0.617365499` | Yes (`78.405418`) |
| 43 | `module_0.quantizer` (`GradedSpikeTokenizer`) | `7.000000` | `0.055118110` | Yes (`7.000000`) |
| 43 | `module_1.blocks.0.neuron.graded_quantizer` | `62.346661` | `0.490918588` | Yes (`62.346661`) |
| 43 | `module_1.blocks.1.neuron.graded_quantizer` | `92.584900` | `0.729014960` | Yes (`92.584900`) |
| 44 | `module_0.quantizer` (`GradedSpikeTokenizer`) | `7.000000` | `0.055118110` | Yes (`7.000000`) |
| 44 | `module_1.blocks.0.neuron.graded_quantizer` | `91.247566` | `0.718484773` | Yes (`91.247566`) |
| 44 | `module_1.blocks.1.neuron.graded_quantizer` | `122.594635` | `0.965312087` | Yes (`122.594635`) |

---

## 3. Reproducibility & Batch-Partitioning Checks

| Seed | Weights Identical to Phase 4 Source | Exact Repeat Calibration Match | `batch_size=64` vs `batch_size=32` Max Relative Diff |
|---:|:---:|:---:|---:|
| 42 | `True` | `True` (`0.0` diff) | `1.084e-5` |
| 43 | `True` | `True` (`0.0` diff) | `7.664e-5` |
| 44 | `True` | `True` (`0.0` diff) | `1.450e-5` |

*Note:* `module_0.quantizer` (`GradedSpikeTokenizer`) shows `0.0` difference across `batch_size=64` and `batch_size=32`. The `~1e-5` relative difference in backbone `blocks.{0,1}` stems from `VariableDtSpikingSSMBlock`'s existing `16-bit` `ste_complex_fake_quant` on `states` (`qat_enabled=True`) plus float32 reduction order.
