# WP1.1 Implementation Summary — Static GradedQuantizer Scales in FP32 Evaluation

## 1. Files Changed / Added

### Source Code (`src/`)
- [graded.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/graded.py):
  - Added registered PyTorch buffers (`static_amax`, `static_x_min`, `static_x_max`, `static_calibrated`) to `GradedQuantizer`.
  - Preserved training-time (`self.training == True`) dynamic per-batch `amax` (or `amin`/`amax`) and STE gradient flow unchanged.
  - Updated evaluation-time (`self.training == False`) behavior to use persisted static buffers when `static_calibrated == True`, eliminating per-batch `amax` computation.
  - Added explicit `require_static_eval` enforcement raising `RuntimeError` when static calibration is required but unavailable (including on all-zero batches).
  - Added stage-by-stage `calibrate_graded_quantizers`, `iter_graded_quantizers`, `set_graded_quantizer_static_eval`, and `has_calibrated_graded_quantizers` helpers.
- [__init__.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/__init__.py): Exported the new calibration utilities.
- [checkpoint_validation.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/checkpoint_validation.py):
  - Extended `load_and_verify_checkpoint` to support calibrated checkpoints (`model_state_dict` + `tokenizer_state_dict`), verify finiteness and strict parity, enforce `require_static_calibration=True` when requested, and explicitly flag legacy pre-WP1.1 checkpoints (`legacy_uncalibrated_checkpoint=True`, `graded_quantizer_static_calibrated=False`) without silently treating missing buffers as valid static calibration.
  - Added `calibrate_and_save_checkpoint` to calibrate legacy checkpoints on the validation split and persist a new calibrated checkpoint (refusing in-place overwrite by default, and verifying bit-for-bit preservation of learned weights).
- [__init__.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/__init__.py): Exported `calibrate_and_save_checkpoint`.

### Scripts, Tests, Documentation & Results
- [run_wp1_1_static_fp32.py](file:///d:/neuromorphic-representation-learning/scripts/phase4_1/run_wp1_1_static_fp32.py): Reproducible WP1.1 calibration and 3-seed CPU/CUDA evaluation script.
- [test_wp1_1_static_graded_quantizer.py](file:///d:/neuromorphic-representation-learning/tests/phase4_1/test_wp1_1_static_graded_quantizer.py): Unit and integration tests covering C1–C4.
- [wp1-1-static-graded-quantizer-eval.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wp1-1-static-graded-quantizer-eval.md): Phase 4.1 documentation for WP1.1.
- `results/phase-4.1/WP1.1/`: Evaluation report, calibration report, manifest, test evidence, and calibrated `.pt` checkpoints (gitignored per `*.pt` rule).

## 2. Key Technical Decisions & Compatibility

1. **Backward Compatibility with Training & Legacy Checkpoints:** `GradedQuantizer(..., require_static_eval=False)` defaults to `False` so per-epoch `model.eval()` validation inside `train_baseline_experiment` and existing Phase 2–4 unit tests remain intact. Once calibrated or restored via `load_and_verify_checkpoint(..., require_static_calibration=True)`, `require_static_eval=True` is enforced automatically.
2. **Legacy Checkpoint Migration:** Historical Phase 3/4 checkpoints (`32` keys) are never modified in-place. `load_and_verify_checkpoint` distinguishes missing `GradedQuantizer` buffer keys from corrupt/mismatched parameter keys, rejects legacy checkpoints when `require_static_calibration=True`, and provides `calibrate_and_save_checkpoint` to produce calibrated copies under `results/phase-4.1/WP1.1/checkpoints/`.
3. **Strict FP32 CUDA Setting (`allow_tf32 = False`):** On Ampere GPUs, PyTorch leaves `torch.backends.cudnn.allow_tf32 = True` by default, causing `Conv1d` in `VariableDtSpikingSSMBlock` to run in 19-bit TF32 rather than 32-bit IEEE FP32. Disabling TF32 on CUDA during `FP32-static` evaluation is required alongside static `GradedQuantizer` scales to achieve `0/2,264` prediction differences on `seed=42` (sample `#1568`).

## 3. Known Limitations

- `VariableDtSpikingSSMBlock` still applies `16`-bit `ste_complex_fake_quant` dynamically per batch to `a_bar`, `b_scale`, and `states` when `qat_enabled=True`, leaving small `max |Δlogit|` (`0.028–0.048`) between CPU and CUDA without affecting any argmax prediction on SHD seeds `42–44`.
- `WP1.1` scope covers `ARCH-01` (`FP32-static`); `ARCH-04`/`ARCH-05` Stage B/D comparisons (`WP1.2`) and 3-seed `HV-09` energy telemetry (`WP1.3`) remain pending subsequent Wave 1 work packages.
