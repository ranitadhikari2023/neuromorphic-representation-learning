# WP1.2 Implementation Summary — `ARCH-04` and `ARCH-05` (`TimeConditionedS5`)

## 1. Files Changed / Added

### Source Code (`src/`)
- [fixed_point.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/fixed_point.py):
  - Extracted shared `_quantize_weight_tensor` and `_run_fixed_point_ssm_layer` helpers so `FixedPointVariableDtSpikingSSM` and `FixedPointTimeConditionedS5` share identical diagonal complex SSM quantization/recurrence semantics without duplicating code.
  - Added `fixed_point_gelu`, `calibrate_time_conditioned_s5_scales`, and `FixedPointTimeConditionedS5` (`NON_SPIKING_EMULATOR`).
  - Preserved `TimeConditionedS5`'s non-spiking semantics: pre-norm residual blocks (`blocks.{i}.norm`), ZOH complex SSM (`blocks.{i}.ssm`), continuous float-valued `GELU` activations (`blocks.{i}.act`), dense `Linear+GLU` (`blocks.{i}.mix`), final post-block `LayerNorm` (`model.norm`), masked mean pooling, and linear classifier head — with zero spiking reset, threshold, or binary restriction.
- [__init__.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/__init__.py): Exported `FixedPointTimeConditionedS5` and `calibrate_time_conditioned_s5_scales`.

### Scripts, Tests, Documentation & Results
- [validate_fixed_point_luts.py](file:///d:/neuromorphic-representation-learning/scripts/phase4/validate_fixed_point_luts.py): Extended Stage B (`run_stage_b_evaluation`) to evaluate `ARCH-04` (`REFERENCE_FP32` + float-reference parity) and `ARCH-05` (`NON_SPIKING_EMULATOR` precision chain, decay LUTs, causal Δt, and non-spiking ops sweeps) while keeping Phase 4 default behavior intact.
- [map_full_model.py](file:///d:/neuromorphic-representation-learning/scripts/phase4/map_full_model.py): Extended Stage D (`run_stage_d_evaluation`) to evaluate 3-seed `ARCH-04` and `ARCH-05` over all `2,264` SHD test samples with explicit `evidence_level` and `implementation_classification`.
- [run_wp1_2_arch04_arch05.py](file:///d:/neuromorphic-representation-learning/scripts/phase4_1/run_wp1_2_arch04_arch05.py): WP1.2 orchestrator generating unified `hv04_hv05_full_deployment_report.json`, Stage B report, per-seed records, and manifest under `results/phase-4.1/WP1.2/`.
- [test_wp1_2_arch04_arch05.py](file:///d:/neuromorphic-representation-learning/tests/phase4_1/test_wp1_2_arch04_arch05.py): Tests for `ARCH-04` checkpoint loading, float-reference parity (`MAE < 1e-5`), padding invariance, continuous float `GELU`, variable-Δt sensitivity, quantized contracts, and `FixedPointVariableDtSpikingSSM` preservation.
- [wp1-2-arch04-arch05-deployment.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wp1-2-arch04-arch05-deployment.md): Phase 4.1 WP1.2 documentation.

## 2. Numerical Representation Contract (`ARCH-05`)

- **Integer Weights (`INT8` symmetric):** `encoder`, `blocks.*.ssm.{B_real,B_imag,C_real,C_imag,D}`, `blocks.*.mix`, `classifier`.
- **Integer Recurrent States:** `blocks.*.ssm.states` in signed symmetric `INT16` (`spinnaker2_int8w_int16s`, `32-bit` accumulator) or `24-bit` (`loihi2_int8w_24bit`, `24-bit` accumulator), scaled by validation-calibrated `layer_state_max_abs`.
- **Quantized Coefficients:** `a_bar` (`log1p_lut@256`, `16-bit` Q0.15), ZOH `b_scale` (`16-bit`), and `GLU` sigmoid (`lut_256` / `pwl_16seg`).
- **Floating-Point Activations:** `blocks.*.act` (`GELU`), residual stream `h`, and `GLU` output product remain float-valued (`float64` emulation; optional `activation_bits` supported).
- **LayerNorm:** `fixed_point_int32` (SpiNNaker2) or `fp32_offload` (Loihi 2 contract).

## 3. Known Limitations

- `ARCH-05` is verified in software deployment emulation (`NON_SPIKING_EMULATOR`); physical SpiNNaker2 and Loihi 2 hardware execution and SDK compilation remain unverified (`py-spinnaker2` and `lava` absent).
- Loihi 2 spiking NeuroCores cannot execute continuous `GELU`, `LayerNorm`, or dense `Linear+GLU` natively without host/Lakemont offload.
- `ARCH-05` `seed=44` under `spinnaker2_int8w_int16s` recorded `15` saturation events (out of `> 19M` state steps across `2,264` test samples) without degrading accuracy (`87.90%` vs `87.54%` FP32).
