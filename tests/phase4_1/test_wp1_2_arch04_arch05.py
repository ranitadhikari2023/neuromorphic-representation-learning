"""WP1.2 tests for ARCH-04 and ARCH-05 TimeConditionedS5 Stage B/D & non-spiking emulator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (
    load_and_verify_checkpoint,
)
from neuromorphic_learning.evaluation.phase4.decay_approximations import DecayApproximationConfig
from neuromorphic_learning.evaluation.phase4.fixed_point import (
    FixedPointTimeConditionedS5,
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
    calibrate_time_conditioned_s5_scales,
)
from neuromorphic_learning.models.ann.time_conditioned_s5 import TimeConditionedS5
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM


class TestWP12Arch04Arch05(unittest.TestCase):
    """Contract and numerical verification tests for ARCH-04 and ARCH-05."""

    def _build_tcs5(self, *, seed: int = 42, d_model: int = 24, state_dim: int = 12) -> TimeConditionedS5:
        torch.manual_seed(seed)
        return TimeConditionedS5(
            input_dim=16,
            d_model=d_model,
            num_classes=5,
            state_dim=state_dim,
            num_layers=2,
            dropout=0.0,
            pooling="mean",
            discretization="zoh",
            recurrence_mode="parallel",
            initial_dt_mode="onset",
            delta_t_mode="true_delta_t",
            reference_dt_sec=0.01,
        ).eval()

    def test_arch04_checkpoint_loading_and_parameter_preservation(self) -> None:
        model = self._build_tcs5(seed=42)
        before_params = {k: v.detach().clone() for k, v in model.named_parameters()}

        x = torch.randint(0, 2, (3, 10, 16)).to(torch.float32)
        lengths = torch.tensor([10, 6, 4], dtype=torch.long)
        ts = torch.cumsum(torch.randint(1000, 15000, (3, 10)), dim=1).to(torch.float64)

        cal = calibrate_time_conditioned_s5_scales(model, [(x, lengths, ts)])
        for name, param in model.named_parameters():
            self.assertTrue(torch.equal(before_params[name], param.detach()))
        self.assertIn("final_layernorm_stats", cal)
        self.assertEqual(len(cal["layer_state_max_abs"]), 2)
        self.assertEqual(len(cal["static_layernorm_stats"]), 2)

        cfg = {
            "reproducibility": {"seed": 42},
            "tokenizer": {"name": "sigma_delta", "target_tokens": 64, "threshold": 114.1015625},
            "model": {
                "architecture": "time_conditioned_s5",
                "d_model": 24,
                "state_dim": 12,
                "num_layers": 2,
                "dropout": 0.0,
                "pooling": "mean",
                "discretization": "zoh",
                "recurrence_mode": "parallel",
                "initial_dt_mode": "onset",
                "delta_t_mode": "true_delta_t",
                "reference_dt_sec": 0.01,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "tcs5_best.pt"
            torch.save(
                {
                    "epoch": 9,
                    "model_state_dict": model.state_dict(),
                    "best_val_acc": 0.95,
                    "config": cfg,
                    "seed": 42,
                },
                ckpt_p,
            )
            loaded_m, loaded_tok, ver = load_and_verify_checkpoint(
                ckpt_p, input_dim=16, num_classes=5, expected_budget=64, expected_graded_bits=None
            )
            self.assertIsInstance(loaded_m, TimeConditionedS5)
            self.assertFalse(loaded_tok.is_graded)
            self.assertTrue(ver["state_dict_key_parity"])
            self.assertTrue(ver["all_tensors_finite"])

    def test_float_reference_parity_and_padding_invariance(self) -> None:
        model = self._build_tcs5(seed=7)
        x = torch.randint(0, 2, (2, 12, 16)).to(torch.float32)
        lengths = torch.tensor([12, 5], dtype=torch.long)
        ts = torch.cumsum(torch.randint(500, 20000, (2, 12)), dim=1).to(torch.float64)

        cal = calibrate_time_conditioned_s5_scales(model, [(x, lengths, ts)])
        ref_contract = PlatformPrecisionContract(
            name="fp32_continuous_ann_reference",
            platform="host_fp32",
            weight_bits=32,
            state_bits=32,
            decay_bits=32,
            accumulator_bits=64,
            graded_payload_bits=0,
            saturating=False,
            layernorm_mode="fp32_offload",
            glu_sigmoid_mode="fp32_offload",
        )
        ref_emu = FixedPointTimeConditionedS5(
            fp32_model=model,
            contract=ref_contract,
            decay_cfg=DecayApproximationConfig(method="direct_exp", lut_size=4, quantize_bits=0),
            calibration=cal,
            float_reference_mode=True,
        )
        with torch.no_grad():
            pt_logits = model.forward_with_stats(x, lengths=lengths, timestamps_us=ts).logits.numpy()
        em_out = ref_emu.forward_numpy(x.numpy(), lengths.numpy(), ts.numpy(), capture_traces=True)

        max_err = float(np.max(np.abs(pt_logits - em_out["logits"])))
        mean_err = float(np.mean(np.abs(pt_logits - em_out["logits"])))
        self.assertLess(max_err, 1e-4)
        self.assertLess(mean_err, 1e-5)
        self.assertEqual(np.argmax(pt_logits, axis=-1).tolist(), em_out["predictions"].tolist())

        # Padding invariance: sample 1 inside batch vs sample 1 standalone
        em_s1 = ref_emu.forward_numpy(x[1:2, :5].numpy(), np.array([5]), ts[1:2, :5].numpy())
        self.assertLess(float(np.max(np.abs(em_out["logits"][1:2] - em_s1["logits"]))), 1e-10)

    def test_non_spiking_semantics_float_gelu_and_variable_dt_sensitivity(self) -> None:
        model = self._build_tcs5(seed=13)
        x = torch.randn(2, 10, 16)
        lengths = torch.tensor([10, 6], dtype=torch.long)
        ts_fast = torch.cumsum(torch.full((2, 10), 1000.0), dim=1).to(torch.float64)
        ts_slow = torch.cumsum(torch.full((2, 10), 50000.0), dim=1).to(torch.float64)

        cal = calibrate_time_conditioned_s5_scales(model, [(x, lengths, ts_fast), (x, lengths, ts_slow)])

        for contract in (
            PlatformPrecisionContract.spinnaker2_int16(),
            PlatformPrecisionContract.loihi2_24bit(),
        ):
            emu = FixedPointTimeConditionedS5(
                fp32_model=model,
                contract=contract,
                decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=64, quantize_bits=16),
                calibration=cal,
            )
            self.assertFalse(emu.representation_contract["spiking_neuron_reset"])
            self.assertFalse(emu.representation_contract["binary_activation_restriction"])
            self.assertEqual(emu.representation_contract["implementation_classification"], "NON_SPIKING_EMULATOR")

            out_fast = emu.forward_numpy(x.numpy(), lengths.numpy(), ts_fast.numpy(), capture_traces=True)
            out_slow = emu.forward_numpy(x.numpy(), lengths.numpy(), ts_slow.numpy(), capture_traces=True)
            out_repeat = emu.forward_numpy(x.numpy(), lengths.numpy(), ts_fast.numpy(), capture_traces=True)

            # Determinism across repeated runs
            self.assertTrue(np.array_equal(out_fast["logits"], out_repeat["logits"]))
            self.assertFalse(out_fast["spiking_neuron_reset"])
            self.assertTrue(out_fast["contraction_satisfied"])
            self.assertTrue(np.all(np.isfinite(out_fast["logits"])))

            # Float GELU activations must remain continuous (contain non-binary fractional/negative values)
            act0 = out_fast["layer_activation_traces"][0]
            self.assertTrue(np.any((act0 != 0.0) & (act0 != 1.0)))
            self.assertTrue(np.any(act0 < 0.0))

            # Variable-dt transitions must alter output when dt changes
            self.assertGreater(float(np.max(np.abs(out_fast["logits"] - out_slow["logits"]))), 1e-3)

            # Batch-vs-single-sample padding invariance
            out_s1 = emu.forward_numpy(x[1:2, :6].numpy(), np.array([6]), ts_fast[1:2, :6].numpy())
            self.assertLess(float(np.max(np.abs(out_fast["logits"][1:2] - out_s1["logits"]))), 1e-6)

        # Optional 16-bit activation quantization mode must also run cleanly
        emu_act16 = FixedPointTimeConditionedS5(
            fp32_model=model,
            contract=PlatformPrecisionContract.spinnaker2_int16(),
            decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=64, quantize_bits=16),
            calibration=cal,
            activation_bits=16,
        )
        out_a16 = emu_act16.forward_numpy(x.numpy(), lengths.numpy(), ts_fast.numpy())
        self.assertTrue(np.all(np.isfinite(out_a16["logits"])))

    def test_spiking_ssm_fixed_point_behavior_preserved(self) -> None:
        torch.manual_seed(42)
        spiking_model = VariableDtSpikingSSM(
            input_dim=16,
            d_model=16,
            num_classes=4,
            state_dim=8,
            num_layers=2,
            dropout=0.0,
            discretization="dirac",
            output_mode="binary",
        ).eval()
        x = torch.randint(0, 2, (2, 8, 16)).to(torch.float32)
        lengths = torch.tensor([8, 4], dtype=torch.long)
        ts = torch.cumsum(torch.full((2, 8), 5000.0), dim=1).to(torch.float64)
        cal = calibrate_fixed_point_scales(spiking_model, [(x, lengths, ts)])
        fx = FixedPointVariableDtSpikingSSM(
            fp32_model=spiking_model,
            contract=PlatformPrecisionContract.spinnaker2_int16(),
            decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=64, quantize_bits=16),
            calibration=cal,
        )
        out = fx.forward_numpy(x.numpy(), lengths.numpy(), ts.numpy())
        self.assertEqual(out["logits"].shape, (2, 4))
        self.assertTrue(out["contraction_satisfied"])


if __name__ == "__main__":
    unittest.main()
