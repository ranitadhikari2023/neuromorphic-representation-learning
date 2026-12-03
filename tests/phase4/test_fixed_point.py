"""Implementation-contract tests for Phase 4 fixed-point arithmetic, saturation, and complex state inference."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from neuromorphic_learning.evaluation.phase4.decay_approximations import DecayApproximationConfig
from neuromorphic_learning.evaluation.phase4.fixed_point import (
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
    quantize_symmetric_fixed,
    saturate_int_array,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM


class TestFixedPoint(unittest.TestCase):
    """Contract tests for INT8/INT16/24-bit fixed-point conversion and padding invariants."""

    def test_quantization_and_saturation_counts(self) -> None:
        arr = np.array([-10.0, -1.0, 0.0, 1.0, 10.0], dtype=np.float64)
        q_int, _, sat = quantize_symmetric_fixed(arr, num_bits=8, scale=1.0 / 127.0)
        self.assertEqual(sat, 2)
        self.assertEqual(int(q_int[0]), -127)
        self.assertEqual(int(q_int[-1]), 127)

        sat_arr, sat2 = saturate_int_array(np.array([-40000, 100, 40000], dtype=np.int64), num_bits=16)
        self.assertEqual(sat2, 2)
        self.assertEqual(sat_arr.tolist(), [-32767, 100, 32767])

    def test_fixed_point_model_preserves_padding_and_outputs_finite_logits(self) -> None:
        """Implementation-contract test on synthetic variable-dt inputs."""
        torch.manual_seed(42)
        model = VariableDtSpikingSSM(
            input_dim=16,
            d_model=24,
            num_classes=5,
            state_dim=12,
            num_layers=2,
            dropout=0.0,
            discretization="dirac",
            spiking_mode="parallel_no_reset",
            output_mode="graded_8bit",
            qat_enabled=True,
        ).eval()

        x = torch.randn(2, 10, 16)
        lengths = torch.tensor([10, 4], dtype=torch.long)
        ts = torch.cumsum(torch.randint(500, 15000, (2, 10)), dim=1).to(torch.float64)

        cal = calibrate_fixed_point_scales(model, [(x, lengths, ts)])
        for contract in (PlatformPrecisionContract.spinnaker2_int16(), PlatformPrecisionContract.loihi2_24bit()):
            fx = FixedPointVariableDtSpikingSSM(
                fp32_model=model,
                contract=contract,
                decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=64, quantize_bits=16),
                calibration=cal,
            )
            out_b = fx.forward_numpy(x.numpy(), lengths.numpy(), ts.numpy(), capture_traces=True)
            self.assertEqual(out_b["logits"].shape, (2, 5))
            self.assertTrue(np.all(np.isfinite(out_b["logits"])))
            self.assertTrue(out_b["contraction_satisfied"])

            # Single-sample parity for padded sample 1 (valid length 4)
            out_s1 = fx.forward_numpy(
                x[1:2, :4].numpy(), np.array([4]), ts[1:2, :4].numpy(), capture_traces=True
            )
            self.assertLess(float(np.max(np.abs(out_b["logits"][1:2] - out_s1["logits"]))), 1e-6)


if __name__ == "__main__":
    unittest.main()
