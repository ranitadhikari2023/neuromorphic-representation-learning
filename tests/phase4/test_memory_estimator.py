"""Unit tests for Phase 4 detailed hardware SRAM, LUT, and buffer memory estimation."""

from __future__ import annotations

import unittest

from neuromorphic_learning.evaluation.phase4.memory_estimator import (
    estimate_detailed_hardware_memory,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM


class TestMemoryEstimator(unittest.TestCase):
    """Contract tests for detailed memory breakdown vs Phase 3 weight+state sum."""

    def test_primary_model_memory_breakdown_and_single_core_flag(self) -> None:
        model = VariableDtSpikingSSM(
            input_dim=700,
            d_model=128,
            num_classes=20,
            state_dim=64,
            num_layers=2,
        )
        mem = estimate_detailed_hardware_memory(model, weight_bits=8, state_bits=16, decay_lut_entries=256)
        self.assertEqual(mem["parameter_count"], 225556)
        self.assertFalse(mem["fits_single_spinnaker2_core"])
        self.assertTrue(mem["fits_spinnaker2_19mb_chip_sram"])
        self.assertGreater(mem["total_data_sram_bytes"], mem["phase3_param_plus_state_bytes"])
        self.assertEqual(mem["decay_lut_bytes"], 2 * 256 * 64 * 4)


if __name__ == "__main__":
    unittest.main()
