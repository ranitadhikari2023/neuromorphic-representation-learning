"""Unit tests for SpiNNaker2 and Loihi 2 multi-core partitioning calculations."""

from __future__ import annotations

import unittest

from neuromorphic_learning.evaluation.phase4.partitioning import (
    partition_for_loihi2,
    partition_for_spinnaker2,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM


class TestPartitioning(unittest.TestCase):
    """Contract tests for SpiNNaker2 ARM M4F and Loihi 2 NeuroCore partitioning."""

    def test_spinnaker2_and_loihi2_partitions_fit_single_chip(self) -> None:
        model = VariableDtSpikingSSM(input_dim=700, d_model=128, num_classes=20, state_dim=64, num_layers=2)
        sp2 = partition_for_spinnaker2(model)
        self.assertGreater(sp2["total_cores_allocated"], 1)
        self.assertLessEqual(sp2["total_cores_allocated"], 153)
        self.assertFalse(sp2["requires_lpddr4_spill"])
        self.assertTrue(sp2["fits_single_chip_without_dram"])

        l2 = partition_for_loihi2(model)
        self.assertGreater(l2["total_neurocores_allocated"], 1)
        self.assertLessEqual(l2["total_neurocores_allocated"], 128)
        self.assertTrue(l2["fits_single_loihi2_chip"])


if __name__ == "__main__":
    unittest.main()
