"""WP1 unit tests for variable-Delta-t extraction, clamping, masking, and time features."""

from __future__ import annotations

import unittest

import torch

from neuromorphic_learning.models.spiking_ssm.time_features import (
    LogDeltaTInputProjector,
    compute_log_dt_feature,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    apply_padding_state_freeze,
    extract_inter_token_intervals,
)


class TestDeltaTExtraction(unittest.TestCase):
    """Verify exact microsecond Delta-t computation, edge cases, and masking."""

    def test_exact_intervals_clamping_and_padding(self) -> None:
        # Sample 0: valid len 4, includes duplicate timestamp (t_2 == t_1 -> dt=0 -> clamp 1 us)
        # Sample 1: valid len 2, includes large gap > 2s -> clamp 2_000_000 us
        timestamps = torch.tensor(
            [
                [500.0, 1500.0, 1500.0, 11500.0, 0.0],
                [0.0, 3_500_000.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        lengths = torch.tensor([4, 2], dtype=torch.long)

        info = extract_inter_token_intervals(
            timestamps_us=timestamps,
            token_lengths=lengths,
            batch_size=2,
            seq_len=5,
            device=torch.device("cpu"),
            initial_dt_mode="onset",
        )
        self.assertEqual(info.zero_token_samples, 0)
        self.assertGreaterEqual(info.clamped_min_count, 2)  # dt_2 of sample 0, dt_0 of sample 1
        self.assertEqual(info.clamped_max_count, 1)  # 3.5s gap of sample 1

        # Sample 0 exact clamped us: [500, 1000, 1, 10000, 0(pad)]
        expected_0 = torch.tensor([500.0, 1000.0, 1.0, 10000.0, 0.0], dtype=torch.float64)
        self.assertTrue(torch.allclose(info.delta_t_us[0], expected_0))
        # Sample 1 exact clamped us: [1, 2_000_000, 0(pad), 0(pad), 0(pad)]
        expected_1 = torch.tensor([1.0, 2_000_000.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        self.assertTrue(torch.allclose(info.delta_t_us[1], expected_1))

        # Normalization against 0.01 s (10,000 us): 10000 us -> 1.0
        self.assertAlmostEqual(float(info.delta_t_norm[0, 3].item()), 1.0, places=5)
        self.assertAlmostEqual(float(info.delta_t_sec[0, 3].item()), 0.01, places=6)

        # Padded positions must be masked False and have 0.0 dt
        self.assertFalse(bool(info.valid_mask[0, 4].item()))
        self.assertFalse(bool(info.valid_mask[1, 2].item()))

    def test_initial_dt_mode_reference_vs_onset_and_zero_length(self) -> None:
        timestamps = torch.tensor([[2500.0, 5500.0], [0.0, 0.0]], dtype=torch.float64)
        lengths = torch.tensor([2, 0], dtype=torch.long)

        info_ref = extract_inter_token_intervals(
            timestamps_us=timestamps,
            token_lengths=lengths,
            batch_size=2,
            seq_len=2,
            device=torch.device("cpu"),
            initial_dt_mode="reference",
        )
        self.assertEqual(info_ref.zero_token_samples, 1)
        self.assertAlmostEqual(float(info_ref.delta_t_us[0, 0].item()), 10_000.0)
        self.assertAlmostEqual(float(info_ref.delta_t_us[0, 1].item()), 3_000.0)
        self.assertTrue(bool(info_ref.valid_mask[1, 0].item()))
        self.assertFalse(bool(info_ref.valid_mask[1, 1].item()))

    def test_delta_t_modes_shuffle_mean_uniform_and_scale(self) -> None:
        timestamps = torch.tensor([[1000.0, 3000.0, 9000.0, 10000.0]], dtype=torch.float64)
        lengths = torch.tensor([4], dtype=torch.long)

        true_info = extract_inter_token_intervals(
            timestamps, lengths, 1, 4, torch.device("cpu"), delta_t_mode="true_delta_t"
        )
        mean_info = extract_inter_token_intervals(
            timestamps, lengths, 1, 4, torch.device("cpu"), delta_t_mode="constant_mean_delta_t"
        )
        shuf_info = extract_inter_token_intervals(
            timestamps, lengths, 1, 4, torch.device("cpu"), delta_t_mode="shuffled_delta_t", shuffle_seed=7
        )
        scale_info = extract_inter_token_intervals(
            timestamps, lengths, 1, 4, torch.device("cpu"), delta_t_mode="time_scaled", speed_scale=2.0
        )

        self.assertAlmostEqual(float(mean_info.delta_t_us[0].mean().item()), 2500.0)
        self.assertEqual(
            sorted(shuf_info.delta_t_us[0].tolist()),
            sorted(true_info.delta_t_us[0].tolist()),
        )
        self.assertTrue(torch.allclose(scale_info.delta_t_us, true_info.delta_t_us * 2.0))

    def test_padding_freeze_and_log_dt_features(self) -> None:
        a_bar = torch.full((2, 4, 3), 0.5 + 0.1j, dtype=torch.complex64)
        b_u = torch.ones((2, 4, 3), dtype=torch.complex64)
        valid_mask = torch.tensor([[True, True, False, False], [True, False, False, False]])

        a_f, b_f = apply_padding_state_freeze(a_bar, b_u, valid_mask)
        self.assertTrue(torch.allclose(a_f[0, 2:], torch.ones((2, 3), dtype=torch.complex64)))
        self.assertTrue(torch.allclose(b_f[0, 2:], torch.zeros((2, 3), dtype=torch.complex64)))

        dt_us = torch.tensor([[1000.0, 9000.0, 0.0, 0.0], [500.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        phi = compute_log_dt_feature(dt_us, valid_mask=valid_mask)
        self.assertEqual(tuple(phi.shape), (2, 4, 1))
        self.assertAlmostEqual(float(phi[0, 2, 0].item()), 0.0)
        proj = LogDeltaTInputProjector(d_model=8)
        out = proj(torch.zeros(2, 4, 8), dt_us, valid_mask=valid_mask)
        self.assertEqual(tuple(out.shape), (2, 4, 8))
        self.assertAlmostEqual(float(out[0, 2:].abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
