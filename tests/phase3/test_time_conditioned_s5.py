"""WP2 tests for TimeConditionedS5 and LogDtSequenceControl."""

from __future__ import annotations

import unittest

import torch

from neuromorphic_learning.models.ann.s5 import S5Baseline
from neuromorphic_learning.models.ann.time_conditioned_s5 import TimeConditionedS5
from neuromorphic_learning.models.spiking_ssm.time_features import LogDtSequenceControl


class TestTimeConditionedS5(unittest.TestCase):
    """Verify TimeConditionedS5 forward pass, recurrence parity, timestamp sensitivity, and LogDt controls."""

    def test_forward_and_parallel_vs_sequential_parity(self) -> None:
        torch.manual_seed(42)
        model = TimeConditionedS5(input_dim=16, d_model=32, num_classes=5, state_dim=16, num_layers=2, dropout=0.0)
        model.eval()

        x = torch.randn(3, 20, 16)
        lengths = torch.tensor([20, 12, 5], dtype=torch.long)
        ts = torch.cumsum(torch.randint(500, 30_000, (3, 20)), dim=1).to(torch.float64)

        out_par = model.forward_with_stats(x, lengths=lengths, timestamps_us=ts, recurrence_override="parallel")
        out_seq = model.forward_with_stats(x, lengths=lengths, timestamps_us=ts, recurrence_override="sequential")
        self.assertEqual(tuple(out_par.logits.shape), (3, 5))
        max_diff = float((out_par.logits - out_seq.logits).abs().max().item())
        self.assertLess(max_diff, 1e-4)

        # Verify timestamps genuinely alter state evolution
        ts_scaled = ts * 10.0
        out_scaled = model.forward_with_stats(x, lengths=lengths, timestamps_us=ts_scaled)
        self.assertGreater(float((out_par.logits - out_scaled.logits).abs().max().item()), 1e-3)

    def test_batch_independence_and_log_dt_control(self) -> None:
        torch.manual_seed(7)
        x = torch.randn(2, 10, 8)
        lengths = torch.tensor([10, 4], dtype=torch.long)
        ts = torch.cumsum(torch.full((2, 10), 5000.0), dim=1)

        tc_s5 = TimeConditionedS5(input_dim=8, d_model=16, num_classes=3, state_dim=8, num_layers=1, dropout=0.0)
        tc_s5.eval()
        logits_batch = tc_s5(x, lengths=lengths, timestamps_us=ts)
        logits_single = tc_s5(x[1:2, :4], lengths=torch.tensor([4]), timestamps_us=ts[1:2, :4])
        self.assertLess(float((logits_batch[1:2] - logits_single).abs().max().item()), 1e-5)

        ctrl = LogDtSequenceControl(S5Baseline(input_dim=9, d_model=16, num_classes=3, state_dim=8, num_layers=1))
        out_ctrl = ctrl.forward_with_stats(x, lengths=lengths, timestamps_us=ts)
        self.assertEqual(tuple(out_ctrl.logits.shape), (2, 3))
        self.assertEqual(out_ctrl.aux_stats["time_feature_control"], "log1p_delta_t_ms")


if __name__ == "__main__":
    unittest.main()
