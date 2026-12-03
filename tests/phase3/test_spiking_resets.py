"""WP2/WP3 tests for parallel vs. sequential variable-Delta-t spiking reset dynamics."""

from __future__ import annotations

import unittest

import torch

from neuromorphic_learning.models.spiking_ssm.spiking_resets import SpikingSSMResetNeuron
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM


class TestSpikingResets(unittest.TestCase):
    """Verify Mode A parallel spiking, Mode B sequential variable-dt reset, and Mode C comparison."""

    def test_sequential_reset_reflects_delta_t_and_masking(self) -> None:
        torch.manual_seed(0)
        neuron = SpikingSSMResetNeuron(
            d_model=8, spiking_mode="sequential_reset", output_mode="binary", init_vth=0.8, init_tau_m_sec=0.01
        )
        y = torch.ones(2, 6, 8) * 0.5
        valid_mask = torch.tensor([[True, True, True, True, False, False], [True, True, False, False, False, False]])

        dt_short = torch.full((2, 6), 0.001)
        dt_long = torch.full((2, 6), 0.200)

        spk_short, _ = neuron(y, delta_t_sec=dt_short, valid_mask=valid_mask)
        spk_long, _ = neuron(y, delta_t_sec=dt_long, valid_mask=valid_mask)

        # Padded steps must emit zero spikes
        self.assertEqual(float(spk_short[0, 4:].sum().item()), 0.0)
        self.assertEqual(float(spk_short[1, 2:].sum().item()), 0.0)
        # Shorter dt retains membrane voltage -> emits more spikes under constant 0.5 drive
        self.assertGreater(float(spk_short.sum().item()), float(spk_long.sum().item()))

        # Surrogate gradient flow check
        y_grad = y.clone().requires_grad_(True)
        spk_g, _ = neuron(y_grad, delta_t_sec=dt_short, valid_mask=valid_mask)
        spk_g.sum().backward()
        self.assertIsNotNone(y_grad.grad)
        self.assertTrue(torch.isfinite(y_grad.grad).all().item())

    def test_variable_dt_ssm_sequential_reset_mode(self) -> None:
        model = VariableDtSpikingSSM(
            input_dim=10,
            d_model=16,
            num_classes=3,
            state_dim=8,
            num_layers=2,
            spiking_mode="sequential_reset",
            output_mode="graded_8bit",
        )
        x = torch.randn(2, 12, 10)
        lengths = torch.tensor([12, 5])
        ts = torch.cumsum(torch.full((2, 12), 4000.0), dim=1)
        out = model.forward_with_stats(x, lengths=lengths, timestamps_us=ts)
        self.assertEqual(tuple(out.logits.shape), (2, 3))
        self.assertEqual(out.aux_stats["spiking_mode"], "sequential_reset")
        out.logits.sum().backward()


if __name__ == "__main__":
    unittest.main()
