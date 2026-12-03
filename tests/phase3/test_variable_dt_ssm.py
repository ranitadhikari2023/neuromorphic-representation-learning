"""WP2/WP3 tests for VariableDtSpikingSSM, binary/graded outputs, QAT, and pipeline integration."""

from __future__ import annotations

import unittest

import torch

from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer


class TestVariableDtSpikingSSM(unittest.TestCase):
    """Verify VariableDtSpikingSSM binary, graded, QAT, and TokenizedSequenceClassifier paths."""

    def test_binary_and_graded_forward_backward_and_batch_consistency(self) -> None:
        torch.manual_seed(42)
        x = torch.randn(2, 14, 16)
        lengths = torch.tensor([14, 6], dtype=torch.long)
        ts = torch.cumsum(torch.randint(1000, 20000, (2, 14)), dim=1).to(torch.float64)

        for out_mode in ("binary", "graded_8bit", "graded_16bit"):
            model = VariableDtSpikingSSM(
                input_dim=16,
                d_model=24,
                num_classes=4,
                state_dim=12,
                num_layers=2,
                dropout=0.0,
                output_mode=out_mode,
                spiking_mode="parallel_no_reset",
            )
            out = model.forward_with_stats(x, lengths=lengths, timestamps_us=ts)
            self.assertEqual(tuple(out.logits.shape), (2, 4))
            self.assertIn("ssm_layer_0", out.spike_records)
            self.assertIn("ssm_layer_1", out.spike_records)
            # Padding positions must be strictly zero in spike_records
            self.assertEqual(float(out.spike_records["ssm_layer_0"][1, 6:].abs().sum().item()), 0.0)
            if out_mode == "binary":
                vals = set(out.spike_records["ssm_layer_0"].unique().tolist())
                self.assertTrue(vals.issubset({0.0, 1.0}))

            loss = out.logits.sum()
            loss.backward()
            grad_ok = any(p.grad is not None and float(p.grad.abs().sum().item()) > 0 for p in model.parameters())
            self.assertTrue(grad_ok)

        # Sample reset / batch consistency check (sample 1 alone == sample 1 in batch)
        model_eval = VariableDtSpikingSSM(
            input_dim=16, d_model=24, num_classes=4, state_dim=12, num_layers=1, dropout=0.0
        ).eval()
        logits_b = model_eval(x, lengths=lengths, timestamps_us=ts)
        logits_s1 = model_eval(x[1:2, :6], lengths=torch.tensor([6]), timestamps_us=ts[1:2, :6])
        self.assertLess(float((logits_b[1:2] - logits_s1).abs().max().item()), 1e-5)

    def test_tokenized_pipeline_passes_timestamps_and_qat_runs(self) -> None:
        torch.manual_seed(42)
        tok = SigmaDeltaTokenizer(input_channels=16, token_dim=16, threshold=4.0, step_us=500.0)
        bb = VariableDtSpikingSSM(
            input_dim=16, d_model=16, num_classes=3, state_dim=8, num_layers=1, qat_enabled=True
        )
        pipe = TokenizedSequenceClassifier(tokenizer=tok, backbone=bb, adapter_mode="identity")

        # Raw events tensor (N, 3)
        t_us = torch.tensor([500, 1500, 4000, 12000, 2000, 8000], dtype=torch.float64)
        ch = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.float64)
        pol = torch.ones(6, dtype=torch.float64)
        events = torch.stack([t_us, ch, pol], dim=-1)
        counts = torch.tensor([4, 2], dtype=torch.long)
        durs = torch.tensor([15000.0, 10000.0], dtype=torch.float64)

        out = pipe.forward_with_stats(events, event_counts=counts, durations_us=durs)
        self.assertEqual(tuple(out.logits.shape), (2, 3))
        self.assertIn("delta_t_summary_us", out.aux_stats)
        self.assertGreater(out.aux_stats["delta_t_summary_us"]["max"], 0.0)
        loss = out.logits.pow(2).mean()
        loss.backward()


if __name__ == "__main__":
    unittest.main()
