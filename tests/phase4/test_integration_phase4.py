"""Integration tests for Phase 4 conversion chain, platform adapters, and latency decomposition."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.phase4.fixed_point import calibrate_fixed_point_scales
from neuromorphic_learning.evaluation.phase4.latency_benchmark import measure_decomposed_latency
from neuromorphic_learning.evaluation.phase4.numerical_fidelity import compute_fidelity_metrics
from neuromorphic_learning.evaluation.phase4.platform_adapter import (
    HardwarePlatformAdapter,
    check_nir_spiking_subgraph,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM
from neuromorphic_learning.tokenization.graded import GradedSpikeTokenizer
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer


class TestPhase4Integration(unittest.TestCase):
    """Implementation-contract integration tests on synthetic event streams."""

    def test_fp32_to_platform_fixed_point_and_latency_pipeline(self) -> None:
        torch.manual_seed(42)
        base_tok = SigmaDeltaTokenizer(
            input_channels=16,
            token_dim=16,
            threshold=4.0,
            norm_type="l1",
            reset_mode="soft_reset",
            step_us=500.0,
            binary_output=False,
        )
        tok = GradedSpikeTokenizer(base_tokenizer=base_tok, payload_bits=8, symmetric=True, qat_enabled=True).eval()
        model = VariableDtSpikingSSM(
            input_dim=16,
            d_model=16,
            num_classes=4,
            state_dim=8,
            num_layers=1,
            dropout=0.0,
            discretization="dirac",
            output_mode="graded_8bit",
            qat_enabled=True,
        ).eval()

        t_us = torch.tensor([500, 1500, 3000, 9000, 12000, 1000, 4000, 8000], dtype=torch.float64)
        x = torch.tensor([0, 2, 4, 6, 8, 1, 3, 5], dtype=torch.long)
        p = torch.ones(8, dtype=torch.float32)
        events = torch.stack([t_us, x.to(torch.float64), p.to(torch.float64)], dim=-1)
        counts = torch.tensor([5, 3], dtype=torch.long)
        durs = torch.tensor([15000.0, 10000.0], dtype=torch.float64)
        targets = torch.tensor([1, 2], dtype=torch.long)
        batch = RawEventBatch(
            events=events, t_us=t_us, x=x, p=p, event_counts=counts, durations_us=durs, targets=targets
        )

        with torch.no_grad():
            tok_out = tok(batch, max_tokens=32)
            safe_l = tok_out.token_lengths.clamp(min=1, max=max(1, int(tok_out.tokens.shape[1])))
            fp_logits = model(tok_out.tokens, lengths=safe_l, timestamps_us=tok_out.token_timestamps_us).numpy()

        cal = calibrate_fixed_point_scales(model, [(tok_out.tokens, safe_l, tok_out.token_timestamps_us)])

        for plat in ("spinnaker2", "loihi2"):
            adapter = HardwarePlatformAdapter(plat)
            sdk = adapter.check_sdk_status()
            self.assertIn("simulator_sdk_available", sdk)
            out_fx = adapter.run_bit_accurate_software_tier(
                fp32_model=model,
                calibration=cal,
                tokens=tok_out.tokens.numpy(),
                lengths=safe_l.numpy(),
                timestamps_us=tok_out.token_timestamps_us.numpy(),
                decay_method="log1p_lut",
                lut_size=64,
            )
            fid = compute_fidelity_metrics(
                y_true=targets.numpy(), fp32_logits=fp_logits, test_logits=out_fx["logits"]
            )
            self.assertTrue(np.isfinite(fid["logit_mae"]))
            self.assertTrue(out_fx["contraction_satisfied"])

        nir_res = check_nir_spiking_subgraph(model, input_dim=16)
        self.assertTrue(nir_res["available"])

        lat = measure_decomposed_latency(
            tokenizer=tok,
            backbone=model,
            sample_batch=batch,
            device="cpu",
            batch_size_target=1,
            warmup_iters=2,
            timed_iters=5,
        )
        self.assertEqual(lat["T_model"]["count"], 5)
        self.assertGreater(lat["q_RTF_model_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
