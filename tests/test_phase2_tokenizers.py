"""Unit and numerical-stability tests for Phase 2 tokenizers (WP3-WP6)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from neuromorphic_learning.data.base import sparse_event_collate
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops
from neuromorphic_learning.models.spiking_ssm import SpikingSSMBaseline
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier
from neuromorphic_learning.tokenization.alif import ALIFTokenizer
from neuromorphic_learning.tokenization.brf import BRFTokenizer
from neuromorphic_learning.tokenization.graded import GradedQuantizer, GradedSpikeTokenizer
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer
from neuromorphic_learning.utils.reproducibility import set_seed


class TestPhase2Tokenizers(unittest.TestCase):
    """Verify mathematical correctness, stability, and accounting of Phase 2 tokenizers."""

    def setUp(self) -> None:
        set_seed(42)

    def _make_sample_batch(self, n_samples: int = 3, num_channels: int = 16, include_empty: bool = False):
        rng = np.random.default_rng(42)
        items = []
        for b in range(n_samples):
            if include_empty and b == 0:
                items.append(
                    (
                        {
                            "t_us": np.array([], dtype=np.int64),
                            "x": np.array([], dtype=np.int64),
                            "p": np.array([], dtype=np.int8),
                            "duration_us": 10000.0,
                        },
                        0,
                    )
                )
                continue
            n_ev = 120 + b * 40
            t_us = np.sort(rng.integers(0, 50000, size=n_ev, dtype=np.int64))
            x = rng.integers(0, num_channels, size=n_ev, dtype=np.int64)
            p = np.ones(n_ev, dtype=np.int8)
            items.append(({"t_us": t_us, "x": x, "p": p, "duration_us": 50000.0}, b % 3))
        return sparse_event_collate(items, num_channels=num_channels)

    def test_sigma_delta_conservation_feedback_and_parity(self) -> None:
        batch = self._make_sample_batch(n_samples=3, num_channels=16, include_empty=True)

        # 1. Residual conservation & error-feedback with continuous (non-binary) emission
        tok_cont = SigmaDeltaTokenizer(
            input_channels=16,
            token_dim=16,
            threshold=25.0,
            norm_type="l1",
            tau_r_us=None,
            step_us=500.0,
            binary_output=False,
            mode="vectorized",
        )
        out_cont = tok_cont(batch)
        self.assertEqual(out_cont.token_lengths[0].item(), 0)
        # Every emitted token sum + final residual <= total events
        for b in range(1, 3):
            k = int(out_cont.token_lengths[b].item())
            self.assertGreater(k, 0)
            emitted_sum = float(out_cont.tokens[b, :k].sum().item())
            total_ev = float(batch.event_counts[b].item())
            self.assertLessEqual(emitted_sum, total_ev + 1e-4)
            self.assertGreater(emitted_sum, total_ev - 25.0)

        # 2. Vectorized fast path vs general path vs event_by_event numerical parity
        batch_nonempty = self._make_sample_batch(n_samples=2, num_channels=16, include_empty=False)
        tok_fast = SigmaDeltaTokenizer(
            input_channels=16,
            token_dim=16,
            threshold=30.0,
            norm_type="l1",
            tau_r_us=None,
            step_us=500.0,
            binary_output=True,
            mode="vectorized",
        )
        tok_ref = SigmaDeltaTokenizer(
            input_channels=16,
            token_dim=16,
            threshold=30.0,
            norm_type="l1",
            tau_r_us=None,
            step_us=500.0,
            binary_output=True,
            mode="event_by_event",
        )
        out_fast = tok_fast(batch_nonempty)
        out_ref = tok_ref(batch_nonempty)
        # Token counts should match closely (identical or within 1 on sub-500us burst boundaries)
        diff_lens = (out_fast.token_lengths - out_ref.token_lengths).abs().max().item()
        self.assertLessEqual(diff_lens, 1)

        # Monotonic timestamps on valid positions & zeroed padding
        for out in (out_fast, out_ref):
            assert out.token_timestamps_us is not None
            for b in range(batch_nonempty.batch_size):
                k = int(out.token_lengths[b].item())
                if k >= 2:
                    ts = out.token_timestamps_us[b, :k]
                    self.assertTrue(bool(torch.all(ts[1:] >= ts[:-1]).item()))
                if k < out.tokens.shape[1]:
                    self.assertEqual(float(out.tokens[b, k:].abs().sum().item()), 0.0)
                    self.assertEqual(float(out.token_timestamps_us[b, k:].abs().sum().item()), 0.0)

        # 3. Threshold monotonicity: theta_1 < theta_2 => tokens(theta_1) >= tokens(theta_2)
        t_low = SigmaDeltaTokenizer(input_channels=16, threshold=15.0, norm_type="l1", step_us=500.0)
        t_high = SigmaDeltaTokenizer(input_channels=16, threshold=45.0, norm_type="l1", step_us=500.0)
        out_low = t_low(batch_nonempty)
        out_high = t_high(batch_nonempty)
        self.assertTrue(bool(torch.all(out_low.token_lengths >= out_high.token_lengths).item()))

        # 4. Deterministic execution, projected D_tok=128, L2/Linf/per_channel, leaky tau_r
        out_a = tok_fast(batch_nonempty)
        out_b = tok_fast(batch_nonempty)
        self.assertTrue(torch.equal(out_a.tokens, out_b.tokens))
        self.assertTrue(torch.equal(out_a.token_lengths, out_b.token_lengths))
        self.assertGreater(out_a.tokenizer_ac_ops_per_sample, 0.0)
        self.assertEqual(out_a.tokenizer_mac_ops_per_sample, 0.0)

        for norm in ("l2", "linf", "per_channel"):
            tok_var = SigmaDeltaTokenizer(
                input_channels=16,
                token_dim=12,
                threshold=2.0,
                norm_type=norm,
                tau_r_us=10000.0,
                step_us=500.0,
            )
            ov = tok_var(batch_nonempty)
            self.assertEqual(ov.tokens.shape[2], 12)
            self.assertGreater(ov.tokenizer_ac_ops_per_sample, 0.0)

    def test_alif_gradient_flow_adaptation_and_lif_ablation(self) -> None:
        batch = self._make_sample_batch(n_samples=3, num_channels=16, include_empty=True)
        alif = ALIFTokenizer(
            input_channels=16,
            token_dim=12,
            dt_us=1000.0,
            max_steps=60,
            target_tokens=8.0,
            lambda_tok=0.2,
            lambda_spk=0.01,
        )
        out = alif(batch)
        self.assertEqual(out.encoder_type, "alif")
        self.assertFalse(out.is_graded)
        self.assertEqual(out.tokens.shape[0], 3)
        self.assertEqual(out.tokens.shape[2], 12)
        self.assertEqual(out.token_lengths[0].item(), 0)
        self.assertIn("aux_loss", out.metadata)

        # Verify finite, log-uniform initialization ranges for tau_m and tau_a
        tau_m, tau_a, beta = alif.get_time_constants_ms()
        self.assertTrue(bool(torch.all((tau_m >= 1.9) & (tau_m <= 20.1)).item()))
        self.assertTrue(bool(torch.all((tau_a >= 49.0) & (tau_a <= 501.0)).item()))

        # Gradient flow to input_weight, raw_tau_m, raw_tau_a, raw_beta_a
        loss = out.tokens.sum() + out.metadata["aux_loss"]
        loss.backward()
        for pname in ("input_weight", "raw_tau_m", "raw_tau_a", "raw_beta_a"):
            param = getattr(alif, pname)
            self.assertIsNotNone(param.grad, f"Missing gradient on {pname}")
            self.assertFalse(bool(torch.isnan(param.grad).any().item()))
            self.assertFalse(bool(torch.isinf(param.grad).any().item()))

        # Constant burst input should produce fewer spikes under ALIF (beta_a=1.8) than LIF (beta_a=0)
        burst_t = np.linspace(0, 40000, 80, dtype=np.int64)
        burst_x = np.zeros(80, dtype=np.int64)
        burst_p = np.ones(80, dtype=np.int8)
        burst_batch = sparse_event_collate([({"t_us": burst_t, "x": burst_x, "p": burst_p, "duration_us": 45000.0}, 0)], num_channels=16)

        set_seed(42)
        alif_cmp = ALIFTokenizer(input_channels=16, token_dim=8, dt_us=1000.0, max_steps=50, beta_a=1.8, learnable_beta=False)
        lif_cmp = ALIFTokenizer(input_channels=16, token_dim=8, dt_us=1000.0, max_steps=50, beta_a=0.0, learnable_beta=False)
        lif_cmp.load_state_dict(alif_cmp.state_dict(), strict=False)
        with torch.no_grad():
            alif_cmp.input_weight.fill_(2.0)
            lif_cmp.input_weight.fill_(2.0)
        o_alif = alif_cmp(burst_batch)
        o_lif = lif_cmp(burst_batch)
        self.assertEqual(o_lif.encoder_type, "lif")
        self.assertLessEqual(float(o_alif.tokens.sum().item()), float(o_lif.tokens.sum().item()))

    def test_brf_stability_oscillation_refractory_and_gradients(self) -> None:
        batch = self._make_sample_batch(n_samples=3, num_channels=16, include_empty=True)
        brf = BRFTokenizer(
            input_channels=16,
            token_dim=12,
            dt_us=1000.0,
            max_steps=60,
            target_tokens=8.0,
            refractory_mode="balanced",
        )
        out = brf(batch)
        self.assertEqual(out.encoder_type, "brf")
        self.assertFalse(out.is_graded)
        self.assertEqual(out.token_lengths[0].item(), 0)

        loss = out.tokens.sum() + out.metadata["aux_loss"]
        loss.backward()
        for pname in ("input_weight", "raw_omega", "raw_b0"):
            param = getattr(brf, pname)
            self.assertIsNotNone(param.grad, f"Missing gradient on {pname}")
            self.assertFalse(bool(torch.isnan(param.grad).any().item()))
            self.assertFalse(bool(torch.isinf(param.grad).any().item()))

        # Bounded state norm over 2,000 zero-input steps after impulse
        with torch.no_grad():
            drive = torch.zeros((2, 2000, 12), dtype=torch.float32)
            drive[:, 0, :] = 1.5
            spk, u_end, v_end, q_end = brf.step_dynamics(drive, dt_sec=1e-3)
            self.assertFalse(bool(torch.isnan(u_end).any().item()))
            self.assertFalse(bool(torch.isnan(v_end).any().item()))
            self.assertLess(float(torch.linalg.vector_norm(u_end).item()), 0.25)
            self.assertLess(float(torch.linalg.vector_norm(v_end).item()), 0.25)

            # Verify refractory burst suppression vs vanilla hard-reset RF
            rf = BRFTokenizer(input_channels=16, token_dim=12, refractory_mode="hard_reset")
            rf.load_state_dict(brf.state_dict())
            drive_burst = torch.ones((1, 80, 12), dtype=torch.float32) * 1.2
            spk_brf, _, _, _ = brf.step_dynamics(drive_burst, dt_sec=1e-3)
            spk_rf, _, _, _ = rf.step_dynamics(drive_burst, dt_sec=1e-3)
            self.assertLessEqual(float(spk_brf.sum().item()), float(spk_rf.sum().item()) + 1e-4)

    def test_graded_quantizer_sparsity_ste_and_mac_accounting(self) -> None:
        # Zero preservation, bit-width discrete levels, and STE gradient flow
        for bits in (8, 16):
            q = GradedQuantizer(bits=bits, symmetric=True)
            x = torch.tensor([[0.0, 0.5, -1.25, 2.0, 0.0]], requires_grad=True)
            y = q(x)
            self.assertEqual(float(y[0, 0].item()), 0.0)
            self.assertEqual(float(y[0, 4].item()), 0.0)
            self.assertLessEqual(int(torch.unique(y.detach()).numel()), 1 << bits)
            y.sum().backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.allclose(x.grad, torch.ones_like(x)))

        batch = self._make_sample_batch(n_samples=3, num_channels=16, include_empty=True)
        base_alif = ALIFTokenizer(input_channels=16, token_dim=8, dt_us=1000.0, max_steps=40, target_tokens=6.0)
        graded = GradedSpikeTokenizer(base_alif, payload_bits=8, symmetric=True, qat_enabled=True)
        out = graded(batch)
        self.assertTrue(out.is_graded)
        self.assertEqual(out.metadata["payload_bits"], 8)
        self.assertIn("bits_per_sample", out.metadata)

        # Verify synops.py counts graded payloads into SpikingSSMBaseline.encoder as sparse MACs, NOT free ACs
        ssm = SpikingSSMBaseline(input_dim=8, d_model=8, num_classes=3, d_state=4, num_layers=1)
        pipe = TokenizedSequenceClassifier(tokenizer=graded, backbone=ssm)
        m_out = pipe.forward_with_stats(batch)
        syn = estimate_theoretical_synops(
            pipe,
            spike_records=m_out.spike_records,
            batch_size=3,
            seq_len=float(out.token_lengths.float().mean().item()),
            aux_stats=m_out.aux_stats,
        )
        # Encoder MACs must be > 0 (not counted as binary ACs!)
        self.assertGreater(syn["layers"]["encoder_linear_macs"], 0.0)
        self.assertEqual(syn["layers"]["encoder_linear_acs"], 0.0)


if __name__ == "__main__":
    unittest.main()
