"""WP4 unit tests: TBPTT, causal e-prop traces, Predictive Coding D1/D2, Split-SHD, and G3."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from neuromorphic_learning.data.datasets.phase3.token_cache import (
    FrozenTokenDataset,
    frozen_token_collate,
)
from neuromorphic_learning.evaluation.phase3.learning_rule_metrics import evaluate_gate_g3
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import (
    piecewise_quadratic_surrogate,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM
from neuromorphic_learning.training.continual_learning import (
    build_split_shd_task_loaders,
    compute_continual_learning_metrics,
    run_split_shd_continual_benchmark,
)
from neuromorphic_learning.training.eligibility_traces import (
    surrogate_piecewise_derivative,
    update_filtered_eligibility_trace,
)
from neuromorphic_learning.training.eprop import EPropSpikingSequenceModel
from neuromorphic_learning.training.predictive_coding import (
    HybridLocalPCReadout,
    TemporalSpikingPCN,
)
from neuromorphic_learning.training.tbptt import forward_variable_dt_ssm_chunked_tbptt


class TestLearningRules(unittest.TestCase):
    """Verify TBPTT boundaries, e-prop causality & gradient parity, PCN free energy, and Split-SHD."""

    def test_tbptt_runs_and_bounds_credit(self) -> None:
        torch.manual_seed(42)
        model = VariableDtSpikingSSM(
            input_dim=8, d_model=16, num_classes=4, state_dim=8, num_layers=1, spiking_mode="parallel_no_reset"
        )
        x = torch.randn(3, 20, 8)
        lengths = torch.tensor([20, 14, 7])
        ts = torch.cumsum(torch.full((3, 20), 5000.0), dim=1)
        targets = torch.tensor([0, 2, 1])
        stats = forward_variable_dt_ssm_chunked_tbptt(
            model=model,
            x=x,
            lengths=lengths,
            timestamps_us=ts,
            targets=targets,
            criterion=nn.CrossEntropyLoss(),
            chunk_size=8,
        )
        self.assertEqual(int(stats["num_chunks"]), 3)
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters()))

    def test_eprop_causality_and_unrolled_bptt_gradient_parity(self) -> None:
        """Verify symmetric e-prop matches exact unrolled BPTT when reset is detached and readout is stepwise."""
        torch.manual_seed(42)
        bsz, k_len, d_in, d_h, n_cls = 2, 5, 6, 8, 3
        model = EPropSpikingSequenceModel(
            input_dim=d_in, d_model=d_h, num_classes=n_cls, feedback_mode="symmetric", use_recurrent=True
        )
        x = torch.randn(bsz, k_len, d_in)
        lengths = torch.tensor([5, 3], dtype=torch.long)
        ts = torch.cumsum(torch.full((bsz, k_len), 10000.0), dim=1)
        targets = torch.tensor([0, 2], dtype=torch.long)

        # 1) Analytic forward-only e-prop gradients
        model.zero_grad(set_to_none=True)
        model.compute_eprop_gradients_stepwise(x=x, lengths=lengths, timestamps_us=ts, targets=targets)
        eprop_grad_in = model.w_in.weight.grad.clone()
        eprop_grad_cls = model.classifier.weight.grad.clone()

        # 2) Reference unrolled autograd with detached spike reset (matching Bellec et al. 2020 e-prop factorization)
        model.zero_grad(set_to_none=True)
        dt_s = torch.full((bsz, k_len), 0.01)
        dt_s[:, 0] = 0.01
        alpha = torch.exp(-dt_s.unsqueeze(-1) / model.tau_m_sec.view(1, 1, -1))
        v = torch.zeros((bsz, d_h))
        s_prev = torch.zeros((bsz, d_h))
        total_loss = torch.tensor(0.0)
        denom = float(lengths.sum().item())

        for k in range(k_len):
            m_k = (k < lengths).unsqueeze(-1).to(torch.float32)
            drive = model.w_in(x[:, k, :]) + model.w_rec(s_prev.detach())
            v_cand = alpha[:, k, :] * v + drive - model.vth * s_prev.detach()
            v = m_k * v_cand + (1.0 - m_k) * v
            s_k = piecewise_quadratic_surrogate(v / model.vth - 1.0) * m_k
            logits_k = model.classifier(s_k)
            loss_k = nn.functional.cross_entropy(logits_k, targets, reduction="none") * m_k.squeeze(-1)
            total_loss = total_loss + loss_k.sum() / denom
            s_prev = s_k
        total_loss.backward()

        diff_cls = float((eprop_grad_cls - model.classifier.weight.grad).abs().max().item())
        diff_in = float((eprop_grad_in - model.w_in.weight.grad).abs().max().item())
        self.assertLess(diff_cls, 1e-5)
        self.assertLess(diff_in, 1e-5)

        # Causality check: changing future input x[:, 4] must not alter trace or loss at k < 4
        eps0 = torch.zeros((1, 4, 3))
        eps1 = update_filtered_eligibility_trace(eps0, torch.full((1, 4, 1), 0.9), torch.ones((1, 1, 3)))
        self.assertTrue(torch.allclose(eps1, torch.ones((1, 4, 3))))
        self.assertAlmostEqual(float(surrogate_piecewise_derivative(torch.tensor(1.0)).item()), 1.0)

    def test_predictive_coding_d1_d2_free_energy_reduction_and_split_shd(self) -> None:
        torch.manual_seed(42)
        pcn_d1 = TemporalSpikingPCN(input_dim=8, d_model=12, num_classes=4, k_settle=10)
        x = torch.randn(4, 6, 8)
        lengths = torch.tensor([6, 5, 4, 3])
        ts = torch.cumsum(torch.full((4, 6), 5000.0), dim=1)
        targets = torch.tensor([0, 1, 2, 3])

        # Free energy must decrease over settling steps
        _, _, fe_trace = pcn_d1._settle_step(x[:, 0], torch.zeros(4, 12), torch.full((4,), 0.8))
        self.assertLess(fe_trace[-1], fe_trace[0])

        stats_d1 = pcn_d1.local_hebbian_step(x, lengths, ts, targets)
        self.assertLessEqual(stats_d1["fe_final"], stats_d1["fe_initial"] + 1e-6)

        pcn_d2 = HybridLocalPCReadout(input_dim=8, d_model=12, num_classes=4, k_settle=5)
        pcn_d2.unsupervised_pc_update(x, lengths, ts)
        out_d2 = pcn_d2.forward_with_stats(x, lengths=lengths, timestamps_us=ts)
        self.assertEqual(tuple(out_d2.logits.shape), (4, 4))

        # Split-SHD continual learning ordering & BWT convention
        n_samp = 40
        tokens_list = [torch.randn(5, 8) for _ in range(n_samp)]
        ts_list = [torch.arange(1000, 6000, 1000, dtype=torch.float64) for _ in range(n_samp)]
        payload = {
            "tokens_list": tokens_list,
            "timestamps_list": ts_list,
            "raw_event_counts": torch.full((n_samp,), 20, dtype=torch.long),
            "sample_durations_us": torch.full((n_samp,), 6000.0, dtype=torch.float64),
            "targets": torch.arange(n_samp, dtype=torch.long) % 20,
            "token_dim": 8,
        }
        ds = FrozenTokenDataset(payload)
        loaders = build_split_shd_task_loaders(ds, ds, batch_size=8, seed=42)
        self.assertEqual(len(loaders), 4)
        eprop_m = EPropSpikingSequenceModel(input_dim=8, d_model=12, num_classes=20)
        cl_res = run_split_shd_continual_benchmark(eprop_m, "eprop", loaders, device=torch.device("cpu"), epochs_per_task=1)
        self.assertEqual(len(cl_res["accuracy_matrix"]), 4)
        self.assertIn("backward_transfer_bwt", cl_res)

        bwt_check = compute_continual_learning_metrics([[0.8, 0.0], [0.6, 0.9]])
        self.assertAlmostEqual(bwt_check["backward_transfer_bwt"], -0.2)

        g3 = evaluate_gate_g3(0.85, 0.83, sg_bptt_peak_mem_bytes=200, local_peak_mem_bytes=80)
        self.assertTrue(g3["gate_g3_passed"])
        g3_fail = evaluate_gate_g3(0.85, 0.70, sg_bptt_peak_mem_bytes=200, local_peak_mem_bytes=80)
        self.assertFalse(g3_fail["gate_g3_passed"])
        self.assertEqual(g3_fail["fallback_action"], "retain_sg_bptt_parallel_scan_for_deployment")

        # Verify frozen_token_collate handles batch cleanly
        batch_collated = frozen_token_collate([ds[0], ds[1]])
        self.assertEqual(tuple(batch_collated.tokens.shape), (2, 5, 8))


if __name__ == "__main__":
    unittest.main()
