"""WP1 tests for variable-Delta-t discretization, scan vs. sequential parity, and gradients."""

from __future__ import annotations

import unittest

import torch

from neuromorphic_learning.models.spiking_ssm.dt_discretization import (
    SUPPORTED_DISCRETIZATIONS,
    compute_discretization_factors,
    parameterize_stable_eigenvalues,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    apply_padding_state_freeze,
    check_ssm_numerical_stability,
    extract_inter_token_intervals,
    variable_dt_parallel_scan,
    variable_dt_sequential_recurrence,
)


class TestVariableDtScanAndDiscretization(unittest.TestCase):
    """Gate G1 mathematical parity, padding invariance, and numerical stability tests."""

    def test_parallel_scan_matches_sequential_recurrence_with_padding_freeze(self) -> None:
        torch.manual_seed(42)
        bsz, k_max, p_dim, h_dim = 4, 37, 16, 12
        timestamps = torch.cumsum(
            torch.randint(1, 50_000, (bsz, k_max), dtype=torch.int64), dim=1
        ).to(torch.float64)
        # Inject duplicate timestamp (dt=0) and edge cases
        timestamps[:, 5] = timestamps[:, 4]
        lengths = torch.tensor([37, 21, 9, 1], dtype=torch.long)

        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps,
            token_lengths=lengths,
            batch_size=bsz,
            seq_len=k_max,
            device=torch.device("cpu"),
        )
        log_lam_nr = torch.full((p_dim,), -0.7, requires_grad=True)
        lam_im = torch.linspace(0.0, 10.0, p_dim, requires_grad=True)
        lam = parameterize_stable_eigenvalues(log_lam_nr, lam_im)
        log_dt_scale = torch.linspace(-1.0, 1.0, p_dim, requires_grad=True)
        dt_eff = dt_info.delta_t_norm.unsqueeze(-1) * torch.exp(log_dt_scale).view(1, 1, p_dim)

        u = torch.randn(bsz, k_max, h_dim, requires_grad=True)
        b_mat = torch.complex(torch.randn(p_dim, h_dim) * 0.1, torch.randn(p_dim, h_dim) * 0.1)

        for method in SUPPORTED_DISCRETIZATIONS:
            a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=method)
            bu_proj = torch.einsum("bkh,ph->bkp", u.to(torch.complex64), b_mat)
            b_u = b_scale * bu_proj
            a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, b_u, dt_info.valid_mask)

            states_par = variable_dt_parallel_scan(a_bar_f, b_u_f)
            states_seq = variable_dt_sequential_recurrence(a_bar_f, b_u_f)

            max_diff = float((states_par - states_seq).abs().max().item())
            self.assertLess(max_diff, 1e-4, msg=f"Method {method} max_diff={max_diff}")

            # Verify zero padding-related state drift: h_k == h_{K_b - 1} for all k >= K_b
            for b in range(bsz):
                kb = int(dt_info.safe_lengths[b].item())
                if kb < k_max:
                    last_valid = states_par[b, kb - 1 : kb].expand(k_max - kb, p_dim)
                    drift = float((states_par[b, kb:] - last_valid).abs().max().item())
                    self.assertLess(drift, 1e-6, msg=f"Padding state drift on method={method}")

            stab = check_ssm_numerical_stability(a_bar_f, b_u_f, states_par, lam=lam)
            self.assertTrue(stab["all_finite"])
            self.assertTrue(stab["contractive"])
            self.assertTrue(stab["eigenvalues_negative_real"])

        # Finite gradient check on ZOH
        a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method="zoh")
        b_u = b_scale * torch.einsum("bkh,ph->bkp", u.to(torch.complex64), b_mat)
        a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, b_u, dt_info.valid_mask)
        states = variable_dt_parallel_scan(a_bar_f, b_u_f)
        loss = states.real.pow(2).mean() + states.imag.pow(2).mean()
        loss.backward()
        for t_grad in (u.grad, log_lam_nr.grad, lam_im.grad, log_dt_scale.grad):
            self.assertIsNotNone(t_grad)
            self.assertTrue(torch.isfinite(t_grad).all().item())

    def test_zoh_near_zero_taylor_and_large_gap_stability(self) -> None:
        lam = parameterize_stable_eigenvalues(torch.tensor([-0.5, 0.0]), torch.tensor([0.1, 1.0]))
        # Tiny dt (|lam * dt| < 1e-5) and huge 2s normalized gap (dt_norm = 200.0)
        dt_eff = torch.tensor([[[1e-7, 1e-7], [200.0, 200.0]]], dtype=torch.float32)
        a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method="zoh")
        self.assertTrue(torch.isfinite(a_bar.real).all().item())
        self.assertTrue(torch.isfinite(b_scale.real).all().item())
        self.assertAlmostEqual(float(b_scale[0, 0, 0].real.item()), 1e-7, places=10)
        self.assertLessEqual(float(a_bar.abs().max().item()), 1.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
