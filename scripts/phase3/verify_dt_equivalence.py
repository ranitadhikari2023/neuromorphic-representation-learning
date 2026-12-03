"""Gate G1 Verification Script: Parallel Scan vs. Sequential Recurrence Parity & Stability."""

from __future__ import annotations

import json
from pathlib import Path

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


def run_equivalence_suite(device: str = "cpu") -> dict[str, object]:
    torch.manual_seed(42)
    dev = torch.device(device)
    bsz, k_max, p_dim, h_dim = 8, 128, 64, 128

    # Synthetic irregular timestamps with bursts (dt=0), variable lengths, and long gaps
    steps = torch.randint(0, 80_000, (bsz, k_max), dtype=torch.int64)
    steps[:, 0] = torch.randint(0, 10_000, (bsz,))
    steps[:, 10] = 0  # duplicate timestamp
    steps[:, 50] = 1_500_000  # 1.5s silent gap
    timestamps = torch.cumsum(steps, dim=1).to(dtype=torch.float64, device=dev)
    lengths = torch.tensor([128, 100, 64, 32, 16, 9, 3, 1], dtype=torch.long, device=dev)

    dt_info = extract_inter_token_intervals(
        timestamps_us=timestamps,
        token_lengths=lengths,
        batch_size=bsz,
        seq_len=k_max,
        device=dev,
    )

    log_lam_nr = torch.full((p_dim,), -0.6931, device=dev, requires_grad=True)
    lam_im = torch.linspace(0.0, 20.0, p_dim, device=dev, requires_grad=True)
    lam = parameterize_stable_eigenvalues(log_lam_nr, lam_im)
    log_dt_scale = torch.linspace(-1.5, 0.5, p_dim, device=dev, requires_grad=True)
    dt_eff = dt_info.delta_t_norm.unsqueeze(-1) * torch.exp(log_dt_scale).view(1, 1, p_dim)

    u = torch.randn(bsz, k_max, h_dim, device=dev, requires_grad=True)
    b_mat = torch.complex(
        torch.randn(p_dim, h_dim, device=dev) * 0.08,
        torch.randn(p_dim, h_dim, device=dev) * 0.08,
    )

    method_results: dict[str, object] = {}
    all_passed = True

    for method in SUPPORTED_DISCRETIZATIONS:
        a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=method)
        bu_proj = torch.einsum("bkh,ph->bkp", u.to(torch.complex64), b_mat)
        b_u = b_scale * bu_proj
        a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, b_u, dt_info.valid_mask)

        states_par = variable_dt_parallel_scan(a_bar_f, b_u_f)
        states_seq = variable_dt_sequential_recurrence(a_bar_f, b_u_f)

        max_abs_diff = float((states_par - states_seq).abs().max().item())
        max_pad_drift_par = 0.0
        max_pad_drift_seq = 0.0
        for b in range(bsz):
            kb = int(dt_info.safe_lengths[b].item())
            if kb < k_max:
                last_par = states_par[b, kb - 1 : kb].expand(k_max - kb, p_dim)
                last_seq = states_seq[b, kb - 1 : kb].expand(k_max - kb, p_dim)
                max_pad_drift_par = max(max_pad_drift_par, float((states_par[b, kb:] - last_par).abs().max().item()))
                max_pad_drift_seq = max(max_pad_drift_seq, float((states_seq[b, kb:] - last_seq).abs().max().item()))

        states_par_128 = variable_dt_parallel_scan(a_bar_f.to(torch.complex128), b_u_f.to(torch.complex128))
        states_seq_128 = variable_dt_sequential_recurrence(a_bar_f.to(torch.complex128), b_u_f.to(torch.complex128))
        max_abs_diff_128 = float((states_par_128 - states_seq_128).abs().max().item())

        stab = check_ssm_numerical_stability(a_bar_f, b_u_f, states_par, lam=lam)
        grad_ok = True
        if method == "zoh":
            loss = states_par.real.pow(2).mean() + states_par.imag.pow(2).mean()
            loss.backward()
            grad_ok = all(
                g is not None and bool(torch.isfinite(g).all().item())
                for g in (u.grad, log_lam_nr.grad, lam_im.grad, log_dt_scale.grad)
            )

        passed = (
            max_abs_diff < 1e-4
            and max_pad_drift_seq == 0.0
            and max_pad_drift_par < 1e-5
            and bool(stab["all_finite"])
            and bool(stab["contractive"])
            and grad_ok
        )
        all_passed = all_passed and passed
        method_results[method] = {
            "max_abs_diff_c64": max_abs_diff,
            "max_abs_diff_c128": max_abs_diff_128,
            "max_padding_drift_seq": max_pad_drift_seq,
            "max_padding_drift_par": max_pad_drift_par,
            "gradients_finite": grad_ok,
            "stability": stab,
            "passed": passed,
        }

    return {
        "device": str(dev),
        "shape": {"B": bsz, "K_max": k_max, "P": p_dim, "H": h_dim},
        "clamped_min_count": dt_info.clamped_min_count,
        "clamped_max_count": dt_info.clamped_max_count,
        "zero_token_samples": dt_info.zero_token_samples,
        "gate_g1_passed": all_passed,
        "methods": method_results,
    }


def main() -> int:
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    report = {dev: run_equivalence_suite(dev) for dev in devices}
    out_path = Path("results/phase-3/manifests/wp1_gate_g1_equivalence.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all(bool(v["gate_g1_passed"]) for v in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
