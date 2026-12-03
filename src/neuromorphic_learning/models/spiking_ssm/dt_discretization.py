"""Continuous-time SSM discretization schemes in FP32/Complex64 precision (WP1/WP3)."""

from __future__ import annotations

import torch

SUPPORTED_DISCRETIZATIONS = ("zoh", "dirac", "bilinear", "euler")


def parameterize_stable_eigenvalues(
    log_lambda_neg_real: torch.Tensor,
    lambda_imag: torch.Tensor,
) -> torch.Tensor:
    """Return complex diagonal eigenvalues with strictly negative real parts in complex64."""
    with torch.amp.autocast("cuda", enabled=False):
        neg_real = -torch.exp(log_lambda_neg_real.float().clamp(min=-12.0, max=8.0))
        imag = lambda_imag.float()
        return torch.complex(neg_real, imag)


def compute_discretization_factors(
    lam: torch.Tensor,
    dt_eff: torch.Tensor,
    method: str = "zoh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute variable-Delta-t diagonal transition ``a_bar`` and input scale ``b_scale``.

    All exponential and division operations are forced into FP32 / Complex64 to prevent
    FP16 overflow or underflow under CUDA AMP.

    Args:
        lam: Complex diagonal eigenvalues of shape ``(P,)`` with ``Re(lam) < 0``.
        dt_eff: Effective per-step, per-state normalized intervals of shape ``(B, K, P)``.
        method: One of ``"zoh"``, ``"dirac"``, ``"bilinear"``, ``"euler"``.

    Returns:
        ``(a_bar, b_scale)`` both complex64 of shape ``(B, K, P)`` such that
        ``b_u = b_scale * (u @ B^T)``.
    """
    if method not in SUPPORTED_DISCRETIZATIONS:
        raise ValueError(
            f"Unsupported discretization method '{method}'. Expected one of {SUPPORTED_DISCRETIZATIONS}."
        )

    with torch.amp.autocast("cuda", enabled=False):
        lam_c = lam.to(torch.complex64).view(1, 1, -1)  # (1, 1, P)
        dt_f = dt_eff.to(torch.float32)  # (B, K, P)
        lam_dt = lam_c * dt_f  # (B, K, P)

        if method == "zoh":
            a_bar = torch.exp(lam_dt)
            taylor_scale = dt_f.to(torch.complex64) * (1.0 + 0.5 * lam_dt)
            exact_scale = (a_bar - 1.0) / lam_c
            b_scale = torch.where(lam_dt.abs() > 1e-5, exact_scale, taylor_scale)
            return a_bar, b_scale

        if method == "dirac":
            a_bar = torch.exp(lam_dt)
            b_scale = torch.ones_like(a_bar)
            return a_bar, b_scale

        if method == "bilinear":
            half_ldt = 0.5 * lam_dt
            denom = 1.0 - half_ldt
            a_bar = (1.0 + half_ldt) / denom
            b_scale = dt_f.to(torch.complex64) / denom
            return a_bar, b_scale

        # Hardware-friendly fixed-point Euler / piecewise decay:
        # Real decay clamped to [0, 1] combined with bounded phase rotation so large silent
        # gaps remain strictly contractive (reduces to clip(1 + lam * dt, 0, 1) when Im(lam) == 0).
        re_lam = lam_c.real  # negative
        im_lam = lam_c.imag
        decay_mag = torch.clamp(1.0 + re_lam * dt_f, min=0.0, max=1.0)
        theta = im_lam * dt_f
        a_bar = torch.complex(decay_mag * torch.cos(theta), decay_mag * torch.sin(theta))
        # Bound forcing step by 1/|Re(lam)| when decay saturates at 0 to prevent Euler impulse spikes
        max_dt_stable = 1.0 / (-re_lam).clamp_min(1e-4)
        dt_bounded = torch.minimum(dt_f, max_dt_stable)
        b_scale = dt_bounded.to(torch.complex64)
        return a_bar, b_scale
