"""Pure-PyTorch Simplified State Space (S5) sequence baseline (Smith et al., 2023).

Implements diagonalized HiPPO-LegS initialization, Zero-Order Hold (ZOH)
discretization, and a parallel associative prefix scan in pure PyTorch so it
runs natively on PyTorch 2.6 CUDA without JAX or custom CUDA extensions.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput, pool_sequence


def make_hippo_legs_nplr_eig(state_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct diagonalized HiPPO-LegS normal-plus-low-rank spectrum (Smith et al., 2023).

    Uses the skew-symmetric normal part of HiPPO-LegS (``S = A + 0.5 I``) whose
    eigenvalues have real part ``-0.5`` and imaginary frequencies sorted by magnitude.
    """
    n = np.arange(state_dim, dtype=np.float64)
    p = np.sqrt(1.0 + 2.0 * n)
    a_mat = p[:, None] * p[None, :]
    a_mat = np.tril(a_mat) - np.diag(n)
    a_mat = -a_mat

    # Normal part S = A + 0.5 * P P^T is skew-symmetric; its eigenvalues are purely imaginary.
    p_vec = np.sqrt(n + 0.5)
    s_mat = a_mat + 0.5 * np.outer(p_vec, p_vec)
    s_skew = 0.5 * (s_mat - s_mat.T)
    eigvals, eigvecs = np.linalg.eigh(1j * s_skew)
    # 1j * s_skew is Hermitian with real eigenvalues; multiply back by -1j for skew-symmetric
    lambda_imag = -eigvals
    lambda_init = -0.5 + 1j * lambda_imag
    order = np.argsort(np.abs(lambda_imag))
    lambda_init = lambda_init[order]
    v_mat = eigvecs[:, order]
    return (
        torch.tensor(lambda_init, dtype=torch.complex64),
        torch.tensor(v_mat, dtype=torch.complex64),
    )


def parallel_linear_scan(
    a_bar: torch.Tensor,
    b_u: torch.Tensor,
) -> torch.Tensor:
    """Compute linear recurrence ``x_t = a_t * x_{t-1} + b_u_t`` via Blelloch-style doubling.

    Args:
        a_bar: Complex transition multipliers of shape ``(T, P)`` or ``(B, T, P)``.
        b_u: Complex forced inputs of shape ``(B, T, P)``.

    Returns:
        Complex state trajectory ``x`` of shape ``(B, T, P)``.
    """
    bsz, t_len, p_dim = b_u.shape
    if a_bar.ndim == 2:
        a = a_bar.unsqueeze(0).expand(bsz, t_len, p_dim).clone()
    else:
        a = a_bar.clone()
    b = b_u.clone()

    # Work in log2 steps using Kogge-Stone parallel prefix doubling (exact, O(T log T) work)
    stride = 1
    while stride < t_len:
        a_prev = a[:, :-stride, :]
        b_prev = b[:, :-stride, :]
        a_curr = a[:, stride:, :]
        b_curr = b[:, stride:, :]

        new_b = a_curr * b_prev + b_curr
        new_a = a_curr * a_prev

        a = torch.cat([a[:, :stride, :], new_a], dim=1)
        b = torch.cat([b[:, :stride, :], new_b], dim=1)
        stride *= 2
    return b


class S5Layer(nn.Module):
    """Diagonal MIMO S5 layer with ZOH discretization and parallel prefix scan."""

    def __init__(
        self,
        d_model: int,
        state_dim: int = 64,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.state_dim = state_dim

        lambda_init, v_mat = make_hippo_legs_nplr_eig(state_dim)
        self.log_lambda_neg_real = nn.Parameter(
            torch.log((-lambda_init.real).clamp_min(1e-4))
        )
        self.lambda_imag = nn.Parameter(lambda_init.imag.clone())

        # Log timescale Delta initialized log-uniformly in [dt_min, dt_max]
        log_dt = torch.rand(state_dim) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)

        # Complex B (P, H) and C (H, P) stored as real/imag pairs for AdamW compatibility
        scale_b = 1.0 / math.sqrt(d_model)
        b_cpx = (torch.randn(state_dim, d_model, dtype=torch.complex64) @ torch.eye(d_model, dtype=torch.complex64)) * scale_b
        # Project B through V^* for HiPPO consistency
        b_cpx = (v_mat.conj().T @ torch.randn(state_dim, d_model, dtype=torch.complex64)) * scale_b
        c_cpx = (torch.randn(d_model, state_dim, dtype=torch.complex64) @ v_mat) / math.sqrt(state_dim)

        self.B_real = nn.Parameter(b_cpx.real.clone())
        self.B_imag = nn.Parameter(b_cpx.imag.clone())
        self.C_real = nn.Parameter(c_cpx.real.clone())
        self.C_imag = nn.Parameter(c_cpx.imag.clone())
        self.D = nn.Parameter(torch.randn(d_model) * 0.1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Apply S5 layer to ``u`` of shape ``(B, T, d_model)``."""
        _, t_len, _ = u.shape
        dt = torch.exp(self.log_dt).clamp(min=1e-5, max=1.0)
        lam = -torch.exp(self.log_lambda_neg_real) + 1j * self.lambda_imag  # (P,)

        lam_dt = lam * dt
        lam_bar = torch.exp(lam_dt)  # (P,)
        # ZOH factor (exp(lam * dt) - 1) / lam, numerically safe near 0
        zoh_scale = torch.where(
            lam_dt.abs() > 1e-5,
            (lam_bar - 1.0) / lam,
            dt.to(lam_bar.dtype),
        )
        b_mat = torch.complex(self.B_real, self.B_imag)  # (P, H)
        b_bar = zoh_scale.unsqueeze(-1) * b_mat  # (P, H)

        u_cpx = u.to(torch.complex64)
        b_u = torch.einsum("bth,ph->btp", u_cpx, b_bar)  # (B, T, P)
        a_bar = lam_bar.unsqueeze(0).expand(t_len, self.state_dim)  # (T, P)
        states = parallel_linear_scan(a_bar, b_u)  # (B, T, P)

        c_mat = torch.complex(self.C_real, self.C_imag)  # (H, P)
        y = torch.einsum("btp,hp->bth", states, c_mat).real
        out: torch.Tensor = y + u * self.D.view(1, 1, -1)
        return out


class S5Block(nn.Module):
    """Pre-norm residual S5 block with GELU + GLU-style gating."""

    def __init__(
        self,
        d_model: int,
        state_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = S5Layer(d_model=d_model, state_dim=state_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.mix = nn.Linear(d_model, d_model * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        h = self.drop(self.act(self.ssm(h)))
        a, g = self.mix(h).chunk(2, dim=-1)
        h = self.drop(a * torch.sigmoid(g))
        out: torch.Tensor = residual + h
        return out


class S5Baseline(BaseSequenceModel):
    """Configurable stacked S5 sequence classification baseline."""

    model_family = "ann_s5"
    baseline_role = "ann_reference"

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        state_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.encoder = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [S5Block(d_model=d_model, state_dim=state_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.encoder(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return pool_sequence(h, lengths=lengths, mode=self.pooling)

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> ModelOutput:
        pooled = self.extract_embeddings(x, lengths=lengths)
        logits = self.classifier(pooled)
        return ModelOutput(logits=logits)
