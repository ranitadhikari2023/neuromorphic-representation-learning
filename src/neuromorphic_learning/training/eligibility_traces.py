"""Causal eligibility trace utilities for online e-prop learning (WP4)."""

from __future__ import annotations

import torch


def surrogate_piecewise_derivative(v_norm: torch.Tensor) -> torch.Tensor:
    """Pseudo-derivative matching ``_PiecewiseQuadraticSurrogate``: ``max(0, 1 - |v_norm - 1|)``."""
    out: torch.Tensor = (1.0 - (v_norm - 1.0).abs()).clamp_min(0.0)
    return out


def update_filtered_eligibility_trace(
    eps_prev: torch.Tensor,
    alpha: torch.Tensor,
    presyn_input: torch.Tensor,
    valid_mask_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update strictly causal filtered presynaptic eligibility trace ``eps_k = alpha_k * eps_{k-1} + x_k``.

    Args:
        eps_prev: Previous trace of shape ``(B, H_out, H_in)`` or factorized ``(B, H_out, 1)`` / ``(B, H_in)``.
        alpha: Variable-Delta-t decay tensor broadcastable to ``eps_prev``.
        presyn_input: Presynaptic input at step ``k``.
        valid_mask_k: Optional boolean mask ``(B,)`` freezing state on padded steps.
    """
    eps_cand = alpha * eps_prev + presyn_input
    if valid_mask_k is None:
        return eps_cand
    shape_expand = (valid_mask_k.shape[0],) + (1,) * (eps_cand.ndim - 1)
    m = valid_mask_k.view(shape_expand).to(eps_cand.dtype)
    out: torch.Tensor = m * eps_cand + (1.0 - m) * eps_prev
    return out
