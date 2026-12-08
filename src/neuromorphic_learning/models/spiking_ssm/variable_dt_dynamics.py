"""Variable-Delta-t extraction, masking, padding freeze, and parallel/sequential scan utilities (WP1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class DeltaTInfo:
    """Structured container for extracted and normalized inter-token intervals."""

    delta_t_us: torch.Tensor  # (B, K) float64 clamped intervals in us (0 on padded)
    delta_t_sec: torch.Tensor  # (B, K) float32 intervals in seconds
    delta_t_norm: torch.Tensor  # (B, K) float32 dimensionless delta_t_sec / reference_dt_sec
    valid_mask: torch.Tensor  # (B, K) bool mask (True for valid positions)
    safe_lengths: torch.Tensor  # (B,) long clamped lengths >= 1
    raw_delta_t_us: torch.Tensor  # (B, K) float64 unclamped raw intervals for auditing
    zero_token_samples: int
    clamped_min_count: int
    clamped_max_count: int
    initial_dt_mode: str
    delta_t_mode: str
    reference_dt_sec: float


def build_valid_mask(
    token_lengths: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Construct boolean validity mask ``(B, K)`` and log zero-token samples."""
    if token_lengths is None:
        safe_lengths = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)
        valid_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        return valid_mask, safe_lengths, 0

    lengths_long = token_lengths.to(device=device, dtype=torch.long).reshape(batch_size)
    zero_token_samples = int((lengths_long <= 0).sum().item())
    safe_lengths = lengths_long.clamp(min=1, max=max(1, seq_len))
    step_idx = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    valid_mask = step_idx < safe_lengths.unsqueeze(1)
    return valid_mask, safe_lengths, zero_token_samples


def extract_inter_token_intervals(
    timestamps_us: torch.Tensor | None,
    token_lengths: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    *,
    dt_min_us: float = 1.0,
    dt_max_us: float = 2_000_000.0,
    initial_dt_mode: str = "onset",
    reference_dt_sec: float = 0.01,
    delta_t_mode: str = "true_delta_t",
    speed_scale: float = 1.0,
    shuffle_seed: int | None = None,
) -> DeltaTInfo:
    """Compute clamped, normalized inter-token intervals from microsecond timestamps.

    Args:
        timestamps_us: Tensor ``(B, K)`` of monotonic emission timestamps in microseconds,
            or ``None`` to fall back to uniform ``reference_dt_sec`` intervals.
        token_lengths: Tensor ``(B,)`` of valid token counts per sample.
        initial_dt_mode: ``"onset"`` uses ``max(t_0, dt_min_us)``; ``"reference"`` uses
            ``reference_dt_sec * 1e6`` for ``k = 0``.
        delta_t_mode: One of ``"true_delta_t"``, ``"constant_mean_delta_t"``,
            ``"shuffled_delta_t"``, ``"uniform_reference"``, or ``"time_scaled"``.
    """
    if initial_dt_mode not in ("onset", "reference"):
        raise ValueError(f"Unsupported initial_dt_mode: '{initial_dt_mode}'. Expected 'onset' or 'reference'.")
    valid_modes = (
        "true_delta_t",
        "constant_mean_delta_t",
        "shuffled_delta_t",
        "uniform_reference",
        "time_scaled",
        "per_sample_median",
    )
    if delta_t_mode not in valid_modes:
        raise ValueError(f"Unsupported delta_t_mode: '{delta_t_mode}'. Expected one of {valid_modes}.")

    valid_mask, safe_lengths, zero_token_samples = build_valid_mask(
        token_lengths=token_lengths,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
    )
    ref_us = float(reference_dt_sec) * 1e6

    if timestamps_us is None:
        raw_dt_us = torch.full((batch_size, seq_len), ref_us, dtype=torch.float64, device=device)
        raw_dt_us = raw_dt_us * valid_mask.to(torch.float64)
        eff_dt_us = raw_dt_us.clone()
        clamped_min = 0
        clamped_max = 0
    else:
        ts = timestamps_us.to(device=device, dtype=torch.float64)
        if ts.shape != (batch_size, seq_len):
            raise ValueError(
                f"Expected timestamps_us of shape ({batch_size}, {seq_len}), got {tuple(ts.shape)}"
            )
        raw_dt_us = torch.zeros((batch_size, seq_len), dtype=torch.float64, device=device)
        if initial_dt_mode == "onset":
            raw_dt_us[:, 0] = ts[:, 0]
        else:
            raw_dt_us[:, 0] = ref_us
        if seq_len > 1:
            raw_dt_us[:, 1:] = ts[:, 1:] - ts[:, :-1]

        # Guard non-monotonic/negative differences safely before clamping
        raw_dt_us = raw_dt_us * valid_mask.to(torch.float64)
        eff_dt_us = raw_dt_us.clone()

        if delta_t_mode == "uniform_reference":
            eff_dt_us = torch.where(valid_mask, torch.full_like(eff_dt_us, ref_us), eff_dt_us)
        elif delta_t_mode == "time_scaled":
            eff_dt_us = eff_dt_us * float(speed_scale)
        elif delta_t_mode == "constant_mean_delta_t":
            clamped_tmp = eff_dt_us.clamp(min=dt_min_us, max=dt_max_us) * valid_mask.to(torch.float64)
            sample_mean = clamped_tmp.sum(dim=1, keepdim=True) / safe_lengths.unsqueeze(1).to(torch.float64)
            eff_dt_us = torch.where(valid_mask, sample_mean.expand_as(eff_dt_us), torch.zeros_like(eff_dt_us))
        elif delta_t_mode == "shuffled_delta_t":
            gen = torch.Generator(device="cpu")
            if shuffle_seed is not None:
                gen.manual_seed(int(shuffle_seed))
            else:
                gen.manual_seed(0)
            shuffled = eff_dt_us.clone()
            for b in range(batch_size):
                k_b = int(safe_lengths[b].item())
                if k_b > 1:
                    perm = torch.randperm(k_b, generator=gen).to(device=device)
                    shuffled[b, :k_b] = eff_dt_us[b, perm]
            eff_dt_us = shuffled

        clamped_min = int(((eff_dt_us < dt_min_us) & valid_mask).sum().item())
        clamped_max = int(((eff_dt_us > dt_max_us) & valid_mask).sum().item())
        eff_dt_us = eff_dt_us.clamp(min=float(dt_min_us), max=float(dt_max_us))
        eff_dt_us = torch.where(valid_mask, eff_dt_us, torch.zeros_like(eff_dt_us))

    delta_t_sec = (eff_dt_us * 1e-6).to(torch.float32)
    if delta_t_mode == "per_sample_median":
        med_vals = torch.full((batch_size, 1), ref_us, dtype=torch.float64, device=device)
        for b in range(batch_size):
            pos_dt = eff_dt_us[b][valid_mask[b] & (eff_dt_us[b] > 0.0)]
            if pos_dt.numel() > 0:
                med_vals[b, 0] = pos_dt.median().clamp(min=float(dt_min_us))
        delta_t_norm = torch.where(
            valid_mask,
            (eff_dt_us / med_vals).to(torch.float32),
            torch.zeros((batch_size, seq_len), dtype=torch.float32, device=device),
        )
    else:
        delta_t_norm = (delta_t_sec / float(reference_dt_sec)).to(torch.float32)

    return DeltaTInfo(
        delta_t_us=eff_dt_us,
        delta_t_sec=delta_t_sec,
        delta_t_norm=delta_t_norm,
        valid_mask=valid_mask,
        safe_lengths=safe_lengths,
        raw_delta_t_us=raw_dt_us,
        zero_token_samples=zero_token_samples,
        clamped_min_count=clamped_min,
        clamped_max_count=clamped_max,
        initial_dt_mode=initial_dt_mode,
        delta_t_mode=delta_t_mode,
        reference_dt_sec=float(reference_dt_sec),
    )


def apply_padding_state_freeze(
    a_bar: torch.Tensor,
    b_u: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce identity-freeze on padded steps: ``a_bar = 1 + 0j`` and ``b_u = 0 + 0j``."""
    mask_3d = valid_mask.unsqueeze(-1)
    ones = torch.ones_like(a_bar)
    zeros = torch.zeros_like(b_u)
    a_frozen = torch.where(mask_3d, a_bar, ones)
    b_frozen = torch.where(mask_3d, b_u, zeros)
    return a_frozen, b_frozen


def variable_dt_parallel_scan(
    a_bar: torch.Tensor,
    b_u: torch.Tensor,
) -> torch.Tensor:
    """Kogge-Stone parallel linear prefix scan for ``h_k = a_k * h_{k-1} + b_k``.

    Supports time-varying ``a_bar`` of shape ``(B, K, P)`` or ``(K, P)`` and
    forced inputs ``b_u`` of shape ``(B, K, P)`` in ``complex64`` or ``complex128``.
    """
    bsz, t_len, p_dim = b_u.shape
    if a_bar.ndim == 2:
        a = a_bar.unsqueeze(0).expand(bsz, t_len, p_dim).clone()
    elif a_bar.ndim == 3:
        a = a_bar.clone()
    else:
        raise ValueError(f"Expected a_bar of shape (K, P) or (B, K, P), got {tuple(a_bar.shape)}")

    b = b_u.clone()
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


def variable_dt_sequential_recurrence(
    a_bar: torch.Tensor,
    b_u: torch.Tensor,
) -> torch.Tensor:
    """Exact sequential reference recurrence ``h_k = a_k * h_{k-1} + b_k`` with ``h_{-1} = 0``."""
    bsz, t_len, p_dim = b_u.shape
    if a_bar.ndim == 2:
        a_seq = a_bar.unsqueeze(0).expand(bsz, t_len, p_dim)
    else:
        a_seq = a_bar

    h = torch.zeros((bsz, p_dim), dtype=b_u.dtype, device=b_u.device)
    outputs: list[torch.Tensor] = []
    for k in range(t_len):
        h = a_seq[:, k, :] * h + b_u[:, k, :]
        outputs.append(h)
    return torch.stack(outputs, dim=1)


@torch.no_grad()
def check_ssm_numerical_stability(
    a_bar: torch.Tensor,
    b_u: torch.Tensor,
    states: torch.Tensor,
    lam: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Validate finite values, contractivity ``|a_bar| <= 1``, and eigenvalue stability."""
    a_mag = a_bar.abs()
    all_finite = bool(
        torch.isfinite(a_bar.real).all().item()
        and torch.isfinite(a_bar.imag).all().item()
        and torch.isfinite(b_u.real).all().item()
        and torch.isfinite(b_u.imag).all().item()
        and torch.isfinite(states.real).all().item()
        and torch.isfinite(states.imag).all().item()
    )
    max_a_mag = float(a_mag.max().item()) if a_mag.numel() > 0 else 0.0
    min_a_mag = float(a_mag.min().item()) if a_mag.numel() > 0 else 0.0
    eig_neg_real = bool((lam.real < 0.0).all().item()) if lam is not None else True
    return {
        "all_finite": all_finite,
        "max_a_bar_abs": max_a_mag,
        "min_a_bar_abs": min_a_mag,
        "contractive": max_a_mag <= 1.0 + 1e-5,
        "eigenvalues_negative_real": eig_neg_real,
        "max_state_abs": float(states.abs().max().item()) if states.numel() > 0 else 0.0,
    }
