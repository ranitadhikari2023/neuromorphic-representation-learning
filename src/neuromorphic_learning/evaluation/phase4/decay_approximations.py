"""Continuous-time exp(A * dt) decay approximation and Q0.15 contractive quantization (WP4.2 / HV-07)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

SUPPORTED_DECAY_METHODS = ("direct_exp", "uniform_lut", "log1p_lut", "pwl", "radix2_shift")


@dataclass(frozen=True)
class DecayApproximationConfig:
    """Configuration for hardware-friendly continuous-time complex decay approximation."""

    method: str = "log1p_lut"
    lut_size: int = 256
    quantize_bits: int = 16  # Q0.15 signed fixed point for (-1, 1) contractive decays
    dt_min_us: float = 1.0
    dt_max_us: float = 2_000_000.0
    reference_dt_sec: float = 0.01
    enforce_contraction: bool = True

    def __post_init__(self) -> None:
        if self.method not in SUPPORTED_DECAY_METHODS:
            raise ValueError(
                f"Unsupported decay method '{self.method}'. Expected one of {SUPPORTED_DECAY_METHODS}."
            )
        if self.lut_size < 4:
            raise ValueError(f"lut_size must be >= 4, got {self.lut_size}")


def _quantize_decay_qformat(
    a_re: np.ndarray,
    a_im: np.ndarray,
    *,
    quantize_bits: int = 16,
    enforce_contraction: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Quantize complex decay factors to signed fixed point while strictly enforcing |A_bar| <= 1.0."""
    if quantize_bits <= 0:
        return a_re.astype(np.float64), a_im.astype(np.float64), a_re, a_im, 0

    q_scale = float((1 << (quantize_bits - 1)) - 1)  # e.g., 32767 for Q0.15
    q_re = np.clip(np.round(a_re * q_scale), -q_scale, q_scale).astype(np.int64)
    q_im = np.clip(np.round(a_im * q_scale), -q_scale, q_scale).astype(np.int64)

    clamped_count = 0
    if enforce_contraction:
        mag_sq = q_re.astype(np.float64) ** 2 + q_im.astype(np.float64) ** 2
        limit_sq = q_scale ** 2
        over = mag_sq > limit_sq
        if np.any(over):
            clamped_count = int(np.sum(over))
            # Contract toward zero (floor) so |A_bar_quant| <= 1.0 strictly holds
            mag = np.sqrt(mag_sq[over])
            factor = (q_scale - 1e-6) / mag
            q_re_over = np.trunc(q_re[over].astype(np.float64) * factor).astype(np.int64)
            q_im_over = np.trunc(q_im[over].astype(np.float64) * factor).astype(np.int64)
            q_re[over] = q_re_over
            q_im[over] = q_im_over

    f_re = q_re.astype(np.float64) / q_scale
    f_im = q_im.astype(np.float64) / q_scale
    return f_re, f_im, q_re, q_im, clamped_count


def build_decay_lut(
    lam_real: np.ndarray,
    lam_imag: np.ndarray,
    dt_scale: np.ndarray,
    cfg: DecayApproximationConfig,
) -> dict[str, Any]:
    """Precompute per-state decay LUT tables for ``uniform_lut``, ``log1p_lut``, or ``pwl``."""
    p_dim = int(lam_real.shape[0])
    n_lut = int(cfg.lut_size)
    dt_min_ms = cfg.dt_min_us / 1000.0
    dt_max_ms = cfg.dt_max_us / 1000.0

    if cfg.method == "uniform_lut":
        grid_ms = np.linspace(dt_min_ms, dt_max_ms, n_lut, dtype=np.float64)
        grid_coord = grid_ms
    else:
        u_min = math.log1p(dt_min_ms)
        u_max = math.log1p(dt_max_ms)
        grid_coord = np.linspace(u_min, u_max, n_lut, dtype=np.float64)
        grid_ms = np.expm1(grid_coord)

    dt_norm_grid = (grid_ms * 1e-3) / cfg.reference_dt_sec  # (N,)
    dt_eff = dt_norm_grid[:, None] * dt_scale[None, :]  # (N, P)
    mag = np.exp(lam_real[None, :] * dt_eff)
    theta = lam_imag[None, :] * dt_eff
    a_re = mag * np.cos(theta)
    a_im = mag * np.sin(theta)

    f_re, f_im, q_re, q_im, clamped = _quantize_decay_qformat(
        a_re,
        a_im,
        quantize_bits=cfg.quantize_bits,
        enforce_contraction=cfg.enforce_contraction,
    )
    bytes_per_entry = max(1, (cfg.quantize_bits + 7) // 8) * 2  # real + imag
    return {
        "method": cfg.method,
        "lut_size": n_lut,
        "state_dim": p_dim,
        "grid_coord": grid_coord,
        "coord_min": float(grid_coord[0]),
        "coord_max": float(grid_coord[-1]),
        "table_re_float": f_re,
        "table_im_float": f_im,
        "table_re_int": q_re,
        "table_im_int": q_im,
        "contraction_clamped_entries": clamped,
        "lut_memory_bytes": int(n_lut * p_dim * bytes_per_entry),
    }


def compute_quantized_decay(
    lam_real: np.ndarray,
    lam_imag: np.ndarray,
    dt_scale: np.ndarray,
    delta_t_us: np.ndarray,
    cfg: DecayApproximationConfig,
    *,
    lut_bundle: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Evaluate ``exp(lam * dt_eff)`` using the selected hardware approximation method.

    Args:
        lam_real: ``(P,)`` negative real eigenvalues.
        lam_imag: ``(P,)`` imaginary eigenvalue parts.
        dt_scale: ``(P,)`` positive timescale multipliers.
        delta_t_us: ``(...,)`` inter-token intervals in microseconds.
        cfg: Decay approximation settings.

    Returns:
        ``(a_re, a_im, metadata)`` with shape ``(..., P)`` and strict ``|A_bar| <= 1.0``.
    """
    dt_clamped_us = np.clip(delta_t_us.astype(np.float64), cfg.dt_min_us, cfg.dt_max_us)
    dt_norm = (dt_clamped_us * 1e-6) / cfg.reference_dt_sec
    dt_eff = dt_norm[..., None] * dt_scale.reshape((1,) * dt_norm.ndim + (-1,))

    lut_bytes = 0
    clamped_count = 0

    if cfg.method == "direct_exp":
        mag = np.exp(lam_real * dt_eff)
        theta = lam_imag * dt_eff
        raw_re = mag * np.cos(theta)
        raw_im = mag * np.sin(theta)
        f_re, f_im, _, _, clamped_count = _quantize_decay_qformat(
            raw_re, raw_im, quantize_bits=cfg.quantize_bits, enforce_contraction=cfg.enforce_contraction
        )
        return f_re, f_im, {"lut_memory_bytes": 0, "contraction_clamped": clamped_count}

    if cfg.method == "radix2_shift":
        # Magnitude approximated by 2^{-m} where m = round(-Re(lam)*dt_eff / ln(2))
        neg_log2 = (-lam_real * dt_eff) / math.log(2.0)
        shifts = np.clip(np.round(neg_log2), 0.0, 30.0)
        mag = np.ldexp(np.ones_like(shifts), -shifts.astype(np.int32))
        # Quantized phase rotation (256-entry trig or Q0.15 unit circle)
        theta = lam_imag * dt_eff
        raw_re = mag * np.cos(theta)
        raw_im = mag * np.sin(theta)
        f_re, f_im, _, _, clamped_count = _quantize_decay_qformat(
            raw_re, raw_im, quantize_bits=cfg.quantize_bits, enforce_contraction=cfg.enforce_contraction
        )
        return f_re, f_im, {"lut_memory_bytes": 0, "contraction_clamped": clamped_count}

    bundle = lut_bundle or build_decay_lut(lam_real, lam_imag, dt_scale, cfg)
    lut_bytes = int(bundle["lut_memory_bytes"])
    n_lut = int(bundle["lut_size"])
    c_min = float(bundle["coord_min"])
    c_max = float(bundle["coord_max"])
    t_re = bundle["table_re_float"]  # (N, P)
    t_im = bundle["table_im_float"]  # (N, P)

    if cfg.method == "uniform_lut":
        coord = dt_clamped_us / 1000.0
    else:
        coord = np.log1p(dt_clamped_us / 1000.0)

    pos = np.clip((coord - c_min) / max(1e-12, c_max - c_min), 0.0, 1.0) * (n_lut - 1)

    if cfg.method in ("uniform_lut", "log1p_lut"):
        idx = np.clip(np.round(pos).astype(np.int64), 0, n_lut - 1)
        f_re = t_re[idx]
        f_im = t_im[idx]
        return f_re, f_im, {
            "lut_memory_bytes": lut_bytes,
            "contraction_clamped": int(bundle["contraction_clamped_entries"]),
        }

    # Piecewise-linear interpolation ("pwl")
    idx_lo = np.clip(np.floor(pos).astype(np.int64), 0, n_lut - 1)
    idx_hi = np.clip(idx_lo + 1, 0, n_lut - 1)
    frac = (pos - idx_lo)[..., None]
    interp_re = (1.0 - frac) * t_re[idx_lo] + frac * t_re[idx_hi]
    interp_im = (1.0 - frac) * t_im[idx_lo] + frac * t_im[idx_hi]
    f_re, f_im, _, _, clamped_count = _quantize_decay_qformat(
        interp_re, interp_im, quantize_bits=cfg.quantize_bits, enforce_contraction=cfg.enforce_contraction
    )
    return f_re, f_im, {
        "lut_memory_bytes": lut_bytes,
        "contraction_clamped": clamped_count,
    }


def benchmark_decay_methods(
    lam_real: np.ndarray,
    lam_imag: np.ndarray,
    dt_scale: np.ndarray,
    delta_t_us: np.ndarray,
    *,
    methods: tuple[str, ...] = SUPPORTED_DECAY_METHODS,
    lut_sizes: tuple[int, ...] = (64, 128, 256, 512),
    quantize_bits: int = 16,
    timing_reps: int = 50,
) -> list[dict[str, Any]]:
    """Benchmark approximation error, contraction safety, LUT memory, and latency across methods."""
    dt_clamped = np.clip(delta_t_us.astype(np.float64), 1.0, 2_000_000.0)
    dt_norm = (dt_clamped * 1e-6) / 0.01
    dt_eff = dt_norm[..., None] * dt_scale.reshape((1,) * dt_norm.ndim + (-1,))
    mag_ref = np.exp(lam_real * dt_eff)
    theta_ref = lam_imag * dt_eff
    ref_re = mag_ref * np.cos(theta_ref)
    ref_im = mag_ref * np.sin(theta_ref)
    ref_cpx = ref_re + 1j * ref_im

    n_tokens = max(1, int(delta_t_us.size))
    results: list[dict[str, Any]] = []

    for method in methods:
        sizes = (0,) if method in ("direct_exp", "radix2_shift") else lut_sizes
        for lut_sz in sizes:
            cfg = DecayApproximationConfig(
                method=method,
                lut_size=max(4, int(lut_sz)) if lut_sz > 0 else 256,
                quantize_bits=quantize_bits,
                enforce_contraction=True,
            )
            bundle = (
                None
                if method in ("direct_exp", "radix2_shift")
                else build_decay_lut(lam_real, lam_imag, dt_scale, cfg)
            )
            # Warmup
            for _ in range(5):
                _ = compute_quantized_decay(lam_real, lam_imag, dt_scale, delta_t_us, cfg, lut_bundle=bundle)
            t0 = time.perf_counter()
            approx_re, approx_im, meta = compute_quantized_decay(
                lam_real, lam_imag, dt_scale, delta_t_us, cfg, lut_bundle=bundle
            )
            for _ in range(timing_reps - 1):
                _ = compute_quantized_decay(lam_real, lam_imag, dt_scale, delta_t_us, cfg, lut_bundle=bundle)
            elapsed_us = ((time.perf_counter() - t0) / timing_reps) * 1e6

            approx_cpx = approx_re + 1j * approx_im
            err = np.abs(approx_cpx - ref_cpx)
            max_mag = float(np.max(np.abs(approx_cpx)))
            results.append(
                {
                    "method": method,
                    "lut_size": int(lut_sz),
                    "quantize_bits": int(quantize_bits),
                    "max_decay_error": float(np.max(err)),
                    "mean_decay_error": float(np.mean(err)),
                    "rmse_decay_error": float(np.sqrt(np.mean(err**2))),
                    "max_a_bar_abs": max_mag,
                    "contraction_satisfied": bool(max_mag <= 1.0 + 1e-9),
                    "contraction_clamped_entries": int(meta["contraction_clamped"]),
                    "lut_memory_bytes": int(meta["lut_memory_bytes"]),
                    "latency_us_per_token": float(elapsed_us / n_tokens),
                }
            )
    return results
