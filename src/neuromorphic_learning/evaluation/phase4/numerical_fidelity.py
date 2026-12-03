"""Numerical fidelity comparison chain (FP32 -> Fixed-Point SW -> Simulator -> Hardware)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_weight_sqnr_db(fp32_arr: np.ndarray, quant_arr: np.ndarray) -> dict[str, float]:
    """Compute Signal-to-Quantization-Noise Ratio (dB) and max absolute error."""
    fp = fp32_arr.astype(np.float64)
    qa = quant_arr.astype(np.float64)
    err = fp - qa
    sig_power = float(np.mean(fp**2)) if fp.size else 0.0
    noise_power = float(np.mean(err**2)) if err.size else 0.0
    sqnr = 10.0 * math.log10(max(sig_power, 1e-16) / max(noise_power, 1e-16))
    return {
        "sqnr_db": float(sqnr),
        "max_abs_err": float(np.max(np.abs(err))) if err.size else 0.0,
        "mae": float(np.mean(np.abs(err))) if err.size else 0.0,
    }


def compute_fidelity_metrics(
    *,
    y_true: np.ndarray,
    fp32_logits: np.ndarray,
    test_logits: np.ndarray,
    fp32_states: list[np.ndarray] | None = None,
    test_states: list[np.ndarray] | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute end-to-end classification and numerical fidelity metrics against FP32 reference."""
    y_t = y_true.astype(np.int64)
    fp_l = fp32_logits.astype(np.float64)
    ts_l = test_logits.astype(np.float64)

    fp_preds = np.argmax(fp_l, axis=-1)
    ts_preds = np.argmax(ts_l, axis=-1)

    fp_acc = float(np.mean(fp_preds == y_t))
    ts_acc = float(np.mean(ts_preds == y_t))
    delta_pp = (ts_acc - fp_acc) * 100.0
    retention_pct = 100.0 * ts_acc / max(fp_acc, 1e-12)
    agreement_pct = 100.0 * float(np.mean(fp_preds == ts_preds))

    diff = ts_l - fp_l
    logit_mae = float(np.mean(np.abs(diff)))
    logit_linf = float(np.max(np.abs(diff)))

    # Per-sample cosine similarity of logit vectors
    fp_norms = np.linalg.norm(fp_l, axis=-1)
    ts_norms = np.linalg.norm(ts_l, axis=-1)
    denom = np.maximum(fp_norms * ts_norms, 1e-12)
    cos_sims = np.sum(fp_l * ts_l, axis=-1) / denom
    logit_cos_mean = float(np.mean(cos_sims))
    logit_cos_min = float(np.min(cos_sims))

    state_rel_l2_by_layer: list[float] = []
    if fp32_states is not None and test_states is not None:
        for h_fp, h_ts in zip(fp32_states, test_states, strict=False):
            if valid_mask is not None:
                m = valid_mask[..., None]
                d = (h_ts - h_fp) * m
                r = h_fp * m
            else:
                d = h_ts - h_fp
                r = h_fp
            num = float(np.linalg.norm(d))
            den = max(float(np.linalg.norm(r)), 1e-12)
            state_rel_l2_by_layer.append(num / den)

    return {
        "num_samples": int(y_t.size),
        "fp32_accuracy": fp_acc,
        "target_accuracy": ts_acc,
        "delta_accuracy_pp": float(delta_pp),
        "retention_pct": float(retention_pct),
        "prediction_agreement_pct": float(agreement_pct),
        "logit_mae": logit_mae,
        "logit_linf_error": logit_linf,
        "logit_cosine_similarity_mean": logit_cos_mean,
        "logit_cosine_similarity_min": logit_cos_min,
        "state_relative_l2_error_by_layer": state_rel_l2_by_layer,
        "state_relative_l2_error_mean": (
            float(np.mean(state_rel_l2_by_layer)) if state_rel_l2_by_layer else None
        ),
    }
