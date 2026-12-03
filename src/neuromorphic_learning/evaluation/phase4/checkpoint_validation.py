"""Stage A checkpoint integrity, SHA-256 verification, and calibrated tokenizer loader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.tokenization.base import BaseEventTokenizer
from neuromorphic_learning.tokenization.graded import GradedSpikeTokenizer
from neuromorphic_learning.tokenization.registry import build_tokenizer

DEFAULT_CALIBRATED_THRESHOLDS_PATH = Path("configs/phase-2/tokenizer/sigma_delta_calibrated.json")


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_calibrated_sigma_delta(
    budget: int = 64,
    *,
    graded_bits: int | None = None,
    calibrated_path: str | Path = DEFAULT_CALIBRATED_THRESHOLDS_PATH,
    input_channels: int = 700,
) -> tuple[BaseEventTokenizer, float, dict[str, Any]]:
    """Instantiate SigmaDelta or GradedSigmaDelta using the exact Phase 2 calibrated threshold."""
    cal_p = Path(calibrated_path)
    cal_data = json.loads(cal_p.read_text(encoding="utf-8"))
    budget_key = str(int(budget))
    if budget_key not in cal_data["budgets"]:
        raise KeyError(f"Budget K={budget} not found in {cal_p}")
    entry = cal_data["budgets"][budget_key]
    theta = float(entry["calibrated_threshold"])

    resolved_token_dim = (
        int(cal_data.get("token_dim", input_channels)) if int(input_channels) == 700 else int(input_channels)
    )
    base_cfg = {
        "tokenizer": {
            "name": "sigma_delta",
            "token_dim": resolved_token_dim,
            "threshold": theta,
            "norm_type": str(cal_data.get("norm_type", "l1")),
            "tau_r_us": cal_data.get("tau_r_us"),
            "step_us": float(cal_data.get("step_us", 500.0)),
            "reset_mode": "soft_reset",
            "binary_output": graded_bits is None,
            "max_tokens": 256,
            "learnable_proj": False,
        }
    }
    base_tok = build_tokenizer(base_cfg, num_channels=input_channels)
    if graded_bits is not None:
        tok: BaseEventTokenizer = GradedSpikeTokenizer(
            base_tokenizer=base_tok,
            payload_bits=int(graded_bits),
            symmetric=True,
            qat_enabled=True,
        )
    else:
        tok = base_tok

    tok.eval()
    for param in tok.parameters():
        param.requires_grad_(False)
    return tok, theta, dict(entry)


def _check_all_tensors_finite(state_dict: dict[str, Any]) -> tuple[bool, list[str]]:
    non_finite: list[str] = []
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and (v.is_floating_point() or v.is_complex()):
            if v.is_complex():
                ok = bool(torch.isfinite(v.real).all().item() and torch.isfinite(v.imag).all().item())
            else:
                ok = bool(torch.isfinite(v).all().item())
            if not ok:
                non_finite.append(k)
    return len(non_finite) == 0, non_finite


def load_and_verify_checkpoint(
    checkpoint_path: str | Path,
    *,
    input_dim: int = 700,
    num_classes: int = 20,
    expected_model_overrides: dict[str, Any] | None = None,
    expected_budget: int | None = None,
    expected_graded_bits: int | None = None,
    calibrated_path: str | Path = DEFAULT_CALIBRATED_THRESHOLDS_PATH,
) -> tuple[nn.Module, BaseEventTokenizer, dict[str, Any]]:
    """Load checkpoint on CPU, verify integrity, freeze parameters, and build calibrated tokenizer."""
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    ckpt_sha = sha256_file(ckpt_p)
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if "model_state_dict" not in ckpt or "config" not in ckpt:
        raise ValueError(f"Checkpoint missing required keys ('model_state_dict', 'config'): {ckpt_p}")

    cfg = dict(ckpt["config"])
    model_cfg = dict(cfg.get("model", {}))
    if expected_model_overrides:
        for k, v in expected_model_overrides.items():
            actual = model_cfg.get(k)
            if actual != v:
                raise ValueError(
                    f"Checkpoint {ckpt_p} mismatch on model.{k}: expected {v!r}, got {actual!r}"
                )

    sd = ckpt["model_state_dict"]
    is_finite, non_finite_keys = _check_all_tensors_finite(sd)
    if not is_finite:
        raise ValueError(f"Checkpoint {ckpt_p} contains non-finite tensors: {non_finite_keys}")

    model = build_model(cfg, input_dim=input_dim, num_classes=num_classes)
    expected_keys = set(model.state_dict().keys())
    actual_keys = set(sd.keys())
    missing_keys = sorted(expected_keys - actual_keys)
    unexpected_keys = sorted(actual_keys - expected_keys)
    if missing_keys or unexpected_keys:
        raise ValueError(
            f"State dict key mismatch for {ckpt_p}: missing={missing_keys}, unexpected={unexpected_keys}"
        )

    model.load_state_dict(sd, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    # Resolve tokenizer threshold strictly from calibrated JSON when SigmaDelta-based
    tok_cfg = dict(cfg.get("tokenizer", {}))
    budget = int(expected_budget or tok_cfg.get("target_tokens", 64))
    graded_bits = expected_graded_bits
    if graded_bits is None and tok_cfg.get("name") in ("graded_spike", "graded"):
        graded_bits = int(tok_cfg.get("payload_bits", 8))

    tokenizer, calibrated_theta, cal_entry = load_calibrated_sigma_delta(
        budget=budget,
        graded_bits=graded_bits,
        calibrated_path=calibrated_path,
        input_channels=input_dim,
    )

    resolved_thresh_in_ckpt = tok_cfg.get("threshold")
    if resolved_thresh_in_ckpt is None and isinstance(tok_cfg.get("base_tokenizer"), dict):
        resolved_thresh_in_ckpt = tok_cfg["base_tokenizer"].get("threshold")

    verification = {
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": ckpt_sha,
        "epoch": int(ckpt.get("epoch", -1)),
        "seed": int(ckpt.get("seed", cfg.get("reproducibility", {}).get("seed", -1))),
        "best_val_acc": float(ckpt.get("best_val_acc", -1.0)),
        "all_tensors_finite": is_finite,
        "state_dict_key_count": len(sd),
        "state_dict_key_parity": True,
        "frozen_eval_mode": not model.training,
        "all_requires_grad_false": all(not p.requires_grad for p in model.parameters()),
        "model_config": model_cfg,
        "tokenizer_budget": budget,
        "tokenizer_graded_bits": graded_bits,
        "calibrated_threshold": calibrated_theta,
        "checkpoint_config_threshold_field": resolved_thresh_in_ckpt,
        "threshold_override_applied": resolved_thresh_in_ckpt != calibrated_theta,
        "calibration_reference": cal_entry,
    }
    return model, tokenizer, verification
