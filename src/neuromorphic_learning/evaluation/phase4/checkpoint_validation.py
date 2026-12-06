"""Stage A checkpoint integrity, SHA-256 verification, and calibrated tokenizer loader."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.data.datasets.phase3.token_cache import FrozenTokenBatch
from neuromorphic_learning.models.base import BaseSequenceModel, TimestampedSequenceModel
from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.tokenization.base import BaseEventTokenizer
from neuromorphic_learning.tokenization.graded import (
    GradedQuantizer,
    GradedSpikeTokenizer,
    calibrate_graded_quantizers,
    has_calibrated_graded_quantizers,
    iter_graded_quantizers,
    set_graded_quantizer_static_eval,
)
from neuromorphic_learning.tokenization.registry import build_tokenizer

DEFAULT_CALIBRATED_THRESHOLDS_PATH = Path("configs/phase-2/tokenizer/sigma_delta_calibrated.json")
_GRADED_BUFFER_NAMES = ("static_amax", "static_x_min", "static_x_max", "static_calibrated")


def _is_graded_quantizer_buffer_key(key: str) -> bool:
    return key in _GRADED_BUFFER_NAMES or any(key.endswith(f".{buf}") for buf in _GRADED_BUFFER_NAMES)


def _extract_quantizer_snapshot(quantizers: list[tuple[str, GradedQuantizer]]) -> dict[str, dict[str, Any]]:
    snap: dict[str, dict[str, Any]] = {}
    for name, q in quantizers:
        entry: dict[str, Any] = {
            "bits": q.bits,
            "symmetric": q.symmetric,
            "static_calibrated": q.is_calibrated,
            "static_amax": float(q.static_amax.item()),
            "static_x_min": float(q.static_x_min.item()),
            "static_x_max": float(q.static_x_max.item()),
        }
        if q.is_calibrated:
            amax_val = float(q.static_amax.item())
            if not math.isfinite(amax_val) or amax_val <= 0.0:
                raise ValueError(f"Invalid calibrated static_amax={amax_val!r} on quantizer '{name}'")
            if float(q.static_x_max.item()) < float(q.static_x_min.item()):
                raise ValueError(
                    f"Invalid asymmetric calibrated bounds on quantizer '{name}': "
                    f"x_min={q.static_x_min.item()}, x_max={q.static_x_max.item()}"
                )
            entry["static_scale"] = q.get_static_scale()
        snap[name] = entry
    return snap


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
    require_static_calibration: bool = False,
    allow_legacy_uncalibrated: bool = True,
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
    if unexpected_keys:
        raise ValueError(
            f"State dict key mismatch for {ckpt_p}: missing={missing_keys}, unexpected={unexpected_keys}"
        )

    non_quantizer_missing = [k for k in missing_keys if not _is_graded_quantizer_buffer_key(k)]
    if non_quantizer_missing:
        raise ValueError(
            f"State dict key mismatch for {ckpt_p}: missing={missing_keys}, unexpected={unexpected_keys}"
        )

    legacy_missing_buffers = bool(missing_keys)
    if legacy_missing_buffers:
        if require_static_calibration or not allow_legacy_uncalibrated:
            raise ValueError(
                f"Legacy checkpoint {ckpt_p} is missing static GradedQuantizer calibration buffers "
                f"({missing_keys}). Run calibrate_and_save_checkpoint(...) on the validation split."
            )
        model.load_state_dict(sd, strict=False)
    else:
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

    has_tokenizer_sd = "tokenizer_state_dict" in ckpt
    if has_tokenizer_sd:
        tok_sd = ckpt["tokenizer_state_dict"]
        tok_finite, tok_non_finite = _check_all_tensors_finite(tok_sd)
        if not tok_finite:
            raise ValueError(
                f"Checkpoint {ckpt_p} tokenizer_state_dict contains non-finite tensors: {tok_non_finite}"
            )
        tok_expected = set(tokenizer.state_dict().keys())
        tok_actual = set(tok_sd.keys())
        if tok_expected != tok_actual:
            raise ValueError(
                f"Tokenizer state dict key mismatch for {ckpt_p}: "
                f"missing={sorted(tok_expected - tok_actual)}, "
                f"unexpected={sorted(tok_actual - tok_expected)}"
            )
        tokenizer.load_state_dict(tok_sd, strict=True)

    model_quantizers = iter_graded_quantizers(model)
    tok_quantizers = iter_graded_quantizers(tokenizer)
    model_cal_ok = has_calibrated_graded_quantizers(model)
    tok_cal_ok = has_calibrated_graded_quantizers(tokenizer)

    if require_static_calibration and not (model_cal_ok and tok_cal_ok):
        raise ValueError(
            f"Checkpoint {ckpt_p} lacks calibrated static GradedQuantizer buffers "
            f"(model_calibrated={model_cal_ok}, tokenizer_calibrated={tok_cal_ok}). "
            "Run calibrate_and_save_checkpoint(...) on the validation split."
        )

    if model_quantizers and model_cal_ok:
        set_graded_quantizer_static_eval(model, True)
    if tok_quantizers and tok_cal_ok:
        set_graded_quantizer_static_eval(tokenizer, True)

    model_q_snap = _extract_quantizer_snapshot(model_quantizers)
    tok_q_snap = _extract_quantizer_snapshot(tok_quantizers)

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
        "state_dict_key_parity": len(missing_keys) == 0 and len(unexpected_keys) == 0,
        "learned_state_dict_key_parity": True,
        "legacy_uncalibrated_checkpoint": legacy_missing_buffers,
        "has_tokenizer_state_dict": has_tokenizer_sd,
        "model_graded_quantizers_calibrated": model_cal_ok if model_quantizers else None,
        "tokenizer_graded_quantizers_calibrated": tok_cal_ok if tok_quantizers else None,
        "graded_quantizer_static_calibrated": bool(
            (len(model_quantizers) + len(tok_quantizers) > 0) and model_cal_ok and tok_cal_ok
        ),
        "calibrated_static_scales": {
            "tokenizer": tok_q_snap,
            "model": model_q_snap,
        },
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


@torch.no_grad()
def calibrate_and_save_checkpoint(
    source_checkpoint_path: str | Path,
    output_checkpoint_path: str | Path,
    val_dataloader: Any,
    *,
    input_dim: int = 700,
    num_classes: int = 20,
    expected_model_overrides: dict[str, Any] | None = None,
    expected_budget: int | None = None,
    expected_graded_bits: int | None = None,
    calibrated_path: str | Path = DEFAULT_CALIBRATED_THRESHOLDS_PATH,
    calibration_device: str = "cpu",
    max_tokens: int = 256,
    calibration_split_name: str = "validation_only",
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Calibrate static GradedQuantizer buffers on validation data and persist a new checkpoint."""
    src_p = Path(source_checkpoint_path)
    out_p = Path(output_checkpoint_path)
    if src_p.resolve() == out_p.resolve() and not allow_overwrite:
        raise ValueError(
            "Refusing to overwrite source checkpoint in-place unless allow_overwrite=True."
        )

    src_ckpt = torch.load(src_p, map_location="cpu", weights_only=False)
    model, tokenizer, src_ver = load_and_verify_checkpoint(
        src_p,
        input_dim=input_dim,
        num_classes=num_classes,
        expected_model_overrides=expected_model_overrides,
        expected_budget=expected_budget,
        expected_graded_bits=expected_graded_bits,
        calibrated_path=calibrated_path,
        require_static_calibration=False,
        allow_legacy_uncalibrated=True,
    )

    dev = torch.device(calibration_device)
    model.eval().to(dev)
    tokenizer.eval().to(dev)

    def _forward_step(batch: Any) -> Any:
        seq_model = cast(BaseSequenceModel, model)
        if isinstance(batch, RawEventBatch):
            raw_dev = batch.to(dev)
            tok_out = tokenizer(raw_dev, max_tokens=max_tokens)
            safe_l = tok_out.token_lengths.clamp(min=1, max=max(1, int(tok_out.tokens.shape[1])))
            if getattr(model, "supports_timestamps", False):
                return cast(TimestampedSequenceModel, model).forward_with_stats(
                    tok_out.tokens,
                    lengths=safe_l,
                    timestamps_us=tok_out.token_timestamps_us,
                    durations_us=tok_out.sample_durations_us,
                )
            return seq_model.forward_with_stats(tok_out.tokens, lengths=safe_l)
        if isinstance(batch, FrozenTokenBatch):
            tok_dev = batch.to(dev)
            safe_l = tok_dev.token_lengths.clamp(min=1, max=max(1, int(tok_dev.tokens.shape[1])))
            if getattr(model, "supports_timestamps", False):
                return cast(TimestampedSequenceModel, model).forward_with_stats(
                    tok_dev.tokens,
                    lengths=safe_l,
                    timestamps_us=tok_dev.token_timestamps_us,
                    durations_us=tok_dev.sample_durations_us,
                )
            return seq_model.forward_with_stats(tok_dev.tokens, lengths=safe_l)
        x, _, lengths = batch
        return seq_model.forward_with_stats(x.to(dev), lengths=lengths.to(dev))

    cal_stats = calibrate_graded_quantizers(
        (tokenizer, model),
        val_dataloader,
        _forward_step,
        require_static_eval=True,
    )

    model.cpu()
    tokenizer.cpu()

    # Verify learned weights/buffers from source checkpoint are bit-for-bit unchanged.
    new_sd = model.state_dict()
    src_sd = src_ckpt["model_state_dict"]
    for key, src_tensor in src_sd.items():
        if _is_graded_quantizer_buffer_key(key):
            continue
        if isinstance(src_tensor, torch.Tensor) and not torch.equal(new_sd[key], src_tensor):
            raise RuntimeError(f"Calibration altered non-quantizer state tensor '{key}'!")

    cal_meta = {
        "calibration_split": calibration_split_name,
        "calibration_device": str(dev),
        "max_tokens": int(max_tokens),
        "source_checkpoint_path": str(src_p),
        "source_checkpoint_sha256": src_ver["checkpoint_sha256"],
        "quantizers": cal_stats,
    }

    out_payload: dict[str, Any] = {
        "epoch": src_ckpt.get("epoch", -1),
        "model_state_dict": new_sd,
        "tokenizer_state_dict": tokenizer.state_dict(),
        "best_val_acc": src_ckpt.get("best_val_acc", -1.0),
        "config": src_ckpt["config"],
        "seed": src_ckpt.get("seed", -1),
        "graded_quantizer_calibration": cal_meta,
    }
    if "optimizer_state_dict" in src_ckpt:
        out_payload["optimizer_state_dict"] = src_ckpt["optimizer_state_dict"]

    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_p)

    return {
        "source_checkpoint_path": str(src_p),
        "source_checkpoint_sha256": src_ver["checkpoint_sha256"],
        "output_checkpoint_path": str(out_p),
        "output_checkpoint_sha256": sha256_file(out_p),
        "weights_identical_to_source": True,
        "calibration": cal_meta,
    }
