"""Graded-spike payload quantization and QAT wrapper (WP6)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, cast

import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.tokens import TokenizationOutput
from neuromorphic_learning.tokenization.base import BaseEventTokenizer


class _BinaryOutputTokenizer(Protocol):
    binary_output: bool
    is_graded: bool


class _EmitOvershootTokenizer(Protocol):
    emit_overshoot: bool
    is_graded: bool


class GradedQuantizer(nn.Module):
    """Straight-Through Estimator (STE) fake-quantizer for multi-bit graded spike payloads.

    Strictly preserves event sparsity: zero-valued entries remain exact ``0.0``
    so graded payloads never convert silent channels into dense MACs.

    In training mode (``self.training == True``), dynamic per-batch ``amax``
    (or ``amin``/``amax`` when asymmetric) is computed to preserve QAT gradient
    flow. In evaluation mode (``self.training == False``), calibrated static
    scale buffers are used when available, eliminating per-batch ``amax``
    dependence and CPU/CUDA tie-break drift.
    """

    static_amax: torch.Tensor
    static_x_min: torch.Tensor
    static_x_max: torch.Tensor
    static_calibrated: torch.Tensor

    def __init__(
        self,
        bits: int = 8,
        symmetric: bool = True,
        *,
        require_static_eval: bool = False,
    ) -> None:
        super().__init__()
        if bits not in (8, 16):
            raise ValueError(f"GradedQuantizer supports bits in {{8, 16}}, got {bits}")
        self.bits = int(bits)
        self.symmetric = bool(symmetric)
        self.require_static_eval = bool(require_static_eval)

        self.register_buffer("static_amax", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("static_x_min", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("static_x_max", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("static_calibrated", torch.tensor(False, dtype=torch.bool))

        self._calibrating: bool = False
        self._calibration_passthrough: bool = False
        self._calib_amax: float | None = None
        self._calib_x_min: float | None = None
        self._calib_x_max: float | None = None
        self._calib_batches: int = 0

    @property
    def is_calibrated(self) -> bool:
        """Return whether valid static calibration buffers are populated."""
        return bool(self.static_calibrated.item())

    def set_require_static_eval(self, required: bool = True) -> None:
        """Enable or disable strict enforcement of static scales in eval mode."""
        self.require_static_eval = bool(required)

    def clear_static_calibration(self) -> None:
        """Reset persisted static calibration buffers to an uncalibrated state."""
        self.static_amax.zero_()
        self.static_x_min.zero_()
        self.static_x_max.zero_()
        self.static_calibrated.fill_(False)

    def set_static_calibration(
        self,
        *,
        amax: float | None = None,
        x_min: float | None = None,
        x_max: float | None = None,
    ) -> None:
        """Manually set and validate persisted static calibration buffers."""
        if self.symmetric:
            if amax is None:
                raise ValueError("Symmetric GradedQuantizer requires 'amax' for static calibration.")
            amax_f = float(amax)
            if not math.isfinite(amax_f) or amax_f <= 0.0:
                raise ValueError(f"Static amax must be finite and > 0, got {amax!r}")
            clamped = max(amax_f, 1e-6)
            self.static_amax.fill_(clamped)
            self.static_x_min.fill_(-clamped)
            self.static_x_max.fill_(clamped)
        else:
            if x_min is None or x_max is None:
                raise ValueError("Asymmetric GradedQuantizer requires both 'x_min' and 'x_max'.")
            min_f = float(x_min)
            max_f = float(x_max)
            if not (math.isfinite(min_f) and math.isfinite(max_f)) or max_f < min_f:
                raise ValueError(
                    f"Static asymmetric bounds must be finite with x_max >= x_min, got ({x_min!r}, {x_max!r})"
                )
            self.static_x_min.fill_(min_f)
            self.static_x_max.fill_(max_f)
            self.static_amax.fill_(max(abs(min_f), abs(max_f), 1e-6))
        self.static_calibrated.fill_(True)

    def get_static_scale(self) -> float:
        """Return the effective scalar quantization step size from static buffers."""
        if not self.is_calibrated:
            raise RuntimeError("GradedQuantizer has no static calibration available.")
        if self.symmetric:
            qmax = float((1 << (self.bits - 1)) - 1)
            return float(max(float(self.static_amax.item()), 1e-6) / qmax)
        qmax = float((1 << self.bits) - 1)
        span = max(float(self.static_x_max.item()) - float(self.static_x_min.item()), 1e-6)
        return float(span / qmax)

    def begin_calibration(self) -> None:
        """Start collecting activation range statistics across validation batches."""
        self._calibrating = True
        self._calibration_passthrough = False
        self._calib_amax = None
        self._calib_x_min = None
        self._calib_x_max = None
        self._calib_batches = 0

    def _observe_calibration_batch(self, x: torch.Tensor) -> None:
        if not x.is_floating_point() or x.numel() == 0:
            return
        self._calib_batches += 1
        nonzero_mask = x != 0
        if not bool(nonzero_mask.any().item()):
            return
        if self.symmetric:
            batch_amax = float(x.detach().abs().amax().item())
            if not math.isfinite(batch_amax):
                raise ValueError(f"Non-finite activation amax encountered during calibration: {batch_amax}")
            self._calib_amax = batch_amax if self._calib_amax is None else max(self._calib_amax, batch_amax)
        else:
            x_nz = x.detach()[nonzero_mask]
            b_min = float(x_nz.amin().item())
            b_max = float(x_nz.amax().item())
            if not (math.isfinite(b_min) and math.isfinite(b_max)):
                raise ValueError(f"Non-finite activation bounds encountered during calibration: ({b_min}, {b_max})")
            self._calib_x_min = b_min if self._calib_x_min is None else min(self._calib_x_min, b_min)
            self._calib_x_max = b_max if self._calib_x_max is None else max(self._calib_x_max, b_max)

    def end_calibration(self) -> dict[str, Any]:
        """Finalize validation statistics into persistent registered buffers."""
        self._calibrating = False
        self._calibration_passthrough = False
        if self._calib_batches == 0:
            raise RuntimeError("No activations were observed during GradedQuantizer calibration.")
        if self.symmetric:
            amax_val = max(self._calib_amax if self._calib_amax is not None else 1e-6, 1e-6)
            self.set_static_calibration(amax=amax_val)
        else:
            x_min_val = self._calib_x_min if self._calib_x_min is not None else 0.0
            x_max_val = self._calib_x_max if self._calib_x_max is not None else 1e-6
            self.set_static_calibration(x_min=x_min_val, x_max=x_max_val)
        return {
            "bits": self.bits,
            "symmetric": self.symmetric,
            "static_amax": float(self.static_amax.item()),
            "static_x_min": float(self.static_x_min.item()),
            "static_x_max": float(self.static_x_max.item()),
            "static_scale": self.get_static_scale(),
            "static_calibrated": self.is_calibrated,
            "batches_observed": int(self._calib_batches),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point() or x.numel() == 0:
            return x

        if not self.training:
            if self._calibrating:
                with torch.no_grad():
                    self._observe_calibration_batch(x)
                return x
            if self._calibration_passthrough:
                return x
            if not self.is_calibrated and self.require_static_eval:
                raise RuntimeError(
                    "GradedQuantizer is in evaluation mode with static calibration required, "
                    "but static scale buffers are uncalibrated. Run calibrate_graded_quantizers(...) "
                    "on the validation split or load a calibrated checkpoint."
                )

        nonzero_mask = x != 0
        if not bool(nonzero_mask.any().item()):
            return x

        use_static = (not self.training) and self.is_calibrated

        if self.symmetric:
            qmax = float((1 << (self.bits - 1)) - 1)
            qmin = -float((1 << (self.bits - 1)) - 1)
            if use_static:
                max_abs = self.static_amax.to(device=x.device, dtype=x.dtype).clamp_min(1e-6)
            else:
                max_abs = x.detach().abs().amax().clamp_min(1e-6)
            scale = max_abs / qmax
            x_q = torch.clamp(torch.round(x / scale), qmin, qmax) * scale
        else:
            qmax = float((1 << self.bits) - 1)
            if use_static:
                x_min = self.static_x_min.to(device=x.device, dtype=x.dtype)
                x_max = self.static_x_max.to(device=x.device, dtype=x.dtype)
            else:
                x_nz = x.detach()[nonzero_mask]
                x_min = x_nz.amin()
                x_max = x_nz.amax()
            span = (x_max - x_min).clamp_min(1e-6)
            scale = span / qmax
            x_q = (torch.clamp(torch.round((x - x_min) / scale), 0.0, qmax) * scale) + x_min

        # Strictly preserve zero sparsity: 0 -> 0
        x_q = torch.where(nonzero_mask, x_q, torch.zeros_like(x_q))
        # Straight-Through Estimator gradient flow
        return x + (x_q - x).detach()


def iter_graded_quantizers(modules: nn.Module | Sequence[nn.Module]) -> list[tuple[str, GradedQuantizer]]:
    """Return all unique ``GradedQuantizer`` modules in traversal order."""
    mod_list = [modules] if isinstance(modules, nn.Module) else list(modules)
    found: list[tuple[str, GradedQuantizer]] = []
    seen_ids: set[int] = set()
    multi = len(mod_list) > 1
    for idx, root in enumerate(mod_list):
        prefix = f"module_{idx}." if multi else ""
        for name, sub in root.named_modules():
            if isinstance(sub, GradedQuantizer) and id(sub) not in seen_ids:
                seen_ids.add(id(sub))
                full_name = f"{prefix}{name}" if name else (prefix.rstrip(".") or "quantizer")
                found.append((full_name, sub))
    return found


def set_graded_quantizer_static_eval(
    modules: nn.Module | Sequence[nn.Module],
    required: bool = True,
) -> int:
    """Set ``require_static_eval`` on all ``GradedQuantizer`` submodules and return count."""
    quantizers = iter_graded_quantizers(modules)
    for _, q in quantizers:
        q.set_require_static_eval(required)
    return len(quantizers)


def has_calibrated_graded_quantizers(modules: nn.Module | Sequence[nn.Module]) -> bool:
    """Return True if all ``GradedQuantizer`` submodules (if any) are statically calibrated."""
    quantizers = iter_graded_quantizers(modules)
    return all(q.is_calibrated for _, q in quantizers)


@torch.no_grad()
def calibrate_graded_quantizers(
    modules: nn.Module | Sequence[nn.Module],
    val_loader: Iterable[Any],
    forward_step: Callable[[Any], Any],
    *,
    require_static_eval: bool = True,
) -> dict[str, dict[str, Any]]:
    """Calibrate all ``GradedQuantizer`` buffers stage-by-stage on a validation loader.

    Stage-by-stage calibration freezes upstream quantizers to their calibrated
    static scales before collecting downstream activation ranges, ensuring the
    calibrated ``amax`` values are independent of validation batch partitioning.
    """
    mod_list = [modules] if isinstance(modules, nn.Module) else list(modules)
    quantizers = iter_graded_quantizers(mod_list)
    if not quantizers:
        return {}

    prev_training = [m.training for m in mod_list]
    prev_require = [q.require_static_eval for _, q in quantizers]
    summary: dict[str, dict[str, Any]] = {}

    try:
        for m in mod_list:
            m.eval()

        # Put all quantizers in passthrough mode until their respective stage runs.
        for _, q in quantizers:
            q.set_require_static_eval(False)
            q._calibrating = False
            q._calibration_passthrough = True

        for name, q in quantizers:
            q.begin_calibration()
            for batch in val_loader:
                forward_step(batch)
            summary[name] = q.end_calibration()

        for _, q in quantizers:
            q.set_require_static_eval(require_static_eval)
    except Exception:
        for _, q in quantizers:
            q._calibrating = False
            q._calibration_passthrough = False
        for q, req in zip((q for _, q in quantizers), prev_require, strict=True):
            q.set_require_static_eval(req)
        raise
    finally:
        for m, was_train in zip(mod_list, prev_training, strict=True):
            m.train(was_train)

    return summary


class GradedSpikeTokenizer(BaseEventTokenizer):
    """Wrap a binary/spiking event tokenizer to emit quantized 8/16-bit graded payloads."""

    def __init__(
        self,
        base_tokenizer: BaseEventTokenizer,
        payload_bits: int = 8,
        symmetric: bool = True,
        qat_enabled: bool = True,
    ) -> None:
        super().__init__(
            input_channels=base_tokenizer.input_channels,
            token_dim=base_tokenizer.token_dim,
            encoder_type=f"graded_{base_tokenizer.encoder_type}_{int(payload_bits)}bit",
            is_graded=True,
        )
        self.base_tokenizer: BaseEventTokenizer = base_tokenizer
        self.payload_bits = int(payload_bits)
        self.qat_enabled = bool(qat_enabled)
        self.quantizer = GradedQuantizer(bits=self.payload_bits, symmetric=symmetric)

        # Configure underlying tokenizer to expose continuous residual / membrane overshoot
        if hasattr(self.base_tokenizer, "binary_output"):
            cast(_BinaryOutputTokenizer, self.base_tokenizer).binary_output = False
            self.base_tokenizer.is_graded = True
        if hasattr(self.base_tokenizer, "emit_overshoot"):
            cast(_EmitOvershootTokenizer, self.base_tokenizer).emit_overshoot = True
            self.base_tokenizer.is_graded = True

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        return self.base_tokenizer.estimate_step_ops(raw_event_counts, token_lengths)

    def forward(
        self,
        events: torch.Tensor | RawEventBatch,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
        *,
        max_tokens: int | None = None,
    ) -> TokenizationOutput:
        base_out = self.base_tokenizer(
            events,
            event_counts=event_counts,
            durations_us=durations_us,
            max_tokens=max_tokens,
        )
        tokens_q = self.quantizer(base_out.tokens) if self.qat_enabled else base_out.tokens

        bs = max(1, int(tokens_q.shape[0]))
        active_elements = float(torch.count_nonzero(tokens_q.detach()).item()) / bs
        meta: dict[str, Any] = dict(base_out.metadata)
        meta["payload_bits"] = self.payload_bits
        meta["base_encoder_type"] = self.base_tokenizer.encoder_type
        meta["active_payload_elements_per_sample"] = active_elements
        meta["bits_per_sample"] = active_elements * float(self.payload_bits)
        meta["qat_enabled"] = self.qat_enabled

        return TokenizationOutput(
            tokens=tokens_q,
            token_lengths=base_out.token_lengths,
            token_timestamps_us=base_out.token_timestamps_us,
            raw_event_counts=base_out.raw_event_counts,
            sample_durations_us=base_out.sample_durations_us,
            max_possible_tokens=base_out.max_possible_tokens,
            encoder_type=self.encoder_type,
            is_graded=True,
            tokenizer_ac_ops_per_sample=base_out.tokenizer_ac_ops_per_sample,
            tokenizer_mac_ops_per_sample=base_out.tokenizer_mac_ops_per_sample,
            tokenizer_latency_ms=base_out.tokenizer_latency_ms,
            metadata=meta,
        )
