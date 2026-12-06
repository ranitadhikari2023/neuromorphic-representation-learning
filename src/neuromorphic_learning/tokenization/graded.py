"""Graded-spike payload quantization and QAT wrapper (WP6)."""

from __future__ import annotations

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
    """

    def __init__(self, bits: int = 8, symmetric: bool = True) -> None:
        super().__init__()
        if bits not in (8, 16):
            raise ValueError(f"GradedQuantizer supports bits in {{8, 16}}, got {bits}")
        self.bits = int(bits)
        self.symmetric = bool(symmetric)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point() or x.numel() == 0:
            return x

        nonzero_mask = x != 0
        if not bool(nonzero_mask.any().item()):
            return x

        if self.symmetric:
            qmax = float((1 << (self.bits - 1)) - 1)
            qmin = -float((1 << (self.bits - 1)) - 1)
            max_abs = x.detach().abs().amax().clamp_min(1e-6)
            scale = max_abs / qmax
            x_q = torch.clamp(torch.round(x / scale), qmin, qmax) * scale
        else:
            qmax = float((1 << self.bits) - 1)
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
