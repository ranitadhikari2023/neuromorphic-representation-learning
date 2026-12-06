"""Common base classes and structured outputs for all sequence baseline models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from neuromorphic_learning.data.base import RawEventBatch


@dataclass
class ModelOutput:
    """Standardized forward-pass container across ANN, SNN, and Spiking SSM baselines."""

    logits: torch.Tensor
    spike_records: dict[str, torch.Tensor] = field(default_factory=dict)
    aux_stats: dict[str, Any] = field(default_factory=dict)


class TimestampedSequenceModel(Protocol):
    """Protocol for sequence models accepting variable-dt timestamps and durations."""

    supports_timestamps: bool

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> ModelOutput: ...

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class RawEventSequenceModel(Protocol):
    """Protocol for tokenized pipelines accepting RawEventBatch inputs."""

    def forward_with_stats(
        self,
        x: torch.Tensor | RawEventBatch,
        lengths: torch.Tensor | None = None,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> ModelOutput: ...

    def extract_embeddings(
        self,
        x: torch.Tensor | RawEventBatch,
        lengths: torch.Tensor | None = None,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class BaseSequenceModel(nn.Module):
    """Abstract base class for Phase 1 sequence classification baselines.

    All models accept inputs of shape ``(batch, seq_len, input_dim)`` and optional
    ``lengths: torch.Tensor`` of shape ``(batch,)``.
    """

    model_family: str = "base"
    baseline_role: str = "baseline"
    supports_timestamps: bool = False

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> ModelOutput:
        """Execute forward pass and return logits alongside optional spike/activity records."""
        raise NotImplementedError

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return pooled pre-classifier sequence embeddings of shape ``(batch, embed_dim)``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement extract_embeddings()."
        )

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return classification logits of shape ``(batch, num_classes)``."""
        return self.forward_with_stats(x, lengths=lengths).logits

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Return total (or trainable-only) scalar parameter count."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_bytes(self) -> int:
        """Return memory footprint of parameters and buffers in bytes."""
        p_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        b_bytes = sum(b.numel() * b.element_size() for b in self.buffers())
        return p_bytes + b_bytes


def pool_sequence(
    hidden: torch.Tensor,
    lengths: torch.Tensor | None = None,
    mode: str = "last",
) -> torch.Tensor:
    """Pool ``(B, T, D)`` sequence features into ``(B, D)`` respecting valid lengths."""
    if mode == "mean":
        if lengths is None:
            return hidden.mean(dim=1)
        bsz, t_max, _ = hidden.shape
        mask = (
            torch.arange(t_max, device=hidden.device)
            .unsqueeze(0)
            .expand(bsz, t_max)
            < lengths.unsqueeze(1)
        )
        mask_f = mask.unsqueeze(-1).to(hidden.dtype)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        return (hidden * mask_f).sum(dim=1) / denom

    if mode == "last":
        if lengths is None:
            return hidden[:, -1, :]
        idx = (lengths - 1).clamp(min=0, max=hidden.shape[1] - 1)
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[batch_idx, idx, :]

    if mode == "max":
        if lengths is None:
            return hidden.amax(dim=1)
        bsz, t_max, _ = hidden.shape
        mask = (
            torch.arange(t_max, device=hidden.device)
            .unsqueeze(0)
            .expand(bsz, t_max)
            < lengths.unsqueeze(1)
        )
        masked = hidden.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        return masked.amax(dim=1)

    raise ValueError(f"Unsupported pooling mode: {mode}")
