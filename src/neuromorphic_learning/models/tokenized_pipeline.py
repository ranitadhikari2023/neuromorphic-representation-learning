"""End-to-end Phase 2 pipeline coupling an event tokenizer with a fixed downstream backbone."""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.sparsity import mask_spike_records
from neuromorphic_learning.evaluation.tokens import TokenizationOutput
from neuromorphic_learning.models.base import (
    BaseSequenceModel,
    ModelOutput,
    TimestampedSequenceModel,
    pool_sequence,
)
from neuromorphic_learning.tokenization.base import BaseEventTokenizer


class TokenizedSequenceClassifier(BaseSequenceModel):
    """Couples a Phase 2 ``BaseEventTokenizer`` with a downstream sequence backbone."""

    model_family = "tokenized_spiking_ssm"
    baseline_role = "phase2_tokenized_pipeline"
    tokenizer: BaseEventTokenizer
    backbone: BaseSequenceModel

    def __init__(
        self,
        tokenizer: BaseEventTokenizer,
        backbone: BaseSequenceModel,
        adapter_mode: str = "linear",
        max_tokens: int | None = None,
        tokenizer_pool_mode: str = "mean",
    ) -> None:
        super().__init__()
        self.tokenizer: BaseEventTokenizer = tokenizer
        self.backbone: BaseSequenceModel = backbone
        self.tokenizer_name = tokenizer.encoder_type
        self.adapter_mode = str(adapter_mode)
        self.max_tokens = max_tokens
        self.tokenizer_pool_mode = str(tokenizer_pool_mode)

        if self.adapter_mode == "identity":
            d_model_attr = getattr(backbone, "d_model", None)
            blocks_attr = getattr(backbone, "blocks", None)
            if isinstance(d_model_attr, (int, float)):
                d_model = int(d_model_attr)
            elif isinstance(blocks_attr, nn.ModuleList) and len(blocks_attr) > 0:
                h_attr = getattr(blocks_attr[0], "h", None)
                if not isinstance(h_attr, (int, float)):
                    raise ValueError(f"Cannot infer d_model for identity adapter on {type(backbone).__name__}.")
                d_model = int(h_attr)
            else:
                raise ValueError(f"Cannot infer d_model for identity adapter on {type(backbone).__name__}.")
            if tokenizer.token_dim != d_model:
                raise ValueError(
                    f"Identity adapter requires tokenizer.token_dim ({tokenizer.token_dim}) "
                    f"== backbone d_model ({d_model})."
                )
            if hasattr(self.backbone, "encoder"):
                self.backbone.encoder = nn.Identity()  # type: ignore[assignment]
            elif hasattr(self.backbone, "input_proj"):
                self.backbone.input_proj = nn.Identity()  # type: ignore[assignment]
        elif self.adapter_mode != "linear":
            raise ValueError(f"Unsupported adapter_mode '{adapter_mode}'. Expected 'linear' or 'identity'.")

    def _tokenize(
        self,
        x: torch.Tensor | RawEventBatch,
        lengths: torch.Tensor | None = None,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> TokenizationOutput:
        if isinstance(x, RawEventBatch):
            tok_out: TokenizationOutput = self.tokenizer(x, max_tokens=self.max_tokens)
            return tok_out
        if event_counts is not None and durations_us is not None:
            tok_out_t: TokenizationOutput = self.tokenizer(
                x,
                event_counts=event_counts,
                durations_us=durations_us,
                max_tokens=self.max_tokens,
            )
            return tok_out_t
        raise TypeError(
            "TokenizedSequenceClassifier expects RawEventBatch or (events, event_counts, durations_us)."
        )

    def forward_with_stats(
        self,
        x: torch.Tensor | RawEventBatch,
        lengths: torch.Tensor | None = None,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> ModelOutput:
        tok_out = self._tokenize(x, lengths=lengths, event_counts=event_counts, durations_us=durations_us)
        k_max = int(tok_out.tokens.shape[1])
        safe_lengths = tok_out.token_lengths.clamp(min=1, max=max(1, k_max))

        if getattr(self.backbone, "supports_timestamps", False):
            ts_backbone = cast(TimestampedSequenceModel, self.backbone)
            bb_out = ts_backbone.forward_with_stats(
                tok_out.tokens,
                lengths=safe_lengths,
                timestamps_us=tok_out.token_timestamps_us,
                durations_us=tok_out.sample_durations_us,
            )
        else:
            bb_out = self.backbone.forward_with_stats(tok_out.tokens, lengths=safe_lengths)
        masked_spikes = mask_spike_records(bb_out.spike_records, lengths=safe_lengths)

        bs = max(1, int(tok_out.tokens.shape[0]))
        active_inputs = float(torch.count_nonzero(tok_out.tokens.detach()).item()) / bs

        aux_stats: dict[str, Any] = {
            **bb_out.aux_stats,
            "tokenization_output": tok_out,
            "safe_token_lengths": safe_lengths,
            "zero_token_samples": int(tok_out.metadata.get("zero_token_samples", 0)),
            "active_token_inputs_per_sample": active_inputs,
            "dense_frontend_projection": bool(tok_out.metadata.get("dense_frontend_projection", False)),
        }
        if "aux_loss" in tok_out.metadata:
            aux_stats["aux_loss"] = tok_out.metadata["aux_loss"]

        return ModelOutput(
            logits=bb_out.logits,
            spike_records=masked_spikes,
            aux_stats=aux_stats,
        )

    def extract_embeddings(
        self,
        x: torch.Tensor | RawEventBatch,
        lengths: torch.Tensor | None = None,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tok_out = self._tokenize(x, lengths=lengths, event_counts=event_counts, durations_us=durations_us)
        k_max = int(tok_out.tokens.shape[1])
        safe_lengths = tok_out.token_lengths.clamp(min=1, max=max(1, k_max))
        if getattr(self.backbone, "supports_timestamps", False):
            ts_backbone = cast(TimestampedSequenceModel, self.backbone)
            return ts_backbone.extract_embeddings(
                tok_out.tokens,
                lengths=safe_lengths,
                timestamps_us=tok_out.token_timestamps_us,
                durations_us=tok_out.sample_durations_us,
            )
        return self.backbone.extract_embeddings(tok_out.tokens, lengths=safe_lengths)

    def extract_tokenizer_embeddings(
        self,
        x: torch.Tensor | RawEventBatch,
        lengths: torch.Tensor | None = None,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
        pooling: str | None = None,
    ) -> torch.Tensor:
        tok_out = self._tokenize(x, lengths=lengths, event_counts=event_counts, durations_us=durations_us)
        k_max = int(tok_out.tokens.shape[1])
        safe_lengths = tok_out.token_lengths.clamp(min=1, max=max(1, k_max))
        mode = pooling or self.tokenizer_pool_mode
        return pool_sequence(tok_out.tokens, lengths=safe_lengths, mode=mode)
