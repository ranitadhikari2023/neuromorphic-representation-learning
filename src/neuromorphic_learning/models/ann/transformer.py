"""Conventional PyTorch Transformer encoder baseline."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput, pool_sequence


class SinusoidalPositionalEncoding(nn.Module):
    """Standard deterministic sinusoidal positional encoding."""

    pe: torch.Tensor

    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[1]
        if t_len > self.pe.shape[1]:
            raise ValueError(f"Sequence length {t_len} exceeds max_seq_len={self.pe.shape[1]}")
        return x + self.pe[:, :t_len, :]


class TransformerBaseline(BaseSequenceModel):
    """Configurable Transformer Encoder sequence classifier."""

    model_family = "ann_transformer"
    baseline_role = "conventional_sequence_reference"

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_seq_len: int = 2048,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        self.pooling = pooling
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, max_len=max_seq_len)
        self.in_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.in_dropout(self.pos_enc(self.input_proj(x)))
        pad_mask: torch.Tensor | None = None
        if lengths is not None:
            bsz, t_max, _ = h.shape
            pad_mask = (
                torch.arange(t_max, device=h.device)
                .unsqueeze(0)
                .expand(bsz, t_max)
                >= lengths.unsqueeze(1)
            )
        encoded = self.encoder(h, src_key_padding_mask=pad_mask)
        return pool_sequence(self.norm(encoded), lengths=lengths, mode=self.pooling)

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> ModelOutput:
        pooled = self.extract_embeddings(x, lengths=lengths)
        logits = self.classifier(pooled)
        return ModelOutput(logits=logits)
