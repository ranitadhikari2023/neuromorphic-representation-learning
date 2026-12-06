"""Conventional PyTorch GRU sequence baseline."""

from __future__ import annotations

import torch
import torch.nn as nn

from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput, pool_sequence


class GRUBaseline(BaseSequenceModel):
    """Configurable multi-layer GRU with optional input projection and readout head."""

    model_family = "ann_gru"
    baseline_role = "conventional_sequence_reference"

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        pooling: str = "last",
        input_proj_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.pooling = pooling

        rnn_in_dim = input_dim
        if input_proj_dim is not None and input_proj_dim > 0:
            self.input_proj: nn.Module = nn.Sequential(
                nn.Linear(input_dim, input_proj_dim),
                nn.ReLU(),
            )
            rnn_in_dim = input_proj_dim
        else:
            self.input_proj = nn.Identity()

        self.gru = nn.GRU(
            input_size=rnn_in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        feat_dim = hidden_dim * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feat_dim, num_classes)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def _encode_pooled(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.input_proj(x)
        lengths_cpu: torch.Tensor | None
        if lengths is not None and lengths.device.type != "cpu":
            lengths_cpu = lengths.detach().cpu()
        else:
            lengths_cpu = lengths

        if lengths_cpu is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths_cpu.clamp(min=1), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.shape[1]
            )
        else:
            out, _ = self.gru(h)

        pooled = pool_sequence(out, lengths=lengths, mode=self.pooling)
        normed: torch.Tensor = self.norm(pooled)
        return normed

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._encode_pooled(x, lengths=lengths)

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> ModelOutput:
        pooled = self.dropout(self._encode_pooled(x, lengths=lengths))
        logits = self.classifier(pooled)
        return ModelOutput(logits=logits)
