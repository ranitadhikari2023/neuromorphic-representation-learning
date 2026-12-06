"""Log-interval time feature computation and input projection for Group 3 controls (WP1/WP2)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    extract_inter_token_intervals,
)


def compute_log_dt_feature(
    delta_t_us: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute numerically safe ``phi(dt_k) = log(1 + dt_k_ms)`` of shape ``(B, K, 1)``."""
    dt_ms = (delta_t_us.to(torch.float32) / 1000.0).clamp_min(0.0)
    feat = torch.log1p(dt_ms).unsqueeze(-1)
    if valid_mask is not None:
        feat = feat * valid_mask.unsqueeze(-1).to(feat.dtype)
    return feat


class LogDeltaTInputProjector(nn.Module):
    """Inject ``log(1 + dt_ms)`` timing features into token representations."""

    def __init__(self, d_model: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(
        self,
        h: torch.Tensor,
        delta_t_us: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        phi = compute_log_dt_feature(delta_t_us, valid_mask=valid_mask)
        delta_emb: torch.Tensor = self.net(phi)
        if valid_mask is not None:
            delta_emb = delta_emb * valid_mask.unsqueeze(-1).to(delta_emb.dtype)
        return h + delta_emb


class LogDtSequenceControl(BaseSequenceModel):
    """Group 3 control: concatenates ``log(1 + dt_ms)`` to tokens while keeping LTI transitions discrete."""

    supports_timestamps = True

    def __init__(
        self,
        inner_backbone: BaseSequenceModel,
        initial_dt_mode: str = "onset",
        delta_t_mode: str = "true_delta_t",
        speed_scale: float = 1.0,
        reference_dt_sec: float = 0.01,
    ) -> None:
        super().__init__()
        self.inner = inner_backbone
        self.initial_dt_mode = str(initial_dt_mode)
        self.delta_t_mode = str(delta_t_mode)
        self.speed_scale = float(speed_scale)
        self.reference_dt_sec = float(reference_dt_sec)
        self.model_family = f"{inner_backbone.model_family}_log_dt"
        self.baseline_role = "phase3_time_feature_control"

    def _augment_inputs(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None,
        timestamps_us: torch.Tensor | None,
        *,
        delta_t_mode_override: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, k_max, _ = x.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us,
            token_lengths=lengths,
            batch_size=bsz,
            seq_len=k_max,
            device=x.device,
            initial_dt_mode=self.initial_dt_mode,
            reference_dt_sec=self.reference_dt_sec,
            delta_t_mode=delta_t_mode_override or self.delta_t_mode,
            speed_scale=self.speed_scale,
        )
        phi = compute_log_dt_feature(dt_info.delta_t_us, valid_mask=dt_info.valid_mask).to(x.dtype)
        return torch.cat([x, phi], dim=-1), dt_info.safe_lengths

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del durations_us
        x_aug, safe_lengths = self._augment_inputs(x, lengths=lengths, timestamps_us=timestamps_us)
        return self.inner.extract_embeddings(x_aug, lengths=safe_lengths)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_stats(
            x, lengths=lengths, timestamps_us=timestamps_us, durations_us=durations_us
        ).logits

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
        *,
        delta_t_mode_override: str | None = None,
    ) -> ModelOutput:
        del durations_us
        x_aug, safe_lengths = self._augment_inputs(
            x, lengths=lengths, timestamps_us=timestamps_us, delta_t_mode_override=delta_t_mode_override
        )
        out = self.inner.forward_with_stats(x_aug, lengths=safe_lengths)
        aux: dict[str, Any] = dict(out.aux_stats)
        aux["time_feature_control"] = "log1p_delta_t_ms"
        return ModelOutput(logits=out.logits, spike_records=out.spike_records, aux_stats=aux)
