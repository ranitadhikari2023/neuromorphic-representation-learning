"""Time-Conditioned S5 continuous-time ANN sequence model (WP2)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.models.ann.s5 import make_hippo_legs_nplr_eig
from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput, pool_sequence
from neuromorphic_learning.models.spiking_ssm.dt_discretization import (
    compute_discretization_factors,
    parameterize_stable_eigenvalues,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    DeltaTInfo,
    apply_padding_state_freeze,
    extract_inter_token_intervals,
    variable_dt_parallel_scan,
    variable_dt_sequential_recurrence,
)


class TimeConditionedS5Layer(nn.Module):
    """Diagonal MIMO S5 layer with explicit per-step variable-Delta-t state transitions."""

    def __init__(
        self,
        d_model: int,
        state_dim: int = 64,
        dt_scale_min: float = 0.1,
        dt_scale_max: float = 10.0,
        discretization: str = "zoh",
        recurrence_mode: str = "parallel",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.state_dim = int(state_dim)
        self.discretization = str(discretization)
        self.recurrence_mode = str(recurrence_mode)

        lambda_init, v_mat = make_hippo_legs_nplr_eig(state_dim)
        self.log_lambda_neg_real = nn.Parameter(
            torch.log((-lambda_init.real).clamp_min(1e-4))
        )
        self.lambda_imag = nn.Parameter(lambda_init.imag.clone())

        # Per-state timescale multiplier relative to reference_dt_sec = 0.01 s
        log_dt = torch.rand(state_dim) * (math.log(dt_scale_max) - math.log(dt_scale_min)) + math.log(dt_scale_min)
        self.log_dt = nn.Parameter(log_dt)

        scale_b = 1.0 / math.sqrt(d_model)
        b_cpx = (v_mat.conj().T @ torch.randn(state_dim, d_model, dtype=torch.complex64)) * scale_b
        c_cpx = (torch.randn(d_model, state_dim, dtype=torch.complex64) @ v_mat) / math.sqrt(state_dim)

        self.B_real = nn.Parameter(b_cpx.real.clone())
        self.B_imag = nn.Parameter(b_cpx.imag.clone())
        self.C_real = nn.Parameter(c_cpx.real.clone())
        self.C_imag = nn.Parameter(c_cpx.imag.clone())
        self.D = nn.Parameter(torch.randn(d_model) * 0.1)

    def forward(
        self,
        u: torch.Tensor,
        dt_info: DeltaTInfo,
        *,
        discretization_override: str | None = None,
        recurrence_override: str | None = None,
    ) -> torch.Tensor:
        method = discretization_override or self.discretization
        rec_mode = recurrence_override or self.recurrence_mode

        with torch.amp.autocast("cuda", enabled=False):
            u_f = u.float()
            lam = parameterize_stable_eigenvalues(self.log_lambda_neg_real, self.lambda_imag)
            dt_scale = torch.exp(self.log_dt.float()).clamp(min=1e-4, max=100.0)
            dt_eff = dt_info.delta_t_norm.to(device=u.device, dtype=torch.float32).unsqueeze(-1) * dt_scale.view(1, 1, -1)

            a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=method)
            b_mat = torch.complex(self.B_real.float(), self.B_imag.float())
            bu_proj = torch.einsum("bkh,ph->bkp", u_f.to(torch.complex64), b_mat)
            b_u = b_scale * bu_proj

            a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, b_u, dt_info.valid_mask)
            if rec_mode == "parallel":
                states = variable_dt_parallel_scan(a_bar_f, b_u_f)
            elif rec_mode == "sequential":
                states = variable_dt_sequential_recurrence(a_bar_f, b_u_f)
            else:
                raise ValueError(f"Unsupported recurrence_mode '{rec_mode}'.")

            c_mat = torch.complex(self.C_real.float(), self.C_imag.float())
            y = torch.einsum("bkp,hp->bkh", states, c_mat).real
            out = y + u_f * self.D.float().view(1, 1, -1)
            out = out * dt_info.valid_mask.unsqueeze(-1).to(out.dtype)
        return out.to(u.dtype)


class TimeConditionedS5Block(nn.Module):
    """Pre-norm residual Time-Conditioned S5 block with GELU + GLU mixing."""

    def __init__(
        self,
        d_model: int,
        state_dim: int = 64,
        dropout: float = 0.1,
        discretization: str = "zoh",
        recurrence_mode: str = "parallel",
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = TimeConditionedS5Layer(
            d_model=d_model,
            state_dim=state_dim,
            discretization=discretization,
            recurrence_mode=recurrence_mode,
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.mix = nn.Linear(d_model, d_model * 2)

    def forward(
        self,
        x: torch.Tensor,
        dt_info: DeltaTInfo,
        *,
        discretization_override: str | None = None,
        recurrence_override: str | None = None,
    ) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        h = self.drop(
            self.act(
                self.ssm(
                    h,
                    dt_info,
                    discretization_override=discretization_override,
                    recurrence_override=recurrence_override,
                )
            )
        )
        a, g = self.mix(h).chunk(2, dim=-1)
        h = self.drop(a * torch.sigmoid(g))
        out: torch.Tensor = (residual + h) * dt_info.valid_mask.unsqueeze(-1).to(x.dtype)
        return out


class TimeConditionedS5(BaseSequenceModel):
    """Continuous variable-Delta-t S5 ANN upper-bound sequence classifier."""

    model_family = "ann_time_conditioned_s5"
    baseline_role = "phase3_continuous_ann_reference"
    supports_timestamps = True

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        state_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        pooling: str = "mean",
        discretization: str = "zoh",
        recurrence_mode: str = "parallel",
        initial_dt_mode: str = "onset",
        delta_t_mode: str = "true_delta_t",
        speed_scale: float = 1.0,
        reference_dt_sec: float = 0.01,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.state_dim = int(state_dim)
        self.num_layers = int(num_layers)
        self.pooling = str(pooling)
        self.discretization = str(discretization)
        self.recurrence_mode = str(recurrence_mode)
        self.initial_dt_mode = str(initial_dt_mode)
        self.delta_t_mode = str(delta_t_mode)
        self.speed_scale = float(speed_scale)
        self.reference_dt_sec = float(reference_dt_sec)

        self.encoder = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                TimeConditionedS5Block(
                    d_model=d_model,
                    state_dim=state_dim,
                    dropout=dropout,
                    discretization=discretization,
                    recurrence_mode=recurrence_mode,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def _compute_dt_info(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None,
        timestamps_us: torch.Tensor | None,
        *,
        delta_t_mode_override: str | None = None,
        speed_scale_override: float | None = None,
    ) -> DeltaTInfo:
        bsz, k_max, _ = x.shape
        return extract_inter_token_intervals(
            timestamps_us=timestamps_us,
            token_lengths=lengths,
            batch_size=bsz,
            seq_len=k_max,
            device=x.device,
            initial_dt_mode=self.initial_dt_mode,
            reference_dt_sec=self.reference_dt_sec,
            delta_t_mode=delta_t_mode_override or self.delta_t_mode,
            speed_scale=speed_scale_override if speed_scale_override is not None else self.speed_scale,
        )

    def _encode_sequence(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        *,
        delta_t_mode_override: str | None = None,
        speed_scale_override: float | None = None,
        discretization_override: str | None = None,
        recurrence_override: str | None = None,
    ) -> tuple[torch.Tensor, DeltaTInfo]:
        dt_info = self._compute_dt_info(
            x,
            lengths=lengths,
            timestamps_us=timestamps_us,
            delta_t_mode_override=delta_t_mode_override,
            speed_scale_override=speed_scale_override,
        )
        h = self.encoder(x) * dt_info.valid_mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks:
            h = block(
                h,
                dt_info,
                discretization_override=discretization_override,
                recurrence_override=recurrence_override,
            )
        h = self.norm(h)
        return h, dt_info

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del durations_us
        h, dt_info = self._encode_sequence(x, lengths=lengths, timestamps_us=timestamps_us)
        return pool_sequence(h, lengths=dt_info.safe_lengths, mode=self.pooling)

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
        speed_scale_override: float | None = None,
        discretization_override: str | None = None,
        recurrence_override: str | None = None,
    ) -> ModelOutput:
        del durations_us
        h, dt_info = self._encode_sequence(
            x,
            lengths=lengths,
            timestamps_us=timestamps_us,
            delta_t_mode_override=delta_t_mode_override,
            speed_scale_override=speed_scale_override,
            discretization_override=discretization_override,
            recurrence_override=recurrence_override,
        )
        pooled = pool_sequence(h, lengths=dt_info.safe_lengths, mode=self.pooling)
        logits = self.classifier(pooled)

        valid_dts = dt_info.delta_t_us[dt_info.valid_mask]
        bsz = max(1, int(x.shape[0]))
        mean_k = float(dt_info.safe_lengths.float().mean().item())
        exp_ops = float(self.num_layers * mean_k * self.state_dim)
        aux_stats: dict[str, Any] = {
            "discretization": discretization_override or self.discretization,
            "delta_t_mode": delta_t_mode_override or self.delta_t_mode,
            "recurrence_mode": recurrence_override or self.recurrence_mode,
            "zero_token_samples": dt_info.zero_token_samples,
            "exp_ops_per_sample": exp_ops,
            "mean_valid_tokens": mean_k,
            "batch_size": bsz,
            "delta_t_summary_us": {
                "mean": float(valid_dts.mean().item()) if valid_dts.numel() > 0 else 0.0,
                "median": float(valid_dts.median().item()) if valid_dts.numel() > 0 else 0.0,
                "min": float(valid_dts.min().item()) if valid_dts.numel() > 0 else 0.0,
                "max": float(valid_dts.max().item()) if valid_dts.numel() > 0 else 0.0,
            },
        }
        return ModelOutput(logits=logits, aux_stats=aux_stats)
