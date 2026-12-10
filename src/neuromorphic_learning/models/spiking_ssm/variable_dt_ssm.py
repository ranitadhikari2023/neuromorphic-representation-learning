"""Variable-Delta-t Spiking State Space Model (WP2/WP3).

Implements explicit continuous-time diagonal SSM transitions conditioned on exact
microsecond inter-token intervals (ZOH, Dirac impulse, Bilinear, Fixed-Point Euler),
paired with parallel post-scan spiking or sequential event-driven threshold reset,
supporting both binary and 8/16-bit graded outputs and STE quantization-aware training.
"""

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
from neuromorphic_learning.models.spiking_ssm.spiking_resets import SpikingSSMResetNeuron
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    DeltaTInfo,
    apply_padding_state_freeze,
    extract_inter_token_intervals,
    variable_dt_parallel_scan,
    variable_dt_sequential_recurrence,
)


def ste_symmetric_fake_quant(tensor: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Straight-Through Estimator symmetric fake quantization for QAT."""
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return tensor
    qmax = float((1 << (num_bits - 1)) - 1)
    qmin = -float(1 << (num_bits - 1))
    max_abs = tensor.detach().abs().amax().clamp_min(1e-8)
    scale = max_abs / qmax
    q = torch.clamp(torch.round(tensor / scale), qmin, qmax) * scale
    return tensor + (q - tensor).detach()


def ste_complex_fake_quant(tensor: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Apply STE symmetric quantization separately to real and imaginary components."""
    re = ste_symmetric_fake_quant(tensor.real, num_bits=num_bits)
    im = ste_symmetric_fake_quant(tensor.imag, num_bits=num_bits)
    return torch.complex(re, im)


class LearnedAffineScale(nn.Module):
    """Norm-free elementwise learned affine scaling ``gamma * x + beta`` (WP3.4 Alternative A1)."""

    def __init__(self, d_model: int, qat_enabled: bool = False, qat_weight_bits: int = 8) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.qat_enabled = bool(qat_enabled)
        self.qat_weight_bits = int(qat_weight_bits)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        del valid_mask
        w = ste_symmetric_fake_quant(self.weight, self.qat_weight_bits) if self.qat_enabled else self.weight
        b = ste_symmetric_fake_quant(self.bias, self.qat_weight_bits) if self.qat_enabled else self.bias
        return x * w.view(1, 1, -1) + b.view(1, 1, -1)


class MaskedBatchNorm1d(nn.Module):
    """BatchNorm1d computed strictly over valid non-padding tokens with inference folding (WP3.4 Alternative A2)."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        qat_enabled: bool = False,
        qat_weight_bits: int = 8,
    ) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(d_model, eps=eps, momentum=momentum, affine=True, track_running_stats=True)
        self.qat_enabled = bool(qat_enabled)
        self.qat_weight_bits = int(qat_weight_bits)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.training and valid_mask is not None:
            flat_x = x[valid_mask]
            if flat_x.numel() > 0:
                # Update BatchNorm running stats strictly from valid training tokens
                _ = self.bn(flat_x)
        scale, shift = self.get_folded_affine()
        if self.training and valid_mask is not None:
            # During training, normalize using batch stats computed on valid tokens
            flat_x = x[valid_mask]
            if flat_x.shape[0] > 1:
                mean = flat_x.mean(dim=0)
                var = flat_x.var(dim=0, unbiased=False)
                inv_std = torch.rsqrt(var + self.bn.eps)
                w = self.bn.weight
                b = self.bn.bias
                s_tr = w * inv_std
                sh_tr = b - s_tr * mean
                if self.qat_enabled:
                    s_tr = ste_symmetric_fake_quant(s_tr, self.qat_weight_bits)
                    sh_tr = ste_symmetric_fake_quant(sh_tr, self.qat_weight_bits)
                return x * s_tr.view(1, 1, -1) + sh_tr.view(1, 1, -1)
        if self.qat_enabled:
            scale = ste_symmetric_fake_quant(scale, self.qat_weight_bits)
            shift = ste_symmetric_fake_quant(shift, self.qat_weight_bits)
        return x * scale.view(1, 1, -1) + shift.view(1, 1, -1)

    def get_folded_affine(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return folded ``(scale, shift)`` such that ``BN(x) == scale * x + shift``."""
        assert self.bn.running_var is not None and self.bn.running_mean is not None
        inv_std = torch.rsqrt(self.bn.running_var + self.bn.eps)
        scale = self.bn.weight * inv_std
        shift = self.bn.bias - scale * self.bn.running_mean
        return scale, shift


class VariableDtSpikingSSMBlock(nn.Module):
    """Spiking diagonal MIMO SSM block conditioned on variable inter-token intervals."""

    def __init__(
        self,
        d_model: int,
        state_dim: int = 64,
        discretization: str = "zoh",
        spiking_mode: str = "parallel_no_reset",
        output_mode: str = "binary",
        recurrence_mode: str = "parallel",
        dropout: float = 0.1,
        learnable_vth: bool = True,
        dt_scale_min: float = 0.1,
        dt_scale_max: float = 10.0,
        qat_enabled: bool = False,
        qat_weight_bits: int = 8,
        qat_state_bits: int = 16,
        glu_mode: str = "glu",
    ) -> None:
        super().__init__()
        if glu_mode not in ("glu", "hard_sigmoid", "relu"):
            raise ValueError(f"Unsupported glu_mode '{glu_mode}'. Expected 'glu', 'hard_sigmoid', or 'relu'.")
        self.h = int(d_model)
        self.d_state = int(state_dim)
        self.discretization = str(discretization)
        self.spiking_mode = str(spiking_mode)
        self.output_mode = str(output_mode)
        self.recurrence_mode = str(recurrence_mode)
        self.qat_enabled = bool(qat_enabled)
        self.qat_weight_bits = int(qat_weight_bits)
        self.qat_state_bits = int(qat_state_bits)
        self.glu_mode = str(glu_mode)

        lambda_init, v_mat = make_hippo_legs_nplr_eig(state_dim)
        self.log_lambda_neg_real = nn.Parameter(
            torch.log((-lambda_init.real).clamp_min(1e-4))
        )
        self.lambda_imag = nn.Parameter(lambda_init.imag.clone())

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

        self.neuron = SpikingSSMResetNeuron(
            d_model=d_model,
            spiking_mode=spiking_mode,
            output_mode=output_mode,
            learnable_vth=learnable_vth,
        )
        self.drop = nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()
        if self.glu_mode == "relu":
            self.output_linear: nn.Sequential = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=1),
                nn.ReLU(),
            )
        elif self.glu_mode == "hard_sigmoid":
            self.output_linear = nn.Sequential(
                nn.Conv1d(d_model, 2 * d_model, kernel_size=1),
            )
        else:
            self.output_linear = nn.Sequential(
                nn.Conv1d(d_model, 2 * d_model, kernel_size=1),
                nn.GLU(dim=-2),
            )

    def forward(
        self,
        u: torch.Tensor,
        dt_info: DeltaTInfo,
        *,
        discretization_override: str | None = None,
        recurrence_override: str | None = None,
        spiking_mode_override: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Forward pass on ``u`` of shape ``(B, K, H)`` returning ``(out, spikes, stats)``."""
        method = discretization_override or self.discretization
        rec_mode = recurrence_override or self.recurrence_mode

        with torch.amp.autocast("cuda", enabled=False):
            u_f = u.float()
            lam = parameterize_stable_eigenvalues(self.log_lambda_neg_real, self.lambda_imag)
            dt_scale = torch.exp(self.log_dt.float()).clamp(min=1e-4, max=100.0)
            dt_eff = dt_info.delta_t_norm.to(device=u.device, dtype=torch.float32).unsqueeze(-1) * dt_scale.view(1, 1, -1)

            a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=method)

            b_re, b_im = self.B_real.float(), self.B_imag.float()
            c_re, c_im = self.C_real.float(), self.C_imag.float()
            d_vec = self.D.float()
            if self.qat_enabled:
                b_re = ste_symmetric_fake_quant(b_re, self.qat_weight_bits)
                b_im = ste_symmetric_fake_quant(b_im, self.qat_weight_bits)
                c_re = ste_symmetric_fake_quant(c_re, self.qat_weight_bits)
                c_im = ste_symmetric_fake_quant(c_im, self.qat_weight_bits)
                d_vec = ste_symmetric_fake_quant(d_vec, self.qat_weight_bits)
                a_bar = ste_complex_fake_quant(a_bar, self.qat_state_bits)
                b_scale = ste_complex_fake_quant(b_scale, self.qat_state_bits)

            b_mat = torch.complex(b_re, b_im)
            bu_proj = torch.einsum("bkh,ph->bkp", u_f.to(torch.complex64), b_mat)
            b_u = b_scale * bu_proj
            a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, b_u, dt_info.valid_mask)

            if rec_mode == "parallel":
                states = variable_dt_parallel_scan(a_bar_f, b_u_f)
            elif rec_mode == "sequential":
                states = variable_dt_sequential_recurrence(a_bar_f, b_u_f)
            else:
                raise ValueError(f"Unsupported recurrence_mode '{rec_mode}'.")

            if self.qat_enabled:
                states = ste_complex_fake_quant(states, self.qat_state_bits)

            c_mat = torch.complex(c_re, c_im)
            y = torch.einsum("bkp,hp->bkh", states, c_mat).real + u_f * d_vec.view(1, 1, -1)
            y = y * dt_info.valid_mask.unsqueeze(-1).to(y.dtype)

        spikes, neuron_stats = self.neuron(
            y,
            delta_t_sec=dt_info.delta_t_sec,
            valid_mask=dt_info.valid_mask,
            override_spiking_mode=spiking_mode_override,
        )

        # Post-spike Conv1d + channel mixing (operates on (B, H, K))
        spk_ch = spikes.transpose(-1, -2)
        conv = self.output_linear[0]
        assert isinstance(conv, nn.Conv1d)
        if self.qat_enabled:
            w_q = ste_symmetric_fake_quant(conv.weight, self.qat_weight_bits)
            b_q = ste_symmetric_fake_quant(conv.bias, self.qat_weight_bits) if conv.bias is not None else None
            mixed = nn.functional.conv1d(self.drop(spk_ch), w_q, b_q, stride=conv.stride, padding=conv.padding)
        else:
            mixed = conv(self.drop(spk_ch))

        if self.glu_mode == "relu":
            out_ch = nn.functional.relu(mixed)
        elif self.glu_mode == "hard_sigmoid":
            a_part, g_part = mixed.chunk(2, dim=-2)
            out_ch = a_part * nn.functional.hardsigmoid(g_part)
        else:
            out_ch = nn.functional.glu(mixed, dim=-2)

        out = out_ch.transpose(-1, -2) * dt_info.valid_mask.unsqueeze(-1).to(u.dtype)
        return out, spikes, {
            "states_last": states[:, -1, :].detach(),
            "membrane_final": neuron_stats["membrane_final"],
        }


class VariableDtSpikingSSM(BaseSequenceModel):
    """Principal Phase 3 variable-Delta-t Spiking State Space sequence classifier."""

    model_family = "variable_dt_spiking_ssm"
    baseline_role = "phase3_primary_spiking_backbone"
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
        spiking_mode: str = "parallel_no_reset",
        output_mode: str = "binary",
        recurrence_mode: str = "parallel",
        initial_dt_mode: str = "onset",
        delta_t_mode: str = "true_delta_t",
        speed_scale: float = 1.0,
        reference_dt_sec: float = 0.01,
        learnable_vth: bool = True,
        qat_enabled: bool = False,
        qat_weight_bits: int = 8,
        qat_state_bits: int = 16,
        norm_mode: str = "layernorm",
        glu_mode: str = "glu",
    ) -> None:
        super().__init__()
        if norm_mode not in ("layernorm", "learned_scale", "folded_batchnorm"):
            raise ValueError(f"Unsupported norm_mode '{norm_mode}'.")
        self.d_model = int(d_model)
        self.state_dim = int(state_dim)
        self.num_layers = int(num_layers)
        self.pooling = str(pooling)
        self.discretization = str(discretization)
        self.spiking_mode = str(spiking_mode)
        self.output_mode = str(output_mode)
        self.recurrence_mode = str(recurrence_mode)
        self.initial_dt_mode = str(initial_dt_mode)
        self.delta_t_mode = str(delta_t_mode)
        self.speed_scale = float(speed_scale)
        self.reference_dt_sec = float(reference_dt_sec)
        self.qat_enabled = bool(qat_enabled)
        self.qat_weight_bits = int(qat_weight_bits)
        self.qat_state_bits = int(qat_state_bits)
        self.norm_mode = str(norm_mode)
        self.glu_mode = str(glu_mode)

        self.encoder: nn.Module = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                VariableDtSpikingSSMBlock(
                    d_model=d_model,
                    state_dim=state_dim,
                    discretization=discretization,
                    spiking_mode=spiking_mode,
                    output_mode=output_mode,
                    recurrence_mode=recurrence_mode,
                    dropout=dropout,
                    learnable_vth=learnable_vth,
                    qat_enabled=qat_enabled,
                    qat_weight_bits=qat_weight_bits,
                    qat_state_bits=qat_state_bits,
                    glu_mode=glu_mode,
                )
                for _ in range(num_layers)
            ]
        )
        if self.norm_mode == "learned_scale":
            self.norms = nn.ModuleList(
                [LearnedAffineScale(d_model, qat_enabled=qat_enabled, qat_weight_bits=qat_weight_bits) for _ in range(num_layers)]
            )
        elif self.norm_mode == "folded_batchnorm":
            self.norms = nn.ModuleList(
                [MaskedBatchNorm1d(d_model, qat_enabled=qat_enabled, qat_weight_bits=qat_weight_bits) for _ in range(num_layers)]
            )
        else:
            self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout) if dropout > 0.0 else nn.Identity() for _ in range(num_layers)]
        )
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
        spiking_mode_override: str | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], DeltaTInfo]:
        dt_info = self._compute_dt_info(
            x,
            lengths=lengths,
            timestamps_us=timestamps_us,
            delta_t_mode_override=delta_t_mode_override,
            speed_scale_override=speed_scale_override,
        )

        if self.qat_enabled and isinstance(self.encoder, nn.Linear):
            w_q = ste_symmetric_fake_quant(self.encoder.weight, self.qat_weight_bits)
            b_q = ste_symmetric_fake_quant(self.encoder.bias, self.qat_weight_bits) if self.encoder.bias is not None else None
            h = nn.functional.linear(x, w_q, b_q)
        else:
            h = self.encoder(x)
        h = h * dt_info.valid_mask.unsqueeze(-1).to(h.dtype)

        spike_records: dict[str, torch.Tensor] = {}
        for idx, (block, norm, drop) in enumerate(zip(self.blocks, self.norms, self.dropouts, strict=False)):
            if isinstance(norm, (LearnedAffineScale, MaskedBatchNorm1d)):
                z = norm(h, valid_mask=dt_info.valid_mask) * dt_info.valid_mask.unsqueeze(-1).to(h.dtype)
            else:
                z = norm(h) * dt_info.valid_mask.unsqueeze(-1).to(h.dtype)
            z_out, spk, _ = block(
                z,
                dt_info,
                discretization_override=discretization_override,
                recurrence_override=recurrence_override,
                spiking_mode_override=spiking_mode_override,
            )
            spike_records[f"ssm_layer_{idx}"] = (
                spk * dt_info.valid_mask.unsqueeze(-1).to(spk.dtype)
            ).detach()
            h = (h + drop(z_out)) * dt_info.valid_mask.unsqueeze(-1).to(h.dtype)

        return h, spike_records, dt_info

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del durations_us
        h, _, dt_info = self._encode_sequence(x, lengths=lengths, timestamps_us=timestamps_us)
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
        spiking_mode_override: str | None = None,
    ) -> ModelOutput:
        del durations_us
        h, spike_records, dt_info = self._encode_sequence(
            x,
            lengths=lengths,
            timestamps_us=timestamps_us,
            delta_t_mode_override=delta_t_mode_override,
            speed_scale_override=speed_scale_override,
            discretization_override=discretization_override,
            recurrence_override=recurrence_override,
            spiking_mode_override=spiking_mode_override,
        )
        pooled = pool_sequence(h, lengths=dt_info.safe_lengths, mode=self.pooling)
        if self.qat_enabled:
            w_q = ste_symmetric_fake_quant(self.classifier.weight, self.qat_weight_bits)
            b_q = ste_symmetric_fake_quant(self.classifier.bias, self.qat_weight_bits) if self.classifier.bias is not None else None
            logits = nn.functional.linear(pooled, w_q, b_q)
        else:
            logits = self.classifier(pooled)

        valid_dts = dt_info.delta_t_us[dt_info.valid_mask]
        mean_k = float(dt_info.safe_lengths.float().mean().item())
        eff_spiking = spiking_mode_override or self.spiking_mode
        exp_ops = float(self.num_layers * mean_k * self.state_dim)
        if eff_spiking == "sequential_reset":
            exp_ops += float(self.num_layers * mean_k * self.d_model)

        aux_stats: dict[str, Any] = {
            "discretization": discretization_override or self.discretization,
            "spiking_mode": eff_spiking,
            "output_mode": self.output_mode,
            "delta_t_mode": delta_t_mode_override or self.delta_t_mode,
            "recurrence_mode": recurrence_override or self.recurrence_mode,
            "qat_enabled": self.qat_enabled,
            "zero_token_samples": dt_info.zero_token_samples,
            "exp_ops_per_sample": exp_ops,
            "mean_valid_tokens": mean_k,
            "delta_t_summary_us": {
                "mean": float(valid_dts.mean().item()) if valid_dts.numel() > 0 else 0.0,
                "median": float(valid_dts.median().item()) if valid_dts.numel() > 0 else 0.0,
                "min": float(valid_dts.min().item()) if valid_dts.numel() > 0 else 0.0,
                "max": float(valid_dts.max().item()) if valid_dts.numel() > 0 else 0.0,
            },
        }
        return ModelOutput(logits=logits, spike_records=spike_records, aux_stats=aux_stats)

    def fold_batchnorm_for_inference(self) -> VariableDtSpikingSSM:
        """Return an eval-mode copy with ``MaskedBatchNorm1d`` folded into static affine parameters."""
        import copy

        folded = copy.deepcopy(self)
        folded.eval()
        with torch.no_grad():
            for idx, norm in enumerate(folded.norms):
                if isinstance(norm, MaskedBatchNorm1d):
                    scale, shift = norm.get_folded_affine()
                    affine = LearnedAffineScale(
                        folded.d_model,
                        qat_enabled=norm.qat_enabled,
                        qat_weight_bits=norm.qat_weight_bits,
                    ).to(scale.device)
                    affine.weight.copy_(scale)
                    affine.bias.copy_(shift)
                    affine.eval()
                    folded.norms[idx] = affine
        return folded
