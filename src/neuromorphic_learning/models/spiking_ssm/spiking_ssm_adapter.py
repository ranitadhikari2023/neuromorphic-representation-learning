"""Adapter for SpikingSSMs (Shen et al., AAAI 2025; MIT-licensed shenshuaijie/SDN).

Adapted from ``https://github.com/shenshuaijie/SDN`` (MIT License, Copyright (c)
2024 Shuaijie Shen; see ``THIRD_PARTY_LICENSE_SDN.txt``) with ``einops`` calls
replaced by native PyTorch tensor operations so it runs cleanly inside the
verified Phase 0/1 ``.venv`` without additional package installs.

Supports both:
- ``neuron_type="sdn"``: Parallel Surrogate Dynamic Network membrane predictor
  using the official TorchScript checkpoint ``assets/mem_pred_d8k8_125.pkl``.
- ``neuron_type="bptt"``: Sequential leaky integrate-and-reset neuron for
  ground-truth temporal reset verification.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput, pool_sequence

_DEFAULT_SDN_CKPT = Path(__file__).resolve().parent / "assets" / "mem_pred_d8k8_125.pkl"


class _PiecewiseQuadraticSurrogate(torch.autograd.Function):
    """Piecewise quadratic surrogate gradient from shenshuaijie/SDN."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if x.requires_grad:
            ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        (x,) = ctx.saved_tensors
        x_abs = x.abs()
        mask = x_abs > 1.0
        grad_x: torch.Tensor = (grad_output * (-x_abs + 1.0)).masked_fill_(mask, 0.0)
        return grad_x


def piecewise_quadratic_surrogate(x: torch.Tensor) -> torch.Tensor:
    out: torch.Tensor = _PiecewiseQuadraticSurrogate.apply(x)
    return out


class SDNNeuron(nn.Module):
    """Parallel Surrogate Dynamic Network spiking neuron (Shen et al., 2025)."""

    def __init__(self, ckpt_path: str | Path = _DEFAULT_SDN_CKPT) -> None:
        super().__init__()
        ckpt = Path(ckpt_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"SDN TorchScript checkpoint not found: {ckpt}")
        self.predictor = torch.jit.load(str(ckpt)).eval()
        for param in self.predictor.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mem = self._predict_membrane(x)
        return piecewise_quadratic_surrogate(mem + x - 1.0)

    @torch.no_grad()
    def _predict_membrane(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        seq_len = x.size(-1)
        pred: torch.Tensor = self.predictor(x.detach().reshape(-1, 1, seq_len)).reshape(shape)
        return pred


class BPTTNeuron(nn.Module):
    """Sequential LIF neuron with reset used in shenshuaijie/SDN."""

    def __init__(self, tau: float = 0.125, vth: float = 1.0, v_r: float = 0.0) -> None:
        super().__init__()
        self.tau = tau
        self.vth = vth
        self.v_r = v_r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = torch.zeros_like(x[..., 0])
        out: list[torch.Tensor] = []
        for idx in range(x.size(-1)):
            u = u * self.tau + x[..., idx]
            s = piecewise_quadratic_surrogate(u - self.vth)
            out.append(s)
            u = (1.0 - s.detach()) * u + s.detach() * self.v_r
        return torch.stack(out, dim=-1)


class S4DKernel(nn.Module):
    """Diagonal S4 convolution kernel using Vandermonde materialization."""

    def __init__(
        self,
        d_model: int,
        n_state: int = 64,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        channels: int = 1,
    ) -> None:
        super().__init__()
        h_dim = d_model
        half_n = max(1, n_state // 2)
        log_dt = torch.rand(h_dim) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        c_param = torch.randn(channels, h_dim, half_n, dtype=torch.cfloat)

        self.C = nn.Parameter(torch.view_as_real(c_param))
        self.log_dt = nn.Parameter(log_dt)
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(h_dim, half_n)))
        a_imag = math.pi * torch.arange(half_n, dtype=torch.float32).unsqueeze(0).expand(h_dim, half_n).clone()
        self.A_imag = nn.Parameter(a_imag)

    def forward(self, seq_len: int) -> torch.Tensor:
        dt = torch.exp(self.log_dt).clamp(min=1e-5, max=1.0)
        c_cpx = torch.view_as_complex(self.C)  # (C, H, N/2)
        a_cpx = -torch.exp(self.log_A_real) + 1j * self.A_imag  # (H, N/2)

        dt_a = a_cpx * dt.unsqueeze(-1)  # (H, N/2)
        steps = torch.arange(seq_len, device=a_cpx.device, dtype=torch.float32)
        k_exp = torch.exp(dt_a.unsqueeze(-1) * steps)  # (H, N/2, L)
        c_scaled = c_cpx * (torch.exp(dt_a) - 1.0) / a_cpx  # (C, H, N/2)
        kernel = 2.0 * torch.einsum("chn,hnl->chl", c_scaled, k_exp).real
        return kernel


class SS4DBlock(nn.Module):
    """Spiking S4D layer adapted from ``shenshuaijie/SDN``."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        neuron_type: str = "sdn",
        learnable_vth: bool = True,
        dropout: float = 0.1,
        bidirectional: bool = False,
        channels: int = 1,
    ) -> None:
        super().__init__()
        self.h = d_model
        self.d_state = d_state
        self.learnable_vth = learnable_vth
        self.bidirectional = bidirectional
        self.channels = channels

        eff_channels = channels * (2 if bidirectional else 1)
        self.D = nn.Parameter(torch.randn(channels, d_model))
        if learnable_vth:
            self.ln_vth = nn.Parameter(torch.zeros(d_model, 1))

        self.kernel = S4DKernel(d_model=d_model, n_state=d_state, channels=eff_channels)
        if neuron_type == "sdn":
            self.neuron: nn.Module = SDNNeuron()
        elif neuron_type == "bptt":
            self.neuron = BPTTNeuron()
        else:
            raise ValueError(f"Unsupported SpikingSSM neuron_type: {neuron_type}")

        self.dropout = nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()
        self.output_linear = nn.Sequential(
            nn.Conv1d(d_model * channels, 2 * d_model * channels, kernel_size=1),
            nn.GLU(dim=-2),
        )

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on ``(B, H, L)`` returning ``(out, spikes)``."""
        seq_len = u.size(-1)
        k = self.kernel(seq_len)  # (eff_C, H, L)
        if self.bidirectional:
            k0, k1 = k.view(2, self.channels, self.h, seq_len)
            k = F.pad(k0, (0, seq_len)) + F.pad(k1.flip(-1), (seq_len, 0))

        n_fft = 2 * seq_len
        k_f = torch.fft.rfft(k, n=n_fft)  # (C, H, F)
        u_f = torch.fft.rfft(u, n=n_fft)  # (B, H, F)
        y_f = torch.einsum("bhf,chf->bchf", u_f, k_f)
        y = torch.fft.irfft(y_f, n=n_fft)[..., :seq_len]

        y = y + torch.einsum("bhl,ch->bchl", u, self.D)
        y = y.reshape(u.shape[0], self.channels * self.h, seq_len)

        if self.learnable_vth:
            y = y / torch.exp(self.ln_vth)

        spikes = self.neuron(y)
        out = self.output_linear(self.dropout(spikes))
        return out, spikes


class SpikingSSMBaseline(BaseSequenceModel):
    """Adapted SpikingSSMs sequence classifier wrapping ``SS4DBlock`` layers."""

    model_family = "spiking_ssm"
    baseline_role = "primary_spiking_downstream"

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        d_state: int = 64,
        num_layers: int = 2,
        neuron_type: str = "sdn",
        dropout: float = 0.1,
        bidirectional: bool = False,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.neuron_type = neuron_type
        self.encoder = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                SS4DBlock(
                    d_model=d_model,
                    d_state=d_state,
                    neuron_type=neuron_type,
                    dropout=dropout,
                    bidirectional=bidirectional,
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout) if dropout > 0.0 else nn.Identity() for _ in range(num_layers)]
        )
        self.classifier = nn.Linear(d_model, num_classes)

    def _encode_sequence(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self.encoder(x)  # (B, L, D)
        h_ch = h.transpose(-1, -2)  # (B, D, L)
        spike_records: dict[str, torch.Tensor] = {}

        for idx, (block, norm, drop) in enumerate(zip(self.blocks, self.norms, self.dropouts, strict=False)):
            z = norm(h_ch.transpose(-1, -2)).transpose(-1, -2)
            z_out, spk = block(z)
            spike_records[f"ssm_layer_{idx}"] = spk.transpose(-1, -2).detach()  # (B, L, D)
            h_ch = h_ch + drop(z_out)

        return h_ch.transpose(-1, -2), spike_records

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, _ = self._encode_sequence(x)
        return pool_sequence(out, lengths=lengths, mode=self.pooling)

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> ModelOutput:
        out, spike_records = self._encode_sequence(x)
        pooled = pool_sequence(out, lengths=lengths, mode=self.pooling)
        logits = self.classifier(pooled)
        return ModelOutput(
            logits=logits,
            spike_records=spike_records,
            aux_stats={"neuron_type": self.neuron_type},
        )
