"""Balanced Resonate-and-Fire (BRF) learnable event tokenizer (WP5)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.tokens import TokenizationOutput
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import (
    piecewise_quadratic_surrogate,
)
from neuromorphic_learning.tokenization.base import BaseEventTokenizer


class BRFTokenizer(BaseEventTokenizer):
    """Balanced Resonate-and-Fire (Higuchi et al., ICML 2024) oscillatory event tokenizer.

    Maintains 2D damped oscillatory states ``(u, v)`` with angular frequencies
    ``omega_j = 2*pi*f_j`` and smooth refractory state ``q_j`` that increases
    effective damping ``b_eff = -b0 - q`` and threshold ``theta_eff = theta_0 + q``
    without collapsing oscillatory phase.

    Supports ``refractory_mode="balanced"`` (default BRF) and
    ``refractory_mode="hard_reset"`` (vanilla RF ablation).
    """

    def __init__(
        self,
        input_channels: int = 700,
        token_dim: int = 128,
        dt_us: float = 1000.0,
        max_steps: int = 1000,
        freq_range_hz: tuple[float, float] = (2.0, 100.0),
        b_min: float = 1.0,
        theta_0: float = 0.3,
        q_decay: float = 0.9,
        q_gamma: float = 0.5,
        refractory_mode: str = "balanced",
        learnable_omega: bool = True,
        min_active_spikes: int = 1,
        target_tokens: float = 64.0,
        lambda_tok: float = 0.1,
        lambda_spk: float = 0.01,
        max_tokens: int | None = 256,
        emit_overshoot: bool = False,
    ) -> None:
        if refractory_mode not in ("balanced", "hard_reset"):
            raise ValueError(f"Unsupported refractory_mode '{refractory_mode}'")
        enc_name = "rf" if refractory_mode == "hard_reset" else "brf"
        super().__init__(
            input_channels=input_channels,
            token_dim=token_dim,
            encoder_type=enc_name,
            is_graded=bool(emit_overshoot),
        )
        self.emit_overshoot = bool(emit_overshoot)
        self.dt_us = float(dt_us)
        self.max_steps = int(max_steps)
        self.b_min = float(b_min)
        self.theta_0 = float(theta_0)
        self.q_decay = float(q_decay)
        self.q_gamma = float(q_gamma)
        self.refractory_mode = str(refractory_mode)
        self.learnable_omega = bool(learnable_omega)
        self.min_active_spikes = max(1, int(min_active_spikes))
        self.target_tokens = float(target_tokens)
        self.lambda_tok = float(lambda_tok)
        self.lambda_spk = float(lambda_spk)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None

        scale = 2.0 / math.sqrt(float(input_channels))
        self.input_weight = nn.Parameter(torch.randn(input_channels, token_dim) * scale)

        # Log-spaced cochlear modulation eigenfrequencies across [2, 100] Hz
        f_lo, f_hi = float(freq_range_hz[0]), float(freq_range_hz[1])
        freqs = torch.exp(torch.linspace(math.log(f_lo), math.log(f_hi), token_dim))
        omega_init = (2.0 * math.pi * freqs).clamp(min=1e-3)
        raw_omega = omega_init + torch.log1p(-torch.exp(-omega_init))
        if self.learnable_omega:
            self.raw_omega = nn.Parameter(raw_omega)
        else:
            self.register_buffer("raw_omega", raw_omega)

        # Positive damping parameter b0 = softplus(raw_b0) + b_min
        self.raw_b0 = nn.Parameter(torch.zeros(token_dim))

    def get_oscillator_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return strictly positive ``(omega_rad_s, b0_s_inv)``."""
        omega = F.softplus(self.raw_omega) + 0.1
        b0 = F.softplus(self.raw_b0) + self.b_min
        return omega, b0

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        mean_ev = float(raw_event_counts.to(torch.float64).mean().item()) if raw_event_counts.numel() > 0 else 0.0
        ac_ops = mean_ev * float(self.token_dim)
        # 4 mults for 2D rotation + decay + refractory update per step
        n_steps = float(min(self.max_steps, 1000))
        mac_ops = n_steps * float(self.token_dim) * 6.0
        return ac_ops, mac_ops

    def _scatter_event_drive(
        self,
        t_us: torch.Tensor,
        x: torch.Tensor,
        p: torch.Tensor,
        counts: torch.Tensor,
        durs: torch.Tensor,
    ) -> tuple[torch.Tensor, float, int]:
        bs = int(counts.shape[0])
        device = self.input_weight.device
        max_dur = float(durs.max().item()) if durs.numel() > 0 else self.dt_us
        eff_dt_us = max(self.dt_us, max_dur / float(self.max_steps))
        n_steps = max(1, min(self.max_steps, int(math.ceil(max_dur / eff_dt_us))))

        drive = torch.zeros((bs, n_steps, self.token_dim), dtype=torch.float32, device=device)
        if int(t_us.numel()) == 0:
            return drive, eff_dt_us, n_steps

        batch_ids = torch.repeat_interleave(
            torch.arange(bs, device=device, dtype=torch.long),
            counts.to(device=device, dtype=torch.long),
        )
        step_ids = (
            torch.floor(t_us.to(device=device, dtype=torch.float64) / eff_dt_us)
            .to(torch.long)
            .clamp(min=0, max=n_steps - 1)
        )
        w_rows = F.embedding(x.to(device=device, dtype=torch.long), self.input_weight)
        w_rows = w_rows * p.to(device=device, dtype=torch.float32).unsqueeze(-1)
        flat_idx = batch_ids * n_steps + step_ids
        drive.view(bs * n_steps, self.token_dim).index_add_(0, flat_idx, w_rows)
        return drive, eff_dt_us, n_steps

    def step_dynamics(
        self,
        drive: torch.Tensor,
        dt_sec: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run BRF oscillatory dynamics over ``drive`` of shape ``(B, T, D)``."""
        spikes, _, u, v, q = self._step_dynamics_with_binary(drive, dt_sec=dt_sec)
        return spikes, u, v, q

    def _step_dynamics_with_binary(
        self,
        drive: torch.Tensor,
        dt_sec: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run BRF oscillatory dynamics returning ``(spikes, z_bin, u, v, q)``."""
        bs, n_steps, d = drive.shape
        device = drive.device
        omega, b0 = self.get_oscillator_params()
        angle = omega * dt_sec
        cos_w = torch.cos(angle).unsqueeze(0)
        sin_w = torch.sin(angle).unsqueeze(0)
        b0_row = b0.unsqueeze(0)

        u = torch.zeros((bs, d), dtype=torch.float32, device=device)
        v = torch.zeros((bs, d), dtype=torch.float32, device=device)
        q = torch.zeros((bs, d), dtype=torch.float32, device=device)

        in_gain = 1.0
        spikes_list: list[torch.Tensor] = []
        z_bin_list: list[torch.Tensor] = []

        for s in range(n_steps):
            if self.refractory_mode == "balanced":
                b_eff = -(b0_row + q)
                decay = torch.exp((b_eff * dt_sec).clamp(min=-20.0, max=-1e-6))
            else:
                decay = torch.exp((-b0_row * dt_sec).clamp(min=-20.0, max=-1e-6))

            u_rot = decay * (u * cos_w - v * sin_w)
            v_rot = decay * (u * sin_w + v * cos_w)
            u = u_rot + in_gain * drive[:, s, :]
            v = v_rot

            if self.refractory_mode == "balanced":
                theta_eff = self.theta_0 + q
                diff = u - theta_eff
                spk = piecewise_quadratic_surrogate(diff)
                q = self.q_decay * q + self.q_gamma * spk.detach()
            else:
                diff = u - self.theta_0
                spk = piecewise_quadratic_surrogate(diff)
                reset_keep = 1.0 - spk.detach()
                u = u * reset_keep
                v = v * reset_keep

            z_bin_list.append(spk)
            if self.emit_overshoot:
                spikes_list.append(spk * (1.0 + F.relu(diff)))
            else:
                spikes_list.append(spk)

        return torch.stack(spikes_list, dim=1), torch.stack(z_bin_list, dim=1), u, v, q

    def forward(
        self,
        events: torch.Tensor | RawEventBatch,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
        *,
        max_tokens: int | None = None,
    ) -> TokenizationOutput:
        t_us, x, p, counts, durs = self._unpack_inputs(events, event_counts, durations_us)
        bs = int(counts.shape[0])
        device = self.input_weight.device

        drive, eff_dt_us, n_steps = self._scatter_event_drive(t_us, x, p, counts, durs)
        dt_sec = eff_dt_us * 1e-6
        spikes, z_bin, _, _, _ = self._step_dynamics_with_binary(drive, dt_sec=dt_sec)

        step_times = (torch.arange(n_steps, device=device, dtype=torch.float64) + 0.5) * eff_dt_us
        valid_time_mask = step_times.unsqueeze(0) <= (
            durs.to(device=device, dtype=torch.float64).unsqueeze(1) + eff_dt_us
        )
        spikes = spikes * valid_time_mask.unsqueeze(-1).to(spikes.dtype)
        z_bin = z_bin * valid_time_mask.unsqueeze(-1).to(z_bin.dtype)

        step_spk_counts = z_bin.sum(dim=-1)
        emit_mask = (step_spk_counts.detach() >= float(self.min_active_spikes)) & valid_time_mask

        cap = max_tokens if max_tokens is not None else (self.max_tokens or n_steps)
        cap = max(1, int(cap))
        raw_lengths = emit_mask.sum(dim=1).to(torch.long)
        k_max = max(1, min(cap, int(raw_lengths.max().item())))

        slot_idx = torch.cumsum(emit_mask.to(torch.long), dim=1) - 1
        gather_mask = emit_mask & (slot_idx < k_max)
        b_idx, s_idx = torch.nonzero(gather_mask, as_tuple=True)
        k_idx = slot_idx[b_idx, s_idx]

        tokens = torch.zeros((bs, k_max, self.token_dim), dtype=spikes.dtype, device=device)
        if b_idx.numel() > 0:
            tokens[b_idx, k_idx] = spikes[b_idx, s_idx]
        else:
            tokens = tokens + 0.0 * spikes.sum()

        timestamps = torch.zeros((bs, k_max), dtype=torch.float64, device=device)
        if b_idx.numel() > 0:
            timestamps[b_idx, k_idx] = step_times[s_idx]

        soft_gate = torch.sigmoid((step_spk_counts - (float(self.min_active_spikes) - 0.5)) * 4.0)
        soft_gate = soft_gate * valid_time_mask.to(soft_gate.dtype)
        gate_ste = emit_mask.to(spikes.dtype) + (soft_gate - soft_gate.detach())
        k_mean = gate_ste.sum(dim=1).mean()
        firing_rate = z_bin.mean()

        aux_loss = (
            self.lambda_tok * ((k_mean / max(1.0, self.target_tokens)) - 1.0) ** 2
            + self.lambda_spk * firing_rate
        )

        omega, b0 = self.get_oscillator_params()
        metadata: dict[str, Any] = {
            "aux_loss": aux_loss,
            "target_tokens": self.target_tokens,
            "eff_dt_us": eff_dt_us,
            "n_fine_steps": n_steps,
            "firing_rate": float(firing_rate.detach().item()),
            "refractory_mode": self.refractory_mode,
            "mean_freq_hz": float((omega.detach() / (2.0 * math.pi)).mean().item()),
            "mean_b0": float(b0.detach().mean().item()),
        }
        return self._finalize_output(
            tokens=tokens,
            token_lengths=raw_lengths.clamp(max=k_max),
            token_timestamps_us=timestamps,
            raw_event_counts=counts,
            durations_us=durs,
            max_possible_tokens=n_steps,
            max_tokens=cap,
            metadata=metadata,
        )
