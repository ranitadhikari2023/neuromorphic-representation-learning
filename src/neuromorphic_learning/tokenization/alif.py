"""Adaptive Leaky Integrate-and-Fire (ALIF) learnable event tokenizer (WP4)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.tokens import TokenizationOutput
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import (
    piecewise_quadratic_surrogate,
)
from neuromorphic_learning.tokenization.base import BaseEventTokenizer


class ALIFTokenizer(BaseEventTokenizer):
    """Learnable multi-timescale Adaptive LIF (ALIF) event tokenizer.

    Maintains fast membrane potential ``V`` and slow spike-frequency adaptation
    state ``b`` with dynamic effective threshold ``V_th(t) = V_th0 + beta_a * b(t)``.
    Setting ``beta_a=0.0`` and ``learnable_beta=False`` recovers standard fixed-threshold
    LIF for controlled ablation.
    """

    def __init__(
        self,
        input_channels: int = 700,
        token_dim: int = 128,
        dt_us: float = 1000.0,
        max_steps: int = 1000,
        tau_m_range_ms: tuple[float, float] = (2.0, 20.0),
        tau_a_range_ms: tuple[float, float] = (50.0, 500.0),
        beta_a: float = 1.8,
        v_th0: float = 1.0,
        min_active_spikes: int = 1,
        target_tokens: float = 64.0,
        lambda_tok: float = 0.1,
        lambda_spk: float = 0.01,
        max_tokens: int | None = 256,
        use_checkpointing: bool = False,
        learnable_tau: bool = True,
        learnable_beta: bool = True,
        emit_overshoot: bool = False,
    ) -> None:
        enc_name = "lif" if (beta_a == 0.0 and not learnable_beta) else "alif"
        super().__init__(
            input_channels=input_channels,
            token_dim=token_dim,
            encoder_type=enc_name,
            is_graded=bool(emit_overshoot),
        )
        self.emit_overshoot = bool(emit_overshoot)
        self.dt_us = float(dt_us)
        self.max_steps = int(max_steps)
        self.v_th0 = float(v_th0)
        self.min_active_spikes = max(1, int(min_active_spikes))
        self.target_tokens = float(target_tokens)
        self.lambda_tok = float(lambda_tok)
        self.lambda_spk = float(lambda_spk)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.use_checkpointing = bool(use_checkpointing)
        self.learnable_tau = bool(learnable_tau)
        self.learnable_beta = bool(learnable_beta)

        # Sparse event-indexed input weights (N_channels, D_tok)
        scale = 4.0 / math.sqrt(float(input_channels))
        self.input_weight = nn.Parameter(torch.randn(input_channels, token_dim) * scale)

        # Log-uniform heterogeneous initialization for tau_m and tau_a
        lo_m, hi_m = float(tau_m_range_ms[0]), float(tau_m_range_ms[1])
        lo_a, hi_a = float(tau_a_range_ms[0]), float(tau_a_range_ms[1])
        tau_m_init = torch.exp(torch.linspace(math.log(lo_m), math.log(hi_m), token_dim))
        tau_a_init = torch.exp(torch.linspace(math.log(lo_a), math.log(hi_a), token_dim))

        # Parameterize via unconstrained raw values -> softplus + floor for strict positivity
        m_target = (tau_m_init - 0.5).clamp(min=1e-3)
        a_target = (tau_a_init - 1.0).clamp(min=1e-3)
        raw_m = m_target + torch.log1p(-torch.exp(-m_target))
        raw_a = a_target + torch.log1p(-torch.exp(-a_target))
        if self.learnable_tau:
            self.raw_tau_m = nn.Parameter(raw_m)
            self.raw_tau_a = nn.Parameter(raw_a)
        else:
            self.register_buffer("raw_tau_m", raw_m)
            self.register_buffer("raw_tau_a", raw_a)

        if self.learnable_beta:
            b_target = torch.full((token_dim,), max(1e-3, float(beta_a)))
            raw_b = b_target + torch.log1p(-torch.exp(-b_target))
            self.raw_beta_a = nn.Parameter(raw_b)
        else:
            self.register_buffer("raw_beta_a", torch.full((token_dim,), float(beta_a)))

        self._last_raw_event_counts: torch.Tensor | None = None

    def get_time_constants_ms(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return positive ``(tau_m_ms, tau_a_ms, beta_a)`` parameter tensors."""
        tau_m = F.softplus(self.raw_tau_m) + 0.5
        tau_a = F.softplus(self.raw_tau_a) + 1.0
        beta = F.softplus(self.raw_beta_a) if self.learnable_beta else self.raw_beta_a
        return tau_m, tau_a, beta

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        mean_ev = float(raw_event_counts.to(torch.float64).mean().item()) if raw_event_counts.numel() > 0 else 0.0
        # Sparse event lookup adds D_tok ACs per incoming spike; ALIF state decay uses elementwise MACs
        ac_ops = mean_ev * float(self.token_dim)
        n_steps = float(min(self.max_steps, 1000))
        mac_ops = n_steps * float(self.token_dim) * 3.0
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

    def _run_chunk(
        self,
        drive_chunk: torch.Tensor,
        v: torch.Tensor,
        b_state: torch.Tensor,
        z_prev: torch.Tensor,
        alpha_m: torch.Tensor,
        alpha_a: torch.Tensor,
        beta_a: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        spikes_list: list[torch.Tensor] = []
        z_bin_list: list[torch.Tensor] = []
        for s in range(drive_chunk.shape[1]):
            z_det = z_prev.detach()
            b_state = alpha_a * b_state + z_det
            v_th = self.v_th0 + beta_a * b_state
            v = alpha_m * v + drive_chunk[:, s, :] - v_th * z_det
            diff = v - v_th
            z = piecewise_quadratic_surrogate(diff)
            z_bin_list.append(z)
            if self.emit_overshoot:
                spikes_list.append(z * (1.0 + F.relu(diff)))
            else:
                spikes_list.append(z)
            z_prev = z
        return torch.stack(spikes_list, dim=1), torch.stack(z_bin_list, dim=1), v, b_state, z_prev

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
        dt_ms = eff_dt_us * 1e-3
        tau_m, tau_a, beta_a = self.get_time_constants_ms()
        alpha_m = torch.exp(-dt_ms / tau_m).unsqueeze(0)
        alpha_a = torch.exp(-dt_ms / tau_a).unsqueeze(0)
        beta_row = beta_a.unsqueeze(0)

        v = torch.zeros((bs, self.token_dim), dtype=torch.float32, device=device)
        b_state = torch.zeros((bs, self.token_dim), dtype=torch.float32, device=device)
        z_prev = torch.zeros((bs, self.token_dim), dtype=torch.float32, device=device)

        if self.use_checkpointing and self.training and n_steps > 250:
            chunk_sz = 200
            spk_chunks: list[torch.Tensor] = []
            zbin_chunks: list[torch.Tensor] = []
            for start in range(0, n_steps, chunk_sz):
                d_sub = drive[:, start : start + chunk_sz, :]
                z_chunk, zb_chunk, v, b_state, z_prev = grad_checkpoint(
                    self._run_chunk,
                    d_sub,
                    v,
                    b_state,
                    z_prev,
                    alpha_m,
                    alpha_a,
                    beta_row,
                    use_reentrant=False,
                )
                spk_chunks.append(z_chunk)
                zbin_chunks.append(zb_chunk)
            spikes = torch.cat(spk_chunks, dim=1)
            z_bin = torch.cat(zbin_chunks, dim=1)
        else:
            spikes, z_bin, _, _, _ = self._run_chunk(drive, v, b_state, z_prev, alpha_m, alpha_a, beta_row)

        # Zero out steps beyond each sample's actual recording duration
        step_times = (torch.arange(n_steps, device=device, dtype=torch.float64) + 0.5) * eff_dt_us
        valid_time_mask = step_times.unsqueeze(0) <= (durs.to(device=device, dtype=torch.float64).unsqueeze(1) + eff_dt_us)
        spikes = spikes * valid_time_mask.unsqueeze(-1).to(spikes.dtype)
        z_bin = z_bin * valid_time_mask.unsqueeze(-1).to(z_bin.dtype)

        # Population-activity compaction with gradient-preserving index_put
        step_spk_counts = z_bin.sum(dim=-1)  # (B, n_steps) - differentiable via z_bin!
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

        # Differentiable budget & firing-rate regularization via straight-through soft gate
        soft_gate = torch.sigmoid((step_spk_counts - (float(self.min_active_spikes) - 0.5)) * 4.0)
        soft_gate = soft_gate * valid_time_mask.to(soft_gate.dtype)
        gate_ste = emit_mask.to(spikes.dtype) + (soft_gate - soft_gate.detach())
        k_mean = gate_ste.sum(dim=1).mean()
        firing_rate = z_bin.mean()

        aux_loss = (
            self.lambda_tok * ((k_mean / max(1.0, self.target_tokens)) - 1.0) ** 2
            + self.lambda_spk * firing_rate
        )

        token_lengths = raw_lengths.clamp(max=k_max)
        metadata: dict[str, Any] = {
            "aux_loss": aux_loss,
            "target_tokens": self.target_tokens,
            "eff_dt_us": eff_dt_us,
            "n_fine_steps": n_steps,
            "firing_rate": float(firing_rate.detach().item()),
            "mean_tau_m_ms": float(tau_m.detach().mean().item()),
            "mean_tau_a_ms": float(tau_a.detach().mean().item()),
            "mean_beta_a": float(beta_a.detach().mean().item()),
        }
        return self._finalize_output(
            tokens=tokens,
            token_lengths=token_lengths,
            token_timestamps_us=timestamps,
            raw_event_counts=counts,
            durations_us=durs,
            max_possible_tokens=n_steps,
            max_tokens=cap,
            metadata=metadata,
        )
