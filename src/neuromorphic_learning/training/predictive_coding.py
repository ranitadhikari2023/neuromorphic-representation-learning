"""Predictive Coding / Free-Energy Learning (D1: Temporal Spiking PCN; D2: Hybrid Local-PC) (WP4)."""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput, pool_sequence
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    extract_inter_token_intervals,
)
from neuromorphic_learning.training.eligibility_traces import (
    surrogate_piecewise_derivative,
)


class _BinarySpikeSurrogateFn(torch.autograd.Function):
    """Binary spike forward with piecewise-quadratic surrogate derivative backward."""

    @staticmethod
    def forward(ctx: Any, mu_norm: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(mu_norm)
        return (mu_norm >= 1.0).to(mu_norm.dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> torch.Tensor:
        (mu_norm,) = ctx.saved_tensors
        grad_out = grad_outputs[0]
        return grad_out * surrogate_piecewise_derivative(mu_norm)


class TemporalSpikingPCN(BaseSequenceModel):
    """Variant D1: Temporal Spiking Predictive Coding Network with Free-Energy Settling.

    Strictly separate from e-prop: minimizes explicit variational free energy
    ``F = 0.5 * ||e_0||^2 + 0.5 * ||e_1||^2 + 0.5 * lam_t * ||mu_1 - alpha(dt)*mu_1_prev||^2``
    over ``K_settle`` iterative state relaxation steps, followed by purely local
    Hebbian weight updates (zero BPTT across time or layers).
    """

    model_family = "temporal_spiking_pcn"
    baseline_role = "phase3_local_learning_pcn_d1"
    supports_timestamps = True

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        k_settle: int = 10,
        eta_state: float = 0.15,
        eta_weight: float = 0.01,
        lambda_temp: float = 0.25,
        tau_m_sec: float = 0.03,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.num_classes = int(num_classes)
        self.k_settle = int(k_settle)
        self.eta_state = float(eta_state)
        self.eta_weight = float(eta_weight)
        self.lambda_temp = float(lambda_temp)
        self.tau_m_sec = float(tau_m_sec)

        # Generative top-down decoder W_gen: latent mu_1 -> predicted input x_hat
        self.w_gen = nn.Parameter(torch.randn(input_dim, d_model) / math.sqrt(float(d_model)))
        # Supervised classification projection W_cls: mu_1 -> class logits (updated locally via e_cls)
        self.w_cls = nn.Parameter(torch.randn(num_classes, d_model) / math.sqrt(float(d_model)))
        self.b_cls = nn.Parameter(torch.zeros(num_classes))

    @staticmethod
    def _act(mu: torch.Tensor) -> torch.Tensor:
        return F.relu(mu)

    @staticmethod
    def _act_grad(mu: torch.Tensor) -> torch.Tensor:
        return (mu > 0.0).to(mu.dtype)

    @torch.no_grad()
    def _settle_step(
        self,
        x_k: torch.Tensor,
        mu_prev: torch.Tensor,
        alpha_k: torch.Tensor,
        y_onehot: torch.Tensor | None = None,
        record_fe: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Relax latent state ``mu`` to minimize free energy F for ``k_settle`` iterations."""
        prior = alpha_k.unsqueeze(-1) * mu_prev
        mu = prior + 0.5 * (x_k @ self.w_gen)
        fe_trace_t: list[torch.Tensor] = []
        bsz_f = float(max(1, x_k.shape[0]))

        for s_idx in range(self.k_settle):
            f_mu = self._act(mu)
            x_pred = f_mu @ self.w_gen.t()
            e_0 = x_k - x_pred
            e_temp = mu - prior

            if record_fe and (s_idx == 0):
                fe_t = 0.5 * (e_0.pow(2).sum() + self.lambda_temp * e_temp.pow(2).sum()) / bsz_f
            else:
                fe_t = None

            d_f_d_mu = -(e_0 @ self.w_gen) * self._act_grad(mu) + self.lambda_temp * e_temp
            if y_onehot is not None:
                logits = f_mu @ self.w_cls.t() + self.b_cls
                e_cls = F.softmax(logits, dim=-1) - y_onehot
                if fe_t is not None:
                    fe_t = fe_t + 0.5 * e_cls.pow(2).sum() / bsz_f
                d_f_d_mu = d_f_d_mu + (e_cls @ self.w_cls) * self._act_grad(mu)

            if fe_t is not None:
                fe_trace_t.append(fe_t)
            elif record_fe and s_idx > 0:
                # Only compute full trace when explicitly requested (e.g., diagnostics/tests)
                fe_mid = 0.5 * (e_0.pow(2).sum() + self.lambda_temp * e_temp.pow(2).sum()) / bsz_f
                fe_trace_t.append(fe_mid)
            mu = mu - self.eta_state * d_f_d_mu

        f_mu = self._act(mu)
        e_0 = x_k - (f_mu @ self.w_gen.t())
        if record_fe:
            e_temp = mu - prior
            fe_end = 0.5 * (e_0.pow(2).sum() + self.lambda_temp * e_temp.pow(2).sum()) / bsz_f
            if y_onehot is not None:
                e_cls = F.softmax(f_mu @ self.w_cls.t() + self.b_cls, dim=-1) - y_onehot
                fe_end = fe_end + 0.5 * e_cls.pow(2).sum() / bsz_f
            fe_trace_t.append(fe_end)
        fe_trace = [float(t.item()) for t in fe_trace_t]
        return mu, e_0, fe_trace

    @torch.no_grad()
    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> ModelOutput:
        del durations_us
        bsz, k_max, _ = x.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us, token_lengths=lengths, batch_size=bsz, seq_len=k_max, device=x.device
        )
        alpha = torch.exp(-dt_info.delta_t_sec / self.tau_m_sec)  # (B, K)
        mu = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        mu_seq = torch.zeros((bsz, k_max, self.d_model), device=x.device, dtype=torch.float32)
        fe_traces: list[list[float]] = []

        for k in range(k_max):
            m_k = dt_info.valid_mask[:, k].unsqueeze(-1).to(torch.float32)
            mu_k, _, fe_k = self._settle_step(x[:, k, :].float(), mu, alpha[:, k], y_onehot=None, record_fe=(k == 0))
            mu = m_k * mu_k + (1.0 - m_k) * mu
            mu_seq[:, k, :] = self._act(mu) * m_k
            if k == 0:
                fe_traces.append(fe_k)

        pooled = pool_sequence(mu_seq, lengths=dt_info.safe_lengths, mode="mean")
        logits = pooled @ self.w_cls.t() + self.b_cls
        return ModelOutput(
            logits=logits,
            spike_records={"pcn_latents": mu_seq},
            aux_stats={"k_settle": self.k_settle, "free_energy_step0": fe_traces[0] if fe_traces else []},
        )

    def _settle_step_bptt(
        self,
        x_k: torch.Tensor,
        mu_prev: torch.Tensor,
        alpha_k: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable free-energy settling step matching ``_settle_step``."""
        prior = alpha_k.unsqueeze(-1) * mu_prev
        mu = prior + 0.5 * (x_k @ self.w_gen)
        for _ in range(self.k_settle):
            f_mu = self._act(mu)
            x_pred = f_mu @ self.w_gen.t()
            e_0 = x_k - x_pred
            e_temp = mu - prior
            d_f_d_mu = -(e_0 @ self.w_gen) * self._act_grad(mu) + self.lambda_temp * e_temp
            mu = mu - self.eta_state * d_f_d_mu
        out: torch.Tensor = mu
        return out

    def forward_bptt(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> ModelOutput:
        """Differentiable SG-BPTT forward pass matching ``forward_with_stats``."""
        del durations_us
        bsz, k_max, _ = x.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us, token_lengths=lengths, batch_size=bsz, seq_len=k_max, device=x.device
        )
        alpha = torch.exp(-dt_info.delta_t_sec / self.tau_m_sec)
        mu = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        mu_steps: list[torch.Tensor] = []

        for k in range(k_max):
            m_k = dt_info.valid_mask[:, k].unsqueeze(-1).to(torch.float32)
            mu_k = self._settle_step_bptt(x[:, k, :].float(), mu, alpha[:, k])
            mu = m_k * mu_k + (1.0 - m_k) * mu
            mu_steps.append(self._act(mu) * m_k)

        mu_seq = torch.stack(mu_steps, dim=1) if mu_steps else torch.zeros((bsz, 0, self.d_model), device=x.device)
        pooled = pool_sequence(mu_seq, lengths=dt_info.safe_lengths, mode="mean")
        logits = pooled @ self.w_cls.t() + self.b_cls
        return ModelOutput(
            logits=logits,
            spike_records={"pcn_latents": mu_seq},
            aux_stats={"k_settle": self.k_settle, "training_rule": "sg_bptt"},
        )

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.forward_with_stats(x, lengths=lengths, timestamps_us=timestamps_us, durations_us=durations_us)
        return pool_sequence(out.spike_records["pcn_latents"], lengths=lengths, mode="mean")

    @torch.no_grad()
    def local_hebbian_step(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        timestamps_us: torch.Tensor | None,
        targets: torch.Tensor,
    ) -> dict[str, float]:
        """Execute local settling + purely local Hebbian weight updates (no BPTT)."""
        bsz, k_max, _ = x.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us, token_lengths=lengths, batch_size=bsz, seq_len=k_max, device=x.device
        )
        alpha = torch.exp(-dt_info.delta_t_sec / self.tau_m_sec)
        y_onehot = F.one_hot(targets, num_classes=self.num_classes).to(torch.float32)

        mu = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        dw_gen = torch.zeros_like(self.w_gen)
        dw_cls = torch.zeros_like(self.w_cls)
        db_cls = torch.zeros_like(self.b_cls)
        mu_acc = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)

        fe_initial = 0.0
        fe_final = 0.0
        denom = max(1.0, float(dt_info.valid_mask.sum().item()))

        for k in range(k_max):
            m_k = dt_info.valid_mask[:, k].unsqueeze(-1).to(torch.float32)
            rec = k == 0
            mu_k, e_0, fe_trace = self._settle_step(
                x[:, k, :].float(), mu, alpha[:, k], y_onehot=y_onehot, record_fe=rec
            )
            mu = m_k * mu_k + (1.0 - m_k) * mu
            f_mu = self._act(mu) * m_k
            if rec and fe_trace:
                fe_initial += fe_trace[0]
                fe_final += fe_trace[-1]

            # Local Hebbian generative update: dW_gen ~ e_0^T @ f(mu)
            dw_gen += ((e_0 * m_k).t() @ f_mu) / denom
            logits_k = f_mu @ self.w_cls.t() + self.b_cls
            e_cls = (F.softmax(logits_k, dim=-1) - y_onehot) * m_k
            dw_cls -= (e_cls.t() @ f_mu) / denom
            db_cls -= e_cls.sum(dim=0) / denom
            mu_acc += f_mu

        # Apply local weight updates with mild weight decay
        self.w_gen.add_(self.eta_weight * (dw_gen - 1e-4 * self.w_gen))
        self.w_cls.add_(self.eta_weight * 2.0 * (dw_cls - 1e-4 * self.w_cls))
        self.b_cls.add_(self.eta_weight * 2.0 * db_cls)

        pooled = mu_acc / dt_info.safe_lengths.unsqueeze(-1).to(torch.float32)
        logits = pooled @ self.w_cls.t() + self.b_cls
        loss = float(F.cross_entropy(logits, targets).item())
        correct = float((logits.argmax(dim=-1) == targets).sum().item())
        return {
            "loss": loss,
            "correct": correct,
            "total": float(bsz),
            "fe_initial": fe_initial,
            "fe_final": fe_final,
        }


class BinarySpikingPCN(TemporalSpikingPCN):
    """Binary-spiking variant of TemporalSpikingPCN using surrogate gradients (WP2.3 Control B2)."""

    model_family = "binary_spiking_pcn"
    baseline_role = "phase4_1_wp2_3_binary_pcn"

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        k_settle: int = 10,
        eta_state: float = 0.15,
        eta_weight: float = 0.01,
        lambda_temp: float = 0.25,
        tau_m_sec: float = 0.03,
        vth: float = 0.5,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            d_model=d_model,
            num_classes=num_classes,
            k_settle=k_settle,
            eta_state=eta_state,
            eta_weight=eta_weight,
            lambda_temp=lambda_temp,
            tau_m_sec=tau_m_sec,
        )
        self.vth = float(vth)

    def _act(self, mu: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return _BinarySpikeSurrogateFn.apply(mu / self.vth)  # type: ignore[no-any-return]

    def _act_grad(self, mu: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return surrogate_piecewise_derivative(mu / self.vth) / self.vth


class HybridLocalPCReadout(BaseSequenceModel):
    """Variant D2: Unsupervised Local Free-Energy Front-End + Local Delta-Rule Supervised Readout.

    Front-end weights ``w_gen`` adapt strictly via unsupervised local predictive-coding
    free energy (zero label/task error propagated into front-end). A separate single-layer
    supervised linear readout learns via exact local delta rule on pooled representations.
    """

    model_family = "hybrid_local_pc_readout"
    baseline_role = "phase3_local_learning_pcn_d2"
    supports_timestamps = True

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        k_settle: int = 10,
        eta_state: float = 0.15,
        eta_pc: float = 0.01,
        lambda_temp: float = 0.25,
        tau_m_sec: float = 0.03,
    ) -> None:
        super().__init__()
        self.pc_frontend = TemporalSpikingPCN(
            input_dim=input_dim,
            d_model=d_model,
            num_classes=num_classes,
            k_settle=k_settle,
            eta_state=eta_state,
            eta_weight=eta_pc,
            lambda_temp=lambda_temp,
            tau_m_sec=tau_m_sec,
        )
        self.readout = nn.Linear(d_model, num_classes)

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> ModelOutput:
        with torch.no_grad():
            pc_out = self.pc_frontend.forward_with_stats(
                x, lengths=lengths, timestamps_us=timestamps_us, durations_us=durations_us
            )
            pooled = pool_sequence(pc_out.spike_records["pcn_latents"], lengths=lengths, mode="mean")
        logits = self.readout(pooled.detach())
        return ModelOutput(
            logits=logits,
            spike_records=pc_out.spike_records,
            aux_stats={**pc_out.aux_stats, "local_signal_scope": "unsupervised_pc_frontend_plus_local_readout"},
        )

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.pc_frontend.extract_embeddings(
            x, lengths=lengths, timestamps_us=timestamps_us, durations_us=durations_us
        )

    @torch.no_grad()
    def unsupervised_pc_update(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        timestamps_us: torch.Tensor | None,
    ) -> dict[str, float]:
        """Update PC front-end strictly unsupervised (no target labels passed)."""
        bsz, k_max, _ = x.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us, token_lengths=lengths, batch_size=bsz, seq_len=k_max, device=x.device
        )
        alpha = torch.exp(-dt_info.delta_t_sec / self.pc_frontend.tau_m_sec)
        mu = torch.zeros((bsz, self.pc_frontend.d_model), device=x.device, dtype=torch.float32)
        dw_gen = torch.zeros_like(self.pc_frontend.w_gen)
        denom = max(1.0, float(dt_info.valid_mask.sum().item()))
        fe_init, fe_end = 0.0, 0.0

        for k in range(k_max):
            m_k = dt_info.valid_mask[:, k].unsqueeze(-1).to(torch.float32)
            rec = k == 0
            mu_k, e_0, fe_t = self.pc_frontend._settle_step(
                x[:, k, :].float(), mu, alpha[:, k], y_onehot=None, record_fe=rec
            )
            mu = m_k * mu_k + (1.0 - m_k) * mu
            f_mu = self.pc_frontend._act(mu) * m_k
            if rec and fe_t:
                fe_init += fe_t[0]
                fe_end += fe_t[-1]
            dw_gen += ((e_0 * m_k).t() @ f_mu) / denom

        self.pc_frontend.w_gen.add_(self.pc_frontend.eta_weight * (dw_gen - 1e-4 * self.pc_frontend.w_gen))
        return {"fe_initial": fe_init, "fe_final": fe_end}


def train_pcn_epoch(
    model: TemporalSpikingPCN | HybridLocalPCReadout,
    dataloader: Any,
    device: torch.device,
    readout_optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """Train one epoch of TemporalSpikingPCN (D1) or HybridLocalPCReadout (D2)."""
    model.train()
    t0 = time.perf_counter()
    tot_loss = 0.0
    tot_correct = 0.0
    tot_n = 0.0
    fe_inits, fe_ends = [], []

    for batch in dataloader:
        b_dev = batch.to(device)
        safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
        if isinstance(model, TemporalSpikingPCN):
            stats = model.local_hebbian_step(b_dev.tokens, safe_l, b_dev.token_timestamps_us, b_dev.targets)
            tot_loss += stats["loss"] * stats["total"]
            tot_correct += stats["correct"]
            tot_n += stats["total"]
            fe_inits.append(stats["fe_initial"])
            fe_ends.append(stats["fe_final"])
        else:
            pc_stats = model.unsupervised_pc_update(b_dev.tokens, safe_l, b_dev.token_timestamps_us)
            fe_inits.append(pc_stats["fe_initial"])
            fe_ends.append(pc_stats["fe_final"])
            assert readout_optimizer is not None
            readout_optimizer.zero_grad(set_to_none=True)
            out = model.forward_with_stats(b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us)
            loss = F.cross_entropy(out.logits, b_dev.targets)
            loss.backward()
            readout_optimizer.step()
            bs = float(b_dev.targets.shape[0])
            tot_loss += float(loss.item()) * bs
            tot_correct += float((out.logits.argmax(-1) == b_dev.targets).sum().item())
            tot_n += bs

    return {
        "loss": tot_loss / max(1.0, tot_n),
        "accuracy": tot_correct / max(1.0, tot_n),
        "fe_initial_mean": float(sum(fe_inits) / max(1, len(fe_inits))),
        "fe_final_mean": float(sum(fe_ends) / max(1, len(fe_ends))),
        "duration_sec": time.perf_counter() - t0,
    }
