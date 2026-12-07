"""Causal e-prop (Bellec et al., 2020) forward-only variable-Delta-t spiking sequence model (WP4)."""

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
    update_filtered_eligibility_trace,
)


class _PiecewiseQuadraticSpikeFn(torch.autograd.Function):
    """Heaviside spike forward with piecewise-quadratic surrogate derivative backward."""

    @staticmethod
    def forward(ctx: Any, v_norm: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(v_norm)
        return (v_norm >= 1.0).to(torch.float32)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> torch.Tensor:
        (v_norm,) = ctx.saved_tensors
        grad_out = grad_outputs[0]
        return grad_out * surrogate_piecewise_derivative(v_norm)


class EPropSpikingSequenceModel(BaseSequenceModel):
    """Variable-Delta-t Recurrent Spiking SNN/SSM trained via strictly causal forward-only e-prop.

    Uses the three-factor rule ``Delta W_{ji} = sum_k L_j(k) * psi_j(k) * eps_{ji}(k)``
    with zero backpropagation through time, supporting both symmetric feedback
    (``feedback_mode="symmetric"``) and fixed random broadcast feedback
    (``feedback_mode="random"``).
    """

    model_family = "eprop_spiking_rnn"
    baseline_role = "phase3_local_learning_eprop"
    supports_timestamps = True
    tau_m_sec: torch.Tensor
    random_feedback: torch.Tensor
    w_rec: nn.Linear | None

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        feedback_mode: str = "symmetric",
        tau_m_min_sec: float = 0.005,
        tau_m_max_sec: float = 0.080,
        vth: float = 1.0,
        use_recurrent: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if feedback_mode not in ("symmetric", "random"):
            raise ValueError(f"Unsupported feedback_mode '{feedback_mode}'. Expected 'symmetric' or 'random'.")
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.num_classes = int(num_classes)
        self.feedback_mode = str(feedback_mode)
        self.vth = float(vth)
        self.use_recurrent = bool(use_recurrent)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Heterogeneous LIF time constants spanning [tau_m_min_sec, tau_m_max_sec]
        tau_init = torch.exp(torch.linspace(math.log(tau_m_min_sec), math.log(tau_m_max_sec), d_model))
        self.register_buffer("tau_m_sec", tau_init)

        self.w_in = nn.Linear(input_dim, d_model, bias=True)
        nn.init.xavier_uniform_(self.w_in.weight)
        nn.init.zeros_(self.w_in.bias)

        if self.use_recurrent:
            self.w_rec = nn.Linear(d_model, d_model, bias=False)
            nn.init.orthogonal_(self.w_rec.weight, gain=0.5)
        else:
            self.w_rec = None

        self.classifier = nn.Linear(d_model, num_classes, bias=True)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        # Fixed random feedback matrix B_fb of shape (num_classes, d_model) for broadcast e-prop
        b_fb = torch.randn(num_classes, d_model) / math.sqrt(float(d_model))
        self.register_buffer("random_feedback", b_fb)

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
            timestamps_us=timestamps_us,
            token_lengths=lengths,
            batch_size=bsz,
            seq_len=k_max,
            device=x.device,
        )
        alpha = torch.exp(-dt_info.delta_t_sec.unsqueeze(-1) / self.tau_m_sec.view(1, 1, -1))

        v = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        s_prev = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        spk_out = torch.zeros((bsz, k_max, self.d_model), device=x.device, dtype=torch.float32)

        for k in range(k_max):
            m_k = dt_info.valid_mask[:, k].unsqueeze(-1).to(torch.float32)
            drive = self.w_in(x[:, k, :].float())
            if self.w_rec is not None:
                drive = drive + self.w_rec(s_prev)
            v_cand = alpha[:, k, :] * v + drive - self.vth * s_prev
            v = m_k * v_cand + (1.0 - m_k) * v
            s_k = ((v / self.vth) >= 1.0).to(torch.float32) * m_k
            spk_out[:, k, :] = s_k
            s_prev = s_k

        pooled = pool_sequence(spk_out, lengths=dt_info.safe_lengths, mode="mean")
        logits = self.classifier(pooled)
        return ModelOutput(
            logits=logits,
            spike_records={"eprop_spikes": spk_out},
            aux_stats={"feedback_mode": self.feedback_mode, "mean_valid_tokens": float(dt_info.safe_lengths.float().mean().item())},
        )

    def forward_bptt(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> ModelOutput:
        """Differentiable SG-BPTT forward pass matching ``forward_with_stats`` topology."""
        del durations_us
        bsz, k_max, _ = x.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us,
            token_lengths=lengths,
            batch_size=bsz,
            seq_len=k_max,
            device=x.device,
        )
        alpha = torch.exp(-dt_info.delta_t_sec.unsqueeze(-1) / self.tau_m_sec.view(1, 1, -1))

        v = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        s_prev = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        spk_steps: list[torch.Tensor] = []

        for k in range(k_max):
            m_k = dt_info.valid_mask[:, k].unsqueeze(-1).to(torch.float32)
            drive = self.w_in(x[:, k, :].float())
            if self.w_rec is not None:
                drive = drive + self.w_rec(s_prev)
            v_cand = alpha[:, k, :] * v + drive - self.vth * s_prev
            v = m_k * v_cand + (1.0 - m_k) * v
            s_k_raw = _PiecewiseQuadraticSpikeFn.apply(v / self.vth)
            s_k = s_k_raw * m_k
            spk_steps.append(s_k)
            s_prev = s_k

        spk_out = torch.stack(spk_steps, dim=1) if spk_steps else torch.zeros((bsz, 0, self.d_model), device=x.device)
        pooled = pool_sequence(spk_out, lengths=dt_info.safe_lengths, mode="mean")
        logits = self.classifier(pooled)
        return ModelOutput(
            logits=logits,
            spike_records={"eprop_spikes": spk_out},
            aux_stats={"training_rule": "sg_bptt", "mean_valid_tokens": float(dt_info.safe_lengths.float().mean().item())},
        )

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        timestamps_us: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.forward_with_stats(x, lengths=lengths, timestamps_us=timestamps_us, durations_us=durations_us)
        return pool_sequence(out.spike_records["eprop_spikes"], lengths=lengths, mode="mean")

    @torch.no_grad()
    def compute_eprop_gradients_stepwise(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        timestamps_us: torch.Tensor | None,
        targets: torch.Tensor,
    ) -> dict[str, Any]:
        """Strictly forward-only causal e-prop gradient accumulation (O(1) memory in K).

        Writes accumulated analytical three-factor gradients directly into ``.grad`` on
        ``w_in``, ``w_rec``, and ``classifier`` without creating any autograd graph over time.
        """
        bsz, k_max, _ = x.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us,
            token_lengths=lengths,
            batch_size=bsz,
            seq_len=k_max,
            device=x.device,
        )
        alpha_all = torch.exp(-dt_info.delta_t_sec.unsqueeze(-1) / self.tau_m_sec.view(1, 1, -1))

        v = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        s_prev = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)

        # Eligibility traces: (B, H_out, H_in) for exact variable-alpha per output neuron j
        eps_in = torch.zeros((bsz, self.d_model, self.input_dim), device=x.device, dtype=torch.float32)
        eps_bias = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)
        eps_rec = (
            torch.zeros((bsz, self.d_model, self.d_model), device=x.device, dtype=torch.float32)
            if self.w_rec is not None
            else None
        )

        grad_w_in = torch.zeros_like(self.w_in.weight)
        grad_b_in = torch.zeros_like(self.w_in.bias)
        grad_w_rec = torch.zeros_like(self.w_rec.weight) if self.w_rec is not None else None
        grad_w_cls = torch.zeros_like(self.classifier.weight)
        grad_b_cls = torch.zeros_like(self.classifier.bias)

        y_onehot = F.one_hot(targets, num_classes=self.num_classes).to(torch.float32)
        total_ce_t = torch.zeros((), device=x.device, dtype=torch.float32)
        total_valid_steps = float(dt_info.valid_mask.sum().item())
        denom = max(1.0, total_valid_steps)

        fb_mat: torch.Tensor = (
            self.classifier.weight if self.feedback_mode == "symmetric" else self.random_feedback
        )
        mean_spikes_acc = torch.zeros((bsz, self.d_model), device=x.device, dtype=torch.float32)

        for k in range(k_max):
            m_k_1d = dt_info.valid_mask[:, k]
            m_k = m_k_1d.unsqueeze(-1).to(torch.float32)
            x_k = x[:, k, :].float()
            a_k = alpha_all[:, k, :]  # (B, H)

            drive = self.w_in(x_k)
            if self.w_rec is not None:
                drive = drive + self.w_rec(s_prev)

            v_cand = a_k * v + drive - self.vth * s_prev
            v = m_k * v_cand + (1.0 - m_k) * v

            u_norm = v / self.vth
            s_k = (u_norm >= 1.0).to(torch.float32) * m_k
            psi_k = surrogate_piecewise_derivative(u_norm) * m_k

            # Update strictly causal eligibility traces (no future information, no BPTT graph)
            eps_in = update_filtered_eligibility_trace(
                eps_in, a_k.unsqueeze(-1), x_k.unsqueeze(1), valid_mask_k=m_k_1d
            )
            eps_bias = update_filtered_eligibility_trace(
                eps_bias, a_k, torch.ones_like(eps_bias), valid_mask_k=m_k_1d
            )
            if eps_rec is not None and grad_w_rec is not None:
                eps_rec = update_filtered_eligibility_trace(
                    eps_rec, a_k.unsqueeze(-1), s_prev.unsqueeze(1), valid_mask_k=m_k_1d
                )

            # Per-step causal readout and learning signal L_j(k)
            logits_k = self.classifier(s_k)
            probs_k = F.softmax(logits_k, dim=-1)
            loss_k = -(y_onehot * torch.log(probs_k.clamp_min(1e-8))).sum(dim=-1) * m_k.squeeze(-1)
            total_ce_t = total_ce_t + loss_k.sum()

            err_k = (probs_k - y_onehot) * m_k  # (B, C)
            grad_w_cls += torch.einsum("bc,bh->ch", err_k, s_k) / denom
            grad_b_cls += err_k.sum(dim=0) / denom

            learning_sig_k = err_k @ fb_mat  # (B, H)
            mod_sig_k = (learning_sig_k * psi_k) / (self.vth * denom)  # (B, H)

            # Three-factor update: sum_b mod_sig(b, j) * eps(b, j, i)
            grad_w_in += torch.einsum("bj,bji->ji", mod_sig_k, eps_in)
            grad_b_in += (mod_sig_k * eps_bias).sum(dim=0)
            if eps_rec is not None and grad_w_rec is not None:
                grad_w_rec += torch.einsum("bj,bji->ji", mod_sig_k, eps_rec)

            mean_spikes_acc += s_k
            s_prev = s_k

        # Populate .grad buffers directly for standard optimizer.step()
        self.w_in.weight.grad = grad_w_in
        self.w_in.bias.grad = grad_b_in
        if self.w_rec is not None and grad_w_rec is not None:
            self.w_rec.weight.grad = grad_w_rec
        self.classifier.weight.grad = grad_w_cls
        self.classifier.bias.grad = grad_b_cls

        pooled_final = mean_spikes_acc / dt_info.safe_lengths.unsqueeze(-1).to(torch.float32)
        final_logits = self.classifier(pooled_final)
        correct = int((final_logits.argmax(dim=-1) == targets).sum().item())
        return {
            "loss": float(total_ce_t.item()) / denom,
            "correct": float(correct),
            "total": float(bsz),
            "trace_norm": float(eps_in.norm().item()),
        }


def train_eprop_epoch(
    model: EPropSpikingSequenceModel,
    dataloader: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Train one epoch via strictly causal forward-only e-prop."""
    model.train()
    t0 = time.perf_counter()
    tot_loss = 0.0
    tot_correct = 0.0
    tot_n = 0.0
    trace_norms: list[float] = []

    for batch in dataloader:
        b_dev = batch.to(device)
        safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
        optimizer.zero_grad(set_to_none=True)
        stats = model.compute_eprop_gradients_stepwise(
            x=b_dev.tokens,
            lengths=safe_l,
            timestamps_us=b_dev.token_timestamps_us,
            targets=b_dev.targets,
        )
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        tot_loss += stats["loss"] * stats["total"]
        tot_correct += stats["correct"]
        tot_n += stats["total"]
        trace_norms.append(stats["trace_norm"])

    return {
        "loss": tot_loss / max(1.0, tot_n),
        "accuracy": tot_correct / max(1.0, tot_n),
        "mean_trace_norm": float(sum(trace_norms) / max(1, len(trace_norms))),
        "duration_sec": time.perf_counter() - t0,
    }
