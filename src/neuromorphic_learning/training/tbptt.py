"""Truncated Backpropagation Through Time (TBPTT) trainer for VariableDtSpikingSSM (WP4)."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.models.spiking_ssm.dt_discretization import (
    compute_discretization_factors,
    parameterize_stable_eigenvalues,
)
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import (
    piecewise_quadratic_surrogate,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    apply_padding_state_freeze,
    extract_inter_token_intervals,
    variable_dt_parallel_scan,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM


def forward_variable_dt_ssm_chunked_tbptt(
    model: VariableDtSpikingSSM,
    x: torch.Tensor,
    lengths: torch.Tensor,
    timestamps_us: torch.Tensor | None,
    targets: torch.Tensor,
    criterion: nn.Module,
    chunk_size: int = 16,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run causal Truncated BPTT over chunks of length ``W = chunk_size``.

    Recurrent SSM states ``h`` and membrane potentials ``u`` are carried across chunk
    boundaries strictly detached so credit assignment is bounded to window ``W`` while
    preserving full causal sequence state progression.
    """
    bsz, k_max, _ = x.shape
    w = max(1, int(chunk_size))
    dt_info = extract_inter_token_intervals(
        timestamps_us=timestamps_us,
        token_lengths=lengths,
        batch_size=bsz,
        seq_len=k_max,
        device=x.device,
        initial_dt_mode=model.initial_dt_mode,
        reference_dt_sec=model.reference_dt_sec,
        delta_t_mode=model.delta_t_mode,
        speed_scale=model.speed_scale,
    )

    n_layers = len(model.blocks)
    # Carried detached states across chunks
    carry_h: list[torch.Tensor | None] = [None] * n_layers
    carry_u: list[torch.Tensor | None] = [None] * n_layers
    carry_s: list[torch.Tensor | None] = [None] * n_layers

    num_chunks = (k_max + w - 1) // w
    total_loss_val = 0.0
    last_logits: torch.Tensor | None = None
    running_pool_sum = torch.zeros((bsz, model.d_model), device=x.device, dtype=torch.float32)
    running_pool_cnt = torch.zeros((bsz, 1), device=x.device, dtype=torch.float32)

    for c_idx, start in enumerate(range(0, k_max, w)):
        end = min(k_max, start + w)
        x_c = x[:, start:end, :]
        mask_c = dt_info.valid_mask[:, start:end]
        dt_norm_c = dt_info.delta_t_norm[:, start:end]
        dt_sec_c = dt_info.delta_t_sec[:, start:end]

        h_c = model.encoder(x_c) * mask_c.unsqueeze(-1).to(x_c.dtype)

        for l_idx, (block, norm, drop) in enumerate(zip(model.blocks, model.norms, model.dropouts, strict=False)):
            z_c = norm(h_c) * mask_c.unsqueeze(-1).to(h_c.dtype)
            with torch.amp.autocast("cuda", enabled=False):
                z_f = z_c.float()
                lam = parameterize_stable_eigenvalues(block.log_lambda_neg_real, block.lambda_imag)
                dt_scale = torch.exp(block.log_dt.float()).clamp(min=1e-4, max=100.0)
                dt_eff = dt_norm_c.unsqueeze(-1) * dt_scale.view(1, 1, -1)
                a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=block.discretization)
                b_mat = torch.complex(block.B_real.float(), block.B_imag.float())
                b_u = b_scale * torch.einsum("bkh,ph->bkp", z_f.to(torch.complex64), b_mat)
                a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, b_u, mask_c)

                # Inject carried initial state from previous chunk into step 0 of this chunk
                prev_h = carry_h[l_idx]
                if prev_h is not None:
                    b_u_f = b_u_f.clone()
                    b_u_f[:, 0, :] = b_u_f[:, 0, :] + a_bar_f[:, 0, :] * prev_h.detach()

                states_c = variable_dt_parallel_scan(a_bar_f, b_u_f)
                carry_h[l_idx] = states_c[:, -1, :].detach()

                c_mat = torch.complex(block.C_real.float(), block.C_imag.float())
                y_c = torch.einsum("bkp,hp->bkh", states_c, c_mat).real + z_f * block.D.float().view(1, 1, -1)
                y_c = y_c * mask_c.unsqueeze(-1).to(y_c.dtype)

            # Spiking neuron with detached carry for sequential reset or parallel post-scan
            vth = block.neuron.get_threshold().view(1, block.h)
            if block.spiking_mode == "parallel_no_reset":
                u_norm = y_c / vth.unsqueeze(1)
                spk_c = block.neuron._emit_from_normalized(u_norm) * mask_c.unsqueeze(-1).to(y_c.dtype)
            else:
                tau_m = block.neuron.get_tau_m_sec().view(1, block.h)
                alpha = torch.exp(-dt_sec_c.unsqueeze(-1) / tau_m.unsqueeze(1))
                prev_u = carry_u[l_idx]
                prev_s = carry_s[l_idx]
                u = prev_u.detach() if prev_u is not None else torch.zeros((bsz, block.h), device=x.device)
                s_prev = prev_s.detach() if prev_s is not None else torch.zeros((bsz, block.h), device=x.device)
                spk_list = []
                for step_k in range(end - start):
                    m_k = mask_c[:, step_k].unsqueeze(-1).to(torch.float32)
                    u_cand = alpha[:, step_k, :] * u + y_c[:, step_k, :] - vth * s_prev
                    u = m_k * u_cand + (1.0 - m_k) * u
                    u_norm_k = u / vth
                    s_bin_k = piecewise_quadratic_surrogate(u_norm_k - 1.0) * m_k
                    spk_list.append(s_bin_k)
                    s_prev = s_bin_k.detach()
                carry_u[l_idx] = u.detach()
                carry_s[l_idx] = s_prev.detach()
                spk_c = torch.stack(spk_list, dim=1)

            out_ch = block.output_linear(block.drop(spk_c.transpose(-1, -2)))
            z_out_c = out_ch.transpose(-1, -2) * mask_c.unsqueeze(-1).to(h_c.dtype)
            h_c = (h_c + drop(z_out_c)) * mask_c.unsqueeze(-1).to(h_c.dtype)

        # Truncated chunk loss over running mean-pooled valid states (detached prefix + current chunk)
        m_f = mask_c.unsqueeze(-1).to(torch.float32)
        chunk_sum = (h_c.float() * m_f).sum(dim=1)
        chunk_cnt = m_f.sum(dim=1)
        total_cnt = (running_pool_cnt + chunk_cnt).clamp_min(1.0)
        pooled_c = (running_pool_sum.detach() + chunk_sum) / total_cnt

        running_pool_sum = (running_pool_sum + chunk_sum).detach()
        running_pool_cnt = (running_pool_cnt + chunk_cnt).detach()

        logits_c = model.classifier(pooled_c)
        # Only compute/backprop loss on chunks that have at least one valid token
        loss_c = criterion(logits_c, targets) / float(num_chunks)
        loss_c.backward()
        total_loss_val += float(loss_c.item())
        if c_idx == num_chunks - 1:
            last_logits = logits_c.detach()

    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    assert last_logits is not None
    correct = int((last_logits.argmax(dim=-1) == targets).sum().item())
    return {
        "loss": total_loss_val,
        "correct": float(correct),
        "total": float(bsz),
        "num_chunks": float(num_chunks),
    }


def train_tbptt_epoch(
    model: VariableDtSpikingSSM,
    dataloader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    chunk_size: int = 16,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Train one epoch with Truncated BPTT."""
    model.train()
    t0 = time.perf_counter()
    tot_loss = 0.0
    tot_correct = 0.0
    tot_n = 0.0

    for batch in dataloader:
        b_dev = batch.to(device)
        safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
        optimizer.zero_grad(set_to_none=True)
        stats = forward_variable_dt_ssm_chunked_tbptt(
            model=model,
            x=b_dev.tokens,
            lengths=safe_l,
            timestamps_us=b_dev.token_timestamps_us,
            targets=b_dev.targets,
            criterion=criterion,
            chunk_size=chunk_size,
            grad_clip=grad_clip,
        )
        optimizer.step()
        tot_loss += stats["loss"] * stats["total"]
        tot_correct += stats["correct"]
        tot_n += stats["total"]

    return {
        "loss": tot_loss / max(1.0, tot_n),
        "accuracy": tot_correct / max(1.0, tot_n),
        "duration_sec": time.perf_counter() - t0,
    }
