"""Phase 3 temporal robustness evaluation: speed scaling, timing jitter, and Delta-t ablations (WP2/WP3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.embeddings import perturb_raw_event_batch


def scale_raw_event_batch_speed(
    batch: RawEventBatch,
    speed_scale: float,
) -> RawEventBatch:
    """Scale raw event timestamps by ``1 / speed_scale`` (2.0x faster -> half durations/intervals)."""
    factor = 1.0 / max(1e-6, float(speed_scale))
    t_scaled = batch.t_us.detach().cpu().to(torch.float64) * factor
    durs_scaled = (batch.durations_us.detach().cpu().to(torch.float64) * factor).clamp(min=1.0)
    x_cpu = batch.x.detach().cpu().clone()
    p_cpu = batch.p.detach().cpu().clone()
    events = torch.stack([t_scaled, x_cpu.to(torch.float64), p_cpu.to(torch.float64)], dim=-1)
    return RawEventBatch(
        events=events,
        t_us=t_scaled,
        x=x_cpu,
        p=p_cpu,
        event_counts=batch.event_counts.detach().cpu().clone(),
        durations_us=durs_scaled,
        targets=batch.targets.detach().cpu().clone(),
    )


@torch.no_grad()
def evaluate_variable_dt_temporal_robustness(
    model: Any,
    dataloader: Any,
    device: torch.device | str = "cpu",
    jitter_sigmas_us: Sequence[float] = (500.0, 2000.0, 10000.0),
    speed_scales: Sequence[float] = (0.5, 1.0, 2.0),
    seed: int = 42,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate accuracy and prediction consistency under jitter, speed scaling, and dt ablation."""
    dev = torch.device(device)
    model.eval()
    model.to(dev)
    gen = torch.Generator().manual_seed(int(seed))

    from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier

    is_tokenized = isinstance(model, TokenizedSequenceClassifier)
    bb = model.backbone if is_tokenized else model
    supports_dt_override = hasattr(bb, "delta_t_mode")

    total = 0
    orig_correct = 0
    orig_preds_all: list[torch.Tensor] = []

    jitter_correct: dict[float, int] = {float(s): 0 for s in jitter_sigmas_us}
    jitter_agree: dict[float, int] = {float(s): 0 for s in jitter_sigmas_us}

    speed_correct: dict[float, int] = {float(f): 0 for f in speed_scales}
    speed_agree: dict[float, int] = {float(f): 0 for f in speed_scales}

    dt_ablation_modes = ("true_delta_t", "shuffled_delta_t", "constant_mean_delta_t", "uniform_reference")
    dt_ablation_correct: dict[str, int] = {m: 0 for m in dt_ablation_modes}
    dt_ablation_agree: dict[str, int] = {m: 0 for m in dt_ablation_modes}

    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        if not isinstance(batch, RawEventBatch):
            raise TypeError("evaluate_variable_dt_temporal_robustness requires RawEventBatch.")

        b_dev = batch.to(dev)
        y_dev = b_dev.targets
        bsz = b_dev.batch_size
        total += bsz

        out_orig = model.forward_with_stats(b_dev)
        preds_orig = out_orig.logits.argmax(dim=-1)
        orig_correct += int((preds_orig == y_dev).sum().item())
        orig_preds_all.append(preds_orig.cpu())

        for sigma in jitter_sigmas_us:
            s_f = float(sigma)
            jit_b = perturb_raw_event_batch(batch, mode="jitter", sigma_us=s_f, generator=gen).to(dev)
            preds_j = model.forward_with_stats(jit_b).logits.argmax(dim=-1)
            jitter_correct[s_f] += int((preds_j == y_dev).sum().item())
            jitter_agree[s_f] += int((preds_j == preds_orig).sum().item())

        for factor in speed_scales:
            f_val = float(factor)
            if abs(f_val - 1.0) < 1e-8:
                preds_s = preds_orig
            else:
                sp_b = scale_raw_event_batch_speed(batch, speed_scale=f_val).to(dev)
                preds_s = model.forward_with_stats(sp_b).logits.argmax(dim=-1)
            speed_correct[f_val] += int((preds_s == y_dev).sum().item())
            speed_agree[f_val] += int((preds_s == preds_orig).sum().item())

        if supports_dt_override:
            tok_out = model._tokenize(b_dev) if is_tokenized else None
            if tok_out is not None:
                k_max = int(tok_out.tokens.shape[1])
                safe_l = tok_out.token_lengths.clamp(min=1, max=max(1, k_max))
                for mode in dt_ablation_modes:
                    out_m = bb.forward_with_stats(
                        tok_out.tokens,
                        lengths=safe_l,
                        timestamps_us=tok_out.token_timestamps_us,
                        durations_us=tok_out.sample_durations_us,
                        delta_t_mode_override=mode,
                    )
                    preds_m = out_m.logits.argmax(dim=-1)
                    dt_ablation_correct[mode] += int((preds_m == y_dev).sum().item())
                    dt_ablation_agree[mode] += int((preds_m == preds_orig).sum().item())

    if total == 0:
        return {"available": False, "reason": "Empty dataloader."}

    orig_acc = orig_correct / total
    jitter_res = {
        str(int(float(s))): {
            "sigma_us": float(s),
            "accuracy": float(jitter_correct[float(s)] / total),
            "accuracy_drop": float(orig_acc - jitter_correct[float(s)] / total),
            "prediction_consistency": float(jitter_agree[float(s)] / total),
        }
        for s in jitter_sigmas_us
    }
    speed_res = {
        f"{float(f):.2f}x": {
            "speed_scale": float(f),
            "accuracy": float(speed_correct[float(f)] / total),
            "accuracy_drop": float(orig_acc - speed_correct[float(f)] / total),
            "prediction_consistency": float(speed_agree[float(f)] / total),
        }
        for f in speed_scales
    }
    dt_ablation_res: dict[str, Any] = {}
    if supports_dt_override:
        for mode in dt_ablation_modes:
            acc_m = dt_ablation_correct[mode] / total
            dt_ablation_res[mode] = {
                "accuracy": float(acc_m),
                "accuracy_drop_vs_true": float(orig_acc - acc_m),
                "prediction_consistency": float(dt_ablation_agree[mode] / total),
            }

    return {
        "available": True,
        "samples_evaluated": int(total),
        "baseline_accuracy": float(orig_acc),
        "jitter_us": jitter_res,
        "speed_scaling": speed_res,
        "delta_t_ablation": dt_ablation_res,
    }
