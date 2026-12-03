"""Phase 3 variable-Delta-t distribution, Mode C reset equivalence, and SRAM profiling (WP1-WP3)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from neuromorphic_learning.evaluation.tokens import TokenizationOutput
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    extract_inter_token_intervals,
)


def summarize_delta_t_distribution(
    outputs: list[TokenizationOutput],
    initial_dt_mode: str = "onset",
) -> dict[str, Any]:
    """Compute min, median, mean, p95, max Delta-t (us) across TokenizationOutput batches."""
    all_dts: list[np.ndarray] = []
    zero_tok_total = 0
    for out in outputs:
        bsz, k_max, _ = out.tokens.shape
        info = extract_inter_token_intervals(
            timestamps_us=out.token_timestamps_us,
            token_lengths=out.token_lengths,
            batch_size=bsz,
            seq_len=k_max,
            device=out.tokens.device,
            initial_dt_mode=initial_dt_mode,
        )
        zero_tok_total += info.zero_token_samples
        valid_dts = info.delta_t_us[info.valid_mask].detach().cpu().numpy()
        if valid_dts.size > 0:
            all_dts.append(valid_dts)

    if not all_dts:
        return {"available": False, "zero_token_samples": zero_tok_total}

    arr = np.concatenate(all_dts, axis=0)
    return {
        "available": True,
        "num_valid_intervals": int(arr.size),
        "zero_token_samples": int(zero_tok_total),
        "min_us": float(np.min(arr)),
        "p25_us": float(np.percentile(arr, 25)),
        "median_us": float(np.median(arr)),
        "mean_us": float(np.mean(arr)),
        "p95_us": float(np.percentile(arr, 95)),
        "max_us": float(np.max(arr)),
    }


@torch.no_grad()
def compare_parallel_vs_sequential_reset(
    model: Any,
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    timestamps_us: torch.Tensor | None,
) -> dict[str, Any]:
    """Mode C evaluation: compare parallel_no_reset vs. sequential_reset on identical inputs."""
    model.eval()
    dev = tokens.device

    def _sync() -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(dev)

    _sync()
    t0 = time.perf_counter()
    out_par = model.forward_with_stats(
        tokens, lengths=lengths, timestamps_us=timestamps_us, spiking_mode_override="parallel_no_reset"
    )
    _sync()
    par_ms = (time.perf_counter() - t0) * 1000.0

    _sync()
    t1 = time.perf_counter()
    out_seq = model.forward_with_stats(
        tokens, lengths=lengths, timestamps_us=timestamps_us, spiking_mode_override="sequential_reset"
    )
    _sync()
    seq_ms = (time.perf_counter() - t1) * 1000.0

    logit_diff = float((out_par.logits - out_seq.logits).abs().max().item())
    pred_agree = float((out_par.logits.argmax(-1) == out_seq.logits.argmax(-1)).float().mean().item())

    spk_diffs: list[float] = []
    for k in out_par.spike_records:
        if k in out_seq.spike_records:
            p_cnt = float(out_par.spike_records[k].sum().item())
            s_cnt = float(out_seq.spike_records[k].sum().item())
            spk_diffs.append(abs(p_cnt - s_cnt) / max(1.0, p_cnt))

    return {
        "max_logit_abs_diff": logit_diff,
        "prediction_agreement": pred_agree,
        "mean_relative_spike_count_diff": float(np.mean(spk_diffs)) if spk_diffs else 0.0,
        "parallel_latency_ms": float(par_ms),
        "sequential_latency_ms": float(seq_ms),
    }


def estimate_hardware_sram_footprint(
    model: Any,
    weight_bits: int = 8,
    state_bits: int = 16,
) -> dict[str, Any]:
    """Estimate analytical SRAM footprint for SpiNNaker2 (19 MB) and Loihi 2 (128 NeuroCores)."""
    from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier

    bb = model.backbone if isinstance(model, TokenizedSequenceClassifier) else model
    param_count = int(sum(p.numel() for p in model.parameters()))
    weight_bytes = int((param_count * weight_bits + 7) // 8)

    n_layers = int(getattr(bb, "num_layers", len(getattr(bb, "blocks", []))))
    p_dim = int(getattr(bb, "state_dim", 64))
    h_dim = int(getattr(bb, "d_model", 128))
    # Complex state (2 * P) + membrane (H) per layer
    state_elems = n_layers * (2 * p_dim + h_dim)
    state_bytes = int((state_elems * state_bits + 7) // 8)
    total_sram_bytes = weight_bytes + state_bytes

    spinnaker2_sram_budget = 19 * 1024 * 1024
    return {
        "parameter_count": param_count,
        "weight_bits": int(weight_bits),
        "state_bits": int(state_bits),
        "estimated_weight_bytes": weight_bytes,
        "estimated_state_bytes_per_sample": state_bytes,
        "estimated_total_sram_bytes": total_sram_bytes,
        "estimated_total_sram_kb": float(total_sram_bytes / 1024.0),
        "fits_spinnaker2_19mb_sram": total_sram_bytes <= spinnaker2_sram_budget,
        "spinnaker2_sram_utilization_pct": float(100.0 * total_sram_bytes / spinnaker2_sram_budget),
        "is_analytical_estimate": True,
    }
