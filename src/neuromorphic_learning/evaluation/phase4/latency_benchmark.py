"""Phase 4 decomposed latency, percentile distribution, throughput, and q_RTF benchmarking (WP4.7)."""

from __future__ import annotations

import statistics
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.latency import _slice_first_raw_sample, _sync_if_cuda


def summarize_distribution_ms(samples_ms: list[float]) -> dict[str, float]:
    """Compute mean, std, median, P95, P99, min, and max in milliseconds."""
    if not samples_ms:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "std_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(statistics.pstdev(samples_ms)) if len(samples_ms) > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


@torch.no_grad()
def measure_decomposed_latency(
    *,
    tokenizer: nn.Module,
    backbone: nn.Module,
    sample_batch: RawEventBatch,
    device: torch.device | str,
    batch_size_target: int = 1,
    warmup_iters: int = 10,
    timed_iters: int = 100,
    use_amp_fp16: bool = False,
    num_cpu_threads: int | None = None,
) -> dict[str, Any]:
    """Measure T_prep, T_tok, T_io, T_model, T_decode, T_e2e, throughput, and q_RTF."""
    dev = torch.device(device)
    prev_threads = torch.get_num_threads()
    if dev.type == "cpu" and num_cpu_threads is not None:
        torch.set_num_threads(int(num_cpu_threads))

    try:
        tokenizer.eval().to(dev)
        backbone.eval().to(dev)

        if batch_size_target == 1 and sample_batch.batch_size > 1:
            host_batch = _slice_first_raw_sample(sample_batch)
        else:
            host_batch = sample_batch

        bio_dur_ms = float(host_batch.durations_us.float().mean().item() / 1000.0)
        raw_events_in_batch = int(host_batch.event_counts.sum().item())

        def _step_once() -> tuple[float, float, float, float, float, float, int]:
            # T_prep: copy / slice preparation on host
            _sync_if_cuda(dev)
            t0 = time.perf_counter()
            cpu_events = host_batch.events.clone()
            cpu_counts = host_batch.event_counts.clone()
            cpu_durs = host_batch.durations_us.clone()
            t1 = time.perf_counter()

            # T_io (host -> device) + T_tok
            ev_dev = cpu_events.to(dev)
            cnt_dev = cpu_counts.to(dev)
            dur_dev = cpu_durs.to(dev)
            _sync_if_cuda(dev)
            t2 = time.perf_counter()

            tok_out = tokenizer(ev_dev, event_counts=cnt_dev, durations_us=dur_dev, max_tokens=256)
            _sync_if_cuda(dev)
            t3 = time.perf_counter()

            safe_l = tok_out.token_lengths.clamp(min=1, max=max(1, int(tok_out.tokens.shape[1])))
            if use_amp_fp16 and dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    if getattr(backbone, "supports_timestamps", False):
                        logits = backbone(
                            tok_out.tokens,
                            lengths=safe_l,
                            timestamps_us=tok_out.token_timestamps_us,
                            durations_us=tok_out.sample_durations_us,
                        )
                    else:
                        logits = backbone(tok_out.tokens, lengths=safe_l)
            else:
                if getattr(backbone, "supports_timestamps", False):
                    logits = backbone(
                        tok_out.tokens,
                        lengths=safe_l,
                        timestamps_us=tok_out.token_timestamps_us,
                        durations_us=tok_out.sample_durations_us,
                    )
                else:
                    logits = backbone(tok_out.tokens, lengths=safe_l)
            _sync_if_cuda(dev)
            t4 = time.perf_counter()

            _ = logits.argmax(dim=-1).cpu()
            _sync_if_cuda(dev)
            t5 = time.perf_counter()

            t_prep = (t1 - t0) * 1000.0
            t_io = (t2 - t1) * 1000.0
            t_tok = (t3 - t2) * 1000.0
            t_model = (t4 - t3) * 1000.0
            t_decode = (t5 - t4) * 1000.0
            t_e2e = (t5 - t0) * 1000.0
            n_toks = int(tok_out.token_lengths.sum().item())
            return t_prep, t_io, t_tok, t_model, t_decode, t_e2e, n_toks

        for _ in range(warmup_iters):
            _ = _step_once()

        vecs: dict[str, list[float]] = {
            "t_prep_ms": [],
            "t_io_ms": [],
            "t_tok_ms": [],
            "t_model_ms": [],
            "t_decode_ms": [],
            "t_e2e_ms": [],
        }
        valid_toks = 0
        for _ in range(timed_iters):
            p, io, tk, md, dc, e2e, n_toks = _step_once()
            vecs["t_prep_ms"].append(p)
            vecs["t_io_ms"].append(io)
            vecs["t_tok_ms"].append(tk)
            vecs["t_model_ms"].append(md)
            vecs["t_decode_ms"].append(dc)
            vecs["t_e2e_ms"].append(e2e)
            valid_toks = n_toks

        model_stats = summarize_distribution_ms(vecs["t_model_ms"])
        e2e_stats = summarize_distribution_ms(vecs["t_e2e_ms"])
        bs = host_batch.batch_size
        mean_e2e_sec = max(e2e_stats["mean_ms"] / 1000.0, 1e-9)
        mean_model_sec = max(model_stats["mean_ms"] / 1000.0, 1e-9)

        return {
            "batch_size": int(bs),
            "device": str(dev),
            "use_amp_fp16": bool(use_amp_fp16),
            "cpu_threads": int(torch.get_num_threads()) if dev.type == "cpu" else None,
            "warmup_iters": int(warmup_iters),
            "timed_iters": int(timed_iters),
            "mean_bio_duration_ms": bio_dur_ms,
            "valid_tokens_in_batch": int(valid_toks),
            "raw_events_in_batch": int(raw_events_in_batch),
            "T_prep": summarize_distribution_ms(vecs["t_prep_ms"]),
            "T_io": summarize_distribution_ms(vecs["t_io_ms"]),
            "T_tok": summarize_distribution_ms(vecs["t_tok_ms"]),
            "T_model": model_stats,
            "T_decode": summarize_distribution_ms(vecs["t_decode_ms"]),
            "T_e2e": e2e_stats,
            "q_RTF_model_mean": float(model_stats["mean_ms"] / max(bio_dur_ms, 1e-9)),
            "q_RTF_model_median": float(model_stats["median_ms"] / max(bio_dur_ms, 1e-9)),
            "q_RTF_e2e_mean": float(e2e_stats["mean_ms"] / max(bio_dur_ms, 1e-9)),
            "throughput_model_samples_per_sec": float(bs / mean_model_sec),
            "throughput_e2e_samples_per_sec": float(bs / mean_e2e_sec),
            "throughput_e2e_tokens_per_sec": float(valid_toks / mean_e2e_sec),
            "throughput_e2e_raw_events_per_sec": float(raw_events_in_batch / mean_e2e_sec),
            "raw_vectors_ms": vecs,
        }
    finally:
        torch.set_num_threads(prev_threads)
