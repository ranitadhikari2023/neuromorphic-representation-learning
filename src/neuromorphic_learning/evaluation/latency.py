"""Standardized latency and throughput benchmarking with CUDA synchronization."""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _get_hardware_label(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        return str(torch.cuda.get_device_name(device))
    return platform.processor() or platform.machine() or "cpu"


def _summarize_timings_ms(timings_ms: list[float]) -> dict[str, float]:
    if not timings_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "std_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "mean_ms": float(statistics.mean(timings_ms)),
        "median_ms": float(statistics.median(timings_ms)),
        "std_ms": float(statistics.pstdev(timings_ms)) if len(timings_ms) > 1 else 0.0,
        "min_ms": float(min(timings_ms)),
        "max_ms": float(max(timings_ms)),
    }


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    sample_batch: torch.Tensor,
    lengths: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    warmup_iters: int = 5,
    timed_iters: int = 20,
    preprocess_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    tokenizer_fn: Callable[[torch.Tensor], Any] | None = None,
) -> dict[str, Any]:
    """Measure separated preprocessing, tokenizer/encoder, backbone inference, and end-to-end latency.

    Uses ``torch.cuda.synchronize()`` around GPU timings and evaluates both the
    provided batch size and single-sample (``batch_size=1``) latency.
    """
    dev = torch.device(device)
    model.eval()
    model.to(dev)
    hardware_name = _get_hardware_label(dev)

    x_batch = sample_batch.to(dev)
    len_batch = lengths.to(dev) if lengths is not None else None
    batch_size = int(x_batch.shape[0])
    seq_len = int(x_batch.shape[1]) if x_batch.ndim >= 2 else 1

    def _invoke_model(x_in: torch.Tensor, l_in: torch.Tensor | None) -> Any:
        return model(x_in, lengths=l_in) if _accepts_lengths(model) else model(x_in)

    def _run_batch(x_in: torch.Tensor, l_in: torch.Tensor | None) -> dict[str, Any]:
        prep_times: list[float] = []
        tok_times: list[float] = []
        model_times: list[float] = []
        e2e_times: list[float] = []

        for _ in range(warmup_iters):
            x_cur = preprocess_fn(x_in) if preprocess_fn is not None else x_in
            l_cur = l_in
            if tokenizer_fn is not None:
                tok_out = tokenizer_fn(x_cur)
                if isinstance(tok_out, tuple):
                    x_cur, l_cur = tok_out[0], tok_out[1]
                else:
                    x_cur = tok_out
            _ = _invoke_model(x_cur, l_cur)
        _sync_if_cuda(dev)

        for _ in range(timed_iters):
            _sync_if_cuda(dev)
            t0 = time.perf_counter()
            x_cur = preprocess_fn(x_in) if preprocess_fn is not None else x_in
            _sync_if_cuda(dev)
            t1 = time.perf_counter()
            l_cur = l_in
            if tokenizer_fn is not None:
                tok_out = tokenizer_fn(x_cur)
                if isinstance(tok_out, tuple):
                    x_cur, l_cur = tok_out[0], tok_out[1]
                else:
                    x_cur = tok_out
                _sync_if_cuda(dev)
            t2 = time.perf_counter()
            _ = _invoke_model(x_cur, l_cur)
            _sync_if_cuda(dev)
            t3 = time.perf_counter()

            prep_times.append((t1 - t0) * 1000.0)
            tok_times.append((t2 - t1) * 1000.0)
            model_times.append((t3 - t2) * 1000.0)
            e2e_times.append((t3 - t0) * 1000.0)

        bs = int(x_in.shape[0])
        model_stats = _summarize_timings_ms(model_times)
        mean_sec = max(model_stats["mean_ms"] / 1000.0, 1e-9)
        result: dict[str, Any] = {
            "batch_size": bs,
            "sequence_length": seq_len,
            "device": str(dev),
            "hardware_name": hardware_name,
            "warmup_iters": warmup_iters,
            "timed_iters": timed_iters,
            "preprocessing": _summarize_timings_ms(prep_times),
            "tokenizer": _summarize_timings_ms(tok_times),
            "tokenizer_measured": tokenizer_fn is not None,
            "model_inference": model_stats,
            "end_to_end": _summarize_timings_ms(e2e_times),
            "samples_per_sec": float(bs / mean_sec),
            "tokens_per_sec": float((bs * seq_len) / mean_sec),
        }
        return result

    batch_metrics = _run_batch(x_batch, len_batch)
    single_x = x_batch[:1]
    single_l = len_batch[:1] if len_batch is not None else None
    single_metrics = _run_batch(single_x, single_l) if batch_size > 1 else batch_metrics

    return {
        "device": str(dev),
        "hardware_name": hardware_name,
        "single_sample": single_metrics,
        "batched": batch_metrics,
    }


def _accepts_lengths(model: nn.Module) -> bool:
    import inspect

    try:
        sig = inspect.signature(model.forward)
        return "lengths" in sig.parameters
    except (ValueError, TypeError):
        return False
