"""Standardized latency and throughput benchmarking with CUDA synchronization."""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch


def _slice_first_raw_sample(batch: RawEventBatch) -> RawEventBatch:
    c0 = int(batch.event_counts[0].item())
    return RawEventBatch(
        events=batch.events[:c0],
        t_us=batch.t_us[:c0],
        x=batch.x[:c0],
        p=batch.p[:c0],
        event_counts=batch.event_counts[:1],
        durations_us=batch.durations_us[:1],
        targets=batch.targets[:1],
    )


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
    sample_batch: torch.Tensor | RawEventBatch,
    lengths: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    warmup_iters: int = 5,
    timed_iters: int = 20,
    preprocess_fn: Callable[[Any], Any] | None = None,
    tokenizer_fn: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Measure separated preprocessing, tokenizer/encoder, backbone inference, and end-to-end latency.

    Uses ``torch.cuda.synchronize()`` around GPU timings and evaluates both the
    provided batch size and single-sample (``batch_size=1``) latency.
    """
    from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier

    dev = torch.device(device)
    model.eval()
    model.to(dev)
    hardware_name = _get_hardware_label(dev)

    eff_tok_fn = tokenizer_fn
    infer_model: nn.Module = model
    if isinstance(model, TokenizedSequenceClassifier) and eff_tok_fn is None:
        tok_mod = model.tokenizer
        max_tok = model.max_tokens
        eff_tok_fn = lambda inp: tok_mod(inp, max_tokens=max_tok)  # noqa: E731
        infer_model = model.backbone

    x_batch = sample_batch.to(dev)
    len_batch = lengths.to(dev) if lengths is not None else None
    batch_size = x_batch.batch_size if isinstance(x_batch, RawEventBatch) else int(x_batch.shape[0])
    default_seq_len = 1 if isinstance(x_batch, RawEventBatch) else (int(x_batch.shape[1]) if x_batch.ndim >= 2 else 1)

    def _invoke_model(
        x_in: Any,
        l_in: torch.Tensor | None,
        ts_in: torch.Tensor | None = None,
        dur_in: torch.Tensor | None = None,
    ) -> Any:
        if getattr(infer_model, "supports_timestamps", False):
            return infer_model(x_in, lengths=l_in, timestamps_us=ts_in, durations_us=dur_in)
        return infer_model(x_in, lengths=l_in) if _accepts_lengths(infer_model) else infer_model(x_in)

    def _run_batch(x_in: Any, l_in: torch.Tensor | None) -> dict[str, Any]:
        prep_times: list[float] = []
        tok_times: list[float] = []
        model_times: list[float] = []
        e2e_times: list[float] = []

        for _ in range(warmup_iters):
            x_cur = preprocess_fn(x_in) if preprocess_fn is not None else x_in
            l_cur = l_in
            ts_cur: torch.Tensor | None = None
            dur_cur: torch.Tensor | None = None
            if eff_tok_fn is not None:
                tok_out = eff_tok_fn(x_cur)
                if hasattr(tok_out, "tokens") and hasattr(tok_out, "token_lengths"):
                    x_cur, l_cur = tok_out.tokens, tok_out.token_lengths.clamp(min=1, max=tok_out.tokens.shape[1])
                    ts_cur = getattr(tok_out, "token_timestamps_us", None)
                    dur_cur = getattr(tok_out, "sample_durations_us", None)
                elif isinstance(tok_out, tuple):
                    x_cur, l_cur = tok_out[0], tok_out[1]
                else:
                    x_cur = tok_out
            _ = _invoke_model(x_cur, l_cur, ts_cur, dur_cur)
        _sync_if_cuda(dev)

        last_l_cur = l_in
        last_seq_len = default_seq_len
        for _ in range(timed_iters):
            _sync_if_cuda(dev)
            t0 = time.perf_counter()
            x_cur = preprocess_fn(x_in) if preprocess_fn is not None else x_in
            _sync_if_cuda(dev)
            t1 = time.perf_counter()
            l_cur = l_in
            ts_cur = None
            dur_cur = None
            if eff_tok_fn is not None:
                tok_out = eff_tok_fn(x_cur)
                if hasattr(tok_out, "tokens") and hasattr(tok_out, "token_lengths"):
                    x_cur = tok_out.tokens
                    l_cur = tok_out.token_lengths
                    ts_cur = getattr(tok_out, "token_timestamps_us", None)
                    dur_cur = getattr(tok_out, "sample_durations_us", None)
                elif isinstance(tok_out, tuple):
                    x_cur, l_cur = tok_out[0], tok_out[1]
                else:
                    x_cur = tok_out
                _sync_if_cuda(dev)
            t2 = time.perf_counter()
            if isinstance(x_cur, torch.Tensor) and x_cur.ndim >= 2:
                last_seq_len = int(x_cur.shape[1])
            safe_l = l_cur.clamp(min=1, max=max(1, last_seq_len)) if l_cur is not None else None
            _ = _invoke_model(x_cur, safe_l, ts_cur, dur_cur)
            _sync_if_cuda(dev)
            t3 = time.perf_counter()
            last_l_cur = l_cur

            prep_times.append((t1 - t0) * 1000.0)
            tok_times.append((t2 - t1) * 1000.0)
            model_times.append((t3 - t2) * 1000.0)
            e2e_times.append((t3 - t0) * 1000.0)

        bs = x_in.batch_size if isinstance(x_in, RawEventBatch) else int(x_in.shape[0])
        model_stats = _summarize_timings_ms(model_times)
        e2e_stats = _summarize_timings_ms(e2e_times)
        mean_sec = max((e2e_stats["mean_ms"] if eff_tok_fn is not None else model_stats["mean_ms"]) / 1000.0, 1e-9)
        total_valid_tokens = (
            int(last_l_cur.sum().item()) if last_l_cur is not None else int(bs * last_seq_len)
        )
        mean_valid_len = float(total_valid_tokens / max(1, bs))
        result: dict[str, Any] = {
            "batch_size": bs,
            "sequence_length": last_seq_len,
            "mean_valid_sequence_length": mean_valid_len,
            "device": str(dev),
            "hardware_name": hardware_name,
            "warmup_iters": warmup_iters,
            "timed_iters": timed_iters,
            "preprocessing": _summarize_timings_ms(prep_times),
            "tokenizer": _summarize_timings_ms(tok_times),
            "tokenizer_measured": eff_tok_fn is not None,
            "model_inference": model_stats,
            "end_to_end": e2e_stats,
            "samples_per_sec": float(bs / mean_sec),
            "tokens_per_sec": float(total_valid_tokens / mean_sec),
        }
        return result

    batch_metrics = _run_batch(x_batch, len_batch)
    if batch_size > 1:
        single_x = _slice_first_raw_sample(x_batch) if isinstance(x_batch, RawEventBatch) else x_batch[:1]
        single_l = len_batch[:1] if len_batch is not None else None
        single_metrics = _run_batch(single_x, single_l)
    else:
        single_metrics = batch_metrics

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
