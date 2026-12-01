"""Standardized token generation metrics interface for Phase 2 event tokenizers.

Provides a common output contract and metric accumulator so Sigma-Delta, ALIF,
Balanced Resonate-and-Fire (BRF), graded-spike, and fixed-window control encoders
can be compared under matched experimental conditions.

Does not implement the Phase 2 tokenizer algorithms themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from neuromorphic_learning.evaluation.energy import EnergyCostModel, estimate_operation_energy


@dataclass
class TokenizationOutput:
    """Standardized output contract expected from Phase 2 event tokenizers."""

    tokens: torch.Tensor  # (B, K_max, D)
    token_lengths: torch.Tensor  # (B,) valid token count per sample
    token_timestamps_us: torch.Tensor | None = None  # (B, K_max) monotonic timestamps in us
    raw_event_counts: torch.Tensor | None = None  # (B,) raw input spike/event counts
    sample_durations_us: torch.Tensor | None = None  # (B,) recording duration in microseconds
    max_possible_tokens: int | None = None  # capacity denominator for token sparsity
    encoder_type: str = "unspecified"
    is_graded: bool = False
    tokenizer_ac_ops_per_sample: float = 0.0
    tokenizer_mac_ops_per_sample: float = 0.0
    tokenizer_latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class TokenStatsAccumulator:
    """Accumulate token-count, rate, inter-token interval, compression, and cost statistics."""

    def __init__(self, encoder_type: str = "unspecified") -> None:
        self.encoder_type = encoder_type
        self._token_counts: list[int] = []
        self._raw_event_counts: list[int] = []
        self._durations_us: list[float] = []
        self._deltas_us: list[float] = []
        self._max_slots: list[int] = []
        self._ac_ops_weighted: float = 0.0
        self._mac_ops_weighted: float = 0.0
        self._latencies_ms: list[float] = []
        self._is_graded: bool = False
        self._samples_seen: int = 0

    def update(self, output: TokenizationOutput) -> None:
        """Ingest one batch of tokenizer outputs."""
        lengths = output.token_lengths.detach().cpu().to(torch.long).reshape(-1)
        bs = int(lengths.numel())
        if bs == 0:
            return
        if output.encoder_type != "unspecified":
            self.encoder_type = output.encoder_type
        self._is_graded = self._is_graded or bool(output.is_graded)
        self._samples_seen += bs
        self._token_counts.extend(int(max(0, v)) for v in lengths.tolist())

        if output.raw_event_counts is not None:
            raw_cnt = output.raw_event_counts.detach().cpu().to(torch.long).reshape(-1)
            self._raw_event_counts.extend(int(max(0, v)) for v in raw_cnt.tolist())

        if output.sample_durations_us is not None:
            durs = output.sample_durations_us.detach().cpu().to(torch.float64).reshape(-1)
            self._durations_us.extend(float(max(0.0, v)) for v in durs.tolist())

        if output.max_possible_tokens is not None and output.max_possible_tokens > 0:
            self._max_slots.extend([int(output.max_possible_tokens)] * bs)
        elif output.tokens.ndim >= 2 and output.tokens.shape[1] > 0:
            self._max_slots.extend([int(output.tokens.shape[1])] * bs)

        if output.token_timestamps_us is not None:
            ts_cpu = output.token_timestamps_us.detach().cpu().to(torch.float64)
            for i in range(bs):
                k = int(min(int(lengths[i].item()), ts_cpu.shape[1]))
                if k >= 2:
                    diffs = ts_cpu[i, 1:k] - ts_cpu[i, : k - 1]
                    valid_diffs = diffs[diffs >= 0.0]
                    self._deltas_us.extend(valid_diffs.tolist())

        self._ac_ops_weighted += float(output.tokenizer_ac_ops_per_sample) * bs
        self._mac_ops_weighted += float(output.tokenizer_mac_ops_per_sample) * bs
        if output.tokenizer_latency_ms is not None:
            self._latencies_ms.append(float(output.tokenizer_latency_ms))

    def compute(self, cost_model: EnergyCostModel | None = None) -> dict[str, Any]:
        """Compute standardized token generation metrics over all accumulated batches."""
        if self._samples_seen == 0:
            return {"available": False, "reason": "No tokenization outputs recorded."}

        counts = np.asarray(self._token_counts, dtype=np.float64)
        total_tokens = int(counts.sum())
        mean_tokens = float(counts.mean())

        distribution = {
            "mean": mean_tokens,
            "std": float(counts.std()),
            "min": int(counts.min()),
            "p10": float(np.percentile(counts, 10)),
            "p25": float(np.percentile(counts, 25)),
            "median": float(np.median(counts)),
            "p75": float(np.percentile(counts, 75)),
            "p95": float(np.percentile(counts, 95)),
            "max": int(counts.max()),
        }

        avg_tokens_per_sec: float | None = None
        if len(self._durations_us) == self._samples_seen:
            total_sec = float(np.sum(self._durations_us)) * 1e-6
            if total_sec > 0.0:
                avg_tokens_per_sec = float(total_tokens / total_sec)

        token_emission_rate_per_event: float | None = None
        compression_ratio: float | None = None
        total_raw_events: int | None = None
        if len(self._raw_event_counts) == self._samples_seen:
            total_raw_events = int(np.sum(self._raw_event_counts))
            if total_raw_events > 0:
                token_emission_rate_per_event = float(total_tokens / total_raw_events)
            if total_tokens > 0:
                compression_ratio = float(total_raw_events / total_tokens)

        if self._deltas_us:
            deltas = np.asarray(self._deltas_us, dtype=np.float64)
            iti_stats: dict[str, Any] = {
                "available": True,
                "num_intervals": int(deltas.size),
                "mean_delta_t_us": float(deltas.mean()),
                "median_delta_t_us": float(np.median(deltas)),
                "std_delta_t_us": float(deltas.std()),
            }
        else:
            iti_stats = {
                "available": False,
                "num_intervals": 0,
                "mean_delta_t_us": None,
                "median_delta_t_us": None,
                "reason": "Requires >= 2 timestamped tokens per sample.",
            }

        token_sparsity: float | None = None
        if self._max_slots:
            total_slots = float(np.sum(self._max_slots))
            if total_slots > 0.0:
                token_sparsity = float(max(0.0, 1.0 - (total_tokens / total_slots)))

        mean_ac = float(self._ac_ops_weighted / self._samples_seen)
        mean_mac = float(self._mac_ops_weighted / self._samples_seen)
        tok_energy = estimate_operation_energy(
            effective_ac_ops=mean_ac,
            dense_mac_ops=mean_mac,
            cost_model=cost_model,
        )

        return {
            "available": True,
            "encoder_type": self.encoder_type,
            "is_graded": self._is_graded,
            "samples_evaluated": self._samples_seen,
            "total_tokens_emitted": total_tokens,
            "mean_tokens_per_sample": mean_tokens,
            "average_tokens_per_sec": avg_tokens_per_sec,
            "token_emission_rate_per_event": token_emission_rate_per_event,
            "inter_token_interval_us": iti_stats,
            "token_count_distribution": distribution,
            "token_sparsity": token_sparsity,
            "total_raw_events": total_raw_events,
            "event_to_token_compression_ratio": compression_ratio,
            "token_generation_latency_ms": float(np.mean(self._latencies_ms)) if self._latencies_ms else None,
            "tokenizer_computational_cost": {
                "effective_ac_ops_per_sample": mean_ac,
                "dense_mac_ops_per_sample": mean_mac,
                "total_ops_per_sample": float(mean_ac + mean_mac),
                "energy_estimated": tok_energy,
            },
        }


def compute_token_generation_metrics(
    output: TokenizationOutput,
    cost_model: EnergyCostModel | None = None,
) -> dict[str, Any]:
    """Convenience single-batch wrapper around ``TokenStatsAccumulator``."""
    acc = TokenStatsAccumulator(encoder_type=output.encoder_type)
    acc.update(output)
    return acc.compute(cost_model=cost_model)
