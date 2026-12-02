"""Common abstract event tokenizer contract and fixed-frame control wrapper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.data.preprocessing.events import EventFrameConfig, EventToDenseFrames
from neuromorphic_learning.evaluation.tokens import TokenizationOutput


class BaseEventTokenizer(nn.Module, ABC):
    """Abstract base class for all Phase 2 spatio-temporal event tokenizers."""

    encoder_type: str = "unspecified"
    is_graded: bool = False
    token_dim: int = 700
    input_channels: int = 700

    def __init__(
        self,
        input_channels: int = 700,
        token_dim: int = 700,
        encoder_type: str = "unspecified",
        is_graded: bool = False,
    ) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        self.token_dim = int(token_dim)
        self.encoder_type = str(encoder_type)
        self.is_graded = bool(is_graded)

    @staticmethod
    def _unpack_inputs(
        events: torch.Tensor | RawEventBatch,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(t_us, x, p, event_counts, durations_us)`` from tensor or ``RawEventBatch``."""
        if isinstance(events, RawEventBatch):
            return (
                events.t_us,
                events.x,
                events.p,
                events.event_counts,
                events.durations_us,
            )

        if event_counts is None or durations_us is None:
            raise ValueError(
                "event_counts and durations_us are required when events is passed as a Tensor."
            )
        if events.ndim != 2 or events.shape[1] != 3:
            raise ValueError(f"Expected packed events of shape (N_total, 3), got {tuple(events.shape)}")
        return (
            events[:, 0],
            events[:, 1].to(torch.long),
            events[:, 2],
            event_counts.to(torch.long),
            durations_us.to(torch.float64),
        )

    @abstractmethod
    def forward(
        self,
        events: torch.Tensor | RawEventBatch,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
        *,
        max_tokens: int | None = None,
    ) -> TokenizationOutput:
        """Convert packed raw microsecond events into a ``TokenizationOutput``."""

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        """Return ``(ac_ops_per_sample, mac_ops_per_sample)`` for the tokenizer front-end."""
        return 0.0, 0.0

    def _finalize_output(
        self,
        tokens: torch.Tensor,
        token_lengths: torch.Tensor,
        token_timestamps_us: torch.Tensor,
        raw_event_counts: torch.Tensor,
        durations_us: torch.Tensor,
        max_possible_tokens: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TokenizationOutput:
        """Enforce padding masks, truncation accounting, monotonic timestamps, and ops."""
        bs = int(token_lengths.shape[0])
        lengths_long = token_lengths.to(torch.long).reshape(bs)
        truncated_samples = 0

        if max_tokens is not None and max_tokens > 0 and tokens.shape[1] > max_tokens:
            truncated_samples = int((lengths_long > max_tokens).sum().item())
            tokens = tokens[:, :max_tokens]
            token_timestamps_us = token_timestamps_us[:, :max_tokens]
            lengths_long = lengths_long.clamp(max=max_tokens)

        if tokens.shape[1] == 0:
            tokens = tokens.new_zeros((bs, 1, self.token_dim))
            token_timestamps_us = token_timestamps_us.new_zeros((bs, 1))

        k_max = int(tokens.shape[1])
        lengths_clamped = lengths_long.clamp(min=0, max=k_max)

        # Zero out all padded positions beyond token_lengths[b]
        step_idx = torch.arange(k_max, device=tokens.device).unsqueeze(0)
        valid_mask = step_idx < lengths_clamped.unsqueeze(1)
        tokens = tokens * valid_mask.unsqueeze(-1).to(tokens.dtype)
        token_timestamps_us = token_timestamps_us * valid_mask.to(token_timestamps_us.dtype)

        # Enforce monotonic non-decreasing valid timestamps (defensive guard for rounding)
        with torch.no_grad():
            for b in range(bs):
                k = int(lengths_clamped[b].item())
                if k >= 2:
                    ts_slice = token_timestamps_us[b, :k]
                    if not bool(torch.all(ts_slice[1:] >= ts_slice[:-1]).item()):
                        token_timestamps_us[b, :k] = torch.cummax(ts_slice, dim=0).values

        zero_token_samples = int((lengths_clamped == 0).sum().item())
        ac_ops, mac_ops = self.estimate_step_ops(raw_event_counts, lengths_clamped)

        meta = dict(metadata) if metadata is not None else {}
        meta.setdefault("token_dim", self.token_dim)
        meta["zero_token_samples"] = zero_token_samples
        meta["truncated_samples"] = truncated_samples

        return TokenizationOutput(
            tokens=tokens,
            token_lengths=lengths_clamped,
            token_timestamps_us=token_timestamps_us,
            raw_event_counts=raw_event_counts.to(torch.long),
            sample_durations_us=durations_us.to(torch.float64),
            max_possible_tokens=max_possible_tokens if max_possible_tokens is not None else k_max,
            encoder_type=self.encoder_type,
            is_graded=self.is_graded,
            tokenizer_ac_ops_per_sample=float(ac_ops),
            tokenizer_mac_ops_per_sample=float(mac_ops),
            metadata=meta,
        )


class FixedFrameControlTokenizer(BaseEventTokenizer):
    """Control adapter wrapping the preserved Phase 1 ``ToFrame(100)`` binning."""

    def __init__(
        self,
        input_channels: int = 700,
        n_time_bins: int = 100,
        time_window: float | None = None,
        normalize: str = "binary",
    ) -> None:
        super().__init__(
            input_channels=input_channels,
            token_dim=input_channels,
            encoder_type="fixed_frame_control",
            is_graded=(normalize != "binary"),
        )
        self.n_time_bins = int(n_time_bins)
        self.time_window = time_window
        self.normalize = str(normalize)
        self.frame_cfg = EventFrameConfig(
            sensor_size=(self.input_channels, 1, 1),
            n_time_bins=self.n_time_bins,
            time_window=time_window,
            merge_polarities=False,
            normalize=self.normalize,
        )
        self.frame_converter = EventToDenseFrames(self.frame_cfg, flatten=True)
        self._tonic_dtype = np.dtype([("t", "<i8"), ("x", "<i8"), ("p", "<i8")])

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        # Histogram binning accumulates 1 event per raw spike (0 MACs inside ToFrame).
        mean_events = float(raw_event_counts.to(torch.float64).mean().item()) if raw_event_counts.numel() > 0 else 0.0
        return mean_events, 0.0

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
        device = t_us.device

        t_cpu = t_us.detach().cpu().to(torch.int64).numpy()
        x_cpu = x.detach().cpu().to(torch.int64).numpy()
        p_cpu = p.detach().cpu().to(torch.int64).numpy()
        counts_cpu = counts.detach().cpu().tolist()
        durs_cpu = durs.detach().cpu().to(torch.float64).tolist()

        frames_list: list[torch.Tensor] = []
        ts_list: list[torch.Tensor] = []
        offset = 0
        for b in range(bs):
            n_ev = int(counts_cpu[b])
            ev_arr = np.empty(n_ev, dtype=self._tonic_dtype)
            if n_ev > 0:
                ev_arr["t"] = t_cpu[offset : offset + n_ev]
                ev_arr["x"] = x_cpu[offset : offset + n_ev]
                ev_arr["p"] = p_cpu[offset : offset + n_ev]
                t_start = float(ev_arr["t"][0])
                t_end = max(t_start + 1.0, float(ev_arr["t"][-1]))
            else:
                t_start = 0.0
                t_end = max(1.0, float(durs_cpu[b]))
            offset += n_ev

            seq = self.frame_converter(ev_arr)  # (T, C)
            frames_list.append(seq)
            t_bins = int(seq.shape[0])
            ts = torch.linspace(t_start, t_end, steps=t_bins + 1, dtype=torch.float64)[1:]
            ts_list.append(ts)

        max_t = max(int(f.shape[0]) for f in frames_list)
        tokens = torch.zeros((bs, max_t, self.token_dim), dtype=torch.float32, device=device)
        timestamps = torch.zeros((bs, max_t), dtype=torch.float64, device=device)
        lengths = torch.zeros((bs,), dtype=torch.long, device=device)
        for b, (seq, ts) in enumerate(zip(frames_list, ts_list, strict=True)):
            t_len = int(seq.shape[0])
            tokens[b, :t_len] = seq.to(device=device, dtype=torch.float32)
            timestamps[b, :t_len] = ts.to(device=device)
            lengths[b] = t_len

        return self._finalize_output(
            tokens=tokens,
            token_lengths=lengths,
            token_timestamps_us=timestamps,
            raw_event_counts=counts,
            durations_us=durs,
            max_possible_tokens=max_t,
            max_tokens=max_tokens,
            metadata={
                "dense_frontend_projection": True,
                "n_time_bins": self.n_time_bins,
                "normalize": self.normalize,
            },
        )
