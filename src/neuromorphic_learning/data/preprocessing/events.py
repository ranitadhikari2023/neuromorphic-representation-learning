"""Explicitly documented event-stream and sequence preprocessing transforms.

Every dense conversion of asynchronous event streams documents its sensor
geometry, timestamp binning, polarity treatment, and normalization so dense
representations are never introduced silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class EventFrameConfig:
    """Configuration for fixed-window event frame binning via Tonic ``ToFrame``."""

    sensor_size: tuple[int, int, int]
    time_window: float | None = None
    n_time_bins: int | None = None
    event_count: int | None = None
    merge_polarities: bool = False
    clip_count: float | None = None
    normalize: str = "none"  # "none", "binary", "max", "log1p"

    def describe(self) -> str:
        """Return a human-readable provenance description of this conversion."""
        parts = [f"Tonic.ToFrame(sensor_size={self.sensor_size}"]
        if self.n_time_bins is not None:
            parts.append(f"n_time_bins={self.n_time_bins}")
        if self.time_window is not None:
            parts.append(f"time_window_us={self.time_window}")
        if self.event_count is not None:
            parts.append(f"event_count={self.event_count}")
        parts.append(f"merge_polarities={self.merge_polarities}")
        parts.append(f"normalize={self.normalize})")
        return ", ".join(parts)


class EventToDenseFrames:
    """Convert structured Tonic events into dense ``(T, C, ...)`` or ``(T, F)`` tensors.

    Documented Transformation:
    - Aggregates asynchronous events ``(t, x, [y], p)`` into fixed temporal slices
      using ``tonic.transforms.ToFrame``.
    - Preserves polarity channels unless ``merge_polarities=True``.
    - Flattens spatial/polarity axes only when ``flatten=True`` for sequence models
      expecting ``(T, features)``.
    """

    def __init__(self, config: EventFrameConfig, flatten: bool = True) -> None:
        import tonic.transforms as transforms

        self.config = config
        self.flatten = flatten

        tf_list: list[Any] = []
        if config.merge_polarities:
            tf_list.append(transforms.MergePolarities())
            effective_sensor = (config.sensor_size[0], config.sensor_size[1], 1)
        else:
            effective_sensor = config.sensor_size

        tf_list.append(
            transforms.ToFrame(
                sensor_size=effective_sensor,
                time_window=config.time_window,
                n_time_bins=config.n_time_bins,
                event_count=config.event_count,
            )
        )
        self.transform = transforms.Compose(tf_list)

    def __call__(self, events: np.ndarray) -> torch.Tensor:
        if len(events) == 0:
            t_steps = self.config.n_time_bins or 1
            c_dim = 1 if self.config.merge_polarities else self.config.sensor_size[2]
            empty = torch.zeros(
                (t_steps, c_dim, self.config.sensor_size[1], self.config.sensor_size[0]),
                dtype=torch.float32,
            )
            return empty.reshape(t_steps, -1) if self.flatten else empty

        frames = self.transform(events)
        tensor = torch.as_tensor(frames, dtype=torch.float32)

        if self.config.clip_count is not None:
            tensor = torch.clamp(tensor, max=float(self.config.clip_count))

        if self.config.normalize == "binary":
            tensor = (tensor > 0).to(torch.float32)
        elif self.config.normalize == "max":
            denom = tensor.amax().clamp_min(1.0)
            tensor = tensor / denom
        elif self.config.normalize == "log1p":
            tensor = torch.log1p(tensor)
        elif self.config.normalize != "none":
            raise ValueError(f"Unsupported normalization mode: {self.config.normalize}")

        if self.flatten:
            tensor = tensor.reshape(tensor.shape[0], -1)
        return tensor


class EventToVoxelGrid:
    """Convert structured Tonic events into bilinear voxel grids ``(T, C, H, W)``."""

    def __init__(
        self,
        sensor_size: tuple[int, int, int],
        n_time_bins: int = 16,
        flatten: bool = False,
    ) -> None:
        import tonic.transforms as transforms

        self.sensor_size = sensor_size
        self.n_time_bins = n_time_bins
        self.flatten = flatten
        self.transform = transforms.ToVoxelGrid(
            sensor_size=sensor_size,
            n_time_bins=n_time_bins,
        )

    def __call__(self, events: np.ndarray) -> torch.Tensor:
        if len(events) == 0:
            empty = torch.zeros(
                (self.n_time_bins, 1, self.sensor_size[1], self.sensor_size[0]),
                dtype=torch.float32,
            )
            return empty.reshape(self.n_time_bins, -1) if self.flatten else empty
        voxels = self.transform(events)
        tensor = torch.as_tensor(voxels, dtype=torch.float32)
        if self.flatten:
            tensor = tensor.reshape(tensor.shape[0], -1)
        return tensor
