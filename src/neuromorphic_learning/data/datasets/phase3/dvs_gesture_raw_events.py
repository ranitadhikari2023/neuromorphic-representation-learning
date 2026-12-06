"""DVS128 Gesture raw-event pipeline (32x32x2) and Spatial-Patch Tokenizer (WP5)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import tonic
import tonic.datasets as td
import tonic.transforms as transforms
import torch
import torch.nn as nn
from torch.utils.data import Subset

from neuromorphic_learning.data.base import (
    BaseSequenceDataset,
    DatasetMetadata,
    RawEventBatch,
    SequenceDataModule,
    maybe_subset,
    sparse_event_collate,
    stratified_train_val_indices,
)
from neuromorphic_learning.data.manifest import collect_directory_checksums
from neuromorphic_learning.data.preprocessing.events import EventFrameConfig, EventToDenseFrames
from neuromorphic_learning.evaluation.tokens import TokenizationOutput
from neuromorphic_learning.tokenization.base import BaseEventTokenizer


def serialize_dvs_events_to_channels(
    events: np.ndarray,
    width: int = 32,
    height: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Convert structured DVS ``(t, x, y, p)`` events to ``(t_us, channel_id, p=1)``.

    Channel encoding: ``channel_id = (y * width + x) * 2 + p`` in ``[0, 2 * width * height)``,
    preserving ON/OFF polarity separation without converting vision events to audio semantics.
    """
    if len(events) == 0:
        return (
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int8),
            1.0,
        )
    t_arr = np.asarray(events["t"], dtype=np.int64)
    x_arr = np.clip(np.asarray(events["x"], dtype=np.int64), 0, width - 1)
    y_arr = np.clip(np.asarray(events["y"], dtype=np.int64), 0, height - 1)
    p_arr = np.clip(np.asarray(events["p"], dtype=np.int64), 0, 1)

    order = np.argsort(t_arr, kind="stable")
    t_sorted = t_arr[order]
    ch_sorted = (y_arr[order] * width + x_arr[order]) * 2 + p_arr[order]
    p_ones = np.ones_like(ch_sorted, dtype=np.int8)
    dur = max(1.0, float(t_sorted[-1]))
    return (
        torch.as_tensor(t_sorted, dtype=torch.int64),
        torch.as_tensor(ch_sorted, dtype=torch.int64),
        torch.as_tensor(p_ones, dtype=torch.int8),
        dur,
    )


class SpatialPatchEventTokenizer(BaseEventTokenizer):
    """Approach B DVS128 Gesture tokenizer: 4x4x2 spatial patches (64 patches, 32 ch/patch).

    Each incoming spatial-polarity event ``channel_id = (y * 32 + x) * 2 + p`` maps to a
    patch index ``patch_id = (y // 4) * 8 + (x // 4)`` in ``[0, 63]``. Maintains per-patch
    residual accumulators and emits a token vector of dimension ``token_dim`` (default 64
    patch activations or projected feature dimension) with exact microsecond timestamps.
    """

    def __init__(
        self,
        width: int = 32,
        height: int = 32,
        patch_size: int = 4,
        token_dim: int = 64,
        threshold: float = 24.0,
        step_us: float = 5000.0,
        max_tokens: int | None = 128,
        binary_output: bool = True,
    ) -> None:
        n_patches = (width // patch_size) * (height // patch_size)
        in_channels = width * height * 2
        super().__init__(
            input_channels=in_channels,
            token_dim=token_dim,
            encoder_type="dvs_spatial_patch",
            is_graded=not bool(binary_output),
        )
        self.width = int(width)
        self.height = int(height)
        self.patch_size = int(patch_size)
        self.n_patches = int(n_patches)
        self.threshold = float(threshold)
        self.step_us = float(step_us)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.binary_output = bool(binary_output)

        if self.token_dim != self.n_patches:
            self.patch_proj: nn.Module = nn.Linear(self.n_patches, self.token_dim, bias=False)
        else:
            self.patch_proj = nn.Identity()

    def _channel_to_patch(self, ch: torch.Tensor) -> torch.Tensor:
        xy = ch // 2
        y = xy // self.width
        x = xy % self.width
        py = (y // self.patch_size).clamp(max=(self.height // self.patch_size) - 1)
        px = (x // self.patch_size).clamp(max=(self.width // self.patch_size) - 1)
        patch_idx: torch.Tensor = py * (self.width // self.patch_size) + px
        return patch_idx

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        mean_ev = float(raw_event_counts.to(torch.float64).mean().item()) if raw_event_counts.numel() > 0 else 0.0
        mean_tok = float(token_lengths.to(torch.float64).mean().item()) if token_lengths.numel() > 0 else 0.0
        if isinstance(self.patch_proj, nn.Identity):
            return mean_ev, 0.0
        return mean_ev, mean_tok * float(self.n_patches * self.token_dim)

    def forward(
        self,
        events: torch.Tensor | RawEventBatch,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
        *,
        max_tokens: int | None = None,
    ) -> TokenizationOutput:
        t_us, ch, p, counts, durs = self._unpack_inputs(events, event_counts, durations_us)
        bs = int(counts.shape[0])
        device = t_us.device
        step_us = max(1.0, self.step_us)
        max_dur = float(durs.max().item()) if durs.numel() > 0 else step_us
        n_steps = min(4096, max(1, int(math.ceil(max_dur / step_us)) + 1))

        grid = torch.zeros((bs, n_steps, self.n_patches), dtype=torch.float32, device=device)
        if int(t_us.numel()) > 0:
            batch_ids = torch.repeat_interleave(torch.arange(bs, device=device, dtype=torch.long), counts)
            step_ids = torch.floor(t_us.to(torch.float64) / step_us).to(torch.long).clamp(0, n_steps - 1)
            patch_ids = self._channel_to_patch(ch.to(torch.long))
            flat_idx = (batch_ids * n_steps + step_ids) * self.n_patches + patch_ids
            grid.view(-1).index_add_(0, flat_idx, p.to(torch.float32))

        cap = max_tokens if max_tokens is not None else (self.max_tokens or n_steps)
        cap = max(1, int(cap))

        r_all = torch.cumsum(grid, dim=1)
        r_sum = r_all.sum(dim=-1)
        tokens_patch = torch.zeros((bs, cap, self.n_patches), dtype=torch.float32, device=device)
        ts_buf = torch.zeros((bs, cap), dtype=torch.float64, device=device)
        lengths_out = torch.zeros((bs,), dtype=torch.long, device=device)
        z_hat = torch.zeros((bs, self.n_patches), dtype=torch.float32, device=device)
        min_s = torch.zeros((bs,), dtype=torch.long, device=device)
        b_idx = torch.arange(bs, device=device)

        for k in range(cap):
            target = z_hat.sum(dim=-1, keepdim=True) + self.threshold
            s_hit = torch.maximum(torch.searchsorted(r_sum, target, right=False).squeeze(-1), min_s)
            valid = s_hit < n_steps
            if not bool(valid.any().item()):
                break
            s_safe = s_hit.clamp(max=n_steps - 1)
            delta = r_all[b_idx, s_safe, :] - z_hat
            valid = valid & (delta.abs().sum(dim=-1) >= self.threshold)
            if not bool(valid.any().item()):
                break
            em = (delta >= 1.0).to(torch.float32) if self.binary_output else delta
            v_mask = valid.unsqueeze(-1).to(torch.float32)
            tokens_patch[:, k, :] = em * v_mask
            ts_buf[:, k] = (s_safe + 1).to(torch.float64) * step_us * valid.to(torch.float64)
            lengths_out = lengths_out + valid.to(torch.long)
            z_hat = torch.where(valid.unsqueeze(-1), r_all[b_idx, s_safe, :], z_hat)
            min_s = torch.where(valid, s_safe + 1, torch.full_like(min_s, n_steps))

        actual_k = max(1, int(lengths_out.max().item()))
        tokens_proj = self.patch_proj(tokens_patch[:, :actual_k])
        return self._finalize_output(
            tokens=tokens_proj,
            token_lengths=lengths_out,
            token_timestamps_us=ts_buf[:, :actual_k],
            raw_event_counts=counts,
            durations_us=durs,
            max_possible_tokens=n_steps,
            max_tokens=cap,
            metadata={"patch_size": self.patch_size, "n_patches": self.n_patches},
        )


class DVSGestureRawEventDataset(BaseSequenceDataset):
    """DVS128 Gesture loader supporting ``raw_events`` (32x32x2 -> 2048 ch) and CSR caching."""

    RAW_SENSOR_SIZE = (128, 128, 2)
    SUPPORTED_MODES = ("fixed_frame_toframe", "raw_events")

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        spatial_factor: float = 0.25,
        n_time_bins: int | None = 60,
        time_window: float | None = None,
        normalize: str = "binary",
        cache_dir: str | Path | None = None,
        representation_mode: str = "raw_events",
    ) -> None:
        if representation_mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported representation_mode '{representation_mode}'.")
        self.root = Path(root)
        self.train = train
        self.spatial_factor = float(spatial_factor)
        self.representation_mode = representation_mode
        eff_w = max(1, int(round(self.RAW_SENSOR_SIZE[0] * self.spatial_factor)))
        eff_h = max(1, int(round(self.RAW_SENSOR_SIZE[1] * self.spatial_factor)))
        self.effective_sensor = (eff_w, eff_h, 2)
        self.num_channels = eff_w * eff_h * 2

        self.downsample = transforms.Downsample(spatial_factor=self.spatial_factor) if self.spatial_factor != 1.0 else None
        self.frame_cfg = EventFrameConfig(
            sensor_size=self.effective_sensor,
            n_time_bins=n_time_bins,
            time_window=time_window,
            merge_polarities=False,
            normalize=normalize,
        )
        self.frame_converter = EventToDenseFrames(self.frame_cfg, flatten=True)

        self._cached_raw_t: torch.Tensor | None = None
        self._cached_raw_x: torch.Tensor | None = None
        self._cached_raw_p: torch.Tensor | None = None
        self._cached_raw_offsets: torch.Tensor | None = None
        self._cached_raw_durations: torch.Tensor | None = None
        self._cached_labels: torch.Tensor | None = None

        split_name = "train" if train else "test"
        cache_file = (
            Path(cache_dir) / f"dvs_gesture_{split_name}_raw.pt"
            if (cache_dir is not None and representation_mode == "raw_events")
            else None
        )
        if cache_file is not None and cache_file.is_file():
            payload = torch.load(cache_file, map_location="cpu", weights_only=True)
            self._cached_raw_t = payload["t_us"]
            self._cached_raw_x = payload["x"]
            self._cached_raw_p = payload["p"]
            self._cached_raw_offsets = payload["offsets"]
            self._cached_raw_durations = payload["durations_us"]
            self._cached_labels = payload["labels"]
            self.dataset: Any = None
        else:
            self.dataset = td.DVSGesture(save_to=str(self.root), train=train)
            if cache_file is not None:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)  # type: ignore[arg-type]
                self._build_raw_csr_cache(cache_file)

    def _build_raw_csr_cache(self, cache_file: Path) -> None:
        t_chunks, x_chunks, p_chunks = [], [], []
        offsets = [0]
        durations, labels = [], []
        running = 0
        eff_w, eff_h, _ = self.effective_sensor
        for idx in range(len(self.dataset)):
            events, label = self.dataset[idx]
            if self.downsample is not None and len(events) > 0:
                events = self.downsample(events)
            t_t, ch_t, p_t, dur = serialize_dvs_events_to_channels(events, width=eff_w, height=eff_h)
            t_chunks.append(t_t)
            x_chunks.append(ch_t.to(torch.uint16))
            p_chunks.append(p_t.to(torch.uint8))
            running += int(t_t.numel())
            offsets.append(running)
            durations.append(dur)
            labels.append(int(label))
        payload = {
            "t_us": torch.cat(t_chunks) if t_chunks else torch.empty(0, dtype=torch.int64),
            "x": torch.cat(x_chunks) if x_chunks else torch.empty(0, dtype=torch.uint16),
            "p": torch.cat(p_chunks) if p_chunks else torch.empty(0, dtype=torch.uint8),
            "offsets": torch.tensor(offsets, dtype=torch.int64),
            "durations_us": torch.tensor(durations, dtype=torch.float64),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        torch.save(payload, cache_file)
        self._cached_raw_t = payload["t_us"]
        self._cached_raw_x = payload["x"]
        self._cached_raw_p = payload["p"]
        self._cached_raw_offsets = payload["offsets"]
        self._cached_raw_durations = payload["durations_us"]
        self._cached_labels = payload["labels"]

    def targets_array(self) -> np.ndarray:
        if self._cached_labels is not None:
            return self._cached_labels.numpy()
        return np.asarray(self.dataset.targets, dtype=np.int64)

    def __len__(self) -> int:
        if self._cached_labels is not None:
            return int(self._cached_labels.shape[0])
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        if self.representation_mode == "raw_events":
            if (
                self._cached_raw_t is not None
                and self._cached_raw_x is not None
                and self._cached_raw_p is not None
                and self._cached_raw_offsets is not None
                and self._cached_raw_durations is not None
                and self._cached_labels is not None
            ):
                s = int(self._cached_raw_offsets[index].item())
                e = int(self._cached_raw_offsets[index + 1].item())
                return {
                    "t_us": self._cached_raw_t[s:e].to(torch.int64),
                    "x": self._cached_raw_x[s:e].to(torch.int64),
                    "p": self._cached_raw_p[s:e].to(torch.int8),
                    "duration_us": float(self._cached_raw_durations[index].item()),
                }, int(self._cached_labels[index].item())

            events, label = self.dataset[index]
            if self.downsample is not None and len(events) > 0:
                events = self.downsample(events)
            eff_w, eff_h, _ = self.effective_sensor
            t_t, ch_t, p_t, dur = serialize_dvs_events_to_channels(events, width=eff_w, height=eff_h)
            return {"t_us": t_t, "x": ch_t, "p": p_t, "duration_us": dur}, int(label)

        events, label = self.dataset[index]
        if self.downsample is not None and len(events) > 0:
            events = self.downsample(events)
        return self.frame_converter(events), int(label)

    def get_metadata(self) -> DatasetMetadata:
        sha256_map, md5_map = collect_directory_checksums(self.root / "DVSGesture", patterns=("*.tar.gz",))
        return DatasetMetadata(
            name="dvs_gesture",
            modality="event_vision",
            source="Amir et al. (2017) / Tonic.datasets.DVSGesture",
            license_name="CC BY 4.0",
            version=f"tonic-{tonic.__version__}",
            num_classes=11,
            input_shape=(self.num_channels,),
            sensor_resolution=self.RAW_SENSOR_SIZE,
            representation=f"Downsample({self.spatial_factor}) -> raw_events (2048 ch)" if self.representation_mode == "raw_events" else self.frame_cfg.describe(),
            timestamp_handling="Native microsecond DVS timestamps; subject-isolated train/test",
            polarity_handling="2 channels (ON, OFF) preserved via (y*W + x)*2 + p",
            temporal_preprocessing="none (raw_events)" if self.representation_mode == "raw_events" else self.frame_cfg.describe(),
            sequence_length_summary=f"{self.effective_sensor[0]}x{self.effective_sensor[1]}x2 spatial-polarity channels",
            train_size=len(self) if self.train else 0,
            val_size=0,
            test_size=len(self) if not self.train else 0,
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
            notes="Official Tonic MD5s: train=3a8f0d4120a166bac7591f77409cb105, test=56070e45dadaa85fff82e0fbfbc06de5",
        )


def build_dvs_gesture_raw_datamodule(
    data_root: str | Path,
    batch_size: int = 16,
    eval_batch_size: int | None = None,
    val_fraction: float = 0.1,
    seed: int = 42,
    spatial_factor: float = 0.25,
    representation_mode: str = "raw_events",
    n_time_bins: int | None = 60,
    time_window: float | None = None,
    normalize: str = "binary",
    use_disk_cache: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    """Build subject-isolated DVS128 Gesture DataModule supporting raw_events and ToFrame."""
    root_p = Path(data_root)
    raw_root = root_p / "raw"
    cache_dir = root_p / "processed" / "dvs_gesture_raw_events_csr" if (use_disk_cache and representation_mode == "raw_events") else None

    full_train = DVSGestureRawEventDataset(
        raw_root, True, spatial_factor, n_time_bins, time_window, normalize, cache_dir=cache_dir, representation_mode=representation_mode
    )
    test_full = DVSGestureRawEventDataset(
        raw_root, False, spatial_factor, n_time_bins, time_window, normalize, cache_dir=cache_dir, representation_mode=representation_mode
    )

    tr_idx, va_idx = stratified_train_val_indices(full_train.targets_array(), val_fraction=val_fraction, seed=seed)
    train_ds = maybe_subset(Subset(full_train, tr_idx), max_train_samples, seed=seed)
    val_ds = maybe_subset(Subset(full_train, va_idx), max_val_samples, seed=seed)
    test_ds = maybe_subset(test_full, max_test_samples, seed=seed)

    meta = full_train.get_metadata()
    meta.train_size = len(train_ds)  # type: ignore[arg-type]
    meta.val_size = len(val_ds)  # type: ignore[arg-type]
    meta.test_size = len(test_ds)  # type: ignore[arg-type]
    collate = (lambda b: sparse_event_collate(b, num_channels=full_train.num_channels)) if representation_mode == "raw_events" else None

    return SequenceDataModule(
        train_dataset=train_ds,  # type: ignore[arg-type]
        val_dataset=val_ds,  # type: ignore[arg-type]
        test_dataset=test_ds,  # type: ignore[arg-type]
        metadata=meta,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
        collate_fn=collate,
    )
