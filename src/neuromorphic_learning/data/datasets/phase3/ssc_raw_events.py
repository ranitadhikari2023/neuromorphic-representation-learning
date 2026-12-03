"""Spiking Speech Commands (SSC) raw microsecond event dataset and CSR cache (WP5)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import tonic
import tonic.datasets as td
import torch

from neuromorphic_learning.data.base import (
    BaseSequenceDataset,
    DatasetMetadata,
    SequenceDataModule,
    maybe_subset,
    sparse_event_collate,
)
from neuromorphic_learning.data.manifest import collect_directory_checksums
from neuromorphic_learning.data.preprocessing.events import EventFrameConfig, EventToDenseFrames


class SSCRawEventDataset(BaseSequenceDataset):
    """SSC loader supporting both preserved ``fixed_frame_toframe`` and ``raw_events`` CSR."""

    SENSOR_SIZE = (700, 1, 1)
    SUPPORTED_MODES = ("fixed_frame_toframe", "raw_events")
    OFFICIAL_SPLITS = ("train", "valid", "test")

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        n_time_bins: int | None = 100,
        time_window: float | None = None,
        normalize: str = "binary",
        max_time_us: float | None = None,
        cache_dir: str | Path | None = None,
        representation_mode: str = "raw_events",
    ) -> None:
        if representation_mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported representation_mode '{representation_mode}'.")
        if split not in self.OFFICIAL_SPLITS:
            raise ValueError(f"SSC split must be one of {self.OFFICIAL_SPLITS}, got '{split}'.")

        self.root = Path(root)
        self.split = split
        self.max_time_us = max_time_us
        self.representation_mode = representation_mode
        self.frame_cfg = EventFrameConfig(
            sensor_size=self.SENSOR_SIZE,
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

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        cache_file = (
            self.cache_dir / f"ssc_{split}_raw.pt"
            if (self.cache_dir is not None and representation_mode == "raw_events")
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
            self.h5_path: Path | None = None
        else:
            self.dataset = td.SSC(save_to=str(self.root), split=split)
            self.h5_path = Path(self.dataset.location_on_system) / self.dataset.data_filename
            if cache_file is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
                self._build_raw_csr_cache(cache_file)

        self._h5_handle: h5py.File | None = None
        self._h5_pid: int | None = None

    def _get_h5(self) -> h5py.File:
        if self.h5_path is None:
            raise RuntimeError("HDF5 handle unavailable when using CSR cache only.")
        pid = os.getpid()
        if self._h5_handle is None or self._h5_pid != pid:
            if self._h5_handle is not None:
                try:
                    self._h5_handle.close()
                except Exception:
                    pass
            self._h5_handle = h5py.File(self.h5_path, "r")
            self._h5_pid = pid
        return self._h5_handle

    def _read_events_and_label(self, index: int) -> tuple[np.ndarray, int]:
        handle = self._get_h5()
        times = handle["spikes/times"][index].astype(np.float64) * 1e6
        units = handle["spikes/units"][index]
        events = np.empty(len(times), dtype=self.dataset.dtype)
        events["t"] = times
        events["x"] = units
        events["p"] = 1
        label = int(handle["labels"][index])
        if self.max_time_us is not None and len(events) > 0:
            events = events[events["t"] <= self.max_time_us]
        return events, label

    def _build_raw_csr_cache(self, cache_file: Path) -> None:
        n_items = len(self.dataset)
        t_chunks: list[torch.Tensor] = []
        x_chunks: list[torch.Tensor] = []
        p_chunks: list[torch.Tensor] = []
        offsets: list[int] = [0]
        durations: list[float] = []
        labels_list: list[int] = []
        running_offset = 0

        for idx in range(n_items):
            events, label = self._read_events_and_label(idx)
            t_arr = torch.as_tensor(np.asarray(events["t"], dtype=np.int64), dtype=torch.int64)
            x_arr = torch.as_tensor(np.asarray(events["x"], dtype=np.uint16), dtype=torch.uint16)
            p_arr = torch.as_tensor(np.asarray(events["p"], dtype=np.uint8), dtype=torch.uint8)
            dur = max(1.0, float(t_arr[-1].item())) if t_arr.numel() > 0 else 1.0
            t_chunks.append(t_arr)
            x_chunks.append(x_arr)
            p_chunks.append(p_arr)
            running_offset += int(t_arr.numel())
            offsets.append(running_offset)
            durations.append(dur)
            labels_list.append(int(label))

        payload = {
            "t_us": torch.cat(t_chunks, dim=0) if t_chunks else torch.empty(0, dtype=torch.int64),
            "x": torch.cat(x_chunks, dim=0) if x_chunks else torch.empty(0, dtype=torch.uint16),
            "p": torch.cat(p_chunks, dim=0) if p_chunks else torch.empty(0, dtype=torch.uint8),
            "offsets": torch.tensor(offsets, dtype=torch.int64),
            "durations_us": torch.tensor(durations, dtype=torch.float64),
            "labels": torch.tensor(labels_list, dtype=torch.long),
        }
        torch.save(payload, cache_file)
        self._cached_raw_t = payload["t_us"]
        self._cached_raw_x = payload["x"]
        self._cached_raw_p = payload["p"]
        self._cached_raw_offsets = payload["offsets"]
        self._cached_raw_durations = payload["durations_us"]
        self._cached_labels = payload["labels"]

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
                start = int(self._cached_raw_offsets[index].item())
                end = int(self._cached_raw_offsets[index + 1].item())
                return {
                    "t_us": self._cached_raw_t[start:end].to(torch.int64),
                    "x": self._cached_raw_x[start:end].to(torch.int64),
                    "p": self._cached_raw_p[start:end].to(torch.int8),
                    "duration_us": float(self._cached_raw_durations[index].item()),
                }, int(self._cached_labels[index].item())

            events, label = self._read_events_and_label(index)
            t_t = torch.as_tensor(np.asarray(events["t"], dtype=np.int64), dtype=torch.int64)
            x_t = torch.as_tensor(np.asarray(events["x"], dtype=np.int64), dtype=torch.int64)
            p_t = torch.as_tensor(np.asarray(events["p"], dtype=np.int8), dtype=torch.int8)
            dur = max(1.0, float(t_t[-1].item())) if t_t.numel() > 0 else 1.0
            return {"t_us": t_t, "x": x_t, "p": p_t, "duration_us": dur}, int(label)

        events, label = self._read_events_and_label(index)
        return self.frame_converter(events), int(label)

    def get_metadata(self) -> DatasetMetadata:
        sha256_map, md5_map = collect_directory_checksums(self.root / "SSC", patterns=("*.h5", "*.zip"))
        return DatasetMetadata(
            name="ssc",
            modality="spiking_audio",
            source="Zenke Lab / Tonic.datasets.SSC (Cramer et al., 2020)",
            license_name="CC BY 4.0",
            version=f"tonic-{tonic.__version__}",
            num_classes=35,
            input_shape=(700,),
            sensor_resolution=self.SENSOR_SIZE,
            representation="raw_microsecond_events (t_us, x, p)" if self.representation_mode == "raw_events" else self.frame_cfg.describe(),
            timestamp_handling="Native microsecond cochlear spike timestamps (int64 us); official speaker-disjoint splits",
            polarity_handling="Single cochlear spike polarity channel (p=1)",
            temporal_preprocessing="none (raw_events)" if self.representation_mode == "raw_events" else self.frame_cfg.describe(),
            sequence_length_summary="Variable-length native events (700 cochlear channels)",
            train_size=len(self) if self.split == "train" else 0,
            val_size=len(self) if self.split == "valid" else 0,
            test_size=len(self) if self.split == "test" else 0,
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
            notes="Official Tonic SSC splits: 75,466 train / 9,981 valid / 20,382 test",
        )


def build_ssc_raw_datamodule(
    data_root: str | Path,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    seed: int = 42,
    representation_mode: str = "raw_events",
    n_time_bins: int | None = 100,
    time_window: float | None = None,
    normalize: str = "binary",
    use_disk_cache: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    """Build speaker-disjoint SSC DataModule with optional CSR caching."""
    root_p = Path(data_root)
    raw_root = root_p / "raw"
    cache_dir = root_p / "processed" / "ssc_raw_events_csr" if (use_disk_cache and representation_mode == "raw_events") else None

    train_full = SSCRawEventDataset(
        raw_root, "train", n_time_bins, time_window, normalize, cache_dir=cache_dir, representation_mode=representation_mode
    )
    val_full = SSCRawEventDataset(
        raw_root, "valid", n_time_bins, time_window, normalize, cache_dir=cache_dir, representation_mode=representation_mode
    )
    test_full = SSCRawEventDataset(
        raw_root, "test", n_time_bins, time_window, normalize, cache_dir=cache_dir, representation_mode=representation_mode
    )

    train_ds = maybe_subset(train_full, max_train_samples, seed=seed)
    val_ds = maybe_subset(val_full, max_val_samples, seed=seed)
    test_ds = maybe_subset(test_full, max_test_samples, seed=seed)

    meta = train_full.get_metadata()
    meta.train_size = len(train_ds)  # type: ignore[arg-type]
    meta.val_size = len(val_ds)  # type: ignore[arg-type]
    meta.test_size = len(test_ds)  # type: ignore[arg-type]
    collate = (lambda b: sparse_event_collate(b, num_channels=700)) if representation_mode == "raw_events" else None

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
