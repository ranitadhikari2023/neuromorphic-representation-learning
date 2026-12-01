"""Spiking Heidelberg Digits (SHD) dataset loader via Tonic."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import tonic
import tonic.datasets as td
import torch
from torch.utils.data import Subset

from neuromorphic_learning.data.base import (
    BaseSequenceDataset,
    DatasetMetadata,
    SequenceDataModule,
    maybe_subset,
    stratified_train_val_indices,
)
from neuromorphic_learning.data.manifest import collect_directory_checksums
from neuromorphic_learning.data.preprocessing.events import EventFrameConfig, EventToDenseFrames


class SHDDataset(BaseSequenceDataset):
    """Spiking Heidelberg Digits (700 cochlear channels, 20 spoken digit classes).

    Explicitly documents conversion from native microsecond spike events ``(t, x, p)``
    to fixed-window binned frames via ``tonic.transforms.ToFrame``.

    For fast reproducible I/O on Windows, caches converted dense frames into a
    single compact ``.pt`` tensor file on ``D:\\`` when ``cache_dir`` is set,
    rather than opening/closing thousands of individual HDF5 files per epoch.
    """

    SENSOR_SIZE = (700, 1, 1)

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        n_time_bins: int | None = 100,
        time_window: float | None = None,
        normalize: str = "binary",
        max_time_us: float | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.train = train
        self.max_time_us = max_time_us
        self.frame_cfg = EventFrameConfig(
            sensor_size=self.SENSOR_SIZE,
            n_time_bins=n_time_bins,
            time_window=time_window,
            merge_polarities=False,
            normalize=normalize,
        )
        self.frame_converter = EventToDenseFrames(self.frame_cfg, flatten=True)
        self.dataset = td.SHD(save_to=str(self.root), train=train)
        self.h5_path = Path(self.dataset.location_on_system) / self.dataset.data_filename
        self._h5_handle: h5py.File | None = None
        self._cached_frames: torch.Tensor | None = None
        self._cached_labels: torch.Tensor | None = None

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            split_name = "train" if train else "test"
            cache_file = self.cache_dir / f"shd_{split_name}_frames.pt"
            if cache_file.is_file():
                payload = torch.load(cache_file, map_location="cpu", weights_only=True)
                self._cached_frames = payload["frames"]
                self._cached_labels = payload["labels"]
            else:
                self._build_tensor_cache(cache_file)

    def _get_h5(self) -> h5py.File:
        if self._h5_handle is None:
            self._h5_handle = h5py.File(self.h5_path, "r")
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
        return events, label

    def _build_tensor_cache(self, cache_file: Path) -> None:
        n_items = len(self.dataset)
        frames_list: list[torch.Tensor] = []
        labels_list: list[int] = []
        store_dtype = torch.uint8 if self.frame_cfg.normalize == "binary" else torch.float16
        for idx in range(n_items):
            events, label = self._read_events_and_label(idx)
            if self.max_time_us is not None and len(events) > 0:
                events = events[events["t"] <= self.max_time_us]
            seq = self.frame_converter(events).to(store_dtype)
            frames_list.append(seq)
            labels_list.append(label)

        frames_tensor = torch.stack(frames_list, dim=0)
        labels_tensor = torch.tensor(labels_list, dtype=torch.long)
        torch.save({"frames": frames_tensor, "labels": labels_tensor}, cache_file)
        self._cached_frames = frames_tensor
        self._cached_labels = labels_tensor

    def __len__(self) -> int:
        if self._cached_labels is not None:
            return int(self._cached_labels.shape[0])
        return len(self.dataset)

    def read_raw_events(self, index: int) -> tuple[np.ndarray, int]:
        """Return raw microsecond SHD events ``(t, x, p)`` and label without frame binning."""
        events, label = self._read_events_and_label(index)
        if self.max_time_us is not None and len(events) > 0:
            events = events[events["t"] <= self.max_time_us]
        return events, label

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if self._cached_frames is not None and self._cached_labels is not None:
            return self._cached_frames[index].to(torch.float32), int(self._cached_labels[index].item())
        events, label = self.read_raw_events(index)
        seq = self.frame_converter(events)
        return seq, label

    def targets_array(self) -> np.ndarray:
        if self._cached_labels is not None:
            return self._cached_labels.numpy()
        with h5py.File(self.h5_path, "r") as handle:
            return np.asarray(handle["labels"][()], dtype=np.int64)

    def get_metadata(self) -> DatasetMetadata:
        sample_seq, _ = self[0]
        raw_dir = self.root / "SHD"
        sha256_map, md5_map = collect_directory_checksums(raw_dir, patterns=("*.h5", "*.zip"))
        counts = Counter(int(x) for x in self.targets_array())
        return DatasetMetadata(
            name="shd",
            modality="spiking_audio",
            source="Zenke Lab / Tonic.datasets.SHD (Cramer et al., 2020)",
            license_name="CC BY 4.0",
            version=f"tonic-{tonic.__version__}",
            num_classes=20,
            input_shape=tuple(sample_seq.shape),
            sensor_resolution=self.SENSOR_SIZE,
            representation=self.frame_cfg.describe(),
            timestamp_handling="Native microsecond cochlear spike timestamps (us); binned into fixed frames for Phase 1 baselines",
            polarity_handling="Single cochlear spike polarity channel (p=1)",
            temporal_preprocessing=self.frame_cfg.describe(),
            sequence_length_summary=f"T={sample_seq.shape[0]} frames (700 channels)",
            train_size=len(self.dataset) if self.train else 0,
            val_size=0,
            test_size=len(self.dataset) if not self.train else 0,
            class_distribution={str(k): int(v) for k, v in sorted(counts.items())},
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
            notes="Official Tonic MD5s: train=f3252aeb598ac776c1b526422d90eecb, test=1503a5064faa34311c398fb0a1ed0a6f",
        )


def build_shd_datamodule(
    data_root: str | Path,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    val_fraction: float = 0.1,
    seed: int = 42,
    n_time_bins: int | None = 100,
    time_window: float | None = None,
    normalize: str = "binary",
    max_time_us: float | None = None,
    use_disk_cache: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    """Build deterministic train/val/test DataLoaders for SHD."""
    raw_root = Path(data_root) / "raw"
    cache_root = (
        Path(data_root) / "processed" / f"shd_cache_bins{n_time_bins}_tw{time_window}_{normalize}"
        if use_disk_cache
        else None
    )
    full_train = SHDDataset(
        root=raw_root,
        train=True,
        n_time_bins=n_time_bins,
        time_window=time_window,
        normalize=normalize,
        max_time_us=max_time_us,
        cache_dir=cache_root,
    )
    test_ds = SHDDataset(
        root=raw_root,
        train=False,
        n_time_bins=n_time_bins,
        time_window=time_window,
        normalize=normalize,
        max_time_us=max_time_us,
        cache_dir=cache_root,
    )

    train_idx, val_idx = stratified_train_val_indices(
        full_train.targets_array(),
        val_fraction=val_fraction,
        seed=seed,
    )
    train_split = maybe_subset(Subset(full_train, train_idx), max_train_samples, seed=seed)
    val_split = maybe_subset(Subset(full_train, val_idx), max_val_samples, seed=seed)
    test_split = maybe_subset(test_ds, max_test_samples, seed=seed)

    meta = full_train.get_metadata()
    meta.train_size = len(train_split)  # type: ignore[arg-type]
    meta.val_size = len(val_split)  # type: ignore[arg-type]
    meta.test_size = len(test_split)  # type: ignore[arg-type]

    return SequenceDataModule(
        train_dataset=train_split,
        val_dataset=val_split,
        test_dataset=test_split,
        metadata=meta,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
    )
