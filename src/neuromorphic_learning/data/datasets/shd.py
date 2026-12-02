"""Spiking Heidelberg Digits (SHD) dataset loader via Tonic."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any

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
    sparse_event_collate,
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
    SUPPORTED_MODES = ("fixed_frame_toframe", "raw_events")

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        n_time_bins: int | None = 100,
        time_window: float | None = None,
        normalize: str = "binary",
        max_time_us: float | None = None,
        cache_dir: str | Path | None = None,
        representation_mode: str = "fixed_frame_toframe",
    ) -> None:
        if representation_mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported representation_mode '{representation_mode}'. "
                f"Expected one of {self.SUPPORTED_MODES}."
            )
        self.root = Path(root)
        self.train = train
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
        self.dataset = td.SHD(save_to=str(self.root), train=train)
        self.h5_path = Path(self.dataset.location_on_system) / self.dataset.data_filename
        self._h5_handle: h5py.File | None = None
        self._h5_pid: int | None = None
        self._cached_frames: torch.Tensor | None = None
        self._cached_labels: torch.Tensor | None = None
        self._cached_raw_t: torch.Tensor | None = None
        self._cached_raw_x: torch.Tensor | None = None
        self._cached_raw_p: torch.Tensor | None = None
        self._cached_raw_offsets: torch.Tensor | None = None
        self._cached_raw_durations: torch.Tensor | None = None

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            split_name = "train" if train else "test"
            if self.representation_mode == "fixed_frame_toframe":
                cache_file = self.cache_dir / f"shd_{split_name}_frames.pt"
                if cache_file.is_file():
                    payload = torch.load(cache_file, map_location="cpu", weights_only=True)
                    self._cached_frames = payload["frames"]
                    self._cached_labels = payload["labels"]
                else:
                    self._build_tensor_cache(cache_file)
            else:
                cache_file = self.cache_dir / f"shd_{split_name}_raw.pt"
                if cache_file.is_file():
                    payload = torch.load(cache_file, map_location="cpu", weights_only=True)
                    self._cached_raw_t = payload["t_us"]
                    self._cached_raw_x = payload["x"]
                    self._cached_raw_p = payload["p"]
                    self._cached_raw_offsets = payload["offsets"]
                    self._cached_raw_durations = payload["durations_us"]
                    self._cached_labels = payload["labels"]
                else:
                    self._build_raw_csr_cache(cache_file)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5_handle"] = None
        state["_h5_pid"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._h5_handle = None
        self._h5_pid = None

    def __del__(self) -> None:
        handle = getattr(self, "_h5_handle", None)
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
            self._h5_handle = None

    def _get_h5(self) -> h5py.File:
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
            events, label = self.read_raw_events(idx)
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

    def read_raw_events(self, index: int) -> tuple[np.ndarray, int]:
        """Return raw microsecond SHD events ``(t, x, p)`` and label without frame binning."""
        events, label = self._read_events_and_label(index)
        if self.max_time_us is not None and len(events) > 0:
            events = events[events["t"] <= self.max_time_us]
        return events, label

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
                sample = {
                    "t_us": self._cached_raw_t[start:end].to(torch.int64),
                    "x": self._cached_raw_x[start:end].to(torch.int64),
                    "p": self._cached_raw_p[start:end].to(torch.int8),
                    "duration_us": float(self._cached_raw_durations[index].item()),
                }
                return sample, int(self._cached_labels[index].item())

            events, label = self.read_raw_events(index)
            t_t = torch.as_tensor(np.asarray(events["t"], dtype=np.int64), dtype=torch.int64)
            x_t = torch.as_tensor(np.asarray(events["x"], dtype=np.int64), dtype=torch.int64)
            p_t = torch.as_tensor(np.asarray(events["p"], dtype=np.int8), dtype=torch.int8)
            dur = max(1.0, float(t_t[-1].item())) if t_t.numel() > 0 else 1.0
            return {"t_us": t_t, "x": x_t, "p": p_t, "duration_us": dur}, int(label)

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
        raw_dir = self.root / "SHD"
        sha256_map, md5_map = collect_directory_checksums(raw_dir, patterns=("*.h5", "*.zip"))
        counts = Counter(int(x) for x in self.targets_array())
        if self.representation_mode == "raw_events":
            return DatasetMetadata(
                name="shd",
                modality="spiking_audio",
                source="Zenke Lab / Tonic.datasets.SHD (Cramer et al., 2020)",
                license_name="CC BY 4.0",
                version=f"tonic-{tonic.__version__}",
                num_classes=20,
                input_shape=(700,),
                sensor_resolution=self.SENSOR_SIZE,
                representation="raw_microsecond_events (t_us, x, p)",
                timestamp_handling="Native microsecond cochlear spike timestamps (int64 us); lossless CSR stream",
                polarity_handling="Single cochlear spike polarity channel (p=1)",
                temporal_preprocessing="none (raw_events)",
                sequence_length_summary="Variable-length native events (700 cochlear channels)",
                train_size=len(self) if self.train else 0,
                val_size=0,
                test_size=len(self) if not self.train else 0,
                class_distribution={str(k): int(v) for k, v in sorted(counts.items())},
                checksums_sha256=sha256_map,
                checksums_md5=md5_map,
                notes="Official Tonic MD5s: train=f3252aeb598ac776c1b526422d90eecb, test=1503a5064faa34311c398fb0a1ed0a6f",
            )

        sample_seq, _ = self[0]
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
    representation_mode: str = "fixed_frame_toframe",
) -> SequenceDataModule:
    """Build deterministic train/val/test DataLoaders for SHD."""
    raw_root = Path(data_root) / "raw"
    if representation_mode == "raw_events":
        cache_root = Path(data_root) / "processed" / "shd_raw_events_csr" if use_disk_cache else None
    else:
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
        representation_mode=representation_mode,
    )
    test_ds = SHDDataset(
        root=raw_root,
        train=False,
        n_time_bins=n_time_bins,
        time_window=time_window,
        normalize=normalize,
        max_time_us=max_time_us,
        cache_dir=cache_root,
        representation_mode=representation_mode,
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
        collate_fn=sparse_event_collate if representation_mode == "raw_events" else None,
    )
