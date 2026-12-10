"""N-MNIST raw microsecond event pipeline (34x34x2 -> 2312 ch) and CSR caching."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from neuromorphic_learning.data.datasets.phase3.dvs_gesture_raw_events import (
    serialize_dvs_events_to_channels,
)
from neuromorphic_learning.data.manifest import collect_directory_checksums
from neuromorphic_learning.data.preprocessing.events import EventFrameConfig, EventToDenseFrames


class NMNISTRawEventDataset(BaseSequenceDataset):
    """N-MNIST loader supporting ``raw_events`` (34x34x2 -> 2312 ch) and CSR caching."""

    SENSOR_SIZE = (34, 34, 2)
    SUPPORTED_MODES = ("fixed_frame_toframe", "raw_events")

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        first_saccade_only: bool = True,
        stabilize: bool = False,
        n_time_bins: int | None = 30,
        time_window: float | None = None,
        normalize: str = "binary",
        cache_dir: str | Path | None = None,
        representation_mode: str = "raw_events",
    ) -> None:
        if representation_mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported representation_mode '{representation_mode}'.")
        self.root = Path(root)
        self.train = train
        self.first_saccade_only = bool(first_saccade_only)
        self.stabilize = bool(stabilize)
        self.representation_mode = representation_mode
        self.num_channels = self.SENSOR_SIZE[0] * self.SENSOR_SIZE[1] * self.SENSOR_SIZE[2]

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

        split_name = "train" if train else "test"
        saccade_tag = "sacc1" if self.first_saccade_only else "full"
        cache_file = (
            Path(cache_dir) / f"nmnist_{split_name}_{saccade_tag}_raw.pt"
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
            self.dataset = td.NMNIST(
                save_to=str(self.root),
                train=train,
                first_saccade_only=self.first_saccade_only,
                stabilize=self.stabilize,
            )
            if cache_file is not None:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)  # type: ignore[arg-type]
                self._build_raw_csr_cache(cache_file)

    def _build_raw_csr_cache(self, cache_file: Path) -> None:
        t_chunks, x_chunks, p_chunks = [], [], []
        offsets = [0]
        durations, labels = [], []
        running = 0
        w, h, _ = self.SENSOR_SIZE
        for idx in range(len(self.dataset)):
            events, label = self.dataset[idx]
            t_t, ch_t, p_t, dur = serialize_dvs_events_to_channels(events, width=w, height=h)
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
            w, h, _ = self.SENSOR_SIZE
            t_t, ch_t, p_t, dur = serialize_dvs_events_to_channels(events, width=w, height=h)
            return {"t_us": t_t, "x": ch_t, "p": p_t, "duration_us": dur}, int(label)

        events, label = self.dataset[index]
        return self.frame_converter(events), int(label)

    def get_metadata(self) -> DatasetMetadata:
        sha256_map, md5_map = collect_directory_checksums(self.root / "NMNIST", patterns=("*.zip",))
        return DatasetMetadata(
            name="nmnist",
            modality="event_vision",
            source="Orchard et al. (2015) / Tonic.datasets.NMNIST",
            license_name="CC BY-SA 4.0",
            version=f"tonic-{tonic.__version__}",
            num_classes=10,
            input_shape=(self.num_channels,),
            sensor_resolution=self.SENSOR_SIZE,
            representation="raw_events (34x34x2 -> 2312 ch)" if self.representation_mode == "raw_events" else self.frame_cfg.describe(),
            timestamp_handling=f"Microsecond ATIS timestamps (first_saccade_only={self.first_saccade_only}, stabilize={self.stabilize})",
            polarity_handling="2 channels (ON, OFF) preserved via (y*W + x)*2 + p",
            temporal_preprocessing="none (raw_events)" if self.representation_mode == "raw_events" else self.frame_cfg.describe(),
            sequence_length_summary="34x34x2 spatial-polarity channels",
            train_size=len(self) if self.train else 0,
            val_size=0,
            test_size=len(self) if not self.train else 0,
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
            notes="Official Tonic MD5s: train=20959b8e626244a1b502305a9e6e2031, test=69ca8762b2fe404d9b9bad1103e97832",
        )


def build_nmnist_raw_datamodule(
    data_root: str | Path,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    val_fraction: float = 0.1,
    seed: int = 42,
    first_saccade_only: bool = True,
    stabilize: bool = False,
    representation_mode: str = "raw_events",
    n_time_bins: int | None = 30,
    time_window: float | None = None,
    normalize: str = "binary",
    use_disk_cache: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    """Build deterministic N-MNIST DataModule supporting raw_events and ToFrame."""
    root_p = Path(data_root)
    raw_root = root_p / "raw"
    cache_dir = root_p / "processed" / "nmnist_raw_events_csr" if (use_disk_cache and representation_mode == "raw_events") else None

    full_train = NMNISTRawEventDataset(
        raw_root, True, first_saccade_only, stabilize, n_time_bins, time_window, normalize,
        cache_dir=cache_dir, representation_mode=representation_mode,
    )
    test_full = NMNISTRawEventDataset(
        raw_root, False, first_saccade_only, stabilize, n_time_bins, time_window, normalize,
        cache_dir=cache_dir, representation_mode=representation_mode,
    )

    tr_idx, val_idx = stratified_train_val_indices(full_train.targets_array(), val_fraction=val_fraction, seed=seed)
    train_ds = maybe_subset(Subset(full_train, tr_idx), max_train_samples, seed=seed)
    val_ds = maybe_subset(Subset(full_train, val_idx), max_val_samples, seed=seed)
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
