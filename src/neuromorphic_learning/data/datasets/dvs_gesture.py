"""IBM DVS128 Gesture dataset loader via Tonic with documented spatial downsampling."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import tonic
import tonic.datasets as td
import tonic.transforms as transforms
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


class DVSGestureDataset(BaseSequenceDataset):
    """DVS128 Gesture (128x128x2 sensor, optionally downsampled, 11 gesture classes)."""

    RAW_SENSOR_SIZE = (128, 128, 2)

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        n_time_bins: int | None = 60,
        time_window: float | None = None,
        spatial_factor: float = 0.25,
        normalize: str = "binary",
        flatten: bool = True,
    ) -> None:
        self.root = Path(root)
        self.train = train
        self.spatial_factor = spatial_factor
        effective_w = max(1, int(round(self.RAW_SENSOR_SIZE[0] * spatial_factor)))
        effective_h = max(1, int(round(self.RAW_SENSOR_SIZE[1] * spatial_factor)))
        self.effective_sensor = (effective_w, effective_h, 2)

        self.downsample = (
            transforms.Downsample(spatial_factor=spatial_factor)
            if spatial_factor != 1.0
            else None
        )
        self.frame_cfg = EventFrameConfig(
            sensor_size=self.effective_sensor,
            n_time_bins=n_time_bins,
            time_window=time_window,
            merge_polarities=False,
            normalize=normalize,
        )
        self.frame_converter = EventToDenseFrames(self.frame_cfg, flatten=flatten)
        self.dataset = td.DVSGesture(save_to=str(self.root), train=train)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        events, label = self.dataset[index]
        if self.downsample is not None and len(events) > 0:
            events = self.downsample(events)
        seq = self.frame_converter(events)
        return seq, int(label)

    def targets_array(self) -> np.ndarray:
        return np.asarray(self.dataset.targets, dtype=np.int64)

    def get_metadata(self) -> DatasetMetadata:
        sample_seq, _ = self[0]
        raw_dir = self.root / "DVSGesture"
        sha256_map, md5_map = collect_directory_checksums(raw_dir, patterns=("*.tar.gz",))
        counts = Counter(int(x) for x in self.targets_array())
        return DatasetMetadata(
            name="dvs_gesture",
            modality="event_vision",
            source="Amir et al. (2017) / Tonic.datasets.DVSGesture",
            license_name="CC BY 4.0",
            version=f"tonic-{tonic.__version__}",
            num_classes=11,
            input_shape=tuple(sample_seq.shape),
            sensor_resolution=self.RAW_SENSOR_SIZE,
            representation=f"Downsample(factor={self.spatial_factor}) -> {self.frame_cfg.describe()}",
            timestamp_handling="Pre-sliced gesture recordings; Tonic converts ms timestamps to us (*1000)",
            polarity_handling="2 channels (ON, OFF)",
            temporal_preprocessing=self.frame_cfg.describe(),
            sequence_length_summary=f"T={sample_seq.shape[0]} frames (spatial {self.effective_sensor[0]}x{self.effective_sensor[1]})",
            train_size=len(self.dataset) if self.train else 0,
            val_size=0,
            test_size=len(self.dataset) if not self.train else 0,
            class_distribution={str(k): int(v) for k, v in sorted(counts.items())},
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
            notes="Official Tonic MD5s: train=3a8f0d4120a166bac7591f77409cb105, test=56070e45dadaa85fff82e0fbfbc06de5",
        )


def build_dvs_gesture_datamodule(
    data_root: str | Path,
    batch_size: int = 16,
    eval_batch_size: int | None = None,
    val_fraction: float = 0.1,
    seed: int = 42,
    n_time_bins: int | None = 60,
    time_window: float | None = None,
    spatial_factor: float = 0.25,
    normalize: str = "binary",
    flatten: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    """Build deterministic train/val/test DataLoaders for DVS128 Gesture."""
    raw_root = Path(data_root) / "raw"
    full_train = DVSGestureDataset(
        root=raw_root,
        train=True,
        n_time_bins=n_time_bins,
        time_window=time_window,
        spatial_factor=spatial_factor,
        normalize=normalize,
        flatten=flatten,
    )
    test_ds = DVSGestureDataset(
        root=raw_root,
        train=False,
        n_time_bins=n_time_bins,
        time_window=time_window,
        spatial_factor=spatial_factor,
        normalize=normalize,
        flatten=flatten,
    )
    train_idx, val_idx = stratified_train_val_indices(
        full_train.targets_array(), val_fraction=val_fraction, seed=seed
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
