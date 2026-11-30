"""N-MNIST event-vision dataset loader via Tonic."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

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


class NMNISTDataset(BaseSequenceDataset):
    """Neuromorphic MNIST (34x34x2 DVS saccade recordings, 10 digit classes)."""

    SENSOR_SIZE = (34, 34, 2)

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        n_time_bins: int | None = 30,
        time_window: float | None = None,
        first_saccade_only: bool = True,
        stabilize: bool = False,
        normalize: str = "binary",
        flatten: bool = True,
    ) -> None:
        self.root = Path(root)
        self.train = train
        self.first_saccade_only = first_saccade_only
        self.stabilize = stabilize
        self.frame_cfg = EventFrameConfig(
            sensor_size=self.SENSOR_SIZE,
            n_time_bins=n_time_bins,
            time_window=time_window,
            merge_polarities=False,
            normalize=normalize,
        )
        self.frame_converter = EventToDenseFrames(self.frame_cfg, flatten=flatten)
        self.dataset = td.NMNIST(
            save_to=str(self.root),
            train=train,
            first_saccade_only=first_saccade_only,
            stabilize=stabilize,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        events, label = self.dataset[index]
        seq = self.frame_converter(events)
        return seq, int(label)

    def targets_array(self) -> np.ndarray:
        return np.asarray(self.dataset.targets, dtype=np.int64)

    def get_metadata(self) -> DatasetMetadata:
        sample_seq, _ = self[0]
        raw_dir = self.root / "NMNIST"
        sha256_map, md5_map = collect_directory_checksums(raw_dir, patterns=("*.zip",))
        counts = Counter(int(x) for x in self.targets_array())
        return DatasetMetadata(
            name="nmnist",
            modality="event_vision",
            source="Orchard et al. (2015) / Tonic.datasets.NMNIST",
            license_name="CC BY-SA 4.0",
            version=f"tonic-{tonic.__version__}",
            num_classes=10,
            input_shape=tuple(sample_seq.shape),
            sensor_resolution=self.SENSOR_SIZE,
            representation=self.frame_cfg.describe(),
            timestamp_handling=f"Microsecond ATIS timestamps (first_saccade_only={self.first_saccade_only}, stabilize={self.stabilize})",
            polarity_handling="2 channels (ON=1, OFF=0)",
            temporal_preprocessing=self.frame_cfg.describe(),
            sequence_length_summary=f"T={sample_seq.shape[0]} frames",
            train_size=len(self.dataset) if self.train else 0,
            val_size=0,
            test_size=len(self.dataset) if not self.train else 0,
            class_distribution={str(k): int(v) for k, v in sorted(counts.items())},
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
            notes="Official Tonic MD5s: train=20959b8e626244a1b502305a9e6e2031, test=69ca8762b2fe404d9b9bad1103e97832",
        )


def build_nmnist_datamodule(
    data_root: str | Path,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    val_fraction: float = 0.1,
    seed: int = 42,
    n_time_bins: int | None = 30,
    time_window: float | None = None,
    first_saccade_only: bool = True,
    stabilize: bool = False,
    normalize: str = "binary",
    flatten: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    """Build deterministic train/val/test DataLoaders for N-MNIST."""
    raw_root = Path(data_root) / "raw"
    full_train = NMNISTDataset(
        root=raw_root,
        train=True,
        n_time_bins=n_time_bins,
        time_window=time_window,
        first_saccade_only=first_saccade_only,
        stabilize=stabilize,
        normalize=normalize,
        flatten=flatten,
    )
    test_ds = NMNISTDataset(
        root=raw_root,
        train=False,
        n_time_bins=n_time_bins,
        time_window=time_window,
        first_saccade_only=first_saccade_only,
        stabilize=stabilize,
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
