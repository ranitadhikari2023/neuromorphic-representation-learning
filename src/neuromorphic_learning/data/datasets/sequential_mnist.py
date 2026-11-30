"""Sequential MNIST (sMNIST / psMNIST) dataset wrapper and DataModule builder."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets as tv_datasets

from neuromorphic_learning.data.base import (
    BaseSequenceDataset,
    DatasetMetadata,
    SequenceDataModule,
    apply_temporal_window,
    maybe_subset,
    stratified_train_val_indices,
)
from neuromorphic_learning.data.manifest import collect_directory_checksums


class SequentialMNISTDataset(BaseSequenceDataset):
    """Unrolled 28x28 MNIST digits as ``(784, 1)`` (or windowed) sequences.

    Supports optional deterministic pixel permutation (permuted sMNIST, psMNIST)
    and optional temporal windowing for length-scaling ablations.
    """

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        download: bool = False,
        permuted: bool = False,
        perm_seed: int = 42,
        normalize_mean: float = 0.1307,
        normalize_std: float = 0.3081,
        window_size: int | None = None,
        window_stride: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.train = train
        self.permuted = permuted
        self.window_size = window_size
        self.window_stride = window_stride

        self.dataset = tv_datasets.MNIST(
            root=str(self.root),
            train=train,
            download=download,
        )
        # Pre-normalize tensor once to avoid per-sample PIL conversion overhead
        data_f = self.dataset.data.to(torch.float32).div(255.0)
        self._images = ((data_f - normalize_mean) / normalize_std).reshape(-1, 784, 1)
        if permuted:
            rng = np.random.default_rng(perm_seed)
            self.permutation: torch.Tensor | None = torch.from_numpy(rng.permutation(784)).long()
            self._images = self._images[:, self.permutation, :]
        else:
            self.permutation = None

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        seq = self._images[index]
        label = int(self.dataset.targets[index].item())
        if self.window_size is not None and self.window_size > 1:
            seq = apply_temporal_window(seq, self.window_size, self.window_stride)
        return seq, label

    def targets_array(self) -> np.ndarray:
        return np.asarray(self.dataset.targets, dtype=np.int64)

    def get_metadata(self) -> DatasetMetadata:
        sample_seq, _ = self[0]
        raw_dir = self.root / "MNIST" / "raw"
        sha256_map, md5_map = collect_directory_checksums(raw_dir, patterns=("*-ubyte", "*.gz"))
        counts = Counter(int(x) for x in self.targets_array())
        name = "psmnist" if self.permuted else "sequential_mnist"
        return DatasetMetadata(
            name=name,
            modality="long_range_sequence_vision",
            source="torchvision.datasets.MNIST (LeCun et al., 1998; CVDF mirror)",
            license_name="CC BY-SA 3.0 (MNIST derivative attribution)",
            version="torchvision-MNIST",
            num_classes=10,
            input_shape=tuple(sample_seq.shape),
            sensor_resolution=(28, 28, 1),
            representation="Normalized pixel intensity sequence (permuted)" if self.permuted else "Normalized pixel intensity sequence (row-major 784x1)",
            timestamp_handling="Discrete synchronous pixel index t in [0, 783]",
            polarity_handling="Single continuous intensity channel (z-scored)",
            temporal_preprocessing=f"window_size={self.window_size}, stride={self.window_stride}" if self.window_size else "None (native 784 steps)",
            sequence_length_summary=f"Fixed T={sample_seq.shape[0]}",
            train_size=60000 if self.train else 0,
            val_size=0,
            test_size=10000 if not self.train else 0,
            class_distribution={str(k): int(v) for k, v in sorted(counts.items())},
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
        )


def build_sequential_mnist_datamodule(
    data_root: str | Path,
    batch_size: int = 64,
    eval_batch_size: int | None = None,
    val_fraction: float = 0.1,
    seed: int = 42,
    download: bool = False,
    permuted: bool = False,
    window_size: int | None = None,
    window_stride: int | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    """Build deterministic train/val/test DataLoaders for Sequential MNIST."""
    mnist_root = Path(data_root) / "raw" / "mnist"
    full_train = SequentialMNISTDataset(
        root=mnist_root,
        train=True,
        download=download,
        permuted=permuted,
        perm_seed=seed,
        window_size=window_size,
        window_stride=window_stride,
    )
    test_ds = SequentialMNISTDataset(
        root=mnist_root,
        train=False,
        download=download,
        permuted=permuted,
        perm_seed=seed,
        window_size=window_size,
        window_stride=window_stride,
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
