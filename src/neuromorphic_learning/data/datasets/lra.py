"""Long Range Arena (sCIFAR, ListOps) and larger audio dataset (SSC, Speech Commands) loaders."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import tonic
import tonic.datasets as td
import torch
from torch.utils.data import Subset
from torchvision import datasets as tv_datasets
from torchvision import transforms as tv_transforms

from neuromorphic_learning.data.base import (
    BaseSequenceDataset,
    DatasetMetadata,
    SequenceDataModule,
    maybe_subset,
    stratified_train_val_indices,
)
from neuromorphic_learning.data.manifest import collect_directory_checksums
from neuromorphic_learning.data.preprocessing.events import EventFrameConfig, EventToDenseFrames

_LISTOPS_TOKENS = [
    "<pad>",
    "<unk>",
    "[",
    "]",
    "(",
    ")",
    "MIN",
    "MAX",
    "MED",
    "SM",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
]
LISTOPS_VOCAB: dict[str, int] = {tok: idx for idx, tok in enumerate(_LISTOPS_TOKENS)}


class SequentialCIFARDataset(BaseSequenceDataset):
    """LRA sCIFAR: 32x32 CIFAR-10 unrolled into a 1024-step sequence (grayscale or RGB)."""

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        download: bool = False,
        grayscale: bool = True,
    ) -> None:
        self.root = Path(root)
        self.train = train
        self.grayscale = grayscale

        tf_list = []
        if grayscale:
            tf_list.append(tv_transforms.Grayscale(num_output_channels=1))
        tf_list.append(tv_transforms.ToTensor())
        if grayscale:
            tf_list.append(tv_transforms.Normalize((0.4809,), (0.2391,)))
        else:
            tf_list.append(tv_transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)))
        self.dataset = tv_datasets.CIFAR10(
            root=str(self.root),
            train=train,
            download=download,
            transform=tv_transforms.Compose(tf_list),
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img, label = self.dataset[index]
        # img: (C, 32, 32) -> (1024, C)
        c_dim = img.shape[0]
        seq = img.permute(1, 2, 0).reshape(1024, c_dim).to(torch.float32)
        return seq, int(label)

    def targets_array(self) -> np.ndarray:
        return np.asarray(self.dataset.targets, dtype=np.int64)

    def get_metadata(self) -> DatasetMetadata:
        sample_seq, _ = self[0]
        sha256_map, md5_map = collect_directory_checksums(self.root, patterns=("*.tar.gz",))
        counts = Counter(int(x) for x in self.targets_array())
        return DatasetMetadata(
            name="lra_scifar",
            modality="long_range_sequence_vision",
            source="CIFAR-10 / LRA Image benchmark (Krizhevsky, 2009; Tay et al., 2021)",
            license_name="MIT / CIFAR-10 Academic Benchmark",
            version="torchvision-CIFAR10",
            num_classes=10,
            input_shape=tuple(sample_seq.shape),
            sensor_resolution=(32, 32, 1 if self.grayscale else 3),
            representation=f"Unrolled 1024-step {'grayscale' if self.grayscale else 'RGB'} pixel sequence",
            timestamp_handling="Discrete synchronous pixel index t in [0, 1023]",
            polarity_handling="1 grayscale channel" if self.grayscale else "3 RGB channels",
            temporal_preprocessing="None (native L=1024)",
            sequence_length_summary="Fixed T=1024",
            train_size=len(self.dataset) if self.train else 0,
            val_size=0,
            test_size=len(self.dataset) if not self.train else 0,
            class_distribution={str(k): int(v) for k, v in sorted(counts.items())},
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
        )


def build_scifar_datamodule(
    data_root: str | Path,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    val_fraction: float = 0.1,
    seed: int = 42,
    download: bool = False,
    grayscale: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    raw_root = Path(data_root) / "raw" / "cifar10"
    full_train = SequentialCIFARDataset(raw_root, train=True, download=download, grayscale=grayscale)
    test_ds = SequentialCIFARDataset(raw_root, train=False, download=download, grayscale=grayscale)
    train_idx, val_idx = stratified_train_val_indices(full_train.targets_array(), val_fraction, seed)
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


class ListOpsDataset(BaseSequenceDataset):
    """Long Range Arena ListOps dataset loader from official ``basic_*.tsv`` files.

    Encodes hierarchical prefix operator expressions into one-hot or token-id
    sequences up to ``max_seq_len`` (default 2000). Expects official LRA TSV files
    (``basic_train.tsv``, ``basic_val.tsv``, ``basic_test.tsv``) under
    ``<root>/listops-1000/``; raises a clear FileNotFoundError when absent.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        max_seq_len: int = 2000,
        one_hot: bool = True,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.max_seq_len = max_seq_len
        self.one_hot = one_hot

        file_map = {
            "train": "basic_train.tsv",
            "val": "basic_val.tsv",
            "test": "basic_test.tsv",
        }
        if split not in file_map:
            raise ValueError(f"Unsupported ListOps split: {split}")
        tsv_path = self.root / "listops-1000" / file_map[split]
        if not tsv_path.is_file():
            raise FileNotFoundError(
                f"LRA ListOps file not found at {tsv_path}. Download official LRA release archive "
                "(lra_release.gz) and extract listops-1000/*.tsv into data/raw/lra/listops-1000/."
            )

        self.samples: list[tuple[list[int], int]] = []
        with tsv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                tokens = row["Source"].replace("(", " ( ").replace(")", " ) ").split()
                ids = [LISTOPS_VOCAB.get(tok, LISTOPS_VOCAB["<unk>"]) for tok in tokens[:max_seq_len]]
                self.samples.append((ids, int(row["Target"])))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        ids, label = self.samples[index]
        idx_tensor = torch.tensor(ids, dtype=torch.long)
        if self.one_hot:
            seq = torch.nn.functional.one_hot(idx_tensor, num_classes=len(LISTOPS_VOCAB)).to(torch.float32)
        else:
            seq = idx_tensor.unsqueeze(-1).to(torch.float32)
        return seq, label

    def get_metadata(self) -> DatasetMetadata:
        sample_seq, _ = self[0]
        sha256_map, md5_map = collect_directory_checksums(self.root / "listops-1000", patterns=("*.tsv",))
        return DatasetMetadata(
            name="lra_listops",
            modality="long_range_symbolic_sequence",
            source="Long Range Arena (Tay et al., 2021; Nangia & Bowman, 2018)",
            license_name="Apache 2.0 (LRA benchmark release)",
            version="lra-listops-1000",
            num_classes=10,
            input_shape=tuple(sample_seq.shape),
            sensor_resolution=None,
            representation=f"Tokenized prefix expression ({'one-hot dim=20' if self.one_hot else 'token id'})",
            timestamp_handling="Discrete token position t < max_seq_len",
            polarity_handling="Not applicable",
            temporal_preprocessing=f"Truncated/padded to max_seq_len={self.max_seq_len}",
            sequence_length_summary=f"Variable up to T={self.max_seq_len}",
            train_size=len(self.samples) if self.split == "train" else 0,
            val_size=len(self.samples) if self.split == "val" else 0,
            test_size=len(self.samples) if self.split == "test" else 0,
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
        )


def build_listops_datamodule(
    data_root: str | Path,
    batch_size: int = 16,
    eval_batch_size: int | None = None,
    seed: int = 42,
    max_seq_len: int = 2000,
    one_hot: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    lra_root = Path(data_root) / "raw" / "lra"
    train_ds = maybe_subset(ListOpsDataset(lra_root, "train", max_seq_len, one_hot), max_train_samples, seed)
    val_ds = maybe_subset(ListOpsDataset(lra_root, "val", max_seq_len, one_hot), max_val_samples, seed)
    test_ds = maybe_subset(ListOpsDataset(lra_root, "test", max_seq_len, one_hot), max_test_samples, seed)

    meta = ListOpsDataset(lra_root, "train", max_seq_len, one_hot).get_metadata()
    meta.train_size = len(train_ds)  # type: ignore[arg-type]
    meta.val_size = len(val_ds)  # type: ignore[arg-type]
    meta.test_size = len(test_ds)  # type: ignore[arg-type]
    return SequenceDataModule(
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        metadata=meta,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
        max_seq_len=max_seq_len,
    )


class SSCDataset(BaseSequenceDataset):
    """Spiking Speech Commands (SSC) loader via Tonic (700 channels, 35 classes)."""

    SENSOR_SIZE = (700, 1, 1)

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        n_time_bins: int | None = 100,
        time_window: float | None = None,
        normalize: str = "binary",
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.frame_cfg = EventFrameConfig(
            sensor_size=self.SENSOR_SIZE,
            n_time_bins=n_time_bins,
            time_window=time_window,
            merge_polarities=False,
            normalize=normalize,
        )
        self.frame_converter = EventToDenseFrames(self.frame_cfg, flatten=True)
        self.dataset = td.SSC(save_to=str(self.root), split=split)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        events, label = self.dataset[index]
        return self.frame_converter(events), int(label)

    def get_metadata(self) -> DatasetMetadata:
        sample_seq, _ = self[0]
        sha256_map, md5_map = collect_directory_checksums(self.root / "SSC", patterns=("*.h5", "*.zip"))
        return DatasetMetadata(
            name="ssc",
            modality="spiking_audio",
            source="Zenke Lab / Tonic.datasets.SSC (Cramer et al., 2020)",
            license_name="CC BY 4.0",
            version=f"tonic-{tonic.__version__}",
            num_classes=35,
            input_shape=tuple(sample_seq.shape),
            sensor_resolution=self.SENSOR_SIZE,
            representation=self.frame_cfg.describe(),
            timestamp_handling="Native microsecond cochlear spike timestamps (us); fixed-window binned",
            polarity_handling="Single cochlear spike polarity channel",
            temporal_preprocessing=self.frame_cfg.describe(),
            sequence_length_summary=f"T={sample_seq.shape[0]} frames (700 channels)",
            train_size=len(self.dataset) if self.split == "train" else 0,
            val_size=len(self.dataset) if self.split == "valid" else 0,
            test_size=len(self.dataset) if self.split == "test" else 0,
            checksums_sha256=sha256_map,
            checksums_md5=md5_map,
        )


def build_ssc_datamodule(
    data_root: str | Path,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    seed: int = 42,
    n_time_bins: int | None = 100,
    time_window: float | None = None,
    normalize: str = "binary",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> SequenceDataModule:
    raw_root = Path(data_root) / "raw"
    train_ds = maybe_subset(SSCDataset(raw_root, "train", n_time_bins, time_window, normalize), max_train_samples, seed)
    val_ds = maybe_subset(SSCDataset(raw_root, "valid", n_time_bins, time_window, normalize), max_val_samples, seed)
    test_ds = maybe_subset(SSCDataset(raw_root, "test", n_time_bins, time_window, normalize), max_test_samples, seed)
    meta = SSCDataset(raw_root, "train", n_time_bins, time_window, normalize).get_metadata()
    meta.train_size = len(train_ds)  # type: ignore[arg-type]
    meta.val_size = len(val_ds)  # type: ignore[arg-type]
    meta.test_size = len(test_ds)  # type: ignore[arg-type]
    return SequenceDataModule(
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        metadata=meta,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
    )
