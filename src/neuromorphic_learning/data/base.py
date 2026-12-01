"""Common dataset interfaces, metadata schemas, splitting, and variable-length batching."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from neuromorphic_learning.utils.reproducibility import make_torch_generator, seed_worker


@dataclass
class DatasetMetadata:
    """Structured metadata describing a dataset, split sizes, and representation."""

    name: str
    modality: str
    source: str
    license_name: str
    version: str
    num_classes: int
    input_shape: tuple[int, ...]
    sensor_resolution: tuple[int, ...] | None
    representation: str
    timestamp_handling: str
    polarity_handling: str
    temporal_preprocessing: str
    sequence_length_summary: str
    train_size: int
    val_size: int
    test_size: int
    class_distribution: dict[str, int] = field(default_factory=dict)
    checksums_sha256: dict[str, str] = field(default_factory=dict)
    checksums_md5: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to a JSON-serializable dictionary."""
        data = asdict(self)
        data["input_shape"] = list(self.input_shape)
        if self.sensor_resolution is not None:
            data["sensor_resolution"] = list(self.sensor_resolution)
        return data


class BaseSequenceDataset(Dataset[tuple[torch.Tensor, int]]):
    """Abstract base interface for Phase 1 sequence datasets.

    Subclasses return ``(sequence_tensor, label)`` where ``sequence_tensor`` has
    leading temporal axis ``(T, ...)`` unless explicitly documented otherwise.
    """

    def get_metadata(self) -> DatasetMetadata:
        """Return structured metadata for manifest generation and tracking."""
        raise NotImplementedError


def stratified_train_val_indices(
    labels: Sequence[int] | np.ndarray,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Create deterministic stratified train/validation index splits."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must lie in (0, 1), got {val_fraction}")

    labels_arr = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for cls in np.unique(labels_arr):
        cls_idx = np.where(labels_arr == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_fraction)))
        if n_val >= len(cls_idx):
            n_val = max(0, len(cls_idx) - 1)
        val_indices.extend(cls_idx[:n_val].tolist())
        train_indices.extend(cls_idx[n_val:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def pad_sequence_collate(
    batch: list[tuple[torch.Tensor, int]],
    max_seq_len: int | None = None,
    pad_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate variable-length ``(T, ...)`` sequences into a padded batch.

    Returns:
        sequences: Tensor of shape ``(B, T_max, ...)``
        targets: LongTensor of shape ``(B,)``
        lengths: LongTensor of shape ``(B,)`` containing valid sequence lengths
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    raw_seqs, raw_labels = zip(*batch, strict=False)
    processed: list[torch.Tensor] = []
    lengths: list[int] = []

    for seq in raw_seqs:
        tensor = torch.as_tensor(seq, dtype=torch.float32)
        if tensor.ndim == 0:
            raise ValueError("Sequence sample must have at least 1 dimension (T, ...).")
        if max_seq_len is not None and tensor.shape[0] > max_seq_len:
            tensor = tensor[:max_seq_len]
        processed.append(tensor)
        lengths.append(int(tensor.shape[0]))

    t_max = max(lengths)
    feat_shape = processed[0].shape[1:]
    padded = torch.full(
        (len(processed), t_max, *feat_shape),
        fill_value=float(pad_value),
        dtype=torch.float32,
    )
    for i, seq in enumerate(processed):
        padded[i, : seq.shape[0]] = seq

    targets = torch.tensor(raw_labels, dtype=torch.long)
    lengths_t = torch.tensor(lengths, dtype=torch.long)
    return padded, targets, lengths_t


def apply_temporal_window(
    sequence: torch.Tensor,
    window_size: int | None = None,
    stride: int | None = None,
) -> torch.Tensor:
    """Optionally pool/window a ``(T, ...)`` sequence into coarser temporal bins."""
    if window_size is None or window_size <= 1:
        return sequence
    step = stride if stride is not None else window_size
    t_len = sequence.shape[0]
    if t_len < window_size:
        return sequence
    windows = sequence.unfold(dimension=0, size=window_size, step=step)
    # unfold appends window axis at the end: (N_win, ..., window_size)
    return windows.mean(dim=-1)


@dataclass
class SequenceDataModule:
    """Unified train/val/test DataLoader factory with deterministic seeding."""

    train_dataset: Dataset[tuple[torch.Tensor, int]]
    val_dataset: Dataset[tuple[torch.Tensor, int]]
    test_dataset: Dataset[tuple[torch.Tensor, int]]
    metadata: DatasetMetadata
    batch_size: int = 32
    eval_batch_size: int | None = None
    num_workers: int = 0
    pin_memory: bool = False
    seed: int = 42
    max_seq_len: int | None = None
    collate_fn: Callable[..., Any] | None = None

    def _build_collate(self) -> Callable[..., Any]:
        if self.collate_fn is not None:
            return self.collate_fn
        max_len = self.max_seq_len
        return lambda batch: pad_sequence_collate(batch, max_seq_len=max_len)

    def _make_loader(
        self,
        dataset: Dataset[tuple[torch.Tensor, int]],
        shuffle: bool,
        batch_size: int,
    ) -> DataLoader[Any]:
        generator = make_torch_generator(self.seed) if shuffle else None
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._build_collate(),
            worker_init_fn=seed_worker if self.num_workers > 0 else None,
            generator=generator,
            drop_last=False,
        )

    def train_dataloader(self) -> DataLoader[Any]:
        return self._make_loader(self.train_dataset, shuffle=True, batch_size=self.batch_size)

    def val_dataloader(self) -> DataLoader[Any]:
        bs = self.eval_batch_size or self.batch_size
        return self._make_loader(self.val_dataset, shuffle=False, batch_size=bs)

    def test_dataloader(self) -> DataLoader[Any]:
        bs = self.eval_batch_size or self.batch_size
        return self._make_loader(self.test_dataset, shuffle=False, batch_size=bs)


def maybe_subset(
    dataset: Dataset[tuple[torch.Tensor, int]],
    max_samples: int | None,
    seed: int = 42,
) -> Dataset[tuple[torch.Tensor, int]]:
    """Deterministically subsample a dataset when running pilot/debug budgets."""
    if max_samples is None or max_samples >= len(dataset):  # type: ignore[arg-type]
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=max_samples, replace=False)  # type: ignore[arg-type]
    return Subset(dataset, sorted(indices.tolist()))
