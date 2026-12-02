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


@dataclass
class RawEventBatch:
    """Packed ragged CSR batch of asynchronous microsecond neuromorphic events."""

    events: torch.Tensor  # (N_total, 3) float64 [t_us, x, p]
    t_us: torch.Tensor  # (N_total,) int64 or float64
    x: torch.Tensor  # (N_total,) int64
    p: torch.Tensor  # (N_total,) int8
    event_counts: torch.Tensor  # (B,) int64
    durations_us: torch.Tensor  # (B,) float64
    targets: torch.Tensor  # (B,) int64

    @property
    def batch_size(self) -> int:
        return int(self.targets.shape[0])

    def offsets(self) -> torch.Tensor:
        """Return CSR sample boundary offsets of shape ``(B + 1,)``."""
        zero = torch.zeros(1, dtype=torch.long, device=self.event_counts.device)
        return torch.cat([zero, torch.cumsum(self.event_counts, dim=0)], dim=0)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> RawEventBatch:
        """Move all batch tensors to ``device``."""
        return RawEventBatch(
            events=self.events.to(device, non_blocking=non_blocking),
            t_us=self.t_us.to(device, non_blocking=non_blocking),
            x=self.x.to(device, non_blocking=non_blocking),
            p=self.p.to(device, non_blocking=non_blocking),
            event_counts=self.event_counts.to(device, non_blocking=non_blocking),
            durations_us=self.durations_us.to(device, non_blocking=non_blocking),
            targets=self.targets.to(device, non_blocking=non_blocking),
        )


def _unpack_raw_event_sample(
    sample: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]:
    if isinstance(sample, dict):
        t_raw = sample["t_us"]
        x_raw = sample["x"]
        p_raw = sample["p"]
        dur = sample.get("duration_us")
    elif isinstance(sample, np.ndarray) and sample.dtype.names is not None:
        t_raw = sample["t"]
        x_raw = sample["x"]
        p_raw = sample["p"]
        dur = None
    elif isinstance(sample, (tuple, list)):
        if len(sample) == 3:
            t_raw, x_raw, p_raw = sample
            dur = None
        elif len(sample) == 4:
            t_raw, x_raw, p_raw, dur = sample
        else:
            raise ValueError(f"Expected 3 or 4 items in raw event tuple, got {len(sample)}")
    else:
        raise TypeError(f"Unsupported raw event sample type: {type(sample).__name__}")

    t_np = np.asarray(t_raw)
    if np.issubdtype(t_np.dtype, np.integer):
        t_t = torch.as_tensor(t_np, dtype=torch.int64).reshape(-1)
    else:
        t_t = torch.as_tensor(t_np, dtype=torch.float64).reshape(-1)
    x_t = torch.as_tensor(np.asarray(x_raw, dtype=np.int64), dtype=torch.int64).reshape(-1)
    p_t = torch.as_tensor(np.asarray(p_raw, dtype=np.int8), dtype=torch.int8).reshape(-1)
    dur_val = float(dur) if dur is not None else None
    return t_t, x_t, p_t, dur_val


def sparse_event_collate(
    batch: list[tuple[Any, int]],
    num_channels: int | None = 700,
    validate: bool = True,
) -> RawEventBatch:
    """Collate variable-length raw event samples into a packed ``RawEventBatch``."""
    if not batch:
        raise ValueError("Cannot collate an empty raw-event batch.")

    t_list: list[torch.Tensor] = []
    x_list: list[torch.Tensor] = []
    p_list: list[torch.Tensor] = []
    counts: list[int] = []
    durations: list[float] = []
    labels: list[int] = []
    any_float_ts = False

    for sample, target in batch:
        t_t, x_t, p_t, dur_val = _unpack_raw_event_sample(sample)
        n_ev = int(t_t.shape[0])
        if int(x_t.shape[0]) != n_ev or int(p_t.shape[0]) != n_ev:
            raise ValueError(
                f"Mismatched event field lengths: t={t_t.shape[0]}, x={x_t.shape[0]}, p={p_t.shape[0]}"
            )
        if t_t.is_floating_point():
            any_float_ts = True

        if validate and n_ev > 1:
            if not bool(torch.all(t_t[1:] >= t_t[:-1]).item()):
                raise ValueError("Raw event timestamps must be monotonically non-decreasing.")
        if validate and n_ev > 0 and num_channels is not None:
            x_min = int(x_t.min().item())
            x_max = int(x_t.max().item())
            if x_min < 0 or x_max >= num_channels:
                raise ValueError(
                    f"Channel index out of bounds [0, {num_channels - 1}]: [{x_min}, {x_max}]"
                )

        if dur_val is None:
            dur_val = max(1.0, float(t_t[-1].item())) if n_ev > 0 else 1.0
        if validate and dur_val <= 0.0:
            raise ValueError(f"Sample duration_us must be positive, got {dur_val}")

        t_list.append(t_t)
        x_list.append(x_t)
        p_list.append(p_t)
        counts.append(n_ev)
        durations.append(float(dur_val))
        labels.append(int(target))

    target_t_dtype = torch.float64 if any_float_ts else torch.int64
    t_all = torch.cat([t.to(target_t_dtype) for t in t_list], dim=0)
    x_all = torch.cat(x_list, dim=0)
    p_all = torch.cat(p_list, dim=0)
    event_counts = torch.tensor(counts, dtype=torch.long)
    durations_us = torch.tensor(durations, dtype=torch.float64)
    targets = torch.tensor(labels, dtype=torch.long)

    if validate:
        if int(event_counts.sum().item()) != int(t_all.shape[0]):
            raise AssertionError("Event count conservation violated during collation.")
        zero = torch.zeros(1, dtype=torch.long)
        offsets = torch.cat([zero, torch.cumsum(event_counts, dim=0)], dim=0)
        if int(offsets[-1].item()) != int(t_all.shape[0]):
            raise AssertionError("CSR sample boundary mismatch during collation.")

    events = torch.stack(
        [t_all.to(torch.float64), x_all.to(torch.float64), p_all.to(torch.float64)],
        dim=-1,
    )
    return RawEventBatch(
        events=events,
        t_us=t_all,
        x=x_all,
        p=p_all,
        event_counts=event_counts,
        durations_us=durations_us,
        targets=targets,
    )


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
