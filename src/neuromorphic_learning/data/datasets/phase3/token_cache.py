"""Frozen-tokenizer cache and batching utilities for exact, fast WP2-WP4 training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from neuromorphic_learning.data.base import DatasetMetadata, RawEventBatch, SequenceDataModule
from neuromorphic_learning.evaluation.tokens import TokenizationOutput
from neuromorphic_learning.tokenization.base import BaseEventTokenizer
from neuromorphic_learning.utils.reproducibility import make_torch_generator, seed_worker


@dataclass
class FrozenTokenBatch:
    """Padded batch of pre-extracted TokenizationOutput tensors alongside targets."""

    tokens: torch.Tensor  # (B, K_max, D_tok)
    token_lengths: torch.Tensor  # (B,)
    token_timestamps_us: torch.Tensor  # (B, K_max)
    raw_event_counts: torch.Tensor  # (B,)
    sample_durations_us: torch.Tensor  # (B,)
    targets: torch.Tensor  # (B,)
    is_graded: bool = False
    tokenizer_ac_ops_per_sample: float = 0.0
    tokenizer_mac_ops_per_sample: float = 0.0

    @property
    def batch_size(self) -> int:
        return int(self.targets.shape[0])

    def to(self, device: torch.device | str, non_blocking: bool = False) -> FrozenTokenBatch:
        return FrozenTokenBatch(
            tokens=self.tokens.to(device, non_blocking=non_blocking),
            token_lengths=self.token_lengths.to(device, non_blocking=non_blocking),
            token_timestamps_us=self.token_timestamps_us.to(device, non_blocking=non_blocking),
            raw_event_counts=self.raw_event_counts.to(device, non_blocking=non_blocking),
            sample_durations_us=self.sample_durations_us.to(device, non_blocking=non_blocking),
            targets=self.targets.to(device, non_blocking=non_blocking),
            is_graded=self.is_graded,
            tokenizer_ac_ops_per_sample=self.tokenizer_ac_ops_per_sample,
            tokenizer_mac_ops_per_sample=self.tokenizer_mac_ops_per_sample,
        )


class FrozenTokenDataset(Dataset[tuple[dict[str, Any], int]]):
    """In-memory dataset storing variable-length frozen token tensors per sample."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.tokens_list: list[torch.Tensor] = payload["tokens_list"]
        self.timestamps_list: list[torch.Tensor] = payload["timestamps_list"]
        self.raw_event_counts: torch.Tensor = payload["raw_event_counts"]
        self.sample_durations_us: torch.Tensor = payload["sample_durations_us"]
        self.targets: torch.Tensor = payload["targets"]
        self.is_graded: bool = bool(payload.get("is_graded", False))
        self.token_dim: int = int(payload["token_dim"])
        self.ac_ops: float = float(payload.get("tokenizer_ac_ops_per_sample", 0.0))
        self.mac_ops: float = float(payload.get("tokenizer_mac_ops_per_sample", 0.0))

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, index: int) -> tuple[dict[str, Any], int]:
        return (
            {
                "tokens": self.tokens_list[index],
                "timestamps_us": self.timestamps_list[index],
                "raw_event_count": int(self.raw_event_counts[index].item()),
                "duration_us": float(self.sample_durations_us[index].item()),
                "is_graded": self.is_graded,
                "ac_ops": self.ac_ops,
                "mac_ops": self.mac_ops,
            },
            int(self.targets[index].item()),
        )


def frozen_token_collate(batch: list[tuple[dict[str, Any], int]]) -> FrozenTokenBatch:
    """Collate variable-length frozen token samples into a padded ``FrozenTokenBatch``."""
    bs = len(batch)
    lengths = [max(0, int(item[0]["tokens"].shape[0])) for item in batch]
    k_max = max(1, max(lengths))
    d_tok = int(batch[0][0]["tokens"].shape[1])

    tokens = torch.zeros((bs, k_max, d_tok), dtype=torch.float32)
    timestamps = torch.zeros((bs, k_max), dtype=torch.float64)
    raw_counts = torch.zeros((bs,), dtype=torch.long)
    durations = torch.zeros((bs,), dtype=torch.float64)
    targets = torch.zeros((bs,), dtype=torch.long)

    for i, (sample, lbl) in enumerate(batch):
        k = int(sample["tokens"].shape[0])
        if k > 0:
            tokens[i, :k] = sample["tokens"].to(torch.float32)
            timestamps[i, :k] = sample["timestamps_us"].to(torch.float64)
        raw_counts[i] = int(sample["raw_event_count"])
        durations[i] = float(sample["duration_us"])
        targets[i] = int(lbl)

    return FrozenTokenBatch(
        tokens=tokens,
        token_lengths=torch.tensor(lengths, dtype=torch.long),
        token_timestamps_us=timestamps,
        raw_event_counts=raw_counts,
        sample_durations_us=durations,
        targets=targets,
        is_graded=bool(batch[0][0]["is_graded"]),
        tokenizer_ac_ops_per_sample=float(batch[0][0]["ac_ops"]),
        tokenizer_mac_ops_per_sample=float(batch[0][0]["mac_ops"]),
    )


@torch.no_grad()
def extract_split_tokens(
    tokenizer: BaseEventTokenizer,
    dataloader: DataLoader[Any],
    device: torch.device | str = "cuda",
    max_tokens: int | None = None,
) -> FrozenTokenDataset:
    """Run a frozen tokenizer once over a RawEventBatch DataLoader without grad."""
    dev = torch.device(device)
    tokenizer.eval()
    tokenizer.to(dev)

    tokens_list: list[torch.Tensor] = []
    ts_list: list[torch.Tensor] = []
    raw_counts_list: list[torch.Tensor] = []
    durs_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    ac_ops_weighted = 0.0
    mac_ops_weighted = 0.0
    total_n = 0

    for batch in dataloader:
        if not isinstance(batch, RawEventBatch):
            raise TypeError("extract_split_tokens expects RawEventBatch.")
        b_dev = batch.to(dev)
        out: TokenizationOutput = tokenizer(b_dev, max_tokens=max_tokens)
        bs = b_dev.batch_size
        total_n += bs
        ac_ops_weighted += float(out.tokenizer_ac_ops_per_sample) * bs
        mac_ops_weighted += float(out.tokenizer_mac_ops_per_sample) * bs

        toks_cpu = out.tokens.detach().cpu()
        lens_cpu = out.token_lengths.detach().cpu()
        ts_cpu = (
            out.token_timestamps_us.detach().cpu()
            if out.token_timestamps_us is not None
            else torch.zeros((bs, toks_cpu.shape[1]), dtype=torch.float64)
        )
        for i in range(bs):
            k = int(lens_cpu[i].item())
            tokens_list.append(toks_cpu[i, :k].clone())
            ts_list.append(ts_cpu[i, :k].clone())

        raw_counts_list.append(b_dev.event_counts.detach().cpu())
        durs_list.append(b_dev.durations_us.detach().cpu())
        targets_list.append(b_dev.targets.detach().cpu())

    payload = {
        "tokens_list": tokens_list,
        "timestamps_list": ts_list,
        "raw_event_counts": torch.cat(raw_counts_list, dim=0),
        "sample_durations_us": torch.cat(durs_list, dim=0),
        "targets": torch.cat(targets_list, dim=0),
        "is_graded": bool(tokenizer.is_graded),
        "token_dim": int(tokenizer.token_dim),
        "tokenizer_ac_ops_per_sample": float(ac_ops_weighted / max(1, total_n)),
        "tokenizer_mac_ops_per_sample": float(mac_ops_weighted / max(1, total_n)),
    }
    return FrozenTokenDataset(payload)


def build_frozen_token_datamodule(
    raw_dm: SequenceDataModule,
    tokenizer: BaseEventTokenizer,
    cache_dir: str | Path | None = None,
    cache_tag: str = "default",
    device: str = "cuda",
    max_tokens: int | None = None,
    seed: int = 42,
) -> SequenceDataModule:
    """Build or load cached FrozenTokenDataset splits preserving exact SequenceDataModule API."""
    c_path = Path(cache_dir) / f"{cache_tag}.pt" if cache_dir is not None else None
    if c_path is not None and c_path.is_file():
        saved = torch.load(c_path, map_location="cpu", weights_only=False)
        train_ds = FrozenTokenDataset(saved["train"])
        val_ds = FrozenTokenDataset(saved["val"])
        test_ds = FrozenTokenDataset(saved["test"])
    else:
        # Use non-shuffled loaders to preserve exact index ordering
        def _seq_loader(ds: Dataset[Any]) -> DataLoader[Any]:
            return DataLoader(
                ds,
                batch_size=raw_dm.eval_batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=raw_dm.collate_fn,
            )

        train_ds = extract_split_tokens(tokenizer, _seq_loader(raw_dm.train_dataset), device=device, max_tokens=max_tokens)
        val_ds = extract_split_tokens(tokenizer, _seq_loader(raw_dm.val_dataset), device=device, max_tokens=max_tokens)
        test_ds = extract_split_tokens(tokenizer, _seq_loader(raw_dm.test_dataset), device=device, max_tokens=max_tokens)

        if c_path is not None:
            c_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "train": {
                        "tokens_list": train_ds.tokens_list,
                        "timestamps_list": train_ds.timestamps_list,
                        "raw_event_counts": train_ds.raw_event_counts,
                        "sample_durations_us": train_ds.sample_durations_us,
                        "targets": train_ds.targets,
                        "is_graded": train_ds.is_graded,
                        "token_dim": train_ds.token_dim,
                        "tokenizer_ac_ops_per_sample": train_ds.ac_ops,
                        "tokenizer_mac_ops_per_sample": train_ds.mac_ops,
                    },
                    "val": {
                        "tokens_list": val_ds.tokens_list,
                        "timestamps_list": val_ds.timestamps_list,
                        "raw_event_counts": val_ds.raw_event_counts,
                        "sample_durations_us": val_ds.sample_durations_us,
                        "targets": val_ds.targets,
                        "is_graded": val_ds.is_graded,
                        "token_dim": val_ds.token_dim,
                        "tokenizer_ac_ops_per_sample": val_ds.ac_ops,
                        "tokenizer_mac_ops_per_sample": val_ds.mac_ops,
                    },
                    "test": {
                        "tokens_list": test_ds.tokens_list,
                        "timestamps_list": test_ds.timestamps_list,
                        "raw_event_counts": test_ds.raw_event_counts,
                        "sample_durations_us": test_ds.sample_durations_us,
                        "targets": test_ds.targets,
                        "is_graded": test_ds.is_graded,
                        "token_dim": test_ds.token_dim,
                        "tokenizer_ac_ops_per_sample": test_ds.ac_ops,
                        "tokenizer_mac_ops_per_sample": test_ds.mac_ops,
                    },
                },
                c_path,
            )

    meta: DatasetMetadata = raw_dm.metadata
    return SequenceDataModule(
        train_dataset=train_ds,  # type: ignore[arg-type]
        val_dataset=val_ds,  # type: ignore[arg-type]
        test_dataset=test_ds,  # type: ignore[arg-type]
        metadata=meta,
        batch_size=raw_dm.batch_size,
        eval_batch_size=raw_dm.eval_batch_size,
        num_workers=0,
        pin_memory=raw_dm.pin_memory,
        seed=seed,
        collate_fn=frozen_token_collate,
    )


def make_subset_loader(
    dataset: Dataset[Any],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[Any]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=frozen_token_collate,
        worker_init_fn=seed_worker,
        generator=make_torch_generator(seed) if shuffle else None,
    )
