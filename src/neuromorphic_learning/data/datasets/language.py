"""Later-stage language modelling extension point (not a Phase 1 dependency).

Provides a clean interface for small-scale character-level and WikiText-style
next-token prediction datasets for Phase 2+ sequence-modelling extensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from neuromorphic_learning.data.base import BaseSequenceDataset, DatasetMetadata


@dataclass(frozen=True)
class LanguageDatasetConfig:
    """Configuration schema for future character-level or subword LM extensions."""

    name: str = "char_lm_extension"
    corpus_path: str = ""
    seq_len: int = 128
    vocab_size: int | None = None


class CharLevelLanguageDataset(BaseSequenceDataset):
    """Minimal character-level next-token prediction dataset extension point.

    Returns ``(input_ids_float, next_token_id)`` or sequence blocks for future
    perplexity-based sequence evaluation (Phase 2+).
    """

    def __init__(self, text: str, seq_len: int = 128) -> None:
        if len(text) <= seq_len:
            raise ValueError(f"Corpus length ({len(text)}) must exceed seq_len ({seq_len}).")
        self.seq_len = seq_len
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.data = torch.tensor([self.stoi[ch] for ch in text], dtype=torch.long)

    @classmethod
    def from_file(cls, path: str | Path, seq_len: int = 128) -> CharLevelLanguageDataset:
        text = Path(path).read_text(encoding="utf-8")
        return cls(text=text, seq_len=seq_len)

    def __len__(self) -> int:
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        start = index * self.seq_len
        x_ids = self.data[start : start + self.seq_len]
        y_next = int(self.data[start + self.seq_len].item())
        one_hot = torch.nn.functional.one_hot(x_ids, num_classes=len(self.stoi)).to(torch.float32)
        return one_hot, y_next

    def get_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            name="char_lm_extension",
            modality="language_modelling_extension",
            source="User-provided text corpus (Phase 2+ extension)",
            license_name="Corpus-dependent",
            version="extension-v1",
            num_classes=len(self.stoi),
            input_shape=(self.seq_len, len(self.stoi)),
            sensor_resolution=None,
            representation="Character-level one-hot sequence",
            timestamp_handling="Discrete character position",
            polarity_handling="Not applicable",
            temporal_preprocessing=f"Fixed context window seq_len={self.seq_len}",
            sequence_length_summary=f"Fixed T={self.seq_len}",
            train_size=len(self),
            val_size=0,
            test_size=0,
        )
