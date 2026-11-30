"""Unit tests for Phase 1 configuration, reproducibility, and dataset infrastructure."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from neuromorphic_learning.data.base import (
    DatasetMetadata,
    apply_temporal_window,
    pad_sequence_collate,
    stratified_train_val_indices,
)
from neuromorphic_learning.data.datasets.language import CharLevelLanguageDataset
from neuromorphic_learning.data.datasets.registry import build_datamodule, list_supported_datasets
from neuromorphic_learning.data.manifest import write_dataset_manifest
from neuromorphic_learning.utils.config import load_config
from neuromorphic_learning.utils.reproducibility import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPhase1DataAndConfig(unittest.TestCase):
    """Verify configs, dataset splitting, collation, and real dataset pipelines."""

    def test_config_inheritance_and_env_resolution(self) -> None:
        cfg = load_config(REPO_ROOT / "configs/phase-1/dataset/sequential_mnist.yaml")
        self.assertEqual(cfg["project"]["phase"], "phase-1")
        self.assertEqual(cfg["dataset"]["name"], "sequential_mnist")
        self.assertEqual(cfg["reproducibility"]["seed"], 42)
        self.assertIn("D:/neuromorphic-representation-learning", cfg["paths"]["data_root"])

    def test_seed_reproducibility(self) -> None:
        set_seed(42)
        a = torch.randn(4, 4)
        set_seed(42)
        b = torch.randn(4, 4)
        self.assertTrue(torch.equal(a, b))

    def test_stratified_split_disjoint_and_deterministic(self) -> None:
        labels = [0] * 20 + [1] * 20 + [2] * 20
        tr1, va1 = stratified_train_val_indices(labels, val_fraction=0.2, seed=42)
        tr2, va2 = stratified_train_val_indices(labels, val_fraction=0.2, seed=42)
        self.assertEqual(tr1, tr2)
        self.assertEqual(va1, va2)
        self.assertEqual(len(set(tr1) & set(va1)), 0)
        self.assertEqual(len(tr1) + len(va1), 60)

    def test_variable_length_padding_and_windowing(self) -> None:
        s1 = torch.ones(5, 4)
        s2 = torch.ones(8, 4) * 2.0
        seqs, targets, lengths = pad_sequence_collate([(s1, 0), (s2, 1)])
        self.assertEqual(tuple(seqs.shape), (2, 8, 4))
        self.assertEqual(targets.tolist(), [0, 1])
        self.assertEqual(lengths.tolist(), [5, 8])
        self.assertTrue(torch.all(seqs[0, 5:] == 0.0))

        win = apply_temporal_window(torch.arange(12, dtype=torch.float32).unsqueeze(-1), window_size=3)
        self.assertEqual(tuple(win.shape), (4, 1))

    def test_language_extension_and_manifest_writing(self) -> None:
        ds = CharLevelLanguageDataset("abcdefghij" * 20, seq_len=16)
        x, y = ds[0]
        self.assertEqual(x.shape[0], 16)
        self.assertIsInstance(y, int)

        with tempfile.TemporaryDirectory() as tmp:
            meta = ds.get_metadata()
            self.assertIsInstance(meta, DatasetMetadata)
            out = write_dataset_manifest(meta, Path(tmp) / "manifest.json")
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["dataset"]["name"], "char_lm_extension")

    def test_supported_dataset_registry_and_real_loaders(self) -> None:
        supported = list_supported_datasets()
        for name in ("sequential_mnist", "shd", "nmnist", "dvs_gesture", "lra_scifar", "lra_listops"):
            self.assertIn(name, supported)

        # Verify real Sequential MNIST if downloaded on D:
        mnist_raw = REPO_ROOT / "data/raw/mnist/MNIST/raw"
        if mnist_raw.exists():
            cfg = load_config(
                REPO_ROOT / "configs/phase-1/dataset/sequential_mnist.yaml",
                overrides={"dataset": {"max_train_samples": 32, "max_val_samples": 16, "max_test_samples": 16}},
            )
            dm = build_datamodule(cfg)
            bx, by, bl = next(iter(dm.train_dataloader()))
            self.assertEqual(tuple(bx.shape), (32, 784, 1))
            self.assertEqual(tuple(by.shape), (32,))
            self.assertEqual(bl[0].item(), 784)

        # Verify real SHD if downloaded on D:
        shd_h5 = REPO_ROOT / "data/raw/SHD/shd_train.h5"
        if shd_h5.exists():
            cfg = load_config(
                REPO_ROOT / "configs/phase-1/dataset/shd.yaml",
                overrides={
                    "dataset": {
                        "max_train_samples": 16,
                        "max_val_samples": 8,
                        "max_test_samples": 8,
                        "use_disk_cache": False,
                    }
                },
            )
            dm = build_datamodule(cfg)
            bx, by, bl = next(iter(dm.train_dataloader()))
            self.assertEqual(bx.shape[0], 16)
            self.assertEqual(bx.shape[2], 700)


if __name__ == "__main__":
    unittest.main()
