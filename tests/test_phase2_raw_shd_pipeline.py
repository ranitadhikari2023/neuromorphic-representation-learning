"""Tests for WP1: native SHD raw-event pipeline, CSR cache, and multiprocessing."""

from __future__ import annotations

import json
import pickle
import unittest
from pathlib import Path

import numpy as np
import torch

from neuromorphic_learning.data.base import RawEventBatch, sparse_event_collate
from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.data.datasets.shd import SHDDataset
from neuromorphic_learning.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPhase2RawSHDPipeline(unittest.TestCase):
    """Validate WP1 raw-event representation, collation, CSR cache, and DataLoader workers."""

    def test_sparse_event_collate_validation_and_dtypes(self) -> None:
        s1 = {
            "t_us": np.array([10, 20, 20, 50], dtype=np.int64),
            "x": np.array([0, 10, 699, 42], dtype=np.int64),
            "p": np.array([1, 1, 1, 1], dtype=np.int8),
            "duration_us": 100.0,
        }
        s2 = {
            "t_us": np.array([5, 15], dtype=np.int64),
            "x": np.array([3, 7], dtype=np.int64),
            "p": np.array([1, 1], dtype=np.int8),
            "duration_us": 50.0,
        }
        batch = sparse_event_collate([(s1, 4), (s2, 9)])
        self.assertIsInstance(batch, RawEventBatch)
        self.assertEqual(batch.batch_size, 2)
        self.assertEqual(tuple(batch.events.shape), (6, 3))
        self.assertEqual(batch.t_us.dtype, torch.int64)
        self.assertEqual(batch.x.dtype, torch.int64)
        self.assertEqual(batch.p.dtype, torch.int8)
        self.assertEqual(batch.event_counts.tolist(), [4, 2])
        self.assertEqual(batch.durations_us.tolist(), [100.0, 50.0])
        self.assertEqual(batch.targets.tolist(), [4, 9])
        self.assertEqual(batch.offsets().tolist(), [0, 4, 6])

        # Zero-event sample should collate cleanly with positive default duration
        s_empty = {"t_us": np.array([], dtype=np.int64), "x": np.array([], dtype=np.int64), "p": np.array([], dtype=np.int8)}
        b_empty = sparse_event_collate([(s_empty, 0), (s2, 1)])
        self.assertEqual(b_empty.event_counts.tolist(), [0, 2])
        self.assertGreater(float(b_empty.durations_us[0].item()), 0.0)

        # Validation failures
        with self.assertRaises(ValueError):
            sparse_event_collate([({"t_us": [20, 10], "x": [1, 2], "p": [1, 1]}, 0)])
        with self.assertRaises(ValueError):
            sparse_event_collate([({"t_us": [10, 20], "x": [1, 700], "p": [1, 1]}, 0)])
        with self.assertRaises(ValueError):
            sparse_event_collate([({"t_us": [10], "x": [1], "p": [1], "duration_us": 0.0}, 0)])

    def test_shd_raw_events_parity_splits_and_workers(self) -> None:
        shd_h5 = REPO_ROOT / "data/raw/SHD/shd_train.h5"
        if not shd_h5.exists():
            self.skipTest("SHD raw HDF5 dataset not present on disk.")

        # Default mode must still produce ToFrame(100)
        ds_default = SHDDataset(root=REPO_ROOT / "data/raw", train=True, cache_dir=None)
        frame_seq, frame_lbl = ds_default[0]
        self.assertEqual(tuple(frame_seq.shape), (100, 700))
        self.assertIsInstance(frame_lbl, int)

        # Raw-event HDF5 dataset pickling safety (__getstate__ drops _h5_handle)
        ds_raw_h5 = SHDDataset(
            root=REPO_ROOT / "data/raw",
            train=True,
            representation_mode="raw_events",
            cache_dir=None,
        )
        _ = ds_raw_h5[0]
        self.assertIsNotNone(ds_raw_h5._h5_handle)
        unpickled = pickle.loads(pickle.dumps(ds_raw_h5))
        self.assertIsNone(unpickled._h5_handle)
        s_unpickled, l_unpickled = unpickled[0]
        self.assertGreater(int(s_unpickled["t_us"].shape[0]), 0)
        self.assertIsInstance(l_unpickled, int)

        # Config and full split verification (7340 / 816 / 2264)
        cfg = load_config(REPO_ROOT / "configs/phase-2/dataset/shd_raw.yaml")
        dm = build_datamodule(cfg)
        self.assertEqual(dm.metadata.train_size, 7340)
        self.assertEqual(dm.metadata.val_size, 816)
        self.assertEqual(dm.metadata.test_size, 2264)

        # CSR cache parity vs read_raw_events()
        cache_dir = REPO_ROOT / "data/processed/shd_raw_events_csr"
        if (cache_dir / "shd_train_raw.pt").is_file():
            ds_csr = SHDDataset(
                root=REPO_ROOT / "data/raw",
                train=True,
                representation_mode="raw_events",
                cache_dir=cache_dir,
            )
            for idx in (0, 17, 123, 2048, 8155):
                ev_h5, lbl_h5 = ds_raw_h5.read_raw_events(idx)
                s_csr, lbl_csr = ds_csr[idx]
                self.assertEqual(lbl_h5, lbl_csr)
                self.assertTrue(torch.equal(s_csr["t_us"], torch.as_tensor(ev_h5["t"], dtype=torch.int64)))
                self.assertTrue(torch.equal(s_csr["x"], torch.as_tensor(ev_h5["x"], dtype=torch.int64)))
                self.assertTrue(torch.equal(s_csr["p"], torch.as_tensor(ev_h5["p"], dtype=torch.int8)))

        # DataLoader with num_workers=0 and num_workers=2 on a bounded subset
        cfg_w0 = load_config(
            REPO_ROOT / "configs/phase-2/dataset/shd_raw.yaml",
            overrides={"dataset": {"max_train_samples": 16, "max_val_samples": 8, "max_test_samples": 8, "batch_size": 4, "num_workers": 0}},
        )
        cfg_w2 = load_config(
            REPO_ROOT / "configs/phase-2/dataset/shd_raw.yaml",
            overrides={"dataset": {"max_train_samples": 16, "max_val_samples": 8, "max_test_samples": 8, "batch_size": 4, "num_workers": 2}},
        )
        b0 = next(iter(build_datamodule(cfg_w0).train_dataloader()))
        b2 = next(iter(build_datamodule(cfg_w2).train_dataloader()))
        self.assertIsInstance(b0, RawEventBatch)
        self.assertIsInstance(b2, RawEventBatch)
        self.assertTrue(torch.equal(b0.t_us, b2.t_us))
        self.assertTrue(torch.equal(b0.x, b2.x))
        self.assertTrue(torch.equal(b0.targets, b2.targets))

        # Manifest check if already prepared
        manifest_path = REPO_ROOT / "data/manifests/shd_raw_manifest.json"
        if manifest_path.is_file():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(m["extra"]["verified_splits"]["train_size"], 7340)
            self.assertEqual(m["extra"]["verified_splits"]["val_size"], 816)
            self.assertEqual(m["extra"]["verified_splits"]["test_size"], 2264)


if __name__ == "__main__":
    unittest.main()
