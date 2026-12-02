"""Prepare and verify the native SHD raw-event CSR cache and manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.data.datasets.shd import SHDDataset
from neuromorphic_learning.data.manifest import compute_file_hashes, write_dataset_manifest
from neuromorphic_learning.utils.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare SHD raw-event CSR cache and manifest.")
    parser.add_argument(
        "--config",
        default="configs/phase-2/dataset/shd_raw.yaml",
        help="Path to raw SHD dataset YAML config.",
    )
    parser.add_argument(
        "--manifest-out",
        default=None,
        help="Optional output manifest JSON path.",
    )
    parser.add_argument(
        "--verify-parity-samples",
        type=int,
        default=32,
        help="Number of train and test samples to check bit-exact parity against HDF5.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dm = build_datamodule(cfg)
    data_root = Path(cfg.get("paths", {}).get("data_root", "D:/neuromorphic-representation-learning/data"))
    raw_root = data_root / "raw"
    cache_dir = data_root / "processed" / "shd_raw_events_csr"
    train_cache = cache_dir / "shd_train_raw.pt"
    test_cache = cache_dir / "shd_test_raw.pt"

    train_payload = torch.load(train_cache, map_location="cpu", weights_only=True)
    test_payload = torch.load(test_cache, map_location="cpu", weights_only=True)

    # Verify parity with HDF5 read_raw_events
    raw_train_h5 = SHDDataset(root=raw_root, train=True, representation_mode="raw_events", cache_dir=None)
    raw_test_h5 = SHDDataset(root=raw_root, train=False, representation_mode="raw_events", cache_dir=None)
    raw_train_csr = SHDDataset(root=raw_root, train=True, representation_mode="raw_events", cache_dir=cache_dir)
    raw_test_csr = SHDDataset(root=raw_root, train=False, representation_mode="raw_events", cache_dir=cache_dir)

    n_check = max(1, int(args.verify_parity_samples))
    for ds_h5, ds_csr in ((raw_train_h5, raw_train_csr), (raw_test_h5, raw_test_csr)):
        step = max(1, len(ds_h5) // n_check)
        for idx in range(0, len(ds_h5), step):
            ev_h5, lbl_h5 = ds_h5.read_raw_events(idx)
            sample_csr, lbl_csr = ds_csr[idx]
            assert lbl_h5 == lbl_csr
            assert torch.equal(sample_csr["t_us"], torch.as_tensor(ev_h5["t"], dtype=torch.int64))
            assert torch.equal(sample_csr["x"], torch.as_tensor(ev_h5["x"], dtype=torch.int64))
            assert torch.equal(sample_csr["p"], torch.as_tensor(ev_h5["p"], dtype=torch.int8))

    def _split_stats(payload: dict[str, torch.Tensor]) -> dict[str, Any]:
        t = payload["t_us"]
        x_i64 = payload["x"].to(torch.int64)
        offsets = payload["offsets"]
        durs = payload["durations_us"]
        return {
            "num_samples": int(payload["labels"].shape[0]),
            "total_events": int(t.shape[0]),
            "dtypes": {k: str(v.dtype) for k, v in payload.items()},
            "t_us_min": int(t.min().item()),
            "t_us_max": int(t.max().item()),
            "x_min": int(x_i64.min().item()),
            "x_max": int(x_i64.max().item()),
            "duration_us_min": float(durs.min().item()),
            "duration_us_max": float(durs.max().item()),
            "offsets_end": int(offsets[-1].item()),
        }

    cache_checksums = {
        "shd_train_raw.pt": compute_file_hashes(train_cache),
        "shd_test_raw.pt": compute_file_hashes(test_cache),
    }

    batch = next(iter(dm.train_dataloader()))
    manifest_path = (
        Path(args.manifest_out)
        if args.manifest_out
        else data_root / "manifests" / "shd_raw_manifest.json"
    )
    write_dataset_manifest(
        dm.metadata,
        manifest_path,
        extra={
            "representation_mode": "raw_events",
            "csr_cache_dir": str(cache_dir),
            "cache_checksums": cache_checksums,
            "train_split_csr_stats": _split_stats(train_payload),
            "test_split_csr_stats": _split_stats(test_payload),
            "verified_splits": {
                "train_size": dm.metadata.train_size,
                "val_size": dm.metadata.val_size,
                "test_size": dm.metadata.test_size,
            },
            "verified_sample_batch": {
                "batch_size": batch.batch_size,
                "packed_events_count": int(batch.t_us.shape[0]),
                "event_counts_sum": int(batch.event_counts.sum().item()),
                "durations_us_range": [
                    float(batch.durations_us.min().item()),
                    float(batch.durations_us.max().item()),
                ],
            },
        },
    )
    print(f"Prepared SHD raw CSR cache in {cache_dir}")
    print(f"Splits: train={dm.metadata.train_size}, val={dm.metadata.val_size}, test={dm.metadata.test_size}")
    print(f"Manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
