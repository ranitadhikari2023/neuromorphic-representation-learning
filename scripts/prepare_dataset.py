"""Prepare a dataset, verify splits/batches, and emit a JSON metadata manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.data.manifest import write_dataset_manifest
from neuromorphic_learning.utils.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Phase 1 dataset and generate manifest.")
    parser.add_argument("--config", required=True, help="Path to dataset YAML config.")
    parser.add_argument("--download", action="store_true", help="Allow dataset download if supported.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subset limit for pilot checks.")
    parser.add_argument("--manifest-out", default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    overrides = {}
    if args.download:
        overrides.setdefault("dataset", {})["download"] = True
    if args.max_samples is not None:
        overrides.setdefault("dataset", {})["max_train_samples"] = args.max_samples
        overrides.setdefault("dataset", {})["max_val_samples"] = max(1, args.max_samples // 5)
        overrides.setdefault("dataset", {})["max_test_samples"] = max(1, args.max_samples // 5)

    cfg = load_config(args.config, overrides=overrides)
    dm = build_datamodule(cfg)
    batch_x, batch_y, batch_len = next(iter(dm.train_dataloader()))

    data_root = Path(cfg.get("paths", {}).get("data_root", "D:/neuromorphic-representation-learning/data"))
    manifest_path = (
        Path(args.manifest_out)
        if args.manifest_out
        else data_root / "manifests" / f"{dm.metadata.name}_manifest.json"
    )
    write_dataset_manifest(
        dm.metadata,
        manifest_path,
        extra={
            "verified_train_batch_shape": list(batch_x.shape),
            "verified_targets_shape": list(batch_y.shape),
            "verified_lengths_range": [int(batch_len.min()), int(batch_len.max())],
        },
    )
    print(f"Prepared dataset: {dm.metadata.name}")
    print(f"Splits: train={dm.metadata.train_size}, val={dm.metadata.val_size}, test={dm.metadata.test_size}")
    print(f"Sample batch shape: {tuple(batch_x.shape)}, manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
