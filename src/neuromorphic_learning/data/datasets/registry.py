"""Unified dataset registry and factory from YAML configuration dictionaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neuromorphic_learning.data.base import SequenceDataModule
from neuromorphic_learning.data.datasets.dvs_gesture import build_dvs_gesture_datamodule
from neuromorphic_learning.data.datasets.lra import (
    build_listops_datamodule,
    build_scifar_datamodule,
    build_ssc_datamodule,
)
from neuromorphic_learning.data.datasets.nmnist import build_nmnist_datamodule
from neuromorphic_learning.data.datasets.sequential_mnist import build_sequential_mnist_datamodule
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule


def list_supported_datasets() -> tuple[str, ...]:
    """Return canonical dataset names registered in Phase 1."""
    return (
        "sequential_mnist",
        "psmnist",
        "shd",
        "nmnist",
        "dvs_gesture",
        "lra_scifar",
        "lra_listops",
        "ssc",
    )


def build_datamodule(cfg: dict[str, Any]) -> SequenceDataModule:
    """Instantiate a ``SequenceDataModule`` from a resolved experiment config."""
    paths_cfg = cfg.get("paths", {})
    data_root = Path(paths_cfg.get("data_root", "D:/neuromorphic-representation-learning/data"))
    repro_cfg = cfg.get("reproducibility", {})
    seed = int(repro_cfg.get("seed", 42))

    ds_cfg = cfg.get("dataset", {})
    name = str(ds_cfg.get("name", "")).lower()

    common_kwargs: dict[str, Any] = {
        "data_root": data_root,
        "batch_size": int(ds_cfg.get("batch_size", 32)),
        "eval_batch_size": ds_cfg.get("eval_batch_size"),
        "seed": seed,
        "max_train_samples": ds_cfg.get("max_train_samples"),
        "max_val_samples": ds_cfg.get("max_val_samples"),
        "max_test_samples": ds_cfg.get("max_test_samples"),
        "num_workers": int(ds_cfg.get("num_workers", 0)),
        "pin_memory": bool(ds_cfg.get("pin_memory", False)),
    }

    if name in ("sequential_mnist", "smnist", "psmnist"):
        return build_sequential_mnist_datamodule(
            **common_kwargs,
            val_fraction=float(ds_cfg.get("val_fraction", 0.1)),
            download=bool(ds_cfg.get("download", False)),
            permuted=(name == "psmnist") or bool(ds_cfg.get("permuted", False)),
            window_size=ds_cfg.get("window_size"),
            window_stride=ds_cfg.get("window_stride"),
        )
    if name == "shd":
        return build_shd_datamodule(
            **common_kwargs,
            val_fraction=float(ds_cfg.get("val_fraction", 0.1)),
            n_time_bins=ds_cfg.get("n_time_bins", 100),
            time_window=ds_cfg.get("time_window"),
            normalize=str(ds_cfg.get("normalize", "binary")),
            max_time_us=ds_cfg.get("max_time_us"),
            use_disk_cache=bool(ds_cfg.get("use_disk_cache", True)),
            representation_mode=str(ds_cfg.get("representation_mode", "fixed_frame_toframe")),
        )
    if name == "nmnist":
        rep_mode = str(ds_cfg.get("representation_mode", "fixed_frame_toframe"))
        if rep_mode == "raw_events":
            from neuromorphic_learning.data.datasets.phase3.nmnist_raw_events import (
                build_nmnist_raw_datamodule,
            )

            return build_nmnist_raw_datamodule(
                **common_kwargs,
                val_fraction=float(ds_cfg.get("val_fraction", 0.1)),
                first_saccade_only=bool(ds_cfg.get("first_saccade_only", True)),
                stabilize=bool(ds_cfg.get("stabilize", False)),
                representation_mode=rep_mode,
                n_time_bins=ds_cfg.get("n_time_bins", 30),
                time_window=ds_cfg.get("time_window"),
                normalize=str(ds_cfg.get("normalize", "binary")),
                use_disk_cache=bool(ds_cfg.get("use_disk_cache", True)),
            )
        return build_nmnist_datamodule(
            **common_kwargs,
            val_fraction=float(ds_cfg.get("val_fraction", 0.1)),
            n_time_bins=ds_cfg.get("n_time_bins", 30),
            time_window=ds_cfg.get("time_window"),
            first_saccade_only=bool(ds_cfg.get("first_saccade_only", True)),
            stabilize=bool(ds_cfg.get("stabilize", False)),
            normalize=str(ds_cfg.get("normalize", "binary")),
            flatten=bool(ds_cfg.get("flatten", True)),
        )
    if name == "dvs_gesture":
        rep_mode = str(ds_cfg.get("representation_mode", "fixed_frame_toframe"))
        if rep_mode == "raw_events":
            from neuromorphic_learning.data.datasets.phase3.dvs_gesture_raw_events import (
                build_dvs_gesture_raw_datamodule,
            )

            return build_dvs_gesture_raw_datamodule(
                **common_kwargs,
                val_fraction=float(ds_cfg.get("val_fraction", 0.1)),
                spatial_factor=float(ds_cfg.get("spatial_factor", 0.25)),
                representation_mode=rep_mode,
                n_time_bins=ds_cfg.get("n_time_bins", 60),
                time_window=ds_cfg.get("time_window"),
                normalize=str(ds_cfg.get("normalize", "binary")),
                use_disk_cache=bool(ds_cfg.get("use_disk_cache", True)),
            )
        return build_dvs_gesture_datamodule(
            **common_kwargs,
            val_fraction=float(ds_cfg.get("val_fraction", 0.1)),
            n_time_bins=ds_cfg.get("n_time_bins", 60),
            time_window=ds_cfg.get("time_window"),
            spatial_factor=float(ds_cfg.get("spatial_factor", 0.25)),
            normalize=str(ds_cfg.get("normalize", "binary")),
            flatten=bool(ds_cfg.get("flatten", True)),
        )
    if name in ("lra_scifar", "scifar"):
        return build_scifar_datamodule(
            **common_kwargs,
            val_fraction=float(ds_cfg.get("val_fraction", 0.1)),
            download=bool(ds_cfg.get("download", False)),
            grayscale=bool(ds_cfg.get("grayscale", True)),
        )
    if name in ("lra_listops", "listops"):
        return build_listops_datamodule(
            **common_kwargs,
            max_seq_len=int(ds_cfg.get("max_seq_len", 2000)),
            one_hot=bool(ds_cfg.get("one_hot", True)),
        )
    if name == "ssc":
        rep_mode = str(ds_cfg.get("representation_mode", "fixed_frame_toframe"))
        if rep_mode == "raw_events":
            from neuromorphic_learning.data.datasets.phase3.ssc_raw_events import (
                build_ssc_raw_datamodule,
            )

            return build_ssc_raw_datamodule(
                **common_kwargs,
                representation_mode=rep_mode,
                n_time_bins=ds_cfg.get("n_time_bins", 100),
                time_window=ds_cfg.get("time_window"),
                normalize=str(ds_cfg.get("normalize", "binary")),
                use_disk_cache=bool(ds_cfg.get("use_disk_cache", True)),
            )
        return build_ssc_datamodule(
            **common_kwargs,
            n_time_bins=ds_cfg.get("n_time_bins", 100),
            time_window=ds_cfg.get("time_window"),
            normalize=str(ds_cfg.get("normalize", "binary")),
        )
    raise ValueError(f"Unsupported dataset name '{name}'. Supported: {list_supported_datasets()}")
