"""Unified dataset, preprocessing, and manifest infrastructure."""

from neuromorphic_learning.data.base import (
    BaseSequenceDataset,
    DatasetMetadata,
    SequenceDataModule,
    apply_temporal_window,
    pad_sequence_collate,
    stratified_train_val_indices,
)
from neuromorphic_learning.data.datasets.registry import build_datamodule, list_supported_datasets
from neuromorphic_learning.data.manifest import (
    collect_directory_checksums,
    compute_file_hashes,
    write_dataset_manifest,
)

__all__ = [
    "BaseSequenceDataset",
    "DatasetMetadata",
    "SequenceDataModule",
    "apply_temporal_window",
    "build_datamodule",
    "collect_directory_checksums",
    "compute_file_hashes",
    "list_supported_datasets",
    "pad_sequence_collate",
    "stratified_train_val_indices",
    "write_dataset_manifest",
]
