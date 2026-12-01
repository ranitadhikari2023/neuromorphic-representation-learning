"""Dataset implementations and registry."""

from neuromorphic_learning.data.datasets.dvs_gesture import (
    DVSGestureDataset,
    build_dvs_gesture_datamodule,
)
from neuromorphic_learning.data.datasets.language import (
    CharLevelLanguageDataset,
    LanguageDatasetConfig,
)
from neuromorphic_learning.data.datasets.lra import (
    ListOpsDataset,
    SequentialCIFARDataset,
    SSCDataset,
    build_listops_datamodule,
    build_scifar_datamodule,
    build_ssc_datamodule,
)
from neuromorphic_learning.data.datasets.nmnist import NMNISTDataset, build_nmnist_datamodule
from neuromorphic_learning.data.datasets.registry import build_datamodule, list_supported_datasets
from neuromorphic_learning.data.datasets.sequential_mnist import (
    SequentialMNISTDataset,
    build_sequential_mnist_datamodule,
)
from neuromorphic_learning.data.datasets.shd import SHDDataset, build_shd_datamodule

__all__ = [
    "CharLevelLanguageDataset",
    "DVSGestureDataset",
    "LanguageDatasetConfig",
    "ListOpsDataset",
    "NMNISTDataset",
    "SHDDataset",
    "SSCDataset",
    "SequentialCIFARDataset",
    "SequentialMNISTDataset",
    "build_datamodule",
    "build_dvs_gesture_datamodule",
    "build_listops_datamodule",
    "build_nmnist_datamodule",
    "build_scifar_datamodule",
    "build_sequential_mnist_datamodule",
    "build_shd_datamodule",
    "build_ssc_datamodule",
    "list_supported_datasets",
]
