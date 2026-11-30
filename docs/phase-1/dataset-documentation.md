# Phase 1 Dataset Documentation

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 1 — Baselines and Metrics  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Unified Dataset Architecture

All datasets share a common interface in [base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/base.py) and [registry.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/registry.py):
- `BaseSequenceDataset`: returns `(sequence_tensor, label)` with leading temporal axis `(T, ...)`.
- `SequenceDataModule`: enforces deterministic stratified train/validation splits (`stratified_train_val_indices`), reproducible `DataLoader` shuffling via `torch.Generator` + `seed_worker`, optional temporal windowing (`apply_temporal_window`), and variable-length sequence collation (`pad_sequence_collate`) returning `(sequences, targets, lengths)`.
- `manifest.py`: generates JSON provenance manifests under `data/manifests/` containing source URLs, licenses, split counts, class distributions, representation documentation, and SHA-256 / MD5 checksums.

---

## 2. Dataset Specifications & Availability Status

| Dataset | Modality | Source & License | Splits (Train / Val / Test) | Representation & Preprocessing | Local Status (`D:\`) |
|---|---|---|---|---|---|
| **Sequential MNIST (sMNIST / psMNIST)** | Long-range sequence vision | `torchvision.datasets.MNIST` (CC BY-SA 3.0) | 54,001 / 5,999 / 10,000 | 28×28 normalized grayscale pixel intensities unrolled into `T=784 × 1` (optional fixed permutation / windowing) | **Downloaded & Verified** ([sequential_mnist_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/sequential_mnist_manifest.json)) |
| **Spiking Heidelberg Digits (SHD)** | Spiking audio | Zenke Lab / `tonic.datasets.SHD` (CC BY 4.0) | 7,340 / 816 / 2,264 | 700 cochlear channels; microsecond timestamps binned via documented `tonic.transforms.ToFrame(n_time_bins=100, normalize="binary")` -> `(100, 700)` | **Downloaded & Verified** ([shd_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/shd_manifest.json)) |
| **N-MNIST** | Event vision | Orchard et al. (2015) / `tonic.datasets.NMNIST` (CC BY-SA 4.0) | 54,000 / 6,000 / 10,000 (loader ready) | `34×34×2` ATIS sensor; ON/OFF polarity preserved; documented `ToFrame(n_time_bins=30, first_saccade_only=True)` | Loader & manifest pipeline implemented; large archive (~6–9 GB uncompressed) deferred per staged priority |
| **DVS128 Gesture** | Event vision | IBM / `tonic.datasets.DVSGesture` (CC BY 4.0) | ~1,076 / ~120 / 264 (loader ready) | `128×128×2` sensor; Tonic converts ms->µs (`*1000`); documented `Downsample(0.25)` + `ToFrame(n_time_bins=60)` | Loader implemented; large archive (~3 GB) deferred per resource policy |
| **LRA sCIFAR** | Long-range sequence vision | `torchvision.datasets.CIFAR10` (MIT/Academic) | 45,000 / 5,000 / 10,000 (loader ready) | 32×32 grayscale/RGB unrolled to `T=1024` | Loader implemented |
| **LRA ListOps** | Long-range symbolic sequence | LRA Release `basic_*.tsv` (Apache 2.0) | Official train/val/test TSVs (loader ready) | Prefix operator vocabulary (`20` tokens, one-hot or ID, `max_seq_len=2000`) | Loader implemented; requires external `lra_release.gz` extraction |
| **Spiking Speech Commands (SSC)** | Spiking audio | Zenke Lab / `tonic.datasets.SSC` (CC BY 4.0) | Official train/valid/test (loader ready) | 700 cochlear channels, 35 classes, `ToFrame` | Loader implemented; deferred due to large archive size |
| **Char-Level Language Extension** | Language modelling prep | User corpus (`CharLevelLanguageDataset`) | Configurable context window | Character one-hot next-token extension (`language.py`) | Documented Phase 2+ extension point only |

---

## 3. Event Representation Transparency

Every dense conversion of asynchronous event streams in Phase 1 is explicitly routed through [events.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/preprocessing/events.py):
- **Sensor geometry:** `(700, 1, 1)` for SHD/SSC; `(34, 34, 2)` for N-MNIST; `(128, 128, 2)` raw (or `(32, 32, 2)` after `spatial_factor=0.25`) for DVS Gesture.
- **Timestamp handling:** Native microsecond timestamps (`us`) are explicitly quantized into fixed bins (`n_time_bins` or `time_window`) solely to establish Phase 1 fixed-window baselines.
- **Polarity handling:** Preserved as distinct channels unless `merge_polarities=True` is explicitly set in `EventFrameConfig`.
- **No silent dense conversion:** All metadata manifests record the exact `EventFrameConfig.describe()` string and MD5/SHA-256 checksums.
