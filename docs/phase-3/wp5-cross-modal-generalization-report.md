# WP5 Report — Cross-Modal Event Sequence Pipelines (SSC & DVS128 Gesture) & Gate G4

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 3 — Stream 2  
**Date:** 2026-12-03 *(Historical Phase 3 close snapshot; updated annotation 2026-12-22)*  
**Primary Hypothesis:** H3 (**RQ-P3.2**)  
**Gate:** **G4 — Cross-Modal Generalization**

> **Superseded (Phase 4.1 Wave 4):** The historical Phase 3 statement below describing `SSC` and `DVS128 Gesture` archives as absent is **superseded**. Both archives (plus `N-MNIST`) are now verified locally (MD5 `OK`; manifests under `results/phase-4.1/wave-4/*/dataset_manifest.json`), and Phase 4.1 Wave 4 completed 3-seed `ARCH-01` training and fixed-point software emulation across `N-MNIST` (`98.13% ± 0.09%`), `DVS128 Gesture` (`76.01% ± 1.53%`, **capped at `max_tokens=128`**), and `SSC` (`77.95% ± 0.42%`). See [wave-4-final-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-final-report.md) and canonical status [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md). Hardware Levels 4–6 remain unverified.

---

## 1. Delivered WP5 Code Infrastructure & Synthetic Verification

All WP5 cross-modal dataset loaders, spatial-event tokenizers, configurations, and unit tests are implemented and passing in the repository:

| Component | Path | Capability & Contract | Verification |
|---|---|---|---|
| **SSC `raw_events` Loader & CSR Cache** | [ssc_raw_events.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/phase3/ssc_raw_events.py) | Official train/valid/test splits (~104,200 SHD-scale 700-ch speech sequences, long-range $L \ge 1000$ ready), deterministic CSR `.pt` cache + checksum manifest | Registry & contract tested |
| **DVS128 Gesture `raw_events` Loader** | [dvs_gesture_raw_events.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/phase3/dvs_gesture_raw_events.py) | Lossless spatial-polarity downsampling (`128×128×2 → 32×32×2`), flattened `2048`-channel `RawEventBatch` preserving polarity & chronological `(t, x, y, p)` order | Verified by [test_wp5_datasets.py](file:///d:/neuromorphic-representation-learning/tests/phase3/test_wp5_datasets.py) |
| **DVS Spatial-Patch Event Tokenizer (`dvs_spatial_patch`)** | [registry.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/registry.py) | `SpatialPatchEventTokenizer` (`4×4×2 = 32` spatial patches + causal $\Delta t$ token timestamps + `128`-d spatial-temporal embeddings) | `2 / 2` tests pass in `test_wp5_datasets.py` |
| **WP5 Data Configurations** | [ssc.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-3/data/ssc.yaml), [dvs128.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-3/data/dvs128.yaml) | Standardized `representation_mode: raw_events` config definitions | Validated in YAML config suite |

---

## 2. Dataset Availability & Gate G4 Scope Status

- **Gate G4 Status:** **CODE & SYNTHETIC TESTS READY / FULL TRAINING BLOCKED BY ABSENT LOCAL ARCHIVES.**
- As recorded in [wp0_audit_snapshot.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/wp0_audit_snapshot.json) and [execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/execution_queue.json), raw **SSC** (`ssc_train.h5`, `ssc_valid.h5`, `ssc_test.h5`) and **DVS128 Gesture** (`data/raw/dvs_gesture`) dataset archives are not present on the local `D:\` workstation (`4.0 GiB` VRAM).
- Zero SSC or DVS128 training accuracy numbers are fabricated or extrapolated. Reproducible execution manifests and exact CLI commands are staged in [execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/execution_queue.json) for immediate execution once archives are staged on an institutional Linux GPU (`≥ 16 GiB` VRAM recommended for ~104k SSC sequences at $L \ge 1000$).
- Note on long-range memory validation: synthetic sequence-length profiling up to $K=512$ (`test_variable_dt_scan.py` + `wp4_memory_scaling.json`) confirms `variable_dt_parallel_scan` numerical stability and bounded `TBPTT W=16` (`54.5 MB` vs `380.8 MB` SG-BPTT, `6.99×` savings) ready for $L \ge 1000$ SSC runs.
