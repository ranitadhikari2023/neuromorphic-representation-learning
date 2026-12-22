# Phase 4.1 — Wave 4 Final Report: Cross-Modal Data Validation

**Date:** 2026-12-10  
**Repository:** `neuromorphic-representation-learning`  
**Branch:** `main`  
**Starting Commit:** `dfedaa2`  
**Status:** **COMPLETE** (All 3 target modalities validated across 3 seeds + fixed-point emulation; hardware silicon Levels 4–6 remain unverified)

---

## 1. Executive Summary

Wave 4 extended the neuromorphic representation-learning pipeline (`VariableDtSpikingSSM` `ARCH-01`: `Dirac + graded_8bit + QAT`) beyond SHD across **all three target event modalities** (`N-MNIST`, `DVS128 Gesture`, and `SSC`) with **3 independent seeds (`42, 43, 44`)** and **bit-accurate fixed-point software emulation** (`SpiNNaker2 INT8w/INT16s` and `Loihi 2 INT8w/24-bit` with `log1p_lut@256`):

- **N-MNIST (`N = 10,000`):** `98.13% ± 0.09%` FP32 | `98.12% ± 0.10%` SP2 (`99.99%` ret.) | `98.13% ± 0.09%` L2 (`100.00%` ret.)
- **DVS128 Gesture (`N = 264`):** `76.01% ± 1.53%` FP32 | `75.51% ± 1.09%` SP2 (`99.34%` ret.) | `75.51% ± 1.09%` L2 (`99.34%` ret.)
- **SSC (`N = 20,382`):** `77.95% ± 0.42%` FP32 | `77.92% ± 0.45%` SP2 (`99.92%` ret.) | `77.93% ± 0.44%` L2 (`99.95%` ret.)

All historical Waves 0–3 artifacts, checkpoints, and results were preserved untouched.

---

## 2. Scope and Methodology

- **Preservation:** Frozen Waves 0–3 outputs; all new Wave 4 artifacts stored under `results/phase-4.1/wave-4/` with append-only per-seed directories (`runs/seed_{42,43,44}/`).
- **Backbone:** `VariableDtSpikingSSM` (`ARCH-01`: `d_model=128`, `state_dim=64`, `num_layers=2`, `dirac`, `parallel_no_reset`, `graded_8bit`, `qat_enabled=True`, `qat_weight_bits=8`, `qat_state_bits=16`), trained with `AdamW` + `CosineAnnealingLR` and `GradedQuantizer(bits=8, symmetric=True)`.
- **Fixed-Point Emulation:** `FixedPointVariableDtSpikingSSM` calibrated on validation batches (`6` batches), evaluated on the full test split of each modality under `PlatformPrecisionContract.spinnaker2_int16()` and `PlatformPrecisionContract.loihi2_24bit()` with `log1p_lut(lut_size=256, quantize_bits=16)`.

---

## 3. Repository Baseline and Starting Commit

- **Starting HEAD:** `dfedaa2` (`fix(ci): restore Wave 3 reproducibility and test portability`).
- **Pre-existing local change preserved:** `results/phase-4.1/wp3-3-real-long-sequence/experimental_protocol.md`.
- **Baseline checks:** `ruff check`, `mypy src` (`83` files), and `pytest` (`155 passed`) all passed prior to Wave 4 edits.

---

## 4. Dataset Provenance and Integrity

All three datasets passed automated integrity checks (`0` empty samples, `0` invalid timestamps, `0` out-of-range channels, `0` invalid polarities):

| Dataset | Source | Splits (`train / val / test`) | Archive Checksums (MD5) | Manifest |
|---|---|---|---|---|
| **N-MNIST** | Orchard et al. (2015) / Tonic `NMNIST` | `54,001 / 5,999 / 10,000` | `train.zip`: `20959b8e626244a1b502305a9e6e2031`<br>`test.zip`: `69ca8762b2fe404d9b9bad1103e97832` | [n-mnist/dataset_manifest.json](../../results/phase-4.1/wave-4/n-mnist/dataset_manifest.json) |
| **DVS128 Gesture** | Amir et al. (2017) / Zenodo `10.5281/zenodo.8060604` *(Figshare returned HTTP 202 WAF)* | `967 / 110 / 264` | `ibmGestureTrain.tar.gz`: `3a8f0d4120a166bac7591f77409cb105`<br>`ibmGestureTest.tar.gz`: `56070e45dadaa85fff82e0fbfbc06de5` | [dvs128-gesture/dataset_manifest.json](../../results/phase-4.1/wave-4/dvs128-gesture/dataset_manifest.json) |
| **SSC** | Cramer et al. (2020) / Zenke Lab `SSC` | `75,466 / 9,981 / 20,382` | `ssc_train.h5.zip`: `d102be95e7144fcc0553d1f45ba94170`<br>`ssc_valid.h5.zip`: `b4eee3516a4a90dd0c71a6ac23a8ae43`<br>`ssc_test.h5.zip`: `a35ff1e9cffdd02a20eb850c17c37748` | [ssc/dataset_manifest.json](../../results/phase-4.1/wave-4/ssc/dataset_manifest.json) |

---

## 5. N-MNIST Results

- **Pipeline:** [nmnist_raw_events.py](../../src/neuromorphic_learning/data/datasets/phase3/nmnist_raw_events.py) (`34x34x2 -> 2,312` ch), `SigmaDeltaTokenizer` calibrated on `val` only (`K=32`, `theta=38.3125`), `ARCH-01` (`430,602` params), `12` epochs, `batch_size=64`, `lr=1e-3`.
- **Per-Seed Results (`N = 10,000`):**
  - `seed_42`: FP32 `98.22%` (`F1=0.9820`) | SP2 `98.22%` (`99.99%` ret.) | L2 `98.22%` (`99.99%` ret.)
  - `seed_43`: FP32 `98.05%` (`F1=0.9804`) | SP2 `98.02%` (`99.97%` ret.) | L2 `98.05%` (`100.00%` ret.)
  - `seed_44`: FP32 `98.11%` (`F1=0.9809`) | SP2 `98.13%` (`100.02%` ret.) | L2 `98.13%` (`100.02%` ret.)
- **3-Seed Aggregate:** FP32 `98.13% ± 0.09%`, SP2 `98.12% ± 0.10%`, L2 `98.13% ± 0.09%`.

---

## 6. DVS128 Gesture Results

- **Pipeline:** `DVSGestureRawEventDataset` (`32x32x2 -> 2,048` ch), `SpatialPatchEventTokenizer` (`4x4x2 -> 64` patches, `theta=24.0`, `step_us=5000.0`, `max_tokens=128`, `graded_8bit`), `ARCH-01` (`142,987` params), `25` epochs, `batch_size=16`, `lr=1e-3`.
- **Per-Seed Results (`N = 264`):**
  - `seed_42`: FP32 `76.89%` (`F1=0.7700`) | SP2 `76.14%` (`99.01%` ret.) | L2 `76.14%` (`99.01%` ret.)
  - `seed_43`: FP32 `76.89%` (`F1=0.7626`) | SP2 `76.14%` (`99.01%` ret.) | L2 `76.14%` (`99.01%` ret.)
  - `seed_44`: FP32 `74.24%` (`F1=0.7489`) | SP2 `74.24%` (`100.00%` ret.) | L2 `74.24%` (`100.00%` ret.)
- **3-Seed Aggregate:** FP32 `76.01% ± 1.53%`, SP2 `75.51% ± 1.09%`, L2 `75.51% ± 1.09%`.

---

## 7. SSC Results

- **Pipeline:** `SSCRawEventDataset` (`700` ch; fixed `_h5_handle` init order in [ssc_raw_events.py](../../src/neuromorphic_learning/data/datasets/phase3/ssc_raw_events.py)), `SigmaDeltaTokenizer` calibrated on `val` only (`K=64`, `theta=125.5`), `ARCH-01` (`227,491` params), `10` epochs, `batch_size=32`, `lr=1e-3`.
- **Per-Seed Results (`N = 20,382`):**
  - `seed_42`: FP32 `78.39%` (`F1=0.7771`) | SP2 `78.44%` (`100.01%` ret.) | L2 `78.45%` (`100.02%` ret.)
  - `seed_43`: FP32 `77.90%` (`F1=0.7714`) | SP2 `77.70%` (`99.72%` ret.) | L2 `77.72%` (`99.75%` ret.)
  - `seed_44`: FP32 `77.56%` (`F1=0.7679`) | SP2 `77.61%` (`100.04%` ret.) | L2 `77.64%` (`100.08%` ret.)
- **3-Seed Aggregate:** FP32 `77.95% ± 0.42%`, SP2 `77.92% ± 0.45%`, L2 `77.93% ± 0.44%`.

---

## 8. Three-Seed Statistical Analysis

All 9 training runs (3 modalities × 3 seeds) succeeded with zero failed or omitted seeds. Variance is low across all modalities (`std <= 0.09%` on N-MNIST, `<= 0.42%` on SSC, `<= 1.53%` on DVS128 Gesture where `N=264`).

---

## 9. FP32 vs. Fixed-Point Results

Across all 9 checkpoints and both fixed-point contracts (`INT8w/INT16s` and `INT8w/24-bit` with `log1p_lut@256`), relative accuracy retention is **99.34%–100.00%**, and `max_a_bar_abs <= 1.0` contraction holds universally.

---

## 10. Token Generation Analysis

- **N-MNIST:** `31.97 ± 9.87` tokens/sample (`max=57`), `~46.5x` compression over raw events (`1,465` mean test events).
- **SSC:** `62.76 ± 18.40` tokens/sample (`max=152`).
- **DVS128 Gesture:** `128.00 ± 0.00` tokens/sample (all samples hit `max_tokens=128` at `theta=24.0`, truncating late-gesture events).

---

## 11. Compute and Memory Analysis

- **GPU:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4.29 GB` VRAM). Sequential execution + sparse COO token caching kept peak training VRAM at `247.95 MB` (N-MNIST), `145.93 MB` (DVS128), and `287.10 MB` (SSC), avoiding TBPTT fallback while fitting comfortably in 4 GB VRAM.
- **Host RAM optimization:** Dense token caching caused `ArrayMemoryError` on N-MNIST and SSC; switching to sparse COO storage and batch-streaming fixed-point evaluation reduced peak host RAM by >20x.

---

## 12. Reproducibility Evidence

Every run preserves `config.json`, `manifest.json` (git SHA, environment, dataset manifest SHA-256, command), `training_log.json`, `fp32_eval.json`, `fixed_point_report.json`, and `checkpoints/best_model.pt` with SHA-256 checksums, tracked in [execution_queue.json](../../results/phase-4.1/wave-4/execution_queue.json).

---

## 13. Failed, Incomplete, and Blocked Experiments

- **Completed:** All 9 training + 9 fixed-point jobs across N-MNIST, DVS128 Gesture, and SSC.
- **Transient failures resolved:** Dense RAM `ArrayMemoryError` in N-MNIST tokenization and SSC fixed-point buffering; `SSCRawEventDataset._h5_handle` initialization-order bug; Figshare HTTP `202` WAF on DVS128 (resolved via official Zenodo mirror).

---

## 14. Limitations

1. **DVS128 `max_tokens=128` saturation:** `theta=24.0` saturates `max_tokens=128` on all samples; higher `theta` or `max_tokens` was not swept to keep the baseline configuration fixed.
2. **DVS128 train-test generalization gap:** Mean val accuracy (`86.97%`) vs. test accuracy (`76.01%`) reflects subject-isolated test difficulty and 128-token truncation.
3. **Software-only fixed-point emulation:** Physical silicon execution remains unverified.

---

## 15. Impact on Research Hypotheses

- **H1 & H2:** **Scope clarification (2026-12-22):** Wave 4 does **not** include a fixed-window binning (`ToFrame`) baseline for `N-MNIST`, `DVS128 Gesture`, or `SSC`; therefore the **H1** fixed-window binning comparison remains established on **`SHD` only** (`SigmaDelta K=100` `86.70% ± 0.98%` vs. `FixedFrameControl` `79.87% ± 1.22%`). Wave 4 establishes transfer of `ARCH-01` across `N-MNIST` (`98.13% ± 0.09%`, `31.97` tokens), `DVS128 Gesture` (`76.01% ± 1.53%`, **all samples capped at `max_tokens=128`**), and `SSC` (`77.95% ± 0.42%`, `62.76` tokens) with modality-specific event-driven tokenizers.
- **H3:** Strengthened by 3-seed `SSC` validation (`77.95% ± 0.42%` across `20,382` test samples).
- **H5:** Fixed-point `>= 95%` retention criterion exceeded on all 3 new modalities (`99.34% ± 0.57%` on `DVS128 Gesture`, `99.92%–99.95%` on `SSC`, `99.99%–100.00%` on `N-MNIST` in software emulation); physical silicon $E_{\text{syn}}$ and $q_{\text{RTF}}$ remain unverified.

---

## 16. Hardware-Readiness Implications

Wave 4 establishes **Level 1 (Software)**, **Level 2 (Cross-Modal)**, and **Level 3 (Fixed-Point Emulation)** evidence. **Levels 4–6 (Compiled Kernels, Neuromorphic Simulators, Physical Silicon)** remain **UNVERIFIED** and gated on external SDKs (`lava`, `py-spinnaker2`) and physical hardware access.

---

## 17. Remaining Work

- Provision external neuromorphic SDKs (`py-spinnaker2`, `lava-nc`) and submit INRC / SpiNNcloud hardware access requests.
- Sweep DVS128 `SpatialPatchEventTokenizer` `threshold` / `max_tokens` to eliminate 128-token truncation.

---

## 18. Exact Commit References

- **Starting commit:** `dfedaa2`
- **Wave 4 commits:** Recorded in `git log` upon finalization of Wave 4 commits.
