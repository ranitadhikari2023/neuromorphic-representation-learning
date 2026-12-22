# Wave 4 Cross-Modal Evidence Analysis (WP4.7)

**Date:** 2026-12-10 *(Verified & annotated 2026-12-22)*  
**Repository:** `neuromorphic-representation-learning`  
**Phase / Milestone:** Phase 4.1 — Wave 4  
**Authoritative Artifact:** [cross_modal_comparison.csv](../../results/phase-4.1/wave-4/cross_modal_comparison.csv) | **Canonical Status:** [PROJECT_PHASE_STATUS.md](../../PROJECT_PHASE_STATUS.md)

> **Scope Clarification (2026-12-22):** Wave 4 includes **no fixed-window binning (`ToFrame`) baseline** for `N-MNIST`, `DVS128 Gesture`, or `SSC`; the **H1** fixed-window binning comparison remains established on `SHD` only. Fixed-point retention on `DVS128 Gesture` is **`99.34% ± 0.57%`** (not `99.9%`), and **`76.01% ± 1.53%`** reflects `max_tokens=128` saturation (`128.00 ± 0.00` mean test tokens) truncating late-gesture events. Hardware Levels 4–6 remain unverified.

---

## 1. Cross-Modal Comparison Summary

All Wave 4 experiments evaluate the frozen `ARCH-01` sequence backbone (`VariableDtSpikingSSM`, `d_model=128`, `state_dim=64`, `num_layers=2`, `dirac`, `parallel_no_reset`, `graded_8bit`, `qat_enabled=True`) across **three independent seeds (`42, 43, 44`)** and two bit-accurate fixed-point software emulation contracts (`spinnaker2_int8w_int16s` and `loihi2_int8w_24bit` with `log1p_lut@256`).

| Dimension | SHD *(Phase 4 Ref.)* | N-MNIST *(Wave 4)* | DVS128 Gesture *(Wave 4)* | SSC *(Wave 4)* |
|---|---|---|---|---|
| **Status** | Completed (frozen) | **Completed (3/3 seeds)** | **Completed (3/3 seeds)** | **Completed (3/3 seeds)** |
| **Dataset Provenance** | Zenke Lab `shd_train/test.h5` (`7,340 / 816 / 2,264`) | Orchard et al. / Tonic `NMNIST` (`54,001 / 5,999 / 10,000`) | Amir et al. / Zenodo `10.5281/zenodo.8060604` (`967 / 110 / 264`) | Zenke Lab / Tonic `SSC` (`75,466 / 9,981 / 20,382`) |
| **Event Representation** | `700` cochlear channels (`t_us`) | `34x34x2 -> 2,312` channels (`first_saccade_only=True`) | `32x32x2 -> 2,048` channels (`spatial_factor=0.25`) | `700` cochlear channels (`t_us`) |
| **Tokenizer** | `SigmaDeltaTokenizer` (`K=64`, `theta=114.10`, `graded_8bit`) | `SigmaDeltaTokenizer` (`K=32`, `theta=38.31`, `graded_8bit`) | `SpatialPatchEventTokenizer` (`4x4x2 -> 64`, `theta=24.0`, `max_tokens=128`, `graded_8bit`) | `SigmaDeltaTokenizer` (`K=64`, `theta=125.50`, `graded_8bit`) |
| **Architecture** | `VariableDtSpikingSSM` (`ARCH-01`) | `VariableDtSpikingSSM` (`ARCH-01`) | `VariableDtSpikingSSM` (`ARCH-01`) | `VariableDtSpikingSSM` (`ARCH-01`) |
| **Parameter Count** | `225,556` | `430,602` | `142,987` | `227,491` |
| **Mean Test Tokens** | `67.29` | `31.97` (`max=57`) | `128.00` *(capped at `max_tokens=128`)* | `62.76` (`max=152`) |
| **Training Seeds** | `42, 43, 44` | `42, 43, 44` | `42, 43, 44` | `42, 43, 44` |
| **FP32 Test Accuracy** | `87.38% ± 1.79%` *(CPU)* | **`98.13% ± 0.09%`** | **`76.01% ± 1.53%`** | **`77.95% ± 0.42%`** |
| **SpiNNaker2 `INT8w/INT16s`** | `87.47% ± 1.79%` | **`98.12% ± 0.10%`** | **`75.51% ± 1.09%`** | **`77.92% ± 0.45%`** |
| **Loihi 2 `INT8w/24-bit`** | `87.49% ± 1.81%` | **`98.13% ± 0.09%`** | **`75.51% ± 1.09%`** | **`77.93% ± 0.44%`** |
| **Accuracy Retention (SP2 / L2)** | `100.10% / 100.13%` | **`99.99% / 100.00%`** | **`99.34% / 99.34%`** | **`99.92% / 99.95%`** |
| **Peak Train VRAM (RTX 3050 Ti)** | — | `247.95 MB` | `145.93 MB` | `287.10 MB` |
| **Mean Train Time / Seed** | — | `563.88 s` (`12` ep) | `82.12 s` (`25` ep) | `1,188.31 s` (`10` ep) |
| **Reproducibility Status** | Frozen 3-seed | **Verified 3-seed** | **Verified 3-seed** | **Verified 3-seed** |

---

## 2. Answers to Wave 4 Research Questions

1. **Does the existing event-to-token approach transfer beyond the original SHD validation?**  
   **Yes, in software and fixed-point emulation.** `ARCH-01` (`VariableDtSpikingSSM` with `Dirac` discretization and 8-bit graded emission) achieved `98.13% ± 0.09%` on N-MNIST (`N=10,000`), `76.01% ± 1.53%` on DVS128 Gesture (`N=264`), and `77.95% ± 0.42%` on SSC (`N=20,382`) without architectural redesign.

2. **Which modality-specific properties require different tokenization?**  
   - **High-density 2D spatial-polarity streams (DVS128 Gesture, `~364k` events/sample over `~6.4 s`):** Channel-wise `SigmaDelta` on `2,048` raw channels scales poorly in input projection parameters and lacks spatial inductive bias; `SpatialPatchEventTokenizer` (`4x4x2 -> 64` patches) reduces `token_dim` from `2,048` to `64` (`142,987` total params).
   - **Compact 1D/2D saccade streams (N-MNIST `~1,494` events/sample, `~100 ms`; SSC `~700` cochlear channels):** `SigmaDeltaTokenizer` (`event_driven` CSR path) works directly with `0` front-end MACs when thresholds are calibrated on the validation split.

3. **How does token generation rate vary across modalities?**  
   - **N-MNIST (`K=32`, `theta=38.3125`, `step_us=500`):** `31.97` tokens/sample (`max=57`, `~46.5x` event compression).
   - **SSC (`K=64`, `theta=125.50`, `step_us=500`):** `62.76` tokens/sample (`max=152`).
   - **DVS128 Gesture (`SpatialPatchEventTokenizer`, `theta=24.0`, `step_us=5000`, `max_tokens=128`):** Saturated at `128.00` tokens/sample across all train/val/test samples because `~364k` events over `~6.4 s` trigger `theta=24.0` before the full gesture finishes.

4. **Are temporal representations preserved consistently?**  
   Yes, within each tokenizer's operating envelope: `SigmaDeltaTokenizer` and `SpatialPatchEventTokenizer` both emit strictly monotonic microsecond timestamps `token_timestamps_us`, which `VariableDtSpikingSSM` consumes via `extract_inter_token_intervals()`. On DVS128 Gesture, however, `max_tokens=128` at `theta=24.0` truncates late-gesture events, likely capping test accuracy at `76.01%` vs. `86.97%` mean validation accuracy.

5. **How much accuracy is retained under fixed-point inference?**  
   Across all three new modalities and all 9 independent checkpoints, fixed-point software emulation retains **> 99.3%** of FP32 accuracy:
   - **N-MNIST:** `99.99% ± 0.03%` (SpiNNaker2 `INT8w/INT16s`) and `100.00% ± 0.02%` (Loihi 2 `INT8w/24-bit`).
   - **DVS128 Gesture:** `99.34% ± 0.57%` (both SpiNNaker2 and Loihi 2).
   - **SSC:** `99.92% ± 0.18%` (SpiNNaker2) and `99.95% ± 0.18%` (Loihi 2).

6. **Are there modality-dependent numerical stability problems?**  
   No catastrophic instabilities were observed (`max_a_bar_abs <= 1.0` contraction satisfied across all runs). Minor saturation events occurred in `INT8w/INT16s` on N-MNIST (`8` events on `seed_42`) without degrading accuracy (`-0.01 pp`). However, storing dense `(K, D)` token tensors in host RAM caused `ArrayMemoryError` on N-MNIST (`D=2312, N=70,000`) and SSC (`D=700, N=20,382`), which was resolved by sparse COO token caching and batch-streaming fixed-point evaluation.

7. **Do the findings support a general representation-learning approach, or substantial modality-specific adaptation?**  
   They support a **shared variable-$\Delta t$ spiking SSM backbone (`ARCH-01`) paired with modality-appropriate event-driven front-ends**: `SigmaDeltaTokenizer` transfers directly across cochlear audio (`SHD`, `SSC`) and brief saccadic vision (`N-MNIST`), while long-duration 2D gesture streams (`DVS128`) require spatial-patch aggregation (`SpatialPatchEventTokenizer`) and higher `theta` or `max_tokens` budgets to avoid early truncation.

8. **Which claims are supported by three-seed evidence vs. remaining hypotheses?**  
   - **Supported (3-seed software & fixed-point evidence):** Cross-modal accuracy and `>= 99.3%` fixed-point retention of `ARCH-01` across `N-MNIST`, `DVS128 Gesture`, and `SSC` (Levels 1–3).
   - **Remaining hypotheses / unverified:** Physical silicon deployment, on-chip energy ($E_{\text{syn}}$), real-time factor ($q_{\text{RTF}}$), and NoC traffic on SpiNNaker2 or Intel Loihi 2 (Levels 4–6 remain **unverified**).
