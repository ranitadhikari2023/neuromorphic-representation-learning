# Phase 3 Readiness Report & Gate G0 Sign-Off (WP0)

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 3 — Stream 2 (Variable-$\Delta t$ Sequence Modelling & Learning Rules)  
**Date:** 2026-12-03  
**Gate:** **G0 — Phase 3 Readiness**

---

## 1. Readiness Checklist Summary

| Check | Criterion | Observed Result | Status |
|---|---|---|---|
| **Existing Test Suite** | `100%` pass on `python -m unittest discover -s tests -v` | `38 / 38` tests passed (`39.872s`) via `.venv\Scripts\python.exe` | **PASS** |
| **Linter Check** | `ruff check src tests scripts` clean | `All checks passed!` (`ruff 0.17.6`) | **PASS** |
| **Phase 0–2 Preservation** | Zero edits to Phase 0–2 checkpoints, code baselines, `results/phase-1/`, `results/phase-2/` | `27` Phase 1 + `42` Phase 2 checkpoints intact; Phase 1 & 2 CSVs unmodified | **PASS** |
| **Phase 2 Anchors** | Verified `SigmaDelta (K=16..128)`, `ALIF (K=64)`, `Graded SD 8b/16b (K=64)`, `FixedFrameControl` | All `13` required anchor paths verified present in [wp0_audit_snapshot.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/wp0_audit_snapshot.json) | **PASS** |
| **SHD CSR Data Cache** | Verified lossless CSR `.pt` files and SHA-256/MD5 manifest | `shd_train_raw.pt` (`704.1 MB`) & `shd_test_raw.pt` (`205.0 MB`) verified | **PASS** |
| **GPU & Environment** | Active `.venv` with PyTorch CUDA, `snntorch`, `tonic`, `nir`, `neurobench`, `mlflow` | `torch 2.6.0+cu124`, CUDA `True`, `RTX 3050 Ti Laptop GPU` (`4.0 GiB` VRAM) | **PASS** |
| **MLflow Store** | Local file store accessible with `MLFLOW_ALLOW_FILE_STORE=true` | `140` existing runs readable (`29` Phase 1, `42` Phase 2) | **PASS** |
| **SSC & DVS128 Archives** | Availability on local `D:\` | Raw archives absent (`data/raw/SSC/`, `data/raw/DVSGesture/` not present) | **SCOPED (WP5)** |
| **Stream 3 HW SDKs** | `py-spinnaker2`, `Brian2`, `lava-nc`, physical silicon | Not installed on Windows `.venv`; physical silicon outside Stream 2 scope | **SCOPED (Stream 3)** |

---

## 2. Gate G0 Decision

**Gate G0 Status: PASSED (with documented WP5 data/hardware scope boundaries).**

All software dependencies, Phase 2 tokenizer checkpoints, SHD raw-event CSR caches, MLflow tracking, Ruff checks, and all 38 Phase 0–2 tests are verified passing without modifying any historical artifact.

### Scope Boundaries Carried into WP1–WP5

1. **Compute Budget (`4.0 GiB` VRAM):** Experiments must run sequentially with controlled batch sizes (`32` / `64`), gradient checkpointing where needed, and FP32 state exponentials.
2. **Deferred Phase 2 `ALIF` Seeds:** `ALIF K=100 (s43, s44)` and `Graded ALIF 8-bit (s43, s44)` were not run in Phase 2 (`seed=42` only). For primary 3-seed Phase 3 comparisons (`WP2`, `WP4`), `SigmaDelta (K=16, 32, 64, 100, 128)`, `Graded SigmaDelta 8-bit (K=64)`, and `ALIF (K=64)` already have verified 3-seed Phase 2 parity (`42, 43, 44`). Any completion of `ALIF K=100` (`s43, s44`) will be logged cleanly under Phase 3 baseline parity without mutating `results/phase-2/`.
3. **SSC & DVS128 Raw Archives (WP5):** Because `SSC` and `DVSGesture` archives are not locally downloaded, WP5 will implement the full `raw_events` loaders, CSR caching, `32×32×2` spatial-polarity downsampling, `4×4×2` patch tokenizer, YAML configs, and synthetic/smoke verification tests, and document archive/institutional-GPU execution requirements cleanly if full datasets are not present locally.

---

## 3. Dependency-Ordered Execution Plan

1. **WP1 (Next):** Implement variable-$\Delta t$ extraction, clamping, normalization, padding identity-freeze, $\log(1+\Delta t^{\text{ms}})$ features, and `(B, K, P)` `parallel_linear_scan` vs. sequential reference equivalence tests (**Gate G1**).
2. **WP2:** Implement `TimeConditionedS5`, `VariableDtSpikingSSM` (parallel post-scan spiking, sequential reset, binary & 8/16-bit graded), and `S5 + log_dt` / `SpikingSSM + log_dt` controls; execute controlled 3-seed SHD comparisons (**Gate G2**).
3. **WP3:** Execute/configure single-axis ablations ($K, P, H, L$, discretization variants, $\Delta t$ shuffling, jitter, speed scaling `0.5×–2.0×`) and comprehensive quantization + QAT pipeline.
4. **WP4:** Implement SG-BPTT reference, TBPTT, causal `e-prop`, Temporal Spiking PCN (`D1`) & Hybrid PC (`D2`), and `Split-SHD` continual learning; evaluate **Gate G3**.
5. **WP5:** Implement SSC & DVS128 `raw_events` pipelines, spatial-patch tokenizer, configs, tests, and conditional LM probe check (**Gate G4**).
6. **WP8/Final:** Produce all WP reports, progress report, and [phase-3-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/phase-3-completion-report.md).
