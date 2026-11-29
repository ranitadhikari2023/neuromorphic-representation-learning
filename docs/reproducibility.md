# Reproducibility and Experiment Management Policy

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Task 9  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

> **Scope Note:** This document defines the standards and conventions governing future Phase 1+ experiments. No training pipelines or experimental runs are implemented in Phase 0.

---

## 1. Python Runtime & Environment Policy

- **Recommended Python:** `3.11.x` (supported by PyTorch 2.x CUDA wheels, `snnTorch`, `Tonic` [3.10–3.12], `MLflow`, `nir`, and `neurobench`).
- **Local Fallback Python:** `3.10.0` (verified locally in `.venv` during Phase 0 offline setup).
- **Disallowed System Interpreter:** System default `Python 3.14.4` must **not** be used due to wheel incompatibility across PyTorch CUDA and neuromorphic libraries.
- **Isolation Rule:** All work must execute inside project-local `.venv/`. Global `pip install` mutations are prohibited.
- **Storage Placement:** Keep `.venv/`, datasets (`NRL_DATA_DIR`), Tonic caches (`NRL_TONIC_CACHE_DIR`), and MLflow artifacts (`MLFLOW_TRACKING_URI`) on drive `D:\` (`184.74 GiB` free) rather than `C:\` (`20.47 GiB` free).

---

## 2. Dependency Version Pinning

- Primary specifications live in [requirements.txt](file:///d:/neuromorphic-representation-learning/requirements.txt), [requirements-dev.txt](file:///d:/neuromorphic-representation-learning/requirements-dev.txt), and [pyproject.toml](file:///d:/neuromorphic-representation-learning/pyproject.toml).
- Optional alternative SNN backends (`spikingjelly`, `norse`) and hardware SDKs (`lava-nc`, `py-spinnaker2`) must remain separated from the core environment so dependency pins do not silently conflict.
- Every Phase 1+ run must export an exact environment snapshot (`pip freeze > experiments/<run_id>/requirements-lock.txt` or MLflow artifact) alongside the MLflow run record.

---

## 3. Random Seed & Determinism Policy

- **Default Baseline Seed:** `42` (defined in [configs/base.yaml](file:///d:/neuromorphic-representation-learning/configs/base.yaml) and [.env.example](file:///d:/neuromorphic-representation-learning/.env.example)).
- **Multi-Seed Evaluation Requirement:** All hypothesis comparisons (H1–H5) must report mean and dispersion across at least **3 distinct random seeds** (e.g., `{42, 123, 456}`), and no architectural claim may rest on a single-seed run.
- **Required RNG Control (Phase 1+ implementation standard):**
  - `PYTHONHASHSEED`
  - Python `random.seed(seed)`
  - `numpy.random.seed(seed)` / `np.random.default_rng(seed)`
  - `torch.manual_seed(seed)` and `torch.cuda.manual_seed_all(seed)`
  - `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`
  - `torch.use_deterministic_algorithms(True, warn_only=True)` (with non-deterministic CUDA scatter ops explicitly logged if encountered in event binning).

---

## 4. Configuration & Experiment Naming Conventions

- All experiments must be driven by declarative YAML files extending [configs/base.yaml](file:///d:/neuromorphic-representation-learning/configs/base.yaml)—no hardcoded magic hyperparameters inside source modules.
- **Standard Run Naming Convention:**

  ```text
  {phase}_{stream}_{dataset}_{backbone}_{seed}_{YYYYMMDD-HHMMSS}
  ```

  *Example (future Phase 1):* `p1_s1_shd_alif-tok-bs4d_s42_20261205-143012`
- Every saved run directory or MLflow run must archive the exact resolved YAML config (`config.resolved.yaml`).

---

## 5. Dataset Versioning & Caching Policy

- Raw datasets (SHD, SSC, DVS128 Gesture, Prophesee Gen1, LRA) are **never** committed to Git (`.gitignore` excludes `data/`, `datasets/`, `tonic_cache/`, `*.aedat*`, `*.h5`).
- Each dataset configuration must record:
  - Dataset name, split definition (official train/val/test), and `tonic` library version.
  - Exact preprocessing transform parameters (spatial downsampling, denoising window, temporal resolution `dt` or native $\mu\text{s}$ event stream).
  - SHA-256 checksums (or Tonic download verification metadata) of raw archives so split/preprocessing parity is auditable across machines.

---

## 6. Hardware & Software Version Tracking

Every benchmark result (local GPU or future SpiNNaker2 / Loihi 2 runs) must log:
- `git rev-parse HEAD` and `git status --porcelain` (flagging dirty working trees).
- OS, CPU, RAM, and GPU (`torch.cuda.get_device_name(0)`, NVIDIA driver, `torch.version.cuda`).
- Exact `torch`, `snntorch`, `tonic`, `nir`, `neurobench`, and (when applicable) `py-spinnaker2` / `lava` versions.
- **Simulation vs. Silicon Separation:** Theoretical metrics (`SynOps`, `Effective MACs/ACs`, `Footprint` from NeuroBench Algorithm Track) must always be labeled separately from physical measurements (`q_RTF`, `E_syn`, wall-clock latency, board power from NeuroBench System Track).

---

## 7. Logging, Experiment Management, and Secret Hygiene

- **Tracking Backend:** Local **MLflow** (`MLFLOW_TRACKING_URI=file:///D:/neuromorphic-representation-learning/mlruns`), requiring zero cloud credentials or external accounts.
- **Tracked Entities:** Resolved config parameters, per-epoch/per-step metrics, NeuroBench complexity metrics, random seed, git SHA, and environment freeze artifact.
- **Secret Hygiene:** Copy `.env.example` to `.env` for local overrides. Never commit `.env`, API tokens, SSH keys, INRC credentials, or `spinnaker2_network_config.yml` host secrets.
