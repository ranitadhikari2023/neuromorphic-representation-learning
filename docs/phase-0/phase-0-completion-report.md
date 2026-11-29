# Phase 0 Completion Report — Neuromorphic Representation Learning

**Project:** Neuromorphic Representation Learning  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Phase:** Phase 0 — Research Foundations and Environment Setup (Weeks 1–4)  
**Report Date:** 2026-11-30  
**Workspace:** `D:\neuromorphic-representation-learning`  

---

## 1. Executive Summary

Phase 0 established the scientific foundations, systematic literature base, gap analysis, research problem statement, testable hypotheses, repository structure, reproducibility conventions, neuromorphic hardware access dossiers, and a verified CUDA-enabled Python development environment for the **Neuromorphic Representation Learning** project.

- **Research & Documentation (Tasks 1–5, 7–9):** **Completed.** All core research documents, 40 verified BibTeX references, gap matrix, 12-section problem statement, five falsifiable hypotheses (`H1–H5`), repository structure, Git initialization, hardware access dossiers, `README.md`, and reproducibility policy are complete and preserved intact.
- **Development Environment & Verification (Task 6 & Task 10):** **Completed (with Documented Host JupyterLab Restriction).** The isolated `.venv` (`Python 3.10.0`) is populated and verified across PyTorch `2.6.0+cu124` (`CUDA 12.4`, `torch.cuda.is_available() == True` on `NVIDIA GeForce RTX 3050 Ti Laptop GPU`, GPU tensor computation verified), core scientific libraries, `snnTorch 1.0.0`, `Tonic 1.7.0`, `NIR 1.0.8`, `NIRTorch 2.6`, `NeuroBench 2.4.0`, `MLflow 3.18.0`, and `5/5` repository QA tests. One non-critical host restriction remains: **Windows Application Control blocks the `_zmq` DLL required by JupyterLab** during interactive notebook kernel startup.
- **Phase 1 Readiness:** **Ready for Phase 1** (local GPU simulation, representation learning, and NeuroBench Algorithm Track evaluation via Python modules/scripts), subject to explicit Phase 1 approval.

---

## 2. Task-by-Task Status Classification

| Task | Description | Status | Notes |
|---|---|---|---|
| **Task 1** | Initial Environment Audit | **Completed** | Audited workspace, OS, CPU/RAM/disk, GPU (`NVIDIA GeForce RTX 3050 Ti Laptop GPU`), Git, Python `3.14.4` & `3.10.0`, `uv 0.12.23`; documented in [initial-environment-audit.md](file:///d:/neuromorphic-representation-learning/docs/phase-0/initial-environment-audit.md). |
| **Task 2** | Systematic Literature Review | **Completed** | Reviewed Streams 1–3, neuron models, learning methods, benchmarking, and 40 verified references in `research/literature-review/`. |
| **Task 3** | Research Gap Analysis | **Completed** | Delivered `Method × Task × Hardware` matrix and 8 evidence-classified gaps in [research-gap-matrix.md](file:///d:/neuromorphic-representation-learning/research/gap-analysis/research-gap-matrix.md). |
| **Task 4** | Research Problem Statement | **Completed** | Authored 12-section problem statement linking all 3 streams in [problem-statement.md](file:///d:/neuromorphic-representation-learning/research/problem-statement.md). |
| **Task 5** | Testable Research Hypotheses | **Completed** | Formulated `H1–H5` with variables, controls, datasets, metrics, and falsification criteria in [testable-hypotheses.md](file:///d:/neuromorphic-representation-learning/research/hypotheses/testable-hypotheses.md). |
| **Task 6** | Development Environment Setup | **Completed** *(JupyterLab `_zmq` restricted on host)* | `.venv` (`Python 3.10.0`) provisioned and verified with `PyTorch 2.6.0+cu124`, `snnTorch 1.0.0`, `Tonic 1.7.0`, `NIR 1.0.8`, `NeuroBench 2.4.0`, `MLflow 3.18.0`, and scientific stack; Windows Application Control blocks `_zmq` DLL for JupyterLab. |
| **Task 7** | Hardware Access Preparation | **Completed** | Prepared Loihi 2 (INRC), SpiNNaker2 (SpiNNcloud), and checklist docs in `docs/hardware/`; no accounts/applications submitted. |
| **Task 8** | Project Repository Structure & Git | **Completed** | All directories, READMEs, `.gitkeep`s, `.gitignore`, and local `.git` repository initialized and verified. |
| **Task 9** | Documentation & Reproducibility | **Completed** | Created [README.md](file:///d:/neuromorphic-representation-learning/README.md) and [reproducibility.md](file:///d:/neuromorphic-representation-learning/docs/reproducibility.md). |
| **Task 10** | Quality Assurance | **Completed** *(with documented host restriction)* | Verified `.venv` activation, all core & neuromorphic imports, CUDA `12.4` + live GPU tensor computation, Git/`.gitignore`, and `5/5` tests in [test_phase0_qa.py](file:///d:/neuromorphic-representation-learning/tests/test_phase0_qa.py); recorded host JupyterLab `_zmq` DLL restriction. |

---

## 3. Initial Environment Audit Summary (Task 1)

Captured in [initial-environment-audit.md](file:///d:/neuromorphic-representation-learning/docs/phase-0/initial-environment-audit.md):
- **OS & Compute:** Windows 11 (`Windows-11-10.0.26300-SP0 AMD64`), 16 logical Intel processors, `15.68 GiB` physical RAM (`5.97 GiB` available at audit).
- **Storage:** `D:\` (`283.28 GiB` total, `184.74 GiB` free) vs. `C:\` (`191.68 GiB` total, `20.47 GiB` free)—dictating that `.venv`, caches, and datasets stay on `D:\`.
- **GPU Hardware:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4096 MiB` VRAM; truncated in initial `nvidia-smi` output and confirmed in full via `torch.cuda.get_device_name(0)`), Driver `621.24`, CUDA UMD `13.5`. System `nvcc` is not installed.
- **Python Installations:** `Python 3.14.4` (default PATH—excluded due to wheel incompatibility) and `Python 3.10.0` (`C:\Users\ranit\AppData\Local\Programs\Python\Python310\python.exe`). `Python 3.11` is not installed locally; `conda` is absent; `uv 0.12.23` is present.

---

## 4. Literature Review Coverage & Key Research Findings (Task 2)

All 40 entries in [master-bibliography.bib](file:///d:/neuromorphic-representation-learning/research/literature-review/master-bibliography.bib) were verified with DOIs/arXiv URLs and organized into [research/literature-review/README.md](file:///d:/neuromorphic-representation-learning/research/literature-review/README.md) plus six topical documents:

1. **Anchor References Verified:**
   - **Senk et al. (2025/2026)** (*Constructive community race: full-density spiking neural network model drives neuromorphic computing*, *Neuromorphic Computing and Engineering*, DOI `10.1088/2634-4386/ae379a`, co-authored by Dr Oliver Rhodes & Dr Luca Peres): Demonstrates that downscaled networks hide real NoC routing and SRAM bottlenecks; mandates rigorous real-time factor ($q_{\text{RTF}}$) and energy per synaptic event ($E_{\text{syn}}$) evaluation.
   - **Yik et al. (2025)** (*The NeuroBench framework for benchmarking neuromorphic computing algorithms and systems*, *Nature Communications*, DOI `10.1038/s41467-025-56739-4`): Establishes dual-track evaluation separating Algorithm Track metrics (`Footprint`, `Connection Sparsity`, `Activation Sparsity`, `Effective MACs/ACs`) from System Track metrics (`Latency`, `Energy`, `Throughput`).
2. **Stream 1 Findings:** Hand-crafted fixed-window representations (`ToFrame`, `ToVoxelGrid`; Zhu et al., 2019) lose fine temporal ordering and destroy sparsity; learned GPU representations (`EST`, Gehrig et al., 2019; `Matrix-LSTM`, Cannici et al., 2020) improve accuracy but produce dense FP32 grids; sparse transformers (`EvT+`, Sabater et al., 2023) drop empty patches but retain fixed time slices and non-spiking attention. Adaptive LIF (Bellec et al., 2018; Yin et al., 2021), Balanced Resonate-and-Fire (Higuchi et al., 2024), and asynchronous Sigma-Delta coding (Yoon, 2017) provide strong primitives for sparse, timing-preserving event tokenizers.
3. **Stream 2 Findings:** Spiking SSMs—including `Binary-S4D` (Stan & Rhodes, 2024), variable-$\Delta t$ event S5 (Schöne et al., 2024), `P-SpikeSSM` (Bal & Sengupta, 2024), `SpikingSSMs` (Shen et al., 2025, ~90% sparsity on LRA), and `SPikE-SSM` (Zhong et al., 2026)—overcome $O(T)$ BPTT bottlenecks via parallel scans, yet lack integrated event-driven sensory tokenizers and physical silicon validation. Meanwhile, `e-prop` (Bellec et al., 2020) and free-energy/predictive coding (Whittington & Bogacz, 2017; Ororbia, 2023; N'dri et al., 2025; Salvatori et al., 2026) still lack strong sequence-scale evidence relative to SG-BPTT/SSMs.
4. **Stream 3 Findings:** Both Intel Loihi 2 (`Intel 4`, 128 NeuroCores, microcode, 32-bit graded spikes, on-chip SRAM; Orchard et al., 2022) and SpiNNaker2 (`22nm` FDSOI, 153 ARM Cortex-M4F cores, 19 MB SRAM, 2 GB LPDDR4, 8/16-bit MAC + Exp/Log accelerators; Gonzalez et al., 2024) reward compact SRAM footprints, fixed-point quantization, and sparse/graded packet traffic, with `NIR` (Pedersen et al., 2024) offering a portable intermediate representation.

---

## 5. Research Gap Analysis & Finalised Hypotheses (Tasks 3–5)

- **Gap Matrix ([research-gap-matrix.md](file:///d:/neuromorphic-representation-learning/research/gap-analysis/research-gap-matrix.md)):** Evaluates all 8 core gaps and classifies them cleanly into *Established limitations* (fixed-window information loss, lack of general-purpose spike embeddings, sim-vs-hardware gap), *Partially addressed problems* (long-sequence SNN training, embedding–sequence integration, microsecond tokenization), and *Open research questions* (free-energy local learning at sequence scale, standardized algorithm–hardware co-design rules).
- **Problem Statement ([problem-statement.md](file:///d:/neuromorphic-representation-learning/research/problem-statement.md)):** Bridges Levels 1–3 (microsecond spikes → spatio-temporal tokens → long-range sequences) across Streams 1–3.
- **Hypotheses ([testable-hypotheses.md](file:///d:/neuromorphic-representation-learning/research/hypotheses/testable-hypotheses.md)):**
  - **H1:** Temporal-preserving learned tokenizers outperform fixed-window baselines at matched token budgets.
  - **H2:** Event-driven (innovation/sigma-delta triggered) tokenization dominates fixed-rate tokenization on the accuracy–sparsity–SynOps Pareto frontier.
  - **H3:** Spiking SSMs outperform LIF/ALIF SRNNs and Spiking Transformers in accuracy-per-SynOp and scaling on sequences $L \ge 10^3$.
  - **H4:** Free-energy local learning improves continual online adaptation/local memory but trails SG-BPTT/SSM training on stationary long sequences without hybrid tokenization/modulation.
  - **H5:** Hardware-aware quantization (INT8/16), SRAM budgeting, and graded/sparse communication retain $\ge 95\%$ of FP32 accuracy while lowering physical $E_{\text{syn}}$ and achieving $q_{\text{RTF}} \le 1$.

---

## 6. Development Environment Configuration & Verification Results (Task 6 & Task 10)

### Environment Architecture Decisions
- **Active Python Runtime:** **Python 3.10.0** (`D:\neuromorphic-representation-learning\.venv\Scripts\python.exe`), selected as the documented local fallback because `Python 3.11` is not installed locally and `Python 3.14.4` lacks ecosystem wheel support.
- **CUDA-Enabled PyTorch Configuration:** `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`, and `torchaudio 2.6.0+cu124` targeting **CUDA Runtime 12.4** on **`NVIDIA GeForce RTX 3050 Ti Laptop GPU`**.
- **Selected Primary SNN Framework:** **`snnTorch 1.0.0`** (selected over `SpikingJelly` and `Norse` for zero-compilation pure-PyTorch Windows compatibility, `Tonic` alignment, and `NIR` / `py-spinnaker2` interoperability). `spikingjelly` and `norse` remain isolated under `[project.optional-dependencies]` in [pyproject.toml](file:///d:/neuromorphic-representation-learning/pyproject.toml).
- **Selected Data, Interoperability, Benchmarking & Tracking Stack:** **`tonic 1.7.0`**, **`nir 1.0.8`**, **`nirtorch 2.6`**, **`neurobench 2.4.0`**, and **`mlflow 3.18.0`**.

### Actual Installed Versions & Verification Results (`D:\neuromorphic-representation-learning\.venv`)

| Component / Check | Verified Version / Outcome | Verification Evidence |
|---|---|---|
| Virtual Environment & Python | `Python 3.10.0` (**Passed**) | `.\.venv\Scripts\Activate.ps1` -> `D:\neuromorphic-representation-learning\.venv\Scripts\python.exe` |
| **PyTorch & CUDA Stack** | `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`, `torchaudio 2.6.0+cu124` (**Passed**) | `torch.cuda.is_available(): True`, `torch.version.cuda: 12.4`, `GPU[0]: NVIDIA GeForce RTX 3050 Ti Laptop GPU` |
| **GPU Tensor Computation** | **Passed** | Executed `x = torch.ones((2, 2), device='cuda'); y = x + x` -> `y.sum().item() == 8.0` on `cuda:0` |
| **Scientific Core** | `NumPy 2.2.6`, `SciPy 1.15.3`, `Pandas 2.3.3`, `Matplotlib 3.10.9`, `Seaborn 0.13.2`, `Scikit-learn 1.7.2` (**Passed**) | Verified via `scripts/check_environment.py` and host verification |
| **Neuromorphic & Benchmark Stack** | `snnTorch 1.0.0`, `Tonic 1.7.0`, `NIR 1.0.8`, `NIRTorch 2.6`, `NeuroBench 2.4.0` (**Passed**) | Verified via `scripts/check_environment.py` and host verification |
| **Tracking & Config Stack** | `MLflow 3.18.0`, `PyYAML 6.0.4`, `Pydantic 2.14.4`, `python-dotenv 1.2.4` (**Passed**) | Verified via `scripts/check_environment.py` and host verification |
| **JupyterLab** | `jupyterlab 4.6.6` (**Failed on Host / Restricted**) | Top-level package exists (`4.6.6`), **but JupyterLab runtime/import fails on host because Windows Application Control blocks the `_zmq` DLL (`pyzmq`)** |
| **Git & `.gitignore`** | **Passed** | Local `.git` initialized; `git check-ignore -v` verified exclusions for `.venv/`, `.env`, `__pycache__/`, `mlruns/`, and `data/` |
| **Repository QA Suite** | **Passed (`5/5`)** | `python -m unittest discover -s tests -p "test_*.py" -v` -> `Ran 5 tests in 0.770s — OK` |

---

## 7. Hardware Access Preparation Status (Task 7)

- **Intel Loihi 2 (INRC):** Eligibility, RFP/proposal requirements, `lava-nc` / `lava-dl` / `lava-loihi` constraints, and Linux/WSL2 staging plan documented in [loihi2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/loihi2-access-requirements.md). **No application submitted.**
- **SpiNNaker2 (SpiNNcloud):** `py-spinnaker2`, Brian2 simulation fallback, official Docker deployment, and University of Manchester/SpiNNcloud pathway documented in [spinnaker2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/spinnaker2-access-requirements.md). **No account registered.**
- **Unified Pre-Submission Checklist:** [hardware-access-checklist.md](file:///d:/neuromorphic-representation-learning/docs/hardware/hardware-access-checklist.md).

---

## 8. Repository Structure & Reproducibility Arrangements (Tasks 8–9)

Repository layout matches the approved Phase 0 structure (`configs/`, `docs/phase-0/`, `docs/hardware/`, `research/{literature-review,gap-analysis,hypotheses}/`, `notebooks/`, `src/neuromorphic_learning/`, `tests/`, `experiments/`, `results/`, `references/`, `scripts/`). Reproducibility standards—seed policy (`42`, minimum 3 seeds), YAML config conventions (`configs/base.yaml`), dataset SHA-256/Tonic versioning, simulation-vs-silicon separation, and local MLflow logging—are formalized in [reproducibility.md](file:///d:/neuromorphic-representation-learning/docs/reproducibility.md).

---

## 9. Remaining Blockers, Risks & Mitigations

1. **Remaining Blocker (Interactive Notebooks Only): Windows Application Control Blocking `_zmq` DLL**
   - *Observed Impact:* `jupyterlab` (`4.6.6`) fails when loading the `_zmq` native DLL (`pyzmq`) under Windows Application Control policy on the host workstation.
   - *Impact Assessment:* **Does not block** Python script execution, PyTorch CUDA training, `snnTorch`/`Tonic`/`NeuroBench` pipelines, or `MLflow` tracking in `.venv`.
   - *Mitigations:* Run Phase 1+ workflows as modular `.py` scripts under `src/` and `scripts/` with `MLflow` + `Matplotlib`/`Seaborn` figure exports; optionally request IT/Windows Application Control allowlisting for `.venv\Lib\site-packages\zmq\*.pyd` / DLLs if interactive JupyterLab sessions are desired later.
2. **External Hardware Access Lead Times (Stream 3 / Phase 2+ Dependency)**
   - *Status:* SpiNNaker2 (`SpiNNcloud`) and Intel Loihi 2 (`INRC`) access not yet requested.
   - *Mitigation:* Confirm institutional access pathways with Dr Oliver Rhodes and Dr Luca Peres at the start of Phase 1 so onboarding runs in parallel with GPU representation experiments.
3. **Local Compute & Disk Constraints (`4 GiB` RTX 3050 Ti VRAM, `15.68 GiB` RAM, `20.47 GiB` free on `C:\`)**
   - *Mitigation:* Keep all datasets, Tonic caches, and MLflow artifacts on `D:\` (`184.74 GiB` free), keep local prototypes compact, and escalate large SSC/Gen1 sweeps to institutional GPU clusters.
4. **Windows-to-Linux Neuromorphic SDK Parity (`py-spinnaker2`, `lava-nc`)**
   - *Mitigation:* Validate WSL2/Docker locally outside the sandbox before Phase 2 hardware mapping.

---

## 10. Readiness Assessment for Phase 1

- **Scientific Readiness:** **Ready.** Literature review, 40-entry verified bibliography, gap matrix, problem statement, and testable hypotheses (`H1–H5`) are complete.
- **Software & GPU Compute Readiness:** **Ready (for script-based workflows).** `.venv` (`Python 3.10.0`) is fully provisioned with `PyTorch 2.6.0+cu124`, `snnTorch 1.0.0`, `Tonic 1.7.0`, `NIR 1.0.8`, `NIRTorch 2.6`, `NeuroBench 2.4.0`, and `MLflow 3.18.0`, with CUDA `12.4` and live tensor computation verified on the `NVIDIA GeForce RTX 3050 Ti Laptop GPU`. Only interactive JupyterLab usage remains blocked by Windows Application Control (`_zmq` DLL), which does not impede Phase 1 execution.
- **Recommendation:** **Phase 0 is complete and the project is ready to enter Phase 1 upon explicit user/PI approval**, using Python module/script workflows while initiating SpiNNaker2 / Loihi 2 access coordination in parallel.
