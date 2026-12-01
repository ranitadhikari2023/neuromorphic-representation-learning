# Neuromorphic Representation Learning

**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Current Phase:** Phase 1 Completed — Baselines, Metrics & Phase 2 Tokenizer Evaluation Readiness  
**Repository Status:** Phase 0 foundations and Phase 1 multi-seed baselines, standardized metrics, NeuroBench 2.4.0 integration, and MLflow tracking completed; Phase 2 spatio-temporal tokenizer evaluation protocol and interfaces ready (Phase 2 tokenizer algorithms not yet implemented).

---

## 1. Research Motivation

Mainstream deep learning relies on an established representation pipeline:

```text
Raw Data  ──►  Tokenisation / Embedding  ──►  Token Sequence  ──►  Transformer / SSM
```

Neuromorphic sensors—such as Dynamic Vision Sensors (DVS) and silicon cochleas—instead produce **sparse, asynchronous spike events** at microsecond resolution. Today, the neuromorphic community lacks a standard, hardware-compatible front-end capable of converting raw asynchronous spike events into meaningful spatio-temporal token embeddings for downstream sequence modelling. Current workflows either collapse events into fixed-window dense frames (losing fine timing and sparsity) or feed raw microsecond steps directly into SNNs (triggering prohibitive $O(T)$ BPTT bottlenecks).

This project investigates the **three-level bridge**:
1. **Individual asynchronous spike events** ($\mu\text{s}$ scale),
2. **Meaningful spatio-temporal token embeddings** (adaptive / event-driven intermediate scale), and
3. **Long-range neuromorphic sequence modelling** (energy-efficient edge intelligence).

---

## 2. Three Research Streams

- **Stream 1 — Spatio-Temporal Feature Extraction and Embeddings:** Investigate how adaptive spiking dynamics (ALIF, Balanced Resonate-and-Fire), sigma-delta / residual triggers, and learnable temporal kernels transform raw spike streams into compact spatio-temporal tokens without fixed-window information loss.
- **Stream 2 — Neuromorphic Sequence Modelling:** Investigate spiking State Space Models (e.g., Binary-S4D, variable-$\Delta t$ S5, SpikingSSMs), Spiking Transformers, and learning paradigms (surrogate-gradient BPTT, `e-prop`, and free-energy / predictive-coding local learning) over long temporal sequences.
- **Stream 3 — Neuromorphic Hardware Validation & Co-Design:** Enforce real hardware constraints (on-chip SRAM budgets, 8/16-bit fixed-point arithmetic, Network-on-Chip packet traffic, graded spikes) targeting **SpiNNaker2** and **Intel Loihi 2**, evaluated via **NeuroBench** (Yik et al., 2025) and full-density hardware benchmarking principles (Senk et al., 2025/2026).

---

## 3. Phase 0 Objectives & Current Status

| Phase 0 Task | Status | Notes / Primary Artifact |
|---|---|---|
| Task 1: Initial Environment Audit | Completed | [initial-environment-audit.md](file:///d:/neuromorphic-representation-learning/docs/phase-0/initial-environment-audit.md) |
| Task 2: Systematic Literature Review | Completed | [research/literature-review/README.md](file:///d:/neuromorphic-representation-learning/research/literature-review/README.md) & [master-bibliography.bib](file:///d:/neuromorphic-representation-learning/research/literature-review/master-bibliography.bib) |
| Task 3: Research Gap Analysis Matrix | Completed | [research-gap-matrix.md](file:///d:/neuromorphic-representation-learning/research/gap-analysis/research-gap-matrix.md) |
| Task 4: Research Problem Statement | Completed | [problem-statement.md](file:///d:/neuromorphic-representation-learning/research/problem-statement.md) |
| Task 5: Testable Research Hypotheses | Completed | [testable-hypotheses.md](file:///d:/neuromorphic-representation-learning/research/hypotheses/testable-hypotheses.md) |
| Task 6: Development Environment Setup | Partially Completed | Local Python `3.10.0` `.venv` fallback & config files created; online PyTorch/snnTorch/Tonic/MLflow install blocked in offline sandbox (manual command below) |
| Task 7: Hardware Access Preparation | Completed (Prep Only) | [hardware-access-checklist.md](file:///d:/neuromorphic-representation-learning/docs/hardware/hardware-access-checklist.md) (no applications submitted) |
| Task 8: Repository Structure & Git Init | Completed | Directory tree, `.gitignore`, `pyproject.toml`, local `.git` initialized |
| Task 9: Documentation & Reproducibility | Completed | This `README.md` & [reproducibility.md](file:///d:/neuromorphic-representation-learning/docs/reproducibility.md) |
| Task 10: Quality Assurance & Final Report | Completed (Offline Scope) | Offline QA tests run; see [phase-0-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-0/phase-0-completion-report.md) |

---

## 4. Repository Structure

```text
neuromorphic-representation-learning/
├── configs/                        # Declarative YAML experiment configs (base.yaml template)
├── docs/
│   ├── hardware/                   # Loihi 2 (INRC) & SpiNNaker2 (SpiNNcloud) access prep
│   ├── phase-0/                    # Environment audit & Phase 0 completion report
│   └── reproducibility.md          # Seed, versioning, config, and logging policy
├── experiments/                    # Runtime logs/checkpoints (gitignored except .gitkeep)
├── notebooks/                      # Exploratory Jupyter notebooks
├── references/                     # Local datasheet / reference guidance
├── research/
│   ├── gap-analysis/               # Method × Task × Hardware gap matrix
│   ├── hypotheses/                 # Falsifiable hypotheses H1–H5
│   ├── literature-review/          # Stream 1–3 reviews, neuron/learning/benchmark reviews, .bib
│   └── problem-statement.md        # Literature-grounded research problem statement
├── results/                        # Generated plots/tables (gitignored except .gitkeep)
├── scripts/                        # Diagnostic utilities (check_environment.py)
├── src/neuromorphic_learning/      # Python package root (Phase 0 placeholder only)
├── tests/                          # Phase 0 QA tests (test_phase0_qa.py)
├── .env.example                    # Environment variable template (copy to .env locally)
├── .gitignore                      # Excludes .venv, secrets, data, mlruns, checkpoints
├── pyproject.toml                  # Package metadata, optional SNN extras, pytest/ruff/mypy
├── requirements.txt                # Core scientific, PyTorch, snnTorch, Tonic, MLflow deps
└── requirements-dev.txt            # Testing, linting, and type-checking tools
```

---

## 5. Environment Setup & Dependency Installation

### Framework Selection Rationale
- **Python Target:** **Python 3.11** (recommended across PyTorch 2.x CUDA wheels, `snnTorch`, `Tonic` [3.10–3.12], `MLflow`, and `NeuroBench`). **Python 3.14.4** (system default) is excluded due to wheel incompatibility. Because Python 3.11 was not locally installed and sandbox policy blocks network downloads, a local **Python 3.10.0** `.venv` fallback was created and verified during Phase 0.
- **Primary SNN Framework:** **`snnTorch`** — pure-PyTorch `nn.Module` integration requiring no Windows `nvcc` C++/CUDA compilation, native compatibility with `Tonic`, and exportability via **NIR** (`nir` / `nirtorch`) toward `py-spinnaker2`. Optional frameworks (`spikingjelly`, `norse`) are isolated as optional extras in [pyproject.toml](file:///d:/neuromorphic-representation-learning/pyproject.toml).
- **Event Data Library:** **`tonic`** (PyTorch `DataLoader` compatible; Python 3.10–3.12).
- **Experiment Tracking:** **`mlflow`** (offline-capable local file/SQLite tracking with zero external credentials required).

### Completing Package Installation (Outside Offline Sandbox)

Run the following commands from `D:\neuromorphic-representation-learning` in a standard networked PowerShell terminal:

```powershell
# Option A (Recommended): Upgrade .venv to Python 3.11 via uv once networked
uv venv .venv --python 3.11 --clear
.\.venv\Scripts\Activate.ps1

# Option B: Keep the verified Python 3.10.0 fallback .venv already created
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel

# 1. Install CUDA-enabled PyTorch FIRST (RTX 3050 GPU, Driver 621.24 / CUDA UMD 13.5)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Verify PyTorch & CUDA availability
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

# 3. Install core & dev dependencies + editable project package
pip install -r requirements-dev.txt
pip install -e . --no-deps

# 4. Run full environment verification
python scripts\check_environment.py
```

---

## 6. Hardware Access Status

- **Local Workstation GPU:** NVIDIA GeForce RTX 3050 (4096 MiB VRAM, Driver 621.24) present; PyTorch CUDA runtime verification pending networked install above.
- **SpiNNaker2 / SpiNNcloud:** Access requirements and `py-spinnaker2` Docker/Brian2 workflow documented in [spinnaker2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/spinnaker2-access-requirements.md); **no account registered** pending PI confirmation.
- **Intel Loihi 2 (INRC):** Eligibility, proposal template, and `lava-nc` / `lava-loihi` constraints documented in [loihi2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/loihi2-access-requirements.md); **no application submitted** pending PI/user approval.

---

## 7. Key Research Documentation

- [Problem Statement](file:///d:/neuromorphic-representation-learning/research/problem-statement.md)
- [Research Gap Matrix](file:///d:/neuromorphic-representation-learning/research/gap-analysis/research-gap-matrix.md)
- [Testable Hypotheses (H1–H5)](file:///d:/neuromorphic-representation-learning/research/hypotheses/testable-hypotheses.md)
- [Consolidated Literature Review & Comparison Table](file:///d:/neuromorphic-representation-learning/research/literature-review/README.md)
- [Reproducibility & Experiment Management Guide](file:///d:/neuromorphic-representation-learning/docs/reproducibility.md)
- [Phase 0 Completion Report](file:///d:/neuromorphic-representation-learning/docs/phase-0/phase-0-completion-report.md)
- [Phase 1 Completion Report](file:///d:/neuromorphic-representation-learning/docs/phase-1/phase-1-completion-report.md)
- [Phase 1 Baseline Architectures & Hierarchy](file:///d:/neuromorphic-representation-learning/docs/phase-1/baseline-architectures.md)
- [Phase 1 Standardized Metrics & NeuroBench Methodology](file:///d:/neuromorphic-representation-learning/docs/phase-1/metrics-methodology.md)
- [Phase 2 Benchmark Protocol (Tokenizer Evaluation Readiness)](file:///d:/neuromorphic-representation-learning/docs/phase-2/benchmark-protocol.md)
