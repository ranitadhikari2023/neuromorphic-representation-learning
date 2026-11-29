# Initial Environment Audit — Phase 0

**Project:** Neuromorphic Representation Learning  
**Audit Date:** 2026-11-30  
**Workspace Path:** `D:\neuromorphic-representation-learning`  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Purpose and Scope

This document records the baseline state of the project workspace, operating system, version control configuration, Python runtime installations, installed libraries, hardware compute resources, and neuromorphic SDK availability prior to creating project files or configuring a development environment.

All entries reflect direct observations captured during the initial audit. Where a system query was restricted by the execution environment, that limitation is explicitly noted.

---

## 2. Project Directory Inspection

| Check | Observation |
|---|---|
| Target directory | `D:\neuromorphic-representation-learning` |
| Directory contents | Empty (0 files, 0 subdirectories prior to this audit document) |
| Existing Git repository | None (`git status` returned `fatal: not a git repository`) |
| Existing virtual environments | None inside project directory; `VIRTUAL_ENV`, `CONDA_PREFIX`, and `CONDA_DEFAULT_ENV` are unset |

---

## 3. Operating System and Storage

| Component | Observation |
|---|---|
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0 AMD64`) |
| System Drive (`C:\`) | 191.68 GiB total, 20.47 GiB free |
| Workspace Drive (`D:\`) | 283.28 GiB total, 184.74 GiB free |
| Virtualisation / Containers | `wsl.exe` and `docker` (`Docker version 29.9.3, build 5457199`) are present on PATH; `wsl -l -v` and Docker config read returned `Access is denied` under the sandboxed shell, so installed WSL distros and running Docker daemon state could not be verified |

**Storage Note:** `C:\` has only 20.47 GiB free, whereas `D:\` has 184.74 GiB free. Virtual environments, package caches (where configurable), and future neuromorphic datasets should reside on `D:\` rather than `C:\`.

---

## 4. Hardware Resources and GPU Availability

| Component | Observation |
|---|---|
| CPU | `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (16 logical processors; `Win32_Processor` name query unavailable via CIM in sandbox) |
| System RAM | 15.68 GiB total physical memory (5.97 GiB available at audit time) |
| GPU (`nvidia-smi`) | NVIDIA GeForce RTX 3050 (Laptop GPU, WDDM driver model), 4096 MiB VRAM |
| NVIDIA Driver / CUDA UMD | Driver `621.24`, CUDA UMD Version `13.5` |
| CUDA Toolkit (`nvcc`) | Not found on `PATH` (system CUDA compiler not installed; PyTorch CUDA wheels bundle runtime libraries independently) |

**Compute Assessment:** Local GPU acceleration (4 GiB VRAM) is viable for prototyping, unit tests, and small-to-medium sequence lengths, but constrained VRAM and 15.68 GiB system RAM will require careful batch sizing, gradient checkpointing/truncated BPTT where applicable, and eventual access to institutional HPC or neuromorphic cloud hardware for large-scale experiments.

---

## 5. Git Configuration

| Setting / Check | Observation |
|---|---|
| Git binary | `git version 2.56.0.windows.2` |
| Local `.git` directory | Not initialized in `D:\neuromorphic-representation-learning` |
| Global `user.name` | `Ranit Adhikari` |
| Global `user.email` | `ranit.adhikari.stu@gmail.com` |
| Global `init.defaultbranch` | `master` |
| Git LFS | Configured in global gitconfig (`git-lfs clean/smudge/filter-process`) |
| `core.autocrlf` | `true` |

---

## 6. Python Installations and Package Managers

| Tool / Runtime | Path / Version | Status & Notes |
|---|---|---|
| Default `python` | `C:\Users\ranit\AppData\Local\Programs\Python\Python314\python.exe` (Python `3.14.4`) | Active on PATH; bleeding-edge version with known ecosystem lag for PyTorch/neuromorphic wheels |
| Secondary `python` | `C:\Users\ranit\AppData\Local\Programs\Python\Python310\python.exe` (Python `3.10.0`) | Installed; not on default `python` PATH |
| `py` launcher | Reported `No installed Pythons found!` | Windows Python Launcher registry entries absent |
| Broken Chocolatey shim | `C:\ProgramData\chocolatey\bin\python3.14.exe` | Points to missing `c:\python314\python.exe` (triggers `uv` warning) |
| `uv` | `C:\Users\ranit\.local\bin\uv.exe` (`uv 0.12.23`) | Available; supports managing isolated Python versions (3.10–3.13) and `.venv` environments |
| `conda` | Not found | Not installed |

### Existing Global Packages Summary

- **Python 3.14.4 global environment:** Contains `numpy 2.5.3`, `scipy 1.18.1`, `pandas 3.0.6`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `transformers 5.19.0`, `huggingface_hub 1.33.0`, `langchain 1.4.3`, `fastapi 0.142.2`, `streamlit 1.65.0`. Does **not** contain `torch`, `seaborn`, `jupyterlab`, or any neuromorphic SDKs.
- **Python 3.10.0 global environment:** Contains `tensorflow 2.21.0`, `keras 3.12.1`, `jupyterlab 4.5.6`, `numpy 2.2.6`, `matplotlib 3.10.8`, `h5py 3.14.0`. Does **not** contain `torch`, `scipy`, `pandas`, `scikit-learn`, `seaborn`, or any neuromorphic SDKs.

---

## 7. Neuromorphic SDKs and Experiment Tracking Availability

Checked across both existing Python installations (`3.14.4` and `3.10.0`):

| Package / SDK | Python 3.14.4 | Python 3.10.0 | Notes |
|---|---|---|---|
| `torch` / `torchvision` / `torchaudio` | Not installed | Not installed | Must be installed in dedicated project `.venv` |
| `snntorch` | Not installed | Not installed | Candidate primary SNN framework |
| `norse` | Not installed | Not installed | Candidate SNN framework |
| `spikingjelly` | Not installed | Not installed | Candidate SNN framework |
| `tonic` | Not installed | Not installed | Neuromorphic dataset/transform library |
| `lava-nc` (Intel Loihi 2) | Not installed | Not installed | Requires compatibility & access check |
| `spinnaker2` / `py-spinnaker2` | Not installed | Not installed | Requires Linux/SpiNNcloud check |
| `mlflow` / `wandb` | Not installed | Not installed | Experiment tracking to be configured |

---

## 8. Key Findings & Immediate Recommendations

1. **Workspace Cleanliness:** The project directory is completely clean and uninitialized, allowing the Phase 0 structure and Git repository to be established cleanly from scratch without overwriting existing files.
2. **Python Version Mismatch:** System default `Python 3.14.4` is too new for stable PyTorch CUDA wheels and neuromorphic packages (`snntorch`, `spikingjelly`, `norse`, `tonic`). Creating an isolated project virtual environment via `uv` pinned to a PyTorch- and neuromorphic-compatible Python version (e.g., Python `3.11` or `3.12`, pending compatibility verification in Task 6) is essential.
3. **No Pre-installed Neuromorphic Toolchains:** Neither PyTorch nor any neuromorphic SDK is installed globally. All dependencies must be cleanly provisioned in a project-local `.venv`.
4. **Hardware Constraints:** Local RTX 3050 (4 GiB VRAM) and Windows 11 host OS mean local development will rely on CPU/CUDA PyTorch simulation, while Loihi 2 (Lava) and SpiNNaker2 (`py-spinnaker2` / SpiNNcloud) typically require Linux/remote cloud access and formal onboarding.
