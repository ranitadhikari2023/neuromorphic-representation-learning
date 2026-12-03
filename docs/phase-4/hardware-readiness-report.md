# Phase 4 Hardware Readiness Report (WP4.0 / HV-01)

**Project:** Neuromorphic Representation Learning  
**Experiment:** `HV-01` — Hardware Environment & SDK Readiness  
**Audit Date:** 2026-12-03  
**Evidence Artifacts:** [env_audit.json](../../env_audit.json), [hv01_env_audit.json](../../results/phase-4/aggregated/hv01_env_audit.json), [requirements-hw.txt](../../requirements-hw.txt), [requirements-lock.txt](../../requirements-lock.txt)

---

## 1. Host Compute Environment (Verified)

| Resource | Verified Specification | Status |
|---|---|---|
| **Operating System** | `Windows-10-10.0.26300-SP0` (Windows 11 host) | **VERIFIED** |
| **CPU** | `12th Gen Intel(R) Core(TM) i7-12650H` (`16` logical processors) | **VERIFIED** |
| **System RAM** | `16,831,729,664` bytes (`~15.68 GiB`) | **VERIFIED** |
| **GPU** | `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4,294,443,008` bytes / `4 GiB` VRAM, Driver `621.47`, CUDA `12.4`) | **VERIFIED** |
| **GPU Telemetry** | `nvidia-smi --query-gpu=power.draw,temperature.gpu` operational (`11.64 W` idle at `45.25 °C`; `power.limit` N/A on laptop VBIOS) | **VERIFIED** (Host baseline only) |
| **Python & PyTorch** | `Python 3.10.0` (`.venv`), `torch 2.6.0+cu124`, `snntorch 1.0.0`, `tonic 1.7.0`, `nir 1.0.8`, `nirtorch 2.6`, `neurobench 2.4.0`, `mlflow 3.18.0` | **VERIFIED** |

---

## 2. Neuromorphic SDK & Simulator Readiness

| Platform / Package | Installation Status | Simulation Status | Physical Hardware Status | Blocker / Next Action |
|---|---|---|---|---|
| **NIR / NIRTorch** (`nir 1.0.8`, `nirtorch 2.6`) | **Installed** in `.venv` | Structural graph export verified for `Affine`/`Input`/`Output` | N/A | Stock NIR lacks `VariableDtSpikingSSM` complex $\exp(A\Delta t_k)$, `LayerNorm`, and `GLU` ops |
| **Intel Loihi 2 (`lava-nc`, `lava-dl`)** | **Not Installed** | **NOT READY** (`No module named 'lava'`) | **BLOCKED (`lava-loihi` absent)** | Requires isolated Linux/WSL2 Python env for `lava-nc`/`lava-dl`; **INRC approval** required for `lava-loihi` |
| **SpiNNaker2 (`py-spinnaker2`, `brian2`)** | **Not Installed** | **NOT READY** (`No module named 'spinnaker2'`, `No module named 'brian2'`) | **BLOCKED (board/config absent)** | Requires official `spinnaker2/py-spinnaker2` Linux Docker container (`WSL2`/`Docker Desktop`) + institutional **SpiNNcloud/Manchester** allocation |

### Virtualization / Container Inspection
- `docker --version` returned `Docker version 29.9.3, build 5457199`.
- `docker info` failed inside the terminal sandbox (`open C:\Users\ranit\.docker\config.json: Access is denied`, `permission denied while trying to connect to the docker API at npipe:////./pipe/docker_engine`).
- `wsl --status` and `wsl -l -v` failed inside the terminal sandbox (`Wsl/E_ACCESSDENIED`).
- Consequently, Docker daemon and WSL2 distro state remain **UNVERIFIED IN SANDBOX** and must be tested directly on the Windows host outside the sandbox when provisioning the isolated Linux SDK containers (`requirements-hw.txt`).

---

## 3. Physical Hardware Access & Institutional Approvals

| Platform | Pathway | Request / Provision Status | Missing Credentials / Approvals |
|---|---|---|---|
| **Intel Loihi 2** | Intel Neuromorphic Research Community (INRC) | **NOT REQUESTED / PENDING** | PI sponsorship (Dr Oliver Rhodes / Dr Luca Peres), INRC proposal submission, `lava-loihi` private repo access, SSH/VPN cloud credentials |
| **SpiNNaker2** | University of Manchester / SpiNNcloud | **NOT REQUESTED / PENDING** | PI confirmation of internal Manchester/SpiNNcloud allocation, `spinnaker2_network_config.yml` board IP/UDP routing config, PMIC telemetry documentation |

*No hardware access has been claimed as requested or granted.*

---

## 4. Gate `P4-HV0` Readiness Assessment

- **Software & Host Baseline Readiness:** **READY** (`.venv` verified, SHD CSR cache verified, Stage A / `HV-11` / Stage B bit-accurate fixed-point conversion executable immediately).
- **Tier 2–3 External SDK Simulation (`Lava` / `py-spinnaker2` / `Brian2`):** **BLOCKED** pending isolated Linux/WSL2/Docker container provisioning outside sandbox.
- **Tier 4–5 Physical Silicon Execution (`Loihi 2` / `SpiNNaker2`):** **BLOCKED (REQUIRES HARDWARE ACCESS)**.
