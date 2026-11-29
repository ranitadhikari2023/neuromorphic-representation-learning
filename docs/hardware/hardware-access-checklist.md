# Neuromorphic Hardware Access Checklist — Phase 0

**Project:** Neuromorphic Representation Learning  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Policy:** No external accounts, registrations, or hardware applications may be submitted without explicit PI / user approval.

---

## 1. Current Hardware Access Status Summary

| Platform | Target Toolchain | Access Status | Local Verification Status | Blocking / Prerequisite Items |
|---|---|---|---|---|
| **Local GPU Workstation** | PyTorch CUDA (`cu124`) | **Available** (RTX 3050, 4 GB VRAM) | `nvidia-smi` verified (Driver 621.24, CUDA UMD 13.5); PyTorch not yet installed (offline sandbox) | User execution of PyTorch CUDA install outside sandbox |
| **SpiNNaker2 / SpiNNcloud** | `py-spinnaker2` + Docker / Brian2 | **Not Requested** (Preparation Complete) | Docker `29.9.3` & `wsl.exe` detected; daemon/WSL unverified in sandbox | Confirm Manchester / SpiNNcloud internal pathway with PIs; test Docker + Brian2 locally |
| **Intel Loihi 2 (INRC)** | `lava-nc`, `lava-dl`, `lava-loihi` | **Not Requested** (Preparation Complete) | Not installed (requires Linux/WSL2 & INRC membership for hardware SDK) | PI approval of INRC proposal; INRC RFP / `inrc_interest@intel.com` submission |

---

## 2. Pre-Submission Checklist (SpiNNaker2 / SpiNNcloud)

- [x] Literature architecture specs documented (`Gonzalez et al., 2024`; `Senk et al., 2025/2026`).
- [x] Software stack (`py-spinnaker2`, Brian2 fallback, NIR bridge, Docker) documented.
- [ ] Confirm with **Dr Oliver Rhodes / Dr Luca Peres** whether institutional University of Manchester / SpiNNcloud access already exists for this project.
- [ ] Verify WSL2 and Docker Desktop status on Windows 11 host outside sandbox (`wsl -l -v`, `docker info`).
- [ ] Test local `py-spinnaker2` simulation (`Brian2` backend) with a small `snnTorch → NIR` sanity test (in Phase 1/2, not Phase 0).
- [ ] Prepare formal SpiNNcloud allocation request (neuron/chip count, expected duration, NeuroBench metrics) and obtain PI sign-off before submission.

---

## 3. Pre-Submission Checklist (Intel Loihi 2 / INRC)

- [x] INRC eligibility, RFP/proposal requirements, and hardware specs (`128 NeuroCores`, SRAM, microcode, graded spikes) documented.
- [x] `lava-nc` / `lava-dl` / `lava-loihi` split and Python/Linux compatibility documented.
- [ ] Confirm institutional eligibility and whether an active Manchester INRC membership can sponsor researcher access.
- [ ] Finalize 1–2 page research proposal abstract connecting Stream 1 graded-spike tokenizers + Stream 2 spiking SSMs to Loihi 2 microcode.
- [ ] Obtain explicit user & PI approval prior to emailing `inrc_interest@intel.com` or submitting through the INRC portal.
- [ ] Once approved, configure isolated Linux/WSL2 environment (`lava-loihi`) and store credentials strictly in gitignored `.env` / local SSH config.

---

## 4. Security & Compliance Guardrails

- **Never commit** VPN configs, SSH keys, INRC tokens, `spinnaker2_network_config.yml` host secrets, or `.env` files to Git (`.gitignore` configured).
- **Never claim** physical hardware compatibility, energy consumption ($E_{\text{syn}}$), or real-time factor ($q_{\text{RTF}}$) until executed on actual silicon or explicitly labeled as simulation estimates.
