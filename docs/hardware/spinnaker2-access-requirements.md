# SpiNNaker2 & SpiNNcloud — Hardware Access & Toolchain Requirements

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Task 7 (Hardware Access Preparation)  
**Status:** Preparation Only — **No account registered and no allocation request submitted (pending user/PI approval).**

---

## 1. Epistemic Distinction: Verified vs. Unverified Details

| Category | Verified During Phase 0 | Requires Direct Confirmation During Onboarding |
|---|---|---|
| **Hardware Architecture** | SpiNNaker2 (`22nm` FDSOI `22FDX`, 153 ARM Cortex-M4F cores/chip, 19 MB on-chip SRAM, 2 GB external LPDDR4 DRAM, 64× 8/16-bit fixed-point MAC units + Exp/Log accelerators per core, ABB/DVFS; Gonzalez et al., 2024). | Exact board/rack allocation size (single-chip test board vs. 48-chip board vs. multi-board SpiNNcloud partition) available to the project. |
| **Software Stack** | `py-spinnaker2` (PyNN-inspired Python interface, integrates with `snnTorch` and `NIR`, includes **Brian2** local simulation fallback, and ships official Docker containers `spinnaker2/py-spinnaker2` requiring `SPINNAKER_CONFIG_PATH` / `/mnt/spinnaker/spinnaker2_network_config.yml` for physical boards). | Exact pinned container tag (`v0.6.0`/`v0.8.0`+ API alignment) matching the target SpiNNcloud cluster firmware. |
| **Access Channels** | Commercial/academic large-scale systems managed via **SpiNNcloud Systems** and academic host clusters (e.g., TU Dresden / GWDG HPC / HPI / University of Manchester collaborations). | Exact registration portal, grant/collaboration form, and institutional allocation pathway via Research Leads (Dr Oliver Rhodes & Dr Luca Peres). |

---

## 2. SpiNNaker2 / SpiNNcloud Access Requirements

1. **Institutional Collaboration / Cluster Account:**
   - Access to physical SpiNNaker2 boards or SpiNNcloud partitions typically requires an academic collaboration agreement, workshop/allocation onboarding, or host-cluster HPC credentials (e.g., TU Dresden / GWDG / Manchester SpiNNaker infrastructure).
   - Given the research leads' direct involvement in the SpiNNaker community (e.g., Senk et al., 2025/2026), internal Manchester/SpiNNcloud access pathways should be confirmed with **Dr Oliver Rhodes** and **Dr Luca Peres** prior to submitting any external request.
2. **Workload & Network Configuration Needs:**
   - Physical boards require Ethernet/UDP host configuration (`spinnaker2_network_config.yml`) mounted into the `py-spinnaker2` runtime or container.
   - Multi-chip runs must specify neuron/core budgets, expected spike-packet rates, and whether weights/states fit within the **19 MB on-chip SRAM** per chip or spill into **2 GB LPDDR4 DRAM**.

---

## 3. Software Stack & Local Development Plan

### Verified Features of `py-spinnaker2`
- **Documentation:** `https://spinnaker2.gitlab.io/` and `https://spinnaker2.gitlab.io/py-spinnaker2/`.
- **Simulation Fallback:** Supports local execution via **Brian2** when physical SpiNNaker2 boards are unreachable, enabling algorithm verification before hardware booking.
- **Framework Interoperability:** Supports `NIR` (`nirtorch`) and `snnTorch` workflows—aligning directly with our selection of **`snnTorch` + `NIR`** as the primary Phase 0/1 software stack.
- **Hardware Accelerators Relevant to Streams 1 & 2:**
  - **8/16-bit Fixed-Point MAC Arrays (64 MACs/core, 29-bit accumulator):** Naturally suited to quantized front-end spatio-temporal embedding projections.
  - **Fixed-Point Exp/Log Accelerators:** Naturally suited to diagonal SSM decay factors (`exp(A Δt)`) and LIF/ALIF membrane updates.

### Windows Host Constraints & Staged Installation Plan
- **Windows 11 Limitation:** `py-spinnaker2` targets Linux environments and distributes official Docker images (`spinnaker2/py-spinnaker2`). During our initial audit, `docker --version` (`29.9.3`) and `wsl.exe` were present on the Windows host, though sandbox restrictions prevented inspecting WSL distros or Docker daemon config (`Access is denied`).
- **Staged Plan (Do Not Execute Until Hardware Onboarding / Phase 2):**
  1. Verify WSL2 Ubuntu + Docker Desktop functionality outside the sandbox on the host workstation.
  2. Pull and test the official `spinnaker2/py-spinnaker2` Docker image locally using the Brian2 simulation backend.
  3. Validate `snnTorch → NIR → py-spinnaker2` conversion on small quantized prototypes before requesting SpiNNcloud board time.
