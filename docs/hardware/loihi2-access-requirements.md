# Intel Loihi 2 — Hardware Access & Toolchain Requirements

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 0 — Task 7 (Hardware Access Preparation)  
**Status:** Preparation Only — **No application submitted and no Intel contact initiated (pending user/PI approval).**

---

## 1. Epistemic Distinction: Verified vs. Unverified Details

| Category | Verified During Phase 0 | Requires Direct Confirmation During Onboarding |
|---|---|---|
| **Programme** | Intel Neuromorphic Research Community (INRC) gates physical and cloud access to Intel Loihi 2 hardware (`Intel 4`, 128 NeuroCores, programmable microcode, up to 32-bit graded spikes; Orchard et al., 2022). | Current open RFP / academic cycle dates, specific cloud partition quotas, and institutional NDA/SLA terms. |
| **Eligibility** | Open to accredited universities, government research laboratories, and enterprise research organizations with demonstrated neuromorphic / SNN research alignment. | Specific institutional sign-off requirements (e.g., University of Manchester / PI sponsorship under Dr Oliver Rhodes / Dr Luca Peres). |
| **Application Channel** | Formal proposal / RFP submission or direct inquiry via Intel's neuromorphic research channel (`inrc_interest@intel.com`). | Exact current web portal URL or updated submission form fields for the active cycle. |
| **Software Stack** | Open-source **Lava** framework (`lava-nc`, `lava-dl` for SLAYER, `lava-optimization`), typically targeting Python 3.8–3.10+ on Linux with C/C++/CUDA simulation components; Loihi 2 hardware extensions (`lava-loihi`) are restricted to INRC members. | Exact current `lava` / `lava-loihi` version compatibility with Python 3.10 vs. 3.11 and Windows WSL2 vs. remote Linux cloud nodes. |

---

## 2. Intel Neuromorphic Research Community (INRC) Application Requirements

Based on published INRC guidance, a typical access proposal should prepare:

1. **Applicant & Institutional Profile:**
   - Principal Investigator (Dr Oliver Rhodes / Dr Luca Peres) and student/researcher affiliations.
   - Accredited academic/research institution credentials and institutional legal contact (for any hardware/IP agreements if required).
2. **Research Abstract & Scientific Objectives:**
   - Clear summary of the missing front-end problem: asynchronous spatio-temporal tokenization + spiking sequence modelling (Stream 1 & Stream 2).
   - Explicit justification for why Loihi 2 architectural features (**graded spikes**, **programmable neuron microcode**, **asynchronous NoC**, **on-chip SRAM**) are uniquely required over GPUs.
3. **Workload Sizing & Resource Estimate:**
   - Estimated neuron/synapse footprint per chip (target $\le 10^5$–$10^6$ neurons and $\le 120\text{M}$ synapses per Loihi 2 chip to stay inside on-chip SRAM).
   - Expected dataset benchmarks (e.g., SHD, SSC, DVS128 Gesture, NeuroBench workloads).
4. **Expected Deliverables & Timeline:**
   - Planned NeuroBench Algorithm & System Track benchmarks (latency, energy/inference, $q_{\text{RTF}}$, $E_{\text{syn}}$) and target peer-reviewed publication outputs.

---

## 3. Lava Software Framework & Local Preparation Plan

### Verified Constraints
- **Core Open-Source Packages:** `lava-nc`, `lava-dl` (SLAYER backpropagation & Loihi-compatible quantization), and `lava-optimization` are open-source via `github.com/lava-nc`.
- **Proprietary Hardware Backend (`lava-loihi`):** Physical Loihi 2 compilation, microcode programming, and cloud board execution require private INRC repository/package access (`lava-loihi` / Loihi 2 SDK).
- **Windows Host Limitation:** Local host runs Windows 11 (`x86_64`), whereas Loihi 2 cloud execution and `lava-loihi` toolchains target Linux (`x86_64`). Moreover, `lava-nc` was **not** installed during Phase 0 because PyTorch/snnTorch are prioritized first and `lava-nc` requires Linux/WSL2 compatibility verification and PyPI access.

### Staged Installation Plan (Do Not Execute Until Phase 1/2 & User Approval)
1. **Local Pre-Validation (Optional Simulation Only):** Provision a separate Linux WSL2 or isolated Python 3.10 environment (`venv-lava`) so `lava-nc` / `lava-dl` dependency pins never conflict with the primary `snnTorch` + `PyTorch 2.x` environment.
2. **NIR Bridge:** Export trained PyTorch/`snnTorch` prototypes via `nir` / `nirtorch` (Pedersen et al., 2024) or re-train quantized fixed-point variants in `lava-dl` once INRC onboarding is approved.
3. **INRC Cloud Access:** Configure SSH/VPN and remote partition variables via local `.env` (never committed to Git).

---

## 4. Draft Proposal Summary (Ready for PI Review)

> *Draft note only — do not submit without PI and user approval.*  
> **Proposed Title:** *Hardware-Aware Spatio-Temporal Tokenisation and Spiking State Space Sequence Modelling on Loihi 2*  
> **Focus:** Evaluate how event-driven graded-spike spatio-temporal tokenizers and microcode-implemented diagonal/resonant spiking SSM layers execute on Loihi 2 SRAM/NoC budgets under NeuroBench System Track energy and latency metrics.
