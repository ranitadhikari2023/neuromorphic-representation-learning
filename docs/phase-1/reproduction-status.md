# Spiking SSM & Reference Reproduction Status Assessment

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 1 — Stage 5 Assessment  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Candidate Spiking SSM Investigation

We audited the Spiking State Space Model implementations identified in the Phase 0 literature review ([stream-2-sequence-modelling.md](file:///d:/neuromorphic-representation-learning/research/literature-review/stream-2-sequence-modelling.md)):

| Candidate | Paper & Authors | Official Public Code | License | Dependency & Windows/PyTorch 2.6 Compatibility | Phase 1 Reproduction / Integration Decision |
|---|---|---|---|---|---|
| **SpikingSSMs** (`SDN` + `SS4D`) | Shen et al. (*AAAI 2025*, arXiv:2408.14909) | Yes — `github.com/shenshuaijie/SDN` | **MIT License** | `SS4D` (`S4DKernel` + FFT conv) + `SDNNeuron` (TorchScript `mem_pred_d8k8_...pkl`) + `BPTTNueron` run natively on **PyTorch 2.6.0+cu124 CUDA on Windows** once `einops` is replaced with native PyTorch ops (`trainable_B=False` avoids external `state-spaces/s4`). | **Adapted & Verified (`SpikingSSMBaseline`)** — Reference implementation adaptation in [spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py). |
| **SPikE-SSM** | Zhong et al. (*IEEE TCDS 2026*, arXiv:2410.17268) | Shares `shenshuaijie/SDN` ecosystem | **MIT License** | Same `SDN` + `SS4D` core framework; full-scale LRA/WikiText-103 training schedules exceed 4 GB VRAM. | **Covered via `SDN` core adapter** for compact Phase 1 baselines; full LRA/WikiText-103 exact reproduction **Not Feasible on 4 GB VRAM**. |
| **P-SpikeSSM** | Bal & Sengupta (*ICLR 2025*, arXiv:2406.02923) | Yes — `github.com/NeuroCompLab-psu/PSpikeSSMs` | **MIT License** | Requires `pytorch-lightning==1.7.0`, `hydra-core`, `timm==0.5.4`, `torchtext`, `pykeops`, and custom C++/CUDA kernels (`extensions/kernels/setup.py`). Tested up to PyTorch `1.13.1`. **Blocked on local Windows host** because system `nvcc` CUDA compiler is absent and `pytorch-lightning==1.7.0` conflicts with the verified `PyTorch 2.6.0+cu124` `.venv`. | **Documented Limitation (Not Integrated)** — Cannot compile custom CUDA kernels or downgrade PyTorch without breaking Phase 0 `.venv`. |
| **Binary-S4D** | Stan & Rhodes (*Scientific Reports 2024*, arXiv:2401.00955) | No primary official Stan/Rhodes GitHub URL indexed in web audit | N/A | Mathematical formulation (diagonal S4D + post-convolution binary spiking + feature mixing) is clear, and structurally closely related to `SS4D` without SDN reset, but no verified official upstream checkpoint/repo was available for direct adaptation. | **Documented Limitation** — Not claimed as an exact reproduction; `SS4D` (`SpikingSSMBaseline`) serves as the verified Spiking SSM reference. |
| **S5 (Conventional ANN SSM)** | Smith, Warrington & Linderman (*ICLR 2023*) | Official JAX (`lindermanlab/S5`); PyTorch port (`i404788/s5-pytorch`, MPL-2.0) | **MPL-2.0** (`s5-pytorch`) / Apache-2.0 (`S5`) | `s5-pytorch` verified to run on PyTorch `2.6.0+cu124` CUDA; to keep `src/` license-uniform, we implemented a clean pure-PyTorch `S5Layer` with HiPPO-LegS init, ZOH discretization, and parallel prefix scan (`s5.py`). | **Implemented & Verified (`S5Baseline`)** — New baseline implementation following Smith et al. (2023). |

---

## 2. Classification of Phase 1 Experiments

- **SHD Multi-Seed Baselines (`GRUBaseline`, `TransformerBaseline`, `S5Baseline`, `RateCodedSNN`, `SpikingSSMBaseline`):** Classified as **New baseline experiments** (for ANN/SNN baselines) and **Reference implementation adaptation** (for `SpikingSSMBaseline`), all run under matched Phase 1 protocols (`3` seeds: `42, 43, 44`, `100` binary frames, 4 GB RTX 3050 Ti GPU).
  - **Formalized Phase 2 Hierarchy:** `SpikingSSMBaseline` (`SDN-SS4D`) is the **Primary Spiking Downstream Reference**, `S5Baseline` is the **Main Conventional ANN Reference**, `RateCodedSNN` is the **Sparse-Operation Reference** (explicitly rate/direct-spike coded, not an event tokenizer), and `TransformerBaseline` / `GRUBaseline` are conventional sequence comparison baselines.
- **Sequential MNIST Pilot / Multi-Seed Runs:** Classified as **New baseline / Protocol-adjusted experiments** (documenting exact epoch counts, sequence lengths, and any pilot subsetting or windowing explicitly).
- **Published LRA (16k Path-X) / WikiText-103 / SSC Full Sweeps:** **Deferred / Resource-Limited** on the 4 GB RTX 3050 Ti laptop GPU; documented transparently for institutional GPU cluster escalation in Phase 2+.

---

## 3. Preserved Phase 1 Limitations & Audit Notes

- **SHD Fixed-Window Control (`ToFrame(100)`):** Discards sub-bin ($\mu\text{s}$) spike timing; retained solely as the Phase 1 control condition alongside native raw SHD event access (`SHDDataset.read_raw_events`).
- **Front-End Bottleneck in `SpikingSSMBaseline`:** `73.05%` of SHD dense MACs (`8.96M / 12.26M`) originate in `Linear(700, 128)`, demonstrating why downstream spike sparsity alone does not establish end-to-end sparse computation.
- **No Physical Neuromorphic Silicon Measurements:** Loihi 2 and SpiNNaker2 hardware remain unprovisioned (`energy_measured.status == "unavailable"`); Horowitz 45nm CMOS numbers are analytical proxies only.
- **No Phase 2 Tokenizers Executed Yet:** Sigma-Delta, ALIF, BRF, and graded-spike tokenizers remain planned Phase 2 implementations (only standardized evaluation interfaces and benchmark protocol templates are prepared).
