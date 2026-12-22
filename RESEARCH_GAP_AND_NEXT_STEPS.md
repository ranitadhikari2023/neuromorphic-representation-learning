# Research Gaps and Recommended Next Steps

**Repository:** `ranitadhikari2023/neuromorphic-representation-learning` | **Canonical Status:** [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md) | **Last Verified Date:** 2026-12-22 | **Baseline Commit:** `63245b2` *(1 commit ahead of `ab5352e`)*

> **Epistemic Scope:** Phases 0–3 are completed on Spiking Heidelberg Digits (`SHD`, plus `sMNIST`), Phase 4 is verified through Tier 1–3 software fixed-point emulation, analytical multi-core mapping, and host CPU/GPU telemetry, and **Phase 4.1 Waves 0–4 are COMPLETE**—including 3-seed cross-modal validation and fixed-point emulation (`HV-12`, software-only scope) on `N-MNIST` (`98.13% ± 0.09%`), `DVS128 Gesture` (`76.01% ± 1.53%`; **all test samples saturate `max_tokens=128` at `threshold=24.0`, truncating late-gesture events**), and `SSC` (`77.95% ± 0.42%`). **Levels 1–3 (Software, Cross-Modal, Fixed-Point Emulation) are ESTABLISHED; Levels 4–6 (Compiled Implementation, Neuromorphic Simulator, Physical Silicon) remain UNVERIFIED.**

---

## 0. Research Gap Classification & Hypothesis Reassessment (Post-Wave 4)

### Completed with Wave 4 Evidence
- Cross-modal software validation on three additional event modalities (`N-MNIST`, `DVS128 Gesture`, `SSC`).
- Three-seed (`42, 43, 44`) `ARCH-01` (`VariableDtSpikingSSM`, `Dirac + graded_8bit + QAT`) evaluation across `N-MNIST`, `DVS128 Gesture`, and `SSC`.
- Fixed-point software-emulation evaluation (`SpiNNaker2 INT8w/INT16s` and `Loihi 2 INT8w/24-bit`, `log1p_lut@256`) across all three modalities.
- Cross-modal accuracy-retention comparison (`99.34%–100.00%` retention across all 9 runs; see [cross_modal_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wave-4/cross_modal_comparison.csv)).
- Modality-specific data pipeline and tokenizer integration (`NMNISTRawEventDataset`, `DVSGestureRawEventDataset` + `SpatialPatchEventTokenizer`, `SSCRawEventDataset` CSR fix).

### Partially Resolved / Requiring Further Investigation
- Generality of event-to-token representations across modalities (`SigmaDeltaTokenizer` vs. `SpatialPatchEventTokenizer` require modality-specific configuration rather than a single universal tokenizer).
- Modality-dependent token generation and sequence-length behavior (`31.97` tokens on `N-MNIST`, `62.76` on `SSC`, `128.00` capped on `DVS128 Gesture`).
- Temporal information preservation under token caps and **DVS128 Gesture token saturation** (`threshold=24.0` saturates `max_tokens=128` on all samples).
- Generalization beyond the currently tested datasets (`LRA` `sCIFAR`/`ListOps`, `CharLevelLanguageDataset` / `WikiText-2`).
- Robustness under different temporal scales and event rates (`WP3.2` speed invariance evaluated on SHD only) and cross-modal model–tokenizer co-design.

### Still Hardware-Dependent (Unverified Levels 4–6)
- Actual `SpiNNaker2` compilation and deployment validation; actual `Loihi 2` SDK and execution validation.
- Neuromorphic simulator validation (`py-spinnaker2`, `lava-nc`, `brian2`) where supported.
- Device-side recurrent-state correctness, physical inference latency ($q_{\text{RTF}}$), physical power and energy ($E_{\text{syn}}$), SRAM/routing/core-allocation validation, and host-versus-device energy separation.

### Hardware-Readiness Classification

| Level | Evidence Category | Wave 4 Status |
|---|---|---|
| **Level 1** | Software validation | **ESTABLISHED** |
| **Level 2** | Cross-modal validation | **ESTABLISHED** |
| **Level 3** | Fixed-point software emulation | **ESTABLISHED** |
| **Level 4** | Compiled implementation validation | **UNVERIFIED** |
| **Level 5** | Neuromorphic simulator validation | **UNVERIFIED** |
| **Level 6** | Physical silicon validation | **UNVERIFIED** |

### Hypothesis Reassessment (`H1–H5`)
- **H1 (Temporal Representation Fidelity) & H2 (Event-Driven Sparsity Pareto):** Fixed-window binning (`ToFrame`) comparison for **H1 is established on `SHD` only** (`SigmaDelta K=100` `86.70% ± 0.98%` vs. `FixedFrameControl` `79.87% ± 1.22%`). Wave 4 contains **no fixed-window binning baseline** for `N-MNIST`, `DVS128 Gesture`, or `SSC`; it establishes transfer of `ARCH-01` across event modalities with modality-specific event-driven tokenizers (`N-MNIST` `98.13%` at `31.97` tokens; `DVS128 Gesture` `76.01%` **capped at `128.00` tokens**; `SSC` `77.95%` at `62.76` tokens).
- **H3 (Spiking SSMs for Long-Range Sequences):** Strengthened on `sMNIST T=784` (`95.42%`), `SHD K=512` (`99.57%` FXP retention; `99.34%` on `L>=512`), and `SSC` (`77.95% ± 0.42%`); `LRA`/language remain pending.
- **H4 (Free-Energy Local Learning):** Refuted for supervised parity (`SG-BPTT`/`TBPTT` remain primary; `WP2.3` confirmed `10.91 pp` matched-architecture `e-prop` gap); unchanged by Wave 4.
- **H5 (Hardware-Aware Co-Design):** Software fixed-point retention (`>= 95%` target) exceeded on all 4 event modalities (`99.92%–100.49%` on `SHD`, `99.99%–100.00%` on `N-MNIST`, `99.92%–99.95%` on `SSC`, **`99.34% ± 0.57%` on `DVS128 Gesture`**); physical silicon $E_{\text{syn}}$ and $q_{\text{RTF}}$ remain unverified.

---

## 1. Prioritised Research & Engineering Gaps

### Critical Priority

1. **Zero Physical Neuromorphic Hardware Execution or Silicon Telemetry (`HV-02`–`HV-10` Tier 4–5)**
   - **Evidence:** [hardware-readiness-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/hardware-readiness-report.md) & [phase-4-hardware-validation-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-hardware-validation-report.md) (local artifacts `results/phase-4/loihi2/physical/physical_access_status.json`, `results/phase-4/spinnaker2/physical/physical_access_status.json`, `results/phase-4/aggregated/hv09_energy_report.json`). INRC (Loihi 2) and SpiNNcloud/Manchester (SpiNNaker2) access have never been requested.
   - **Consequences:** All power/energy claims rely on Horowitz `45 nm` compute-only proxies (`5.89–30.49 µJ`, excluding SRAM/DRAM/NoC/leakage) or host laptop RTX 3050 Ti board telemetry (`40.35–155.14 mJ`); real silicon $E_{\text{syn}}$, $q_{\text{RTF}}$, NoC congestion, and edge power remain **UNVERIFIED**.
   - **Recommended Action:** Obtain PI sign-off and submit INRC and SpiNNcloud access requests per [hardware-access-checklist.md](file:///d:/neuromorphic-representation-learning/docs/hardware/hardware-access-checklist.md); once granted, deploy the `HV-02` tiny probe first, then `ARCH-01` and `ARCH-02`, capturing board/chip power and end-to-end latency.

2. **Absent External Neuromorphic SDKs & Compiler Verification (`Lava`, `py-spinnaker2`, `Brian2`)**
   - **Evidence:** [env_audit.json](file:///d:/neuromorphic-representation-learning/env_audit.json), [platform_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/platform_adapter.py), and [early-hardware-probe-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/early-hardware-probe-report.md) (local template `results/phase-4/spinnaker2/simulation/var_dt_ssm_spinnaker2_kernel.c`). `lava`, `spinnaker2`, and `brian2` are absent from `.venv`; `docker info` / `wsl` failed (`Access is denied`) in sandbox; the C kernel is an uncompiled 36-line inner-loop template; stock `NIR 1.0.8` exports only 4 static nodes (`Input -> Affine(encoder) -> Affine(classifier) -> Output`).
   - **Consequences:** Analytical core counts (`11` SpiNNaker2 ARM cores / `7` Loihi 2 NeuroCores), axon-table/microcode instruction limits, and Lakemont/ARM offload costs remain uncompiled analytical estimates rather than cycle-accurate simulator telemetry.
   - **Recommended Action:** On host outside sandbox, verify WSL2 + Docker Desktop, pull `spinnaker2/py-spinnaker2`, provision isolated `lava-nc`/`lava-dl` Linux environment per [requirements-hw.txt](file:///d:/neuromorphic-representation-learning/requirements-hw.txt), and compile/simulate the `HV-02` probe end-to-end.

3. **Cross-Modal Generalization (`N-MNIST`, `DVS128 Gesture`, `SSC` Complete in Wave 4; DVS128 Token-Cap & `LRA`/Language Pending)**
   - **Evidence:** [wave-4-cross-modal-results.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-cross-modal-results.md) & [wave-4-final-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-final-report.md) (local artifacts `results/phase-4.1/wave-4/cross_modal_comparison.csv`). Wave 4 acquired and verified all three target datasets (`N-MNIST`, `DVS128 Gesture`, `SSC`) and completed 3-seed `ARCH-01` training plus `SpiNNaker2 INT8w/INT16s` and `Loihi 2 INT8w/24-bit` fixed-point emulation: `N-MNIST` (`98.13% ± 0.09%`, `99.99% ± 0.03%` SP2 / `100.00% ± 0.02%` L2 retention), `DVS128 Gesture` (`76.01% ± 1.53%`, `99.34% ± 0.57%` retention), and `SSC` (`77.95% ± 0.42%`, `99.92%` SP2 / `99.95%` L2 retention).
   - **Consequences:** Cross-modal software and fixed-point emulation evidence (Levels 1–3) is established across 4 event datasets (`SHD`, `N-MNIST`, `DVS128 Gesture`, `SSC`). However, on `DVS128 Gesture`, `SpatialPatchEventTokenizer` at `threshold=24.0` saturates `max_tokens=128` (`128.00` mean tokens) on all samples, and `LRA`/`Char-LM` remain untrained.
   - **Recommended Action:** Sweep `DVS128 Gesture` `SpatialPatchEventTokenizer` `threshold`/`max_tokens` to eliminate 128-token truncation, and execute `LRA`/`Char-LM` benchmarks.

### High Priority

4. **Host Tokenization Latency Bottleneck (CPU-1T Resolved in `WP2.1`; CUDA Pending) & Uncompiled Non-Spiking Ops (`LayerNorm`/`GLU` Resolved in `WP3.4`)**
   - **Evidence:** [phase-4-execution-log.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-execution-log.md), [wp2-1-host-tokenization-bottleneck.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wp2-1-host-tokenization-bottleneck.md), [algorithm-hardware-codesign-guidelines.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/algorithm-hardware-codesign-guidelines.md), & [wp3_4_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-4-layernorm-glu-alternatives/reports/wp3_4_completion_report.md). In historical `HV-08` (`_forward_vectorized`, $B=1$), `ARCH-01` `T_tok / T_e2e` was `74.3%` (`18.26/24.58 ms`, CPU-1T) and `83.6%` (`70.13/83.90 ms`, CUDA); `ARCH-02` CUDA reached `90.8%` median / `91.4%` mean (`85.97/94.72 ms`); all `HV-08` `B=1` configs spanned `60.9%–93.7%`. `WP2.1` CSR `SigmaDeltaTokenizer` reduced CPU-1T `T_tok` share from `70.9%–81.9%` down to **`28.4%–40.1%`** (`3.9×–8.6×` speedup); CUDA still runs `_forward_vectorized`. In `WP3.4`, 3-seed QAT ablations replaced `LayerNorm` and `GLU` without accuracy loss: `A1` norm-free learned scaling (`87.09% ± 1.52%`, `+3.19 pp` vs `B0` `83.89% ± 1.22%`, `1,792` vs `2,564` off-NeuroCore ops/token) and `A4` ReLU (`85.25% ± 1.39%`, `+1.35 pp`, `1,540` off-NeuroCore ops/token, `192,532` params) form the Pareto frontier, while `A2` QAT folded BatchNorm (`84.08% ± 2.05%`, `0.0` folding logit diff) resolved the historical `27.47%` post-training folding failure.
   - **Consequences:** Host-side Python/PyTorch `SigmaDelta` unrolling (`500 us` steps) remains the primary host latency bottleneck; `LayerNorm`/`GLU` off-NeuroCore overhead is now mitigated in software by `A1`/`A4`, pending streaming C/AER ingress and physical Loihi 2 benchmarking.
   - **Recommended Action:** Implement streaming C/AER-ingress `SigmaDelta` kernel for SpiNNaker2/Loihi 2 ingress cores and benchmark Lakemont/ARM offload vs. `A1` (`LearnedAffineScale`) and `A4` (`ReLU`) on physical hardware.

5. **Sequence-Length Scaling ($L \ge 512$ Resolved on SHD & Full `sMNIST` in `WP3.3`; $L \ge 1{,}000$ `SSC`/Language Pending)**
   - **Evidence:** [language.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/language.py) (`CharLevelLanguageDataset` stub only) & [wp3_3_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-3-real-long-sequence/reports/wp3_3_completion_report.md) (`WP3.3` replaced the `16`-sample synthetic `K=512` Numerical Drift Test with full `60k/10k` `sMNIST T=784` [`95.42% ± 1.18%`] and real SHD `K=512` [`83.58%` FP32, `99.57%` fixed-point retention; `99.34%` retention on `1,394` samples with $L \ge 512$]).
   - **Consequences:** Real-data long-sequence accuracy and fixed-point stability are now verified through `T=784` (`sMNIST`) and `L >= 512` (`SHD`), while $L \ge 1{,}000$ cross-modal `SSC` and language modeling remain pending.
   - **Recommended Action:** Benchmark `VariableDtSpikingSSM` (`Dirac` + `TBPTT W=64`) on `SSC` ($L \ge 1000$), `LRA` (`sCIFAR`, `ListOps`), and next-token prediction on `CharLevelLanguageDataset` / `WikiText-2` perplexity.

6. **Methodological Gaps in Local Learning (`WP4`) & Speed-Scale Trade-off (`WP3` / Resolved in `WP3.2`)**
   - **Evidence:** [eprop.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/eprop.py) (1-layer LIF RNN, `35k–109k` params), [predictive_coding.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/predictive_coding.py) (`TemporalSpikingPCN` uses `F.relu`, non-spiking); `WP2.3` confirmed the `10.91 pp` matched-architecture `e-prop` vs. `SG-BPTT` gap, and `WP3.2` ([wp3_2_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-2-speed-invariance/reports/wp3_2_completion_report.md)) resolved the zero-shot speed-scale collapse (`33.6–37.4%` -> `77.7–82.0%` across `0.50×–2.00×`), while quantifying a `5.05–6.85 pp` `1.00×` accuracy trade-off when normalizing/augmenting away absolute timescale.
   - **Consequences:** `SG-BPTT` + `TBPTT (W=64)` remain the primary learning rules; speed-invariant deployments must balance robustness against `~5–7 pp` in-distribution accuracy loss on absolute-timing tasks like SHD.

### Medium Priority

7. **Dynamic `GradedQuantizer` `amax`, Unverified `ARCH-04`/`ARCH-05`, and Single-Seed `HV-09` (Addressed in Phase 4.1 Waves 1 & 3)**
   - **Evidence:** [phase-2-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-completion-report.md) & [wp3_1_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/reports/wp3_1_completion_report.md) (`WP3.1` completed 3-seed coverage `[42, 43, 44]` across all 7 deferred Phase 2 cells: `ALIF K={16,32,100,128}`, `Graded ALIF 8-bit K=64`, and `BRF K={32,100}`, confirming consistent `ALIF K<=32` collapse at `59.75% ± 1.85%` and `71.13% ± 2.02%`); [graded.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/graded.py), [numerical-fidelity-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/numerical-fidelity-report.md), and [phase-4-hardware-validation-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-hardware-validation-report.md) (`WP1.1`–`WP1.3` addressed static-scale `GradedQuantizer`, `ARCH-04`/`ARCH-05`, and 3-seed `HV-09`).
   - **Remaining Action:** Phase 4.1 Waves 0–4 are complete (`N-MNIST`, `DVS128 Gesture`, and `SSC` validated across 3 seeds in Wave 4). Five Phase 2 cells remain `seed=42` only: `graded_alif_16bit_ssm`, `alif_identity_adapter_ssm`, `brf_frozen_omega_ablation_ssm`, `lif_ablation_ssm`, and `rf_hard_reset_ablation_ssm` (see [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md)).

### Long-Term Research Opportunities

8. **End-to-End Hardware-Native Tokenizer + SSM Co-Training, Native `NIR` Variable-$\Delta t$ Primitives, and Continual Consolidation (`EWC`/Replay with `e-prop`).**

---

## 2. Dependency-Aware Next Milestone Roadmap

1. **Priority 1 — Hardware and Simulator Access (Critical Path):** Obtain PI sign-off and submit Intel Loihi 2 (INRC) and SpiNNaker2 (institutional / SpiNNcloud) access requests per [hardware-access-checklist.md](file:///d:/neuromorphic-representation-learning/docs/hardware/hardware-access-checklist.md); verify Docker/WSL2 outside sandbox and provision official `spinnaker2/py-spinnaker2` and `lava-nc`/`lava-dl` environments per [requirements-hw.txt](file:///d:/neuromorphic-representation-learning/requirements-hw.txt).
2. **Priority 2 — Compiled Implementation Validation (Level 4):** Validate the existing generated C/microcode kernels in target toolchains against software references, recording compilation outputs and SRAM/axon-table limits (compilation alone does not establish physical deployment).
3. **Priority 3 — Neuromorphic Simulator Validation (Level 5):** Run the `7,108`-parameter `HV-02` tiny probe in `py-spinnaker2`/`brian2` and `lava-nc`, validating recurrent-state behavior and numerical differences separately from physical silicon.
4. **Priority 4 — Physical Silicon Validation (Level 6):** Deploy `HV-02` and `ARCH-01`/`ARCH-02` on physical SpiNNaker2 and Loihi 2 once access is granted; measure device-side latency ($q_{\text{RTF}}$), physical power telemetry, energy per inference ($E_{\text{syn}}$), and memory/routing allocation.
5. **Follow-Up Software Scaling (`DVS128` Token Cap, `LRA`, `Char-LM`):** Sweep DVS128 `SpatialPatchEventTokenizer` `threshold`/`max_tokens` beyond `128` to eliminate saturation, and evaluate `VariableDtSpikingSSM` + `TBPTT (W=64)` on `LRA` (`sCIFAR`, `ListOps`) and `CharLevelLanguageDataset` / `WikiText-2`.
6. **Publication Synthesis:** Integrate `SHD`, Wave 4 cross-modal (`N-MNIST`, `DVS128 Gesture`, `SSC`), and physical SpiNNaker2/Loihi 2 silicon telemetry into final manuscripts.
