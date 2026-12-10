# Research Gaps and Recommended Next Steps

**Repository:** `ranitadhikari2023/neuromorphic-representation-learning` | **Authoritative Reference:** [README.md](file:///d:/neuromorphic-representation-learning/README.md) | **Wave 0 Sync Date:** 2026-12-06

> **Epistemic Scope:** Phases 0–3 are completed on Spiking Heidelberg Digits (`SHD`, plus the Phase 1 `sMNIST` `6k/1k/2k` pilot), and Phase 4 is verified through Tier 1–3 software fixed-point emulation, analytical multi-core mapping, and host CPU/GPU telemetry. Phase 4.1 Wave 0 (`WP0.1` Python `3.11.9` environment/pytest repair, `WP0.2` Linux CI with Ruff/mypy/pytest, `WP0.3` status doc sync) is complete; Phase 4.1 Waves 1–4, external SDK simulation, cross-modal training, and physical silicon execution remain **pending or blocked**.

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

3. **SHD-Centric Empirical Validation — Cross-Modal Generalization Unverified (`Gate G4` / `HV-12` Blocked)**
   - **Evidence:** [wp5-cross-modal-generalization-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp5-cross-modal-generalization-report.md) & [phase-4-hardware-validation-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-hardware-validation-report.md) (local artifacts `results/phase-3/manifests/execution_queue.json`, `results/phase-4/aggregated/hv10_hv12_stress_report.json`). While `SSC`, `DVS128 Gesture`, `N-MNIST`, and `LRA` dataset loaders and `SpatialPatchEventTokenizer` are **implemented in code**, raw `SSC` and `DVS128 Gesture` archives are absent locally, `N-MNIST` is untrained, and `sMNIST` was run only as a `6k/1k/2k` Phase 1 pilot.
   - **Consequences:** Cannot claim `SigmaDelta`/`ALIF` + `VariableDtSpikingSSM` generalizes beyond 700-channel cochlear digit classification (`SHD`) to large-vocabulary speech (`SSC`, ~104k samples, $L \ge 1000$) or 2D spatial-polarity event vision (`DVS128`).
   - **Recommended Action:** Stage `SSC` and `DVS128 Gesture` archives on an institutional `>= 16 GiB` Linux GPU and execute the queued `execution_queue.json` benchmarks (`run_sequence_benchmarks.py --dataset ssc` and `SpatialPatchEventTokenizer` DVS128 runs) followed by fixed-point validation (`HV-12`).

### High Priority

4. **Host Tokenization Latency Bottleneck (`74%–91%` of $B=1$ Latency) & Uncompiled Non-Spiking Ops**
   - **Evidence:** [phase-4-execution-log.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-execution-log.md) & [algorithm-hardware-codesign-guidelines.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/algorithm-hardware-codesign-guidelines.md) (local artifacts `results/phase-4/aggregated/hv08_latency_report.json`, `results/phase-4/loihi2/simulation/loihi2_probe_diagnostics.json`). For `ARCH-01` at $B=1$, CPU-1T `T_tok = 18.26 ms` vs `T_model = 5.92 ms` (`T_e2e = 24.58 ms`), and CUDA `T_tok = 70.13 ms` vs `T_model = 12.54 ms` (`T_e2e = 83.90 ms`); `LayerNorm(128)` and `Conv1d + GLU` are flagged for Lakemont x86 offload on Loihi 2 unless replaced with on-chip integer variants.
   - **Consequences:** Host-side Python/PyTorch `SigmaDelta` unrolling (`500 us` steps) negates downstream SSM speed; Lakemont offload for `LayerNorm`/`GLU` at every token step could dominate physical Loihi 2 latency and energy.
   - **Recommended Action:** Implement streaming C/AER-ingress `SigmaDelta` kernel for SpiNNaker2/Loihi 2 ingress cores and benchmark Lakemont/ARM offload cost vs. training a `LayerNorm`-free / spike-gated `VariableDtSpikingSSM` variant.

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
   - **Remaining Action (Phase 4.1 Wave 3–4):** Complete remaining Wave 3 (`WP3.2`–`WP3.4`) and Wave 4 cross-modal items; `graded_alif_16bit_ssm` and single-seed Phase 2 ablations remain `seed=42` only.

### Long-Term Research Opportunities

8. **End-to-End Hardware-Native Tokenizer + SSM Co-Training, Native `NIR` Variable-$\Delta t$ Primitives, and Continual Consolidation (`EWC`/Replay with `e-prop`).**

---

## 2. Dependency-Aware Next Milestone Roadmap

1. **Milestone 1 (Phase 4.1 Pre-Silicon Code & Protocol Hygiene — Pending Waves 1–4):** Wave 0 tooling, CI, and status-doc synchronization are complete; next waves cover static-scale `GradedQuantizer`, `ARCH-04`/`ARCH-05` Stage B/D comparisons, multi-seed `HV-09` telemetry, tokenization optimization, C kernel verification, and matched-architecture Gate G3 follow-up (do **not** re-run completed Phase 1–3 baselines).
2. **Milestone 2 (SDK & Hardware Access — Critical Path):** Verify Docker/WSL2 on host outside sandbox; install `spinnaker2/py-spinnaker2` + `lava-nc`/`lava-dl` per [requirements-hw.txt](file:///d:/neuromorphic-representation-learning/requirements-hw.txt); obtain PI sign-off and submit INRC + SpiNNcloud applications.
3. **Milestone 3 (Tier 3 Simulator & Minimal Physical Probe — `HV-02`):** Compile and execute the `7,108`-param tiny probe in `py-spinnaker2`/`Brian2` and `lava-nc`, followed by a single-chip physical `HV-02` run measuring exact compile/microcode/Lakemont/ARM behavior.
4. **Milestone 4 (Full Physical Deployment & Silicon Telemetry — `HV-04`–`HV-09`):** Deploy `ARCH-01` (`graded_8bit`) and `ARCH-02` (`binary`) on physical SpiNNaker2 and Loihi 2 with streaming AER `SigmaDelta` ingress; measure real $q_{\text{RTF}}$, $E_{\text{syn}}$, NoC traffic, and full board/chip power.
5. **Milestone 5 (Cross-Modal Generalization — `WP5` / `HV-12`):** Stage `SSC` and `DVS128 Gesture` on institutional GPU (`>= 16 GiB` VRAM) and execute the queued `execution_queue.json` benchmarks + fixed-point validation.
6. **Milestone 6 (Sequence Scaling & Language Extension):** Run `CharLevelLanguageDataset` / `WikiText-2` and `LRA` (`sCIFAR`, `ListOps`) benchmarks with `VariableDtSpikingSSM` + `TBPTT (W=64)` and `LayerNorm`-free / speed-normalized ablations.
7. **Milestone 7 (Publication Synthesis):** Integrate SHD, cross-modal `SSC`/`DVS128`, and physical SpiNNaker2/Loihi 2 silicon telemetry into final manuscript.
