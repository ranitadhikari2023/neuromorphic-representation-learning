# Research Gaps and Recommended Next Steps
**Repository:** `neuromorphic-representation-learning` | **HEAD:** `13c8872` | **Audit Date:** 2026-12-04

---

## 1. Prioritised Research & Engineering Gaps

### Critical Priority

1. **Zero Physical Neuromorphic Hardware Execution or Silicon Telemetry (`HV-02`–`HV-10` Tier 4–5)**
   - **Evidence:** [physical_access_status.json](file:///d:/neuromorphic-representation-learning/results/phase-4/loihi2/physical/physical_access_status.json), [spinnaker2 physical_access_status.json](file:///d:/neuromorphic-representation-learning/results/phase-4/spinnaker2/physical/physical_access_status.json), [hv09_energy_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv09_energy_report.json). INRC (Loihi 2) and SpiNNcloud/Manchester (SpiNNaker2) access have never been requested.
   - **Consequences:** All power/energy claims rely on Horowitz `45 nm` compute-only proxies (`5.89–30.49 µJ`, excluding SRAM/DRAM/NoC/leakage) or laptop RTX 3050 Ti board telemetry (`40.35–155.14 mJ`); real silicon $E_{\text{syn}}$, $q_{\text{RTF}}$, NoC congestion, and the ~20 W edge target remain **UNVERIFIED**.
   - **Recommended Action:** Submit PI-approved INRC and SpiNNcloud access requests immediately; once granted, deploy `HV-02` tiny probe first, then `ARCH-01` and `ARCH-02`, capturing board/chip power and end-to-end latency.

2. **Absent External Neuromorphic SDKs & Compiler Verification (`Lava`, `py-spinnaker2`, `Brian2`)**
   - **Evidence:** [env_audit.json](file:///d:/neuromorphic-representation-learning/env_audit.json), [platform_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/platform_adapter.py), [var_dt_ssm_spinnaker2_kernel.c](file:///d:/neuromorphic-representation-learning/results/phase-4/spinnaker2/simulation/var_dt_ssm_spinnaker2_kernel.c). `lava`, `spinnaker2`, and `brian2` are absent from `.venv`; `docker info` / `wsl` failed (`Access is denied`) in sandbox; the C kernel is an uncompiled 36-line inner-loop template; stock `NIR 1.0.8` exports only 4 dummy affine nodes.
   - **Consequences:** Analytical core counts (`11` SpiNNaker2 / `7` Loihi 2), axon-table/microcode instruction limits, and Lakemont/ARM offload costs are uncompiled estimates.
   - **Recommended Action:** On host outside sandbox, verify WSL2 + Docker Desktop, pull `spinnaker2/py-spinnaker2`, provision isolated `lava-nc`/`lava-dl` Linux env per [requirements-hw.txt](file:///d:/neuromorphic-representation-learning/requirements-hw.txt), and compile/simulate the `HV-02` probe end-to-end.

3. **Single Real Asynchronous Event Dataset (`SHD` Only) — Cross-Modal Generalization Unverified**
   - **Evidence:** [execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/execution_queue.json), [hv10_hv12_stress_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv10_hv12_stress_report.json). `SSC` and `DVS128 Gesture` archives are absent; `N-MNIST` is untrained.
   - **Consequences:** Cannot claim `SigmaDelta`/`ALIF` + `VariableDtSpikingSSM` generalizes beyond 700-channel cochlear digit classification (`SHD`) to large-vocabulary speech (`SSC`, ~104k samples, $L \ge 1000$) or 2D spatial-polarity event vision (`DVS128`).
   - **Recommended Action:** Stage `SSC` and `DVS128 Gesture` archives on an institutional `>= 16 GiB` Linux GPU and execute the queued `execution_queue.json` commands (`run_sequence_benchmarks.py --dataset ssc` and `SpatialPatchEventTokenizer` DVS128 runs).

### High Priority

4. **Host Tokenization Latency Bottleneck (`74%–91%` of $B=1$ Latency) & Uncompiled Non-Spiking Ops**
   - **Evidence:** [hv08_latency_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv08_latency_report.json) (`ARCH-01` $B=1$ CPU-1T: `T_tok = 18.26 ms` vs `T_model = 5.92 ms`; CUDA: `T_tok = 70.13 ms` vs `T_model = 12.54 ms`); [loihi2_probe_diagnostics.json](file:///d:/neuromorphic-representation-learning/results/phase-4/loihi2/simulation/loihi2_probe_diagnostics.json) (`LayerNorm` + `GLU` offloaded to Lakemont x86).
   - **Consequences:** Host-side Python/PyTorch `SigmaDelta` unrolling negates downstream SSM speed; Lakemont offload for `LayerNorm`/`GLU` at every token step could dominate physical Loihi 2 latency/energy.
   - **Recommended Action:** Implement streaming C/AER-ingress `SigmaDelta` kernel for SpiNNaker2/Loihi 2 ingress cores and benchmark Lakemont/ARM offload cost vs. training a `LayerNorm`-free / spike-gated `VariableDtSpikingSSM` variant.

5. **Unproven Sequence-Length Scaling ($L \ge 1{,}000$ Real Data) & Zero Language-Modelling Evidence**
   - **Evidence:** [language.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/language.py) (`CharLevelLanguageDataset` stub only); [hv10_hv12_stress_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv10_hv12_stress_report.json) (`K=512` tested on 16 synthetic vectors only).
   - **Consequences:** Gap B's long-range and language-type sequence capability remains unproven beyond SHD (`K <= 128`) and Phase 1 `sMNIST` (`T=784`, `6k/1k/2k` pilot).
   - **Recommended Action:** Benchmark `VariableDtSpikingSSM` (`Dirac` + `TBPTT W=64`) on `SSC` ($L \ge 1000$), `LRA` (`sCIFAR`, `ListOps`), and next-token prediction on `CharLevelLanguageDataset` / `WikiText-2` perplexity.

6. **Methodological Gaps in Local Learning (`WP4`) & Speed-Scale Lock-In (`WP3`)**
   - **Evidence:** [eprop.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/eprop.py) (1-layer LIF RNN, `35k–109k` params), [predictive_coding.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/predictive_coding.py) (`TemporalSpikingPCN` uses `F.relu`, not spikes), [wp3-dynamics-quantization-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp3-dynamics-quantization-report.md) (`0.5×`/`2.0×` playback drops accuracy to `35%–50%`).
   - **Consequences:** WP4 did not isolate learning-rule loss from architecture-capacity loss (diagonal complex SSM vs. 1-layer RNN/ReLU PCN); continuous-time SSMs fail zero-shot rate shifts without time-scale normalization.
   - **Recommended Action:** Document the WP4 architecture asymmetry clearly; test causal `e-prop` directly on diagonal complex SSM states (for on-chip adaptation) and evaluate rate-normalized $\Delta t_k$ or speed-augmented training for `0.5×`/`2.0×` robustness.

### Medium Priority

7. **FP32 Dynamic `GradedQuantizer` `amax`, Unverified `ARCH-04`/`ARCH-05`, and Single-Seed `HV-09`**
   - **Evidence:** [graded.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/graded.py) (per-batch dynamic `amax` causing 1-sample `ARCH-01` seed 44 CUDA-vs-CPU difference `87.40%` vs `87.38%`); [stage_b_fidelity_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/stage_b_fidelity_report.json) & [hv04_hv05_full_deployment_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv04_hv05_full_deployment_report.json) omit `ARCH-04` and `ARCH-05`; [hv09_energy_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv09_energy_report.json) tests `seed=42` only.
   - **Recommended Action:** Add static-scale `GradedQuantizer` eval mode, run `ARCH-04`/`ARCH-05` through Stage B/D for completeness, and update stale [README.md](file:///d:/neuromorphic-representation-learning/README.md).

### Long-Term Research Opportunities

8. **End-to-End Hardware-Native Tokenizer + SSM Co-Training, Native `NIR` Variable-$\Delta t$ Primitives, and Continual Consolidation (`EWC`/Replay with `e-prop`).**

---

## 2. Dependency-Aware Next Milestone Roadmap

1. **Milestone 1 (Software Hygiene — Low Effort):** Update [README.md](file:///d:/neuromorphic-representation-learning/README.md); complete `ARCH-04`/`ARCH-05` Stage B/D comparison if needed for publication tables (do **not** re-run completed Phases 1–3).
2. **Milestone 2 (SDK & Hardware Access — Critical Path):** Verify Docker/WSL2 on host outside sandbox; install `spinnaker2/py-spinnaker2` + `lava-nc`/`lava-dl`; obtain PI sign-off and submit INRC + SpiNNcloud applications.
3. **Milestone 3 (Tier 3 Simulator & Minimal Physical Probe — `HV-02`):** Compile and execute the `7,108`-param tiny probe in `py-spinnaker2`/`Brian2` and `lava-nc`, followed by a single-chip physical `HV-02` run measuring exact compile/microcode/Lakemont/ARM behavior.
4. **Milestone 4 (Full Physical Deployment & Silicon Telemetry — `HV-04`–`HV-09`):** Deploy `ARCH-01` (`graded_8bit`) and `ARCH-02` (`binary`) on physical SpiNNaker2 and Loihi 2; measure real $q_{\text{RTF}}$, $E_{\text{syn}}$, NoC traffic, and full board/chip power.
5. **Milestone 5 (Cross-Modal Generalization — `WP5` / `HV-12`):** Stage `SSC` and `DVS128 Gesture` on institutional GPU (`>= 16 GiB` VRAM) and execute the queued `execution_queue.json` benchmarks + fixed-point validation.
6. **Milestone 6 (Sequence Scaling & Language Extension):** Run `CharLevelLanguageDataset` / `WikiText-2` and `LRA` benchmarks with `VariableDtSpikingSSM` + `TBPTT (W=64)` and `LayerNorm`-free ablations.
7. **Milestone 7 (Publication Synthesis):** Integrate SHD + SSC/DVS128 + physical SpiNNaker2/Loihi 2 silicon telemetry into final manuscript.
