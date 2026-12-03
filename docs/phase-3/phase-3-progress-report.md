# Phase 3 Progress Report

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 3 — Stream 2 (Variable-$\Delta t$ Sequence Modelling, Learning Rules & Neuromorphic Representations)  
**Date:** 2026-12-03  
**Status:** **Completed (All Core WP0–WP4 Benchmarks Executed & Verified; WP5 Archive Runs Queued)**

---

## Work Package & Gate Completion Tracker

| Work Package | Deliverable / Scope | Gate | Status | Key Evidence |
|---|---|---|---|---|
| **WP0** | Repository audit, Phase 2 anchor verification, clean baseline checks | **G0** | **PASSED** | [phase-3-repository-audit.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/phase-3-repository-audit.md), [phase-3-readiness-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/phase-3-readiness-report.md) |
| **WP1** | $\Delta t_k$ extraction, clamping, identity-freeze mask, FP32/Complex64 parallel vs. sequential scan equivalence | **G1** | **PASSED** | [wp1-variable-dt-infrastructure-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp1-variable-dt-infrastructure-report.md), [wp1_gate_g1_equivalence.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/wp1_gate_g1_equivalence.json) |
| **WP2** | `TimeConditionedS5`, `VariableDtSpikingSSM` (Mode A/B, binary/graded 8b), `logΔt` controls across SHD `K ∈ {16, 32, 64, 100, 128}` + `ALIF K=64` + `Graded SD 8b K=64` (3 seeds) | **G2** | **PASSED** | [wp2-variable-dt-sequence-modelling-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp2-variable-dt-sequence-modelling-report.md), [wp2_wp3_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp2_wp3_aggregated.csv) |
| **WP3** | Causal $\Delta t_k$ perturbations, speed scaling, jitter, discretization (`zoh/dirac/bilinear/euler`), $\Delta t_0$ (`onset/ref`), `(P,H,L)` capacity, whole-model PTQ & STE QAT | — | **COMPLETED** | [wp3-dynamics-quantization-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp3-dynamics-quantization-report.md) |
| **WP4** | `SG-BPTT`, `TBPTT`, causal `e-prop`, `PCN D1/D2`, `Split-SHD` continual learning, VRAM scaling (`K=16..512`) | **G3** | **EVALUATED (Fallback to SG-BPTT/TBPTT)** | [wp4-learning-rules-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp4-learning-rules-report.md), [month-8-learning-decision-g3.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/month-8-learning-decision-g3.md) |
| **WP5** | SSC & DVS128 `raw_events` loaders, CSR caching, `32×32×2` + `4×4×2` spatial-patch tokenizer, configs, synthetic tests | **G4** | **CODE READY / ARCHIVES ABSENT** | [wp5-cross-modal-generalization-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/wp5-cross-modal-generalization-report.md), [execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/execution_queue.json) |
| **WP8** | Aggregated CSVs, publication plots, full test/lint verification, Completion Report | **G5** | **COMPLETED** | [phase-3-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/phase-3-completion-report.md) |
