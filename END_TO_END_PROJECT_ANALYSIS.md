# End-to-End Research Project Analysis Report
## Neuromorphic Representation Learning for Sequence Modelling

**Repository:** `neuromorphic-representation-learning` (`D:\neuromorphic-representation-learning`)  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Audit Date:** 2026-12-22 *(Reconciled post-Phase 4.1 Wave 4; original audit 2026-12-04)*  
**Audited Git State:** `main` @ `63245b2` *(1 commit ahead of Wave 4 docs commit `ab5352e`)*, extending Phase 4 baseline `13c8872`, Phase 3 baseline `120488b`, and initial Phase 0 commit `9abd249`.  
**Canonical Current Status:** [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md) *(single source of truth for current phase, dataset, seed, test, and hardware-readiness status)*  
**Confidence Taxonomy:** **HIGH** (directly verified against source code, JSON/CSV artifacts, and live checks in this session), **MEDIUM** (supported by a phase report and at least one supporting artifact), **LOW** (documentation/indirect claim only), **UNVERIFIED** (evidence unavailable or execution blocked).

---

## Part I — Executive Summary

### 1. Research Objective
The project investigates the **missing front-end representation layer** in neuromorphic sequence intelligence: how sparse, asynchronous, microsecond-resolution spike events $(c_k, p_k, t_k)$ from neuromorphic sensors (silicon cochleas and event cameras) can be transformed into compact, timing-preserving spatio-temporal tokens and processed by hardware-compatible Spiking State Space Models (SSMs) targeting edge neuromorphic processors (**SpiNNaker2** and **Intel Loihi 2**).

### 2. Current Project Maturity
Through Phase 4.1 Wave 4 (`ab5352e`), the repository has reached **strong cross-modal pre-silicon software and fixed-point emulation maturity** (Phases 0–3 complete on SHD/sMNIST; Phase 4 complete for Tier 1–3 bit-accurate fixed-point emulation, analytical mapping, and host CPU/GPU telemetry; Phase 4.1 Waves 0–4 complete, including 3-seed cross-modal validation on `N-MNIST`, `DVS128 Gesture`, and `SSC`), while **remaining strictly pre-silicon for physical neuromorphic hardware** (**HIGH**):
- **Software & Algorithmic Simulation (SHD, sMNIST, N-MNIST, DVS128 Gesture, SSC):** Mature, modular, well-tested (`ruff` clean, `mypy` clean across `84` source files, `160` `pytest` tests passing).
- **External Neuromorphic SDK Simulators (`lava-nc`, `lava-dl`, `py-spinnaker2`, `brian2`):** Not installed in `.venv`; Linux/WSL2/Docker container access unverified inside sandbox (**HIGH**).
- **Physical Neuromorphic Silicon (`Loihi 2` via INRC, `SpiNNaker2` via SpiNNcloud/Manchester):** Neither requested nor provisioned; **zero physical-chip execution, latency, or energy measurements exist** (**HIGH**).
- **Language & LRA Scaling (`LRA`, `Char-LM`):** Loaders implemented, but trained multi-seed evaluations remain pending (**HIGH**).

### 3. Main Scientific Achievements
1. **Event-Driven Tokenization Beats Fixed-Window Binning (`H1`, `H2` — HIGH):** On the official speaker-held-out Spiking Heidelberg Digits (SHD, $N=2{,}264$ test) benchmark, `SigmaDeltaTokenizer` (`K=100`, 3 seeds) reaches `86.70% ± 0.98%` (`104.55` tokens/sample, `0` front-end MACs, `18.32 µJ` Horowitz proxy) vs. `79.87% ± 1.22%` for `FixedFrameControlTokenizer` (`ToFrame(100)`, `8.96M` front-end MACs, `57.77 µJ`). Even at `K=16` (`16.67` tokens/sample, `493.6×` event compression), `SigmaDeltaTokenizer` achieves `82.39% ± 1.47%` at `3.29 µJ` Horowitz proxy. `ALIFTokenizer` (`K=64`, 3 seeds) achieves `83.80% ± 0.22%`, raising frozen *tokenizer*-level linear-probe accuracy to `72.38%` (`76.77%` at `K=128`) vs. `53.27%` for `ToFrame(100)`, and outperforms fixed-threshold `LIF` (`beta_a=0`, `74.07%`) by `+9.63 pp` on `seed=42`.
2. **Causal Variable-$\Delta t$ Conditioning & Dirac Impulse Discretization (`H1`, `H3` — HIGH):** Replacing fixed-step `SpikingSSMBaseline` with continuous-time `TimeConditionedS5` (`87.82% ± 0.85%` at `K=100`) and `VariableDtSpikingSSM` (`Dirac` impulse discretization: `87.59% ± 2.29%` binary `K=64`; `ZOH + graded_8bit`: `87.66% ± 0.11%`; combined `ARCH-01` Dirac + `graded_8bit` + STE QAT: `87.40% ± 1.81%` CUDA / `87.38% ± 1.79%` CPU) closes the gap with non-spiking SSMs. Shuffling $\Delta t_k$ collapses `TimeConditionedS5` by `-46.35 pp` and `VariableDtSpikingSSM (Dirac)` by `-30.21 pp`, whereas scalar `logΔt` feature controls show `<= 0.16 pp` drop.
3. **Asymmetric Mixed-Precision Requirement & Decay LUT Discovery (`H5` — HIGH):** Bit-accurate integer emulation on full SHD ($N=2{,}264$) proves that uniform `INT8` (`INT8w/INT8s/8b decay`) degrades `ARCH-01` by `-8.88 pp` (`78.49%` vs. `87.37%`), whereas mixed precision (`INT8` weights + `INT16` states/decays for SpiNNaker2: `87.47% ± 1.79%`, or `24-bit` state for Loihi 2: `87.49% ± 1.81%`) achieves `>= 99.92%` retention on SHD (`99.92%–100.49%` across all 4 SHD candidates; see Wave 4 cross-modal retention below, including `99.34% ± 0.57%` on `DVS128 Gesture`) with `0` saturation events. Log-spaced decay LUTs (`log1p_lut@128/256`, `87.54%–88.34%`) succeed where `uniform_lut@256` (`24.91%`) and `radix2_shift` (`55.39%`) collapse.
4. **Empirical Gate G3 Assessment of Local Learning (`H4` — HIGH):** `e-prop` (`66.53% ± 0.67%` on `ALIF K=64`) and predictive coding (`PCN D1/D2`: `5.34%–7.67%`) cut `K=512` peak training VRAM by `4.92×` and `8.53×`, respectively, but miss accuracy parity and fail to prevent catastrophic forgetting on `Split-SHD`, triggering fallback to `SG-BPTT` and `TBPTT (W=64)`.

5. **Cross-Modal Validation Across Three Additional Event Modalities (Phase 4.1 Wave 4 — HIGH):** Extending beyond SHD, `ARCH-01` (`VariableDtSpikingSSM`, `Dirac + graded_8bit + QAT`) was evaluated across 3 independent seeds (`42, 43, 44`) on `N-MNIST` (`98.13% ± 0.09%`, `SigmaDelta K=32`), `DVS128 Gesture` (`76.01% ± 1.53%`, `SpatialPatchEventTokenizer 4x4x2 -> 64`, **`max_tokens=128` cap saturated on all test samples — `128.00 ± 0.00` mean tokens, truncating late-gesture events**), and `SSC` (`77.95% ± 0.42%`, `SigmaDelta K=64`). Bit-accurate fixed-point software emulation retains `99.99% ± 0.03%` (`SP2`) / `100.00% ± 0.02%` (`L2`) on `N-MNIST`, `99.34% ± 0.57%` (`SP2` & `L2`) on `DVS128 Gesture`, and `99.92% ± 0.18%` (`SP2`) / `99.95% ± 0.18%` (`L2`) on `SSC`. Importantly, these results demonstrate that the common `ARCH-01` sequence backbone transfers across modalities when paired with modality-appropriate tokenizer configurations—not that one identical tokenizer configuration works unchanged across all modalities, and Wave 4 does **not** include fixed-window binning (`ToFrame`) baselines for `N-MNIST`, `DVS128 Gesture`, or `SSC`.

### 4. Main Technical Achievements
- Modular `src/neuromorphic_learning/` Python package with unified dataset/tokenizer/model registries, lossless CSR microsecond event caches (including Wave 4 `NMNISTRawEventDataset` and fixed `SSCRawEventDataset` initialization), sparse COO token caching, batch-streaming fixed-point evaluation, MLflow tracking, and `160` passing `pytest` tests (`ruff` and `mypy` clean).
- True integer/Q-format emulation engine ([fixed_point.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/fixed_point.py)), analytical multi-core SpiNNaker2/Loihi 2 partitioners ([partitioning.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/partitioning.py)), NIR structural subgraph audit, and an inner-loop ARM Cortex-M4F C template ([var_dt_ssm_spinnaker2_kernel.c](file:///d:/neuromorphic-representation-learning/results/phase-4/spinnaker2/simulation/var_dt_ssm_spinnaker2_kernel.c)).

### 5. Current Limitations
1. **Zero physical neuromorphic hardware execution or silicon energy/latency telemetry** (`Loihi 2` and `SpiNNaker2` blocked on INRC/SpiNNcloud access and isolated Linux/Docker SDKs; Hardware Levels 4–6 remain unverified).
2. **DVS128 Gesture token-cap saturation:** `SpatialPatchEventTokenizer` at `threshold=24.0` saturates `max_tokens=128` (`128.00` mean test tokens) on all samples, truncating late-gesture events rather than providing unrestricted event-to-token representation.
3. **LRA & language benchmarks remain untrained:** `N-MNIST`, `DVS128 Gesture`, and `SSC` are now validated across 3 seeds, while `LRA` (`sCIFAR`/`ListOps`) and `Char-LM` remain pending.
4. **Host tokenization bottleneck (Resolved on CPU-1T in `WP2.1`; Historical `HV-08` Context):** In historical Phase 4 `HV-08` (`_forward_vectorized`, $B=1$), `SigmaDelta` tokenization accounted for `74.3%` (`18.26/24.58 ms`, CPU-1T) and `83.6%` (`70.13/83.90 ms`, CUDA) for `ARCH-01`, `90.8%` median / `91.4%` mean (`85.97/94.72 ms`) for `ARCH-02` CUDA, and `60.9%–93.7%` across all `HV-08` `B=1` configs. In Phase 4.1 `WP2.1` ([wp2-1-host-tokenization-bottleneck.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wp2-1-host-tokenization-bottleneck.md)), the event-driven CSR `SigmaDeltaTokenizer` reduced CPU-1T `B=1` `T_tok` share from `70.9%–81.9%` down to **`28.4%–40.1%`** (`3.9×–8.6×` speedup); CUDA inputs still use `_forward_vectorized`.
5. **Non-spiking architectural blocks (`LayerNorm`, `Conv1d + GLU`, complex `exp()`)** are unsupported by stock `NIR 1.0.8` (mitigated in software via `WP3.4` `A1`/`A4` variants, pending hardware compilation).
6. **Methodological nuances:** Phase 3 WP4 `e-prop` and `PCN` used different model architectures/parameter counts than `VariableDtSpikingSSM`, and `TemporalSpikingPCN` uses `F.relu` rather than binary spikes.

### 6. Overall Assessment
The project has executed a disciplined, reproducible, hypothesis-driven software research programme through Phase 3, Phase 4 (Tier 1–3), and Phase 4.1 Waves 0–4, establishing **Levels 1–3 (Software, Cross-Modal, and Fixed-Point Emulation)** across **SHD, N-MNIST, DVS128 Gesture, and SSC**. However, **Levels 4–6 (Compiled Implementation, Neuromorphic Simulator, and Physical Silicon Validation) and Stream 2 `LRA`/language scaling remain unverified/pending**.

---

## Part II — Research Vision and Original Roadmap

### 1. Core Problem
Conventional sequence AI follows `Raw Data -> Tokenizer/Patch Embedding -> Token Embeddings -> Transformer/SSM`. Neuromorphic sensors instead emit sparse asynchronous spike tuples $e_k = (c_k, p_k, t_k)$ at microsecond resolution. Fixed-window binning (`ToFrame`, `ToVoxelGrid`) destroys sub-window timing and inflates empty tensor compute, while dense learned GPU front-ends (`EST`, `Matrix-LSTM`) emit floating-point grids incompatible with fixed-point, SRAM-bounded neuromorphic hardware. The project targets a three-level bridge: **microsecond spike events -> event-driven spatio-temporal tokens -> long-range spiking SSMs** ([problem-statement.md](file:///d:/neuromorphic-representation-learning/research/problem-statement.md)).

### 2. Three Research Gaps
- **Gap A — Spatio-Temporal Representation Learning:** Converting asynchronous microsecond events into compact, timing-preserving tokens via adaptive neurons (`ALIF`), oscillators (`BRF`), `Sigma-Delta` innovation triggers, and graded spike payloads (`H1`, `H2`).
- **Gap B — Efficient Sequence Modelling:** Handling irregular inter-token intervals $\Delta t_k$ in Spiking SSMs (`H3`), comparing surrogate-gradient BPTT, TBPTT, causal `e-prop`, and free-energy/predictive-coding local learning (`H4`), and scaling toward long-range and language tasks.
- **Gap C — Algorithm–Hardware Co-Design:** Mapping tokenizers and SSMs onto **SpiNNaker2** (`153` ARM M4F cores, `19 MB` SRAM, `8/16-bit` MAC + `Exp/Log`) and **Intel Loihi 2** (`128` NeuroCores, `24-bit` compartments, `32-bit` graded spikes, programmable microcode), respecting fixed-point precision, SRAM limits, and NoC traffic toward an aspirational edge power envelope (~`20 W` system / sub-watt sensor-edge operation) (`H5`).

### 3. Three Expected Outcomes
1. **Outcome 1 (Embedding Models):** Modular encoder library, spatio-temporal tokenization methodology, and multi-modal embedding benchmark study.
2. **Outcome 2 (Efficient Algorithms for Edge):** Variable-$\Delta t$ Spiking SSM family, hardware-friendly numerical representation, and QAT/training recipes.
3. **Outcome 3 (Algorithm–Hardware Design Guidelines):** Evidence-based co-design rules specifying SRAM, precision, token-rate, and neuron-model trade-offs validated across simulation and silicon.

### 4. Original Development Plan
- **Phase 0 (Weeks 1–4):** Literature review, gap matrix, problem statement, hypotheses `H1–H5`, `.venv` + hardware access prep.
- **Phase 1 (Weeks 4–8):** Dataset pipelines, ANN/SNN/SpikingSSM baselines, NeuroBench + MLflow harness.
- **Phase 2 (Stream 1):** Event-driven tokenizers (`SigmaDelta`, `ALIF`, `BRF`, `GradedSpike`) on raw microsecond SHD events.
- **Phase 3 (Stream 2):** Variable-$\Delta t$ S5/SpikingSSM (`ZOH`/`Dirac`), `e-prop`/PCN/TBPTT Gate G3, `K=512` scaling, cross-modal `SSC`/`DVS128` prep.
- **Phase 4 (Stream 3):** Hardware readiness (`HV-01`), tiny probe (`HV-02`), fixed-point & decay LUTs (`HV-03`, `HV-06`, `HV-07`), full mapping (`HV-04`, `HV-05`), latency/energy/stress/baselines (`HV-08`–`HV-12`).

---

## Part III — Repository and Development History

### 1. Repository Structure
The repository uses a clean `src/`-layout Python package ([pyproject.toml](file:///d:/neuromorphic-representation-learning/pyproject.toml)) separated from declarative YAML configs (`configs/`), raw/cached datasets (`data/`, gitignored), research/phase documentation (`research/`, `docs/`), execution drivers (`scripts/`), checkpoints (`experiments/`, `results/`), and automated tests (`tests/`).

### 2. Development Chronology (All 6 Commits on `main`)

| Commit | Timestamp | Author | Message | Scope & Key Additions |
|---|---|---|---|---|
| `9abd249` | 2026-11-30 03:17 +0530 | Ranit Adhikari | `feat(phase-0): establish research foundations and development environment` | 36 files (+3,167): literature reviews, 40-entry `.bib`, gap matrix, problem statement, `H1–H5`, hardware access checklists, `pyproject.toml`, `test_phase0_qa.py`. |
| `cb15e33` | 2026-11-30 17:12 +0530 | Ranit Adhikari | `feat(phase-1): implement baselines and benchmarking framework` | 75 files (+6,822/-7): `data/datasets/`, `GRUBaseline`, `TransformerBaseline`, `S5Baseline`, `RateCodedSNN`, `SpikingSSMBaseline` (`SDN` adapter), `evaluation/`, `trainer.py`, `mlflow_logger.py`, 3 Phase 1 test files. |
| `7d97c9c` | 2026-12-02 01:00 +0530 | Ranit Adhikari | `Update Phase 1 baselines and Phase 2 benchmark protocol` | 35 files (+2,113/-168): `evaluation/embeddings.py`, `tokens.py`, updated `synops.py`/`sparsity.py`, [docs/phase-2/benchmark-protocol.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/benchmark-protocol.md), `test_phase1_phase2_readiness.py`. |
| `c0ec910` | 2026-12-02 20:37 +0530 | Ranit Adhikari | `Complete Phase 2 spatio-temporal tokenization implementation` | 45 files (+7,126/-145): `tokenization/{base,sigma_delta,alif,brf,graded,registry}.py`, `RawEventBatch` & CSR SHD pipeline, `TokenizedSequenceClassifier`, `run_phase2_sweeps.py`, 5 Phase 2 test files. |
| **`120488b`** *(Baseline)* | 2026-12-03 21:09 +0530 | Ranit Adhikari | `Complete Phase 3 variable-dt spiking sequence modelling` | 77 files (+9,248/-29): `variable_dt_dynamics.py`, `dt_discretization.py`, `spiking_resets.py`, `variable_dt_ssm.py`, `time_conditioned_s5.py`, `tbptt.py`, `eprop.py`, `predictive_coding.py`, `continual_learning.py`, `phase3/` datasets/eval/scripts, 8 `tests/phase3/` files. |
| **`13c8872`** | 2026-12-04 02:51 +0530 | Ranit Adhikari | `Complete Phase 4 software validation and hardware readiness reports` | 51 files (+8,327): `configs/phase-4/`, `evaluation/phase4/` (11 modules), `scripts/phase4/` (12 scripts), `tests/phase4/` (8 files), `docs/phase-4/` (9 reports), `env_audit.json`, `requirements-{hw,lock}.txt`. |
| **Phase 4.1 Waves 0–3** (`dfedaa2`) | 2026-12-06 – 2026-12-10 | Ranit Adhikari | `Phase 4.1 Waves 0–3 (CI, static QAT, C kernel, WP3.1–WP3.4)` | Python `3.11.9` `.venv` + Linux CI, static `GradedQuantizer`, `ARCH-04`/`ARCH-05`, 3-seed `HV-09`, `O(N_events)` CSR `SigmaDelta`, Cortex-M4F C kernel build/test, `WP3.1`–`WP3.4` (`sMNIST T=784`, `SHD K=512`, speed invariance, `LayerNorm`/`GLU` ablations). |
| **Phase 4.1 Wave 4** (`e1f291b`–`ab5352e`) | 2026-12-10 | Ranit Adhikari | `Phase 4.1 Wave 4 cross-modal validation (N-MNIST, DVS128 Gesture, SSC)` | `NMNISTRawEventDataset` + CSR cache, `SSCRawEventDataset` `_h5_handle` fix, sparse COO token caching, batch-streaming fixed-point eval, 3-seed `ARCH-01` + `SP2`/`L2` fixed-point validation across `N-MNIST`, `DVS128 Gesture`, and `SSC`, 5 Wave 4 tests, and Wave 4 reports. |

### 3. Changes After Baseline Commit `120488b`
Between `120488b` and `13c8872` (HEAD), **zero existing Phase 0–3 source files, configs, checkpoints, or results were modified or deleted** (`51 files changed, 8,327 insertions(+)` strictly additive). All Phase 4 work added `configs/phase-4/`, `docs/phase-4/`, `src/neuromorphic_learning/evaluation/phase4/`, `scripts/phase4/`, `tests/phase4/`, `env_audit.json`, `requirements-hw.txt`, `requirements-lock.txt`, and runtime outputs under `results/phase-4/` (gitignored).

### 4. Historical Artifact Preservation
- **Phase 1 checkpoints (`experiments/phase-1/`):** `27` `best_model.pt` files preserved (**HIGH**).
- **Phase 2 checkpoints (`experiments/phase-2/`):** `42` `best_model.pt` files preserved matching all `42` entries in [experiment_status_audit.json](file:///d:/neuromorphic-representation-learning/results/phase-2/experiment_status_audit.json) (**HIGH**).
- **Phase 3 checkpoints (`results/phase-3/raw/`):** `135` `best_model.pt` files (`3` smoke + `84` WP2 + `48` WP3) + WP4 `summary.json`/`continual.json` preserved (**HIGH**).
- **Phase 4 checkpoints (`results/phase-4/`):** `3` `ARCH-01` `best_model.pt` (`seed_{42,43,44}`) + `2` tiny probe checkpoints (`probe_binary.pt`, `probe_graded_8bit.pt`) (**HIGH**).
- **Stale Documentation Note:** **Superseded (Phase 4.1 Wave 4):** Root [README.md](file:///d:/neuromorphic-representation-learning/README.md) has been synchronized with [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md) through Phase 4.1 Wave 4. *(Historically stuck at Phase 1 in the original 2026-12-04 audit.)*

---

## Part IV — Phase-by-Phase Analysis

### Phase 0 — Foundations
- **Objectives:** Literature review across Streams 1–3, neuron models, learning rules, and benchmarks; gap matrix; problem statement; hypotheses `H1–H5`; environment & hardware access preparation.
- **Implemented Work & Artifacts:** 6 topical literature documents + 40-entry [master-bibliography.bib](file:///d:/neuromorphic-representation-learning/research/literature-review/master-bibliography.bib), [research-gap-matrix.md](file:///d:/neuromorphic-representation-learning/research/gap-analysis/research-gap-matrix.md), [problem-statement.md](file:///d:/neuromorphic-representation-learning/research/problem-statement.md), [testable-hypotheses.md](file:///d:/neuromorphic-representation-learning/research/hypotheses/testable-hypotheses.md), [reproducibility.md](file:///d:/neuromorphic-representation-learning/docs/reproducibility.md), `docs/hardware/`, `Python 3.10.0` `.venv` (`torch 2.6.0+cu124`, `snntorch 1.0.0`, `tonic 1.7.0`, `nir 1.0.8`, `neurobench 2.4.0`, `mlflow 3.18.0`).
- **Verified Results:** `test_phase0_qa.py` passes `5/5` in `1.085s` (**HIGH**). Literature adequately covers LIF/ALIF, RF/BRF, SG-BPTT, Spiking Transformers (`Spikformer`, `SpikeGPT`, `SpikeLLM`), SSMs (`S4`, `S5`, `Mamba`, `Binary-S4D`, `SpikingSSMs`, `P-SpikeSSM`), `e-prop`, predictive coding/NGC, and sigma-delta/DVS sensing.
- **Limitations:** `Python 3.10.0` used as fallback for `3.11`; JupyterLab blocked on host by Windows App Control (`_zmq` DLL); `mypy` also blocked on host by Windows App Control (`mypyc` DLL, observed in this audit); `pytest 9.2.0` fails on Python `3.10.0` (`NodeId._str_cache`), requiring `unittest`; hardware access checklists prepared without submitting applications.
- **Status:** **Completed** (offline/host caveats documented). **Confidence: HIGH.**

### Phase 1 — Baselines and Metrics
- **Objectives:** Unified dataset pipelines, ANN/SNN/SpikingSSM baselines, standardized accuracy/sparsity/SynOps/energy/memory/quantization/NeuroBench metrics, multi-seed runs.
- **Implemented Work & Artifacts:** Loaders for `SHD`, `Sequential MNIST`, `N-MNIST`, `DVS128 Gesture`, `SSC`, `LRA` (`sCIFAR`/`ListOps`), and `CharLevelLanguageDataset`; models `GRUBaseline`, `TransformerBaseline`, `S5Baseline`, `RateCodedSNN`, `SpikingSSMBaseline` (`shenshuaijie/SDN` adaptation); `evaluation/` suite + `neurobench_adapter.py`.
- **Verified Results ([phase-1/shd_multi_seed](file:///d:/neuromorphic-representation-learning/results/phase-1/shd_multi_seed/aggregated_comparison.md), [smnist_multi_seed](file:///d:/neuromorphic-representation-learning/results/phase-1/smnist_multi_seed/aggregated_comparison.md)):**
  - **SHD (`T=100` `ToFrame`, 3 seeds):** `TransformerBaseline` `86.26% ± 1.54%`; `S5Baseline` `84.14% ± 1.61%`; `SpikingSSMBaseline` `80.68% ± 2.08%` (`76.39%` sparsity, `73.05%` of its `12.26M` dense MACs in `Linear(700, 128)`); `GRUBaseline` `78.09% ± 1.80%`; `RateCodedSNN` `73.48% ± 1.35%` (`1.34M` ACs, `0` MACs, NeuroBench exact parity verified on `seed=42`).
  - **sMNIST (`T=784`, `6k/1k/2k` pilot split, 3 seeds):** `S5Baseline` `94.02% ± 0.54%`; `SpikingSSMBaseline` `90.30% ± 0.84%`; `GRUBaseline` `36.93% ± 6.66%`. Single-seed `RateCodedSNN` (`rate_bernoulli`, `T=112`): `15.20%` test.
- **Limitations:** `N-MNIST`, `DVS128`, `SSC`, `sCIFAR`, `ListOps`, and `Char-LM` had no trained baselines; `P-SpikeSSM` blocked on Windows (`nvcc` + `pytorch-lightning==1.7.0`); `Binary-S4D` had no indexed upstream repo; `sMNIST` used a `6k/1k/2k` pilot split; `SpikingSSM` suffered `-18.33%` (SHD) and `-80.35%` (sMNIST) collapse under simulated `INT4`.
- **Status:** **Completed** (scoped to SHD + sMNIST pilot). **Confidence: HIGH.**

### Phase 2 — Spatio-Temporal Embeddings
- **Objectives:** Replace fixed `ToFrame(100)` with raw microsecond event-driven tokenizers (`SigmaDelta`, `ALIF`, `BRF`, `GradedSpike`) under locked `SpikingSSMBaseline` (`192.7k–209.5k` params) on SHD (`N=2{,}264` test).
- **Implemented Work & Artifacts:** `RawEventBatch` + CSR SHD caches (`704 MB` train, `205 MB` test), `TokenizationOutput` contract, `TokenizedSequenceClassifier`, 4 tokenizer families, `42` completed runs across `22` operating points ([aggregated_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-2/aggregated_comparison.csv)).
- **Verified Results:** `SigmaDelta K=100` (`86.70% ± 0.98%`, `0` front-end MACs, `18.32 µJ` est.); `SigmaDelta K=16` (`82.39% ± 1.47%`, `16.67` tokens, `3.29 µJ` est.); `ALIF K=64` (`83.80% ± 0.22%`, tokenizer probe `72.38%`, Fisher `5.37`, `+9.63 pp` over `LIF` on `seed=42`); `GradedSigmaDelta 8-bit K=64` (`84.45% ± 1.14%`, `+2.50 pp` over binary `K=64`); `BRF K=64` rejected (`70.51% ± 2.32%`, `-24.64%` drop under `10 ms` jitter).
- **Limitations:** Secondary budget cells (`ALIF K={16,32,100,128}`, `Graded ALIF 8-bit K=64`, `BRF K={32,100}`) ran on `seed=42` only in Phase 2 (`8 + 2 + 4` seeds deferred); `SpikingSSMBaseline` discarded `token_timestamps_us` (fixed in Phase 3); `SHD`-only evaluation; `ALIF` collapsed at `K<=32` (`58.61%` at `K=16`).
- **Superseded (Phase 4.1 Wave 4):** Phase 4.1 `WP3.1` ([wp3_1_completion_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wp3-1-phase2-secondary-seeds/reports/wp3_1_completion_report.md)) completed 3-seed evaluation (`42, 43, 44`) for all 7 deferred Phase 2 cells (`ALIF K={16,32,100,128}`, `graded_alif_8bit_ssm K=64`, `BRF K={32,100}`), bringing `17/22` operating points to 3 seeds. Five cells remain `seed=42` only: `graded_alif_16bit_ssm`, `alif_identity_adapter_ssm`, `brf_frozen_omega_ablation_ssm`, `lif_ablation_ssm`, and `rf_hard_reset_ablation_ssm`. See [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md).
- **Status:** **Completed on SHD (`17/22` cells 3-seed via `WP3.1`; 5 ablation/16-bit cells 1-seed).** **Confidence: HIGH.**

### Phase 3 — Sequence Modelling
- **Objectives:** Continuous-time variable-$\Delta t$ SSMs (`TimeConditionedS5`, `VariableDtSpikingSSM`), discretization (`ZOH`/`Dirac`/`Bilinear`/`Euler`), precision co-design (`INT8w/INT16s` QAT), local learning Gate G3 (`TBPTT`, `e-prop`, `PCN` + `Split-SHD`), and `SSC`/`DVS128` cross-modal pipelines.
- **Implemented Work & Artifacts:** `175` executed SHD runs (`132` WP2/WP3 across `44` 3-seed groups + `31` WP4 supervised + `12` WP4 `Split-SHD`) in [wp2_wp3_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp2_wp3_aggregated.csv), [wp4_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp4_aggregated.csv), [wp4_split_shd_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp4_split_shd_aggregated.csv); `19/19` `tests/phase3` passing (**HIGH**).
- **Verified Results:**
  - `TimeConditionedS5` (`87.82% ± 0.85%` at `K=100`) beats `S5Baseline` (`84.97%`) and `S5+logΔt` (`84.92%`).
  - `Dirac` discretization (`87.59% ± 2.29%` at `K=64`) beats `ZOH` (`83.83% ± 2.50%`), `Bilinear` (`84.29%`), and `Euler` (`83.89%`).
  - `GradedSigmaDelta 8-bit K=64` + `VariableDtSpikingSSM (ZOH, graded_8bit)` reaches `87.66% ± 0.11%` (`31.30 µJ` est.).
  - `INT8w/INT16s` PTQ retains `99.58%–100.31%`; STE QAT (`ZOH binary K=64`) lifts accuracy from `82.92%` to `84.23% ± 0.54%`.
  - Gate G3 fallback triggered: `e-prop` (`66.53% ± 0.67%` on `ALIF K=64`) and `PCN D1/D2` (`5.34%–7.67%`) miss accuracy parity and fail `Split-SHD` (`BWT = -0.733` / `-0.046` non-convergent vs. `-0.898` `SG-BPTT`); `TBPTT (W=64)` retains `83.13% ± 2.80%` with `6.99×` VRAM savings at `K=512` (`W=16`).
- **Limitations:** `SSC` and `DVS128 Gesture` archives absent during Phase 3 (Gate G4 code/synthetic tests only); zero-shot `0.5×`/`2.0×` playback speed scaling drops continuous-time models to `35%–50%`; WP4 `e-prop`/`PCN` used different model topologies/parameter counts than `VariableDtSpikingSSM`.
- **Superseded (Phase 4.1 Wave 4):** `SSC` and `DVS128 Gesture` archives are verified locally (MD5 `OK`; see `results/phase-4.1/wave-4/*/dataset_manifest.json`), and both modalities were trained and fixed-point emulated across 3 seeds in Phase 4.1 Wave 4 ([wave-4-final-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-final-report.md)). `WP3.2` resolved speed-scale collapse (`77.7%–82.0%` across `0.5×–2.0×` with `5.05–6.85 pp` `1.00×` trade-off), and `WP2.3` confirmed the `10.91 pp` matched-architecture `e-prop` gap.
- **Status:** **Completed on SHD (Gates G1–G2 PASS, G3 Fallback); Cross-modal `SSC`/`DVS128` completed in software & FXP in Phase 4.1 Wave 4.** **Confidence: HIGH.**

### Phase 4 — Hardware Validation
- **Objectives:** Execute `HV-01`–`HV-12` covering environment readiness, tiny probe, fixed-point conversion, decay approximations, multi-core mapping, CPU/GPU baselines, latency, energy, long-sequence stress, and cross-modal validation.
- **Implemented Work & Artifacts:** `evaluation/phase4/` (11 modules), `scripts/phase4/` (12 scripts), `14/14` `tests/phase4` passing (**HIGH**), Stage A combined `ARCH-01` checkpoints, Stage B–D JSON reports, `hv08`/`hv09`/`hv10_hv12`/`cpu_gpu_reference` reports, and co-design guidelines.
- **Verified Results & Limitations:** See Parts V–VII below. All Tier 1–3 software/fixed-point/analytical/host-telemetry checks passed; **all Tier 2–3 external SDK simulators (`Lava`, `py-spinnaker2`, `Brian2`), Tier 4–5 physical silicon runs (`Loihi 2`, `SpiNNaker2`), and CPU RAPL remain BLOCKED**. **Superseded (Phase 4.1 Wave 4):** Cross-modal `HV-12` software and fixed-point emulation (`N-MNIST`, `DVS128 Gesture`, `SSC`, seeds `42, 43, 44`) are now **COMPLETE (software-only scope; hardware Levels 4–6 remain unverified)**.
- **Status:** **Verified in Software, Cross-Modal (SW/FXP) & Host Baselines / External SDKs & Physical Silicon BLOCKED.** **Confidence: HIGH.**

### Phase 4.1 — Pre-Silicon Hygiene, Long-Sequence & Cross-Modal Validation (Waves 0–4)
- **Waves 0–3 (COMPLETE):** Rebuilt `.venv` to Python `3.11.9` and added Linux CI (`Wave 0`); resolved static `GradedQuantizer` scaling, `ARCH-04`/`ARCH-05`, and 3-seed `HV-09` telemetry (`Wave 1`); implemented `O(N_events)` CSR `SigmaDeltaTokenizer`, cross-compiled Cortex-M4F kernel, and matched Gate G3 controls (`Wave 2`); completed Phase 2 secondary seeds (`WP3.1`), speed invariance (`WP3.2`), real `sMNIST T=784` (`95.42% ± 1.18%`) & `SHD K=512` (`99.57%` FXP retention, `WP3.3`), and `LayerNorm`/`GLU` alternatives (`WP3.4`).
- **Wave 4 — Cross-Modal Data Validation (COMPLETE):** Acquired and integrity-verified `N-MNIST`, `DVS128 Gesture` (via official Zenodo mirror `10.5281/zenodo.8060604`), and `SSC`. Implemented [nmnist_raw_events.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/phase3/nmnist_raw_events.py), fixed `SSCRawEventDataset._h5_handle` initialization in [ssc_raw_events.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/datasets/phase3/ssc_raw_events.py), and added sparse COO token caching + batch-streaming fixed-point evaluation in [run_wave4_cross_modal.py](file:///d:/neuromorphic-representation-learning/scripts/phase4_1/run_wave4_cross_modal.py). Completed 3-seed `ARCH-01` training and `SpiNNaker2`/`Loihi 2` fixed-point emulation across all three modalities ([cross_modal_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wave-4/cross_modal_comparison.csv)).
- **Status:** **COMPLETE (Waves 0–4 Software & Fixed-Point Emulation Verified / Physical Silicon Levels 4–6 Unverified).** **Confidence: HIGH.**

---

## Part V — Technical Architecture

### 1. End-to-End Pipeline Architecture

```text
Raw Microsecond Events (RawEventBatch: t_us[int64], x[uint16], p[uint8], durations_us)
   │
   ▼  [Level 2: Event Tokenizer — sigma_delta / graded_spike / alif / dvs_spatial_patch]
TokenizationOutput (tokens [B, K_max, 700], token_timestamps_us [B, K_max], token_lengths [B])
   │   • SigmaDelta (K=64): step_us=500.0, l1 norm, soft_reset, theta=114.1015625
   │   • GradedQuantizer (8-bit symmetric STE, preserves exact 0.0 sparsity)
   ▼
[Level 3: VariableDtSpikingSSM (225,556 params on SHD; TokenizedSequenceClassifier)]
   ├── Encoder: Linear(700 -> 128)  [sparse AC/MAC lookup on zero-preserved tokens]
   ├── Δt Extractor: Δt_k = clamp(t_k - t_{k-1}, 1 us, 2 s) / 0.01 s; valid_mask freeze
   ├── Block 0 & Block 1 (residual h + z_out):
   │     ├── LayerNorm(128)
   │     ├── Complex Diagonal SSM (P=64, HiPPO-LegS init, λ = -exp(a) + j·b):
   │     │     a_bar = exp(λ · Δt_eff), b_scale = 1 (Dirac) or (a_bar-1)/λ (ZOH)
   │     │     Parallel scan (O(log K) depth) or Sequential recurrence (O(1) step)
   │     │     y = Re(C · x_k) + D · u_k
   │     ├── SpikingSSMResetNeuron (Mode A parallel_no_reset / Mode B sequential_reset,
   │     │                          binary or graded_8bit with STE GradedQuantizer)
   │     └── Conv1d(128 -> 256, k=1) + GLU(dim=-2) + Dropout1d
   └── Masked Mean Pool over token_lengths -> Classifier: Linear(128 -> 20)
```

### 2. Core Algorithmic Mechanisms
- **Data Pipelines:** Lossless SHD CSR `.pt` caches (`7,340` train / `816` val / `2,264` official speaker-held-out test; `shd_raw_manifest.json`) with PID-scoped lazy HDF5 handles. **Superseded (Phase 4.1 Wave 4):** `N-MNIST`, `SSC`, and `DVS128 Gesture` raw archives and CSR caches are now present and integrity-verified under `data/` and `results/phase-4.1/wave-4/*/dataset_manifest.json` (see [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md)).
- **Tokenization:** `SigmaDeltaTokenizer` integrates per-channel event arrivals in `500 us` steps and emits packets when $\|r\|_1 \ge \theta$, resetting residual state (`soft_reset`). `ALIFTokenizer` projects `(700 -> 128)` with learnable heterogeneous $\tau_m \in [2, 20]\text{ ms}$, $\tau_a \in [50, 500]\text{ ms}$, and $\beta_a$, using detached reset (`z_det`) to prevent `5000×` BPTT gradient explosion. `BRFTokenizer` models damped complex oscillators $(u, v)$ + smooth refractory $q$.
- **SSM & Discretization:** Continuous-time complex eigenvalues $\lambda_p = -\exp(\text{log\_lambda\_neg\_real}_p) + j\lambda_{\text{imag},p}$ (`Re(λ) < 0`) execute in FP32/Complex64 with `autocast` disabled. Padding steps enforce $\bar{A}=1+0j, \bar{B}u=0+0j$ so terminal states freeze without decay.
- **Training, QAT & Fixed-Point Emulation:** `ARCH-01` trains via `SG-BPTT` (`12` epochs, `AdamW lr=2e-3`) with STE fake-quant (`INT8` weights on `encoder`, `B`, `C`, `D`, `Conv1d`, `classifier`; `INT16` on `a_bar`, `b_scale`, `states`; `LayerNorm`, `log_dt`, `λ`, `ln_vth`, and `GLU` sigmoid remain FP32 during QAT). In Phase 4 Stage B (`FixedPointVariableDtSpikingSSM`), weights/activations/states/decays are converted to true integer arrays (`INT8` weights, `Q0.15` contractive complex decays with $|\bar{A}| \le 1.0$, `INT32` accumulators with `INT16` or `24-bit` saturating state writeback, `fixed_point_int32` LayerNorm, and `lut_256` / `pwl_16seg` GLU sigmoid), using validation-calibrated static `GradedQuantizer` scales.

---

## Part VI — Experimental Results

### 1. SHD Multi-Seed Classification & Efficiency Progression (Official Test Set, $N=2{,}264$, 3 Seeds)

| Phase / Model | Tokenizer / Discretization | Precision | Mean Tokens | Params | Test Acc (`mean ± std`) | Analytical Est. Energy (`µJ`) |
|---|---|---|---:|---:|---:|---:|
| P1 `RateCodedSNN` | `ToFrame(100)` (`direct_spikes`) | FP32 | 100.00 | 108,820 | `73.48% ± 1.35%` | `1.21` *(AC only)* |
| P1 `GRUBaseline` | `ToFrame(100)` | FP32 | 100.00 | 420,628 | `78.09% ± 1.80%` | `191.49` |
| P1 `SpikingSSMBaseline` (`sdn`) | `ToFrame(100)` | FP32 | 100.00 | 192,710 | `80.68% ± 2.08%` | `57.81` |
| P1 `S5Baseline` | `ToFrame(100)` | FP32 | 100.00 | 225,300 | `84.14% ± 1.61%` | `71.37` |
| P1 `TransformerBaseline` | `ToFrame(100)` | FP32 | 100.00 | 357,524 | `86.26% ± 1.54%` | `116.59` |
| P2 `FixedFrameControl` + `SpikingSSM` | `ToFrame(100)` | FP32 | 100.00 | 192,710 | `79.87% ± 1.22%` | `57.77` |
| P2 `SigmaDelta` (`K=16`) + `SpikingSSM` | `SigmaDelta` binary | FP32 | 16.67 | 192,710 | `82.39% ± 1.47%` | `3.29` |
| P2 `SigmaDelta` (`K=100`) + `SpikingSSM` | `SigmaDelta` binary | FP32 | 104.55 | 192,710 | `86.70% ± 0.98%` | `18.32` |
| P2 `ALIF` (`K=64`) + `SpikingSSM` | `ALIF` binary | FP32 | 66.36 | 209,478 | `83.80% ± 0.22%` | `12.50` |
| P2 `BRF` (`K=64`) + `SpikingSSM` | `BRF` binary | FP32 | 83.90 | 209,350 | `70.51% ± 2.32%` | `16.28` |
| P3 `TimeConditionedS5` (`ARCH-04` at K=64) | `SigmaDelta K=100` / `K=64` (ZOH) | FP32 | 104.55 / 67.29 | 225,300 | `87.82% ± 0.85%` / `86.84% ± 0.61%` | `74.63` / `48.05` |
| P3 `VariableDtSpikingSSM` (`ARCH-01-ZOH`) | `GradedSD 8b K=64` (ZOH) | FP32 | 67.29 | 225,556 | `87.66% ± 0.11%` | `31.30` |
| P3 `VariableDtSpikingSSM` (`ARCH-02`) | `SigmaDelta K=64` (`Dirac`, binary) | FP32 | 67.29 | 225,556 | `87.59% ± 2.29%` | `22.96` *(22.98 HV-09)* |
| P3 `VariableDtSpikingSSM` (`ARCH-02-ZOH-QAT`) | `SigmaDelta K=64` (ZOH, binary, QAT) | FP32 / QAT | 67.29 | 225,556 | `84.23% ± 0.54%` *(0.50% in HV04)* | `~22.55` |
| P4 `ARCH-01` (Stage A CUDA / HV-04 CPU) | `GradedSD 8b K=64` (`Dirac`, QAT) | FP32 | 67.29 | 225,556 | `87.40% ± 1.81%` *(Stage A)* / `87.38% ± 1.79%` *(HV-04)* | `30.49` *(seed 42 HV-09)* |
| P4 `ARCH-01` (`FixedPoint` SpiNNaker2) | `GradedSD 8b K=64` (`Dirac`, QAT) | `INT8w/INT16s` | 67.29 | 225,556 | **`87.47% ± 1.79%`** (`+0.09 pp` vs CPU FP32) | *Tier 4–5 BLOCKED* |
| P4 `ARCH-01` (`FixedPoint` Loihi 2) | `GradedSD 8b K=64` (`Dirac`, QAT) | `INT8w/24-bit` | 67.29 | 225,556 | **`87.49% ± 1.81%`** (`+0.10 pp` vs CPU FP32) | *Tier 4–5 BLOCKED* |

### 2. Reconciled Cross-Report Numerical Discrepancies
- **`ARCH-01` FP32 `87.40% ± 1.81%` vs. `87.38% ± 1.79%`:** Verified directly in [stage_a_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4/predeployment/stage_a_manifest.json) vs. [hv04_hv05_full_deployment_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv04_hv05_full_deployment_report.json). Seed `44` scored `2020/2264` (`0.892226`) in Stage A (`device="cuda"`), vs. `2019/2264` (`0.891784`) in `map_full_model.py` (`device="cpu"`) and `training_summary.json` (`cached_dm`). Similarly, `seed=42` scored `0.874558` on `cached_dm` in `training_summary.json` vs. `0.873675` on `raw_dm` in Stage A/HV-04. Cause: FP32 CPU-vs-GPU rounding and dynamic `GradedQuantizer` `amax` batch-level tie-breaking on a 1-sample decision boundary. Both are genuine; `stage_a_manifest.json` is authoritative for CUDA FP32 reference, while `hv04_hv05_full_deployment_report.json` is authoritative for paired CPU FP32-vs-fixed-point comparison.
- **`ARCH-04` and `ARCH-05` in Phase 4:** Defined in [phase-4-protocol-clarifications.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-protocol-clarifications.md), `ARCH-04` (`TimeConditionedS5`) was evaluated in Stage A and `HV-11` (`seed=42`, `86.53%`), but omitted from Stage B (`stage_b_fidelity_report.json`) and Stage D (`hv04_hv05_full_deployment_report.json`), and `ARCH-05` (`TimeConditionedS5 INT8w/INT16s PTQ`) was not executed in original Phase 4. **Superseded (Phase 4.1 WP1.2):** Both `ARCH-04` (`86.84% ± 0.61%`) and `ARCH-05` (`87.01% ± 0.79%` SP2, `87.04% ± 0.72%` L2 `NON_SPIKING_EMULATOR`) were evaluated across 3 seeds in [wp1-2-arch04-arch05-deployment.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wp1-2-arch04-arch05-deployment.md).

### 3. Stage B Precision & Decay Ablations (`ARCH-01` Seed 42, $N=2{,}264$)
- **Mixed Precision (`HV-03`, `HV-06`):** `spinnaker2_int8w_int16s` (`87.54%`, `+0.18 pp`, `100.20%` retention, `0` saturations, `diag32` state rel L2 `0.1613`), `loihi2_int8w_24bit` (`87.54%`, `100.20%` retention, `0` saturations), `int16_uniform_reference` (`87.59%`, `100.25%` retention), vs. **`int8_uniform_negative_control` (`78.49%`, `-8.88 pp`, `89.84%` retention, state rel L2 `0.3601`)**.
- **Decay Approximations & Causal Integrity (`HV-07`):** `direct_exp` (`87.41%`; `shuffled_delta_t`: `47.31%`; `uniform_reference`: `13.38%`), `log1p_lut@128` (`88.34%`, `32 KiB`), `log1p_lut@256` (`87.54%`, `64 KiB`; `shuffled`: `47.04%`; `uniform`: `11.75%`), `pwl@128` (`87.81%`), vs. `uniform_lut@256` (`24.91%`) and `radix2_shift` (`55.39%`).
- **Non-Spiking Ops:** `fixed_point_int32` LayerNorm + `pwl_16seg`/`lut_256` GLU sigmoid retains `87.54%` (`100.20%` retention); naive `static_affine_folded` collapses to `27.47%`.

### 4. Host Latency, Energy, Stress Tests & Missing Metrics (`HV-08`–`HV-12`)
- **Latency (`HV-08`, `HV-11`, Windows 11 host):** For `ARCH-01` ($B=1$), `CPU-1T` achieves `5.92 ms` median `T_model` (`q_RTF = 0.0081`), `18.26 ms` `T_tok`, `24.58 ms` `T_e2e`; `CUDA` achieves `12.54 ms` `T_model`, `70.13 ms` `T_tok`, `83.90 ms` `T_e2e`, while leading batched throughput ($B=64$: `3,231.4` model samples/s, `466.0` E2E samples/s).
- **Energy (`HV-09`):** Tier 1 Horowitz `45 nm` compute-only proxy (`30.49 µJ` for `ARCH-01`, `22.98 µJ` for `ARCH-02`, `5.89 µJ` for `K=16`); Tier 3 `nvidia-smi` host GPU board power (`40.35 ± 0.54 mJ/sample` for `ARCH-01`, `155.14 ± 8.45 mJ` for `ARCH-02`, `129.77 ± 4.73 mJ` for `K=16`). CPU RAPL (`UNAVAILABLE_WINDOWS_HOST`) and Tier 4–5 silicon energy (`BLOCKED`) are missing.
- **Stress Tests (`HV-10`):** Real SHD `K=128` ($N=2{,}264$): `81.32%` FP32 -> `81.18%` (`spinnaker2_int16`, `99.84%` ret) / `81.40%` (`loihi2_24bit`, `100.11%` ret), `0` saturations. **Synthetic `K=512` ($N=16$ synthetic inputs — NOT a dataset accuracy benchmark):** relative state L2 drift stays bounded (`0.2123 -> 0.2119 -> 0.2099 -> 0.2108`), logit cosine similarity `0.999996`, `0` saturations.
- **Missing Benchmarks:** `LRA` (`sCIFAR`/`ListOps`/`Path-X`), `Char-LM`/perplexity, and physical chip latency/energy/NoC measurements (`N-MNIST`, `DVS128 Gesture`, and `SSC` completed in Phase 4.1 Wave 4 below).

### 5. Phase 4.1 Wave 4 Cross-Modal Results (`ARCH-01`, 3 Seeds: `42, 43, 44`, Fixed-Point Software Emulation)

Authoritative consolidated artifact: [cross_modal_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wave-4/cross_modal_comparison.csv) (detailed analysis in [wave-4-cross-modal-results.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-cross-modal-results.md) and [wave-4-final-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-final-report.md)).

| Modality | Tokenizer | Params | Mean Tokens | FP32 Acc (`mean ± std`) | SpiNNaker2 `INT8w/INT16s` (`log1p_lut@256`) | Loihi 2 `INT8w/24-bit` (`log1p_lut@256`) | Retention (SP2 / L2) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **N-MNIST** (`N=10,000`) | `SigmaDelta` (`2312 ch`, `K=32`, `theta=38.3125`) | `430,602` | `31.97` (`max=57`) | **`98.13% ± 0.09%`** | `98.12% ± 0.10%` | `98.13% ± 0.09%` | `99.99% ± 0.03%` / `100.00% ± 0.02%` | `247.95 MB` |
| **DVS128 Gesture** (`N=264`) | `SpatialPatchEventTokenizer` (`4x4x2->64`, `theta=24.0`, `K=128` cap) | `142,987` | `128.00` *(saturated)* | **`76.01% ± 1.53%`** | `75.51% ± 1.09%` | `75.51% ± 1.09%` | `99.34% ± 0.57%` / `99.34% ± 0.57%` | `145.93 MB` |
| **SSC** (`N=20,382`) | `SigmaDelta` (`700 ch`, `K=64`, `theta=125.50`) | `227,491` | `62.76` (`max=152`) | **`77.95% ± 0.42%`** | `77.92% ± 0.45%` | `77.93% ± 0.44%` | `99.92%` / `99.95%` | `287.10 MB` |

- **Interpretation & Limitations:** These results demonstrate that the common `ARCH-01` (`VariableDtSpikingSSM`, `Dirac + graded_8bit + QAT`) backbone transfers across cochlear audio (`SHD`, `SSC`) and event vision (`N-MNIST`, `DVS128 Gesture`) with `>= 99.3%` fixed-point software-emulation retention when paired with modality-appropriate tokenizers. They do **not** establish that a single identical tokenizer works across all modalities, and on DVS128 Gesture `threshold=24.0` saturates `max_tokens=128` on all test samples, truncating late-gesture events.

---

## Part VII — Hardware Readiness

### 1. SpiNNaker2
- **Analytical Mapping (`HV-04`, `HV-05`):** `ARCH-01` partitions across `11 / 153` ARM Cortex-M4F cores (`7.19%` chip cores): `4` encoder MAC tiles, `4` SSM cores (`2` tiles/layer), `2` LayerNorm+Conv1d+GLU mixer cores, `1` readout core. Peak core SRAM is `56,064 B` (`50.69%` of `108 KiB` usable DTCM) with native hardware `Exp`, or `70,720 B` (`63.95%`) with `256`-entry `log1p_lut`; total `579.13 KiB` allocated (`2.98%` of `19 MiB` SRAM), `requires_lpddr4_spill = false`. Tiny probe (`HV-02`, `7,108` params) fits a single core (`16.30 KiB` data SRAM).
- **C Kernel & SDK Status:** Generated [var_dt_ssm_spinnaker2_kernel.c](file:///d:/neuromorphic-representation-learning/results/phase-4/spinnaker2/simulation/var_dt_ssm_spinnaker2_kernel.c) is an uncompiled 36-line C function for the inner `INT16` complex recurrence only (not a full `py-spinnaker2` executable). `py-spinnaker2` and `brian2` are absent; Docker/WSL2 access failed (`Access is denied`) in sandbox; physical SpiNNcloud/Manchester access is not requested. **Confidence: HIGH.**

### 2. Intel Loihi 2
- **Analytical Mapping (`HV-04`, `HV-05`):** `ARCH-01` maps to `7 / 128` NeuroCores (`5.47%` chip cores), peak NeuroCore SRAM `82,432 B` (`83.85%` of `96 KiB` usable SRAM), total `349.08 KiB` NeuroCore SRAM. `LayerNorm(128)` and `GLU sigmoid` are explicitly marked as offloaded to on-chip Lakemont x86 management cores, and `exact NeuroCore microcode instruction-slot and axon-table limits remain UNVERIFIED until lava-loihi compilation` ([loihi2_probe_diagnostics.json](file:///d:/neuromorphic-representation-learning/results/phase-4/loihi2/simulation/loihi2_probe_diagnostics.json)).
- **NIR & SDK Status:** `check_nir_spiking_subgraph` in [platform_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/phase4/platform_adapter.py) exports only 4 dummy nodes (`Input -> Affine(encoder) -> Affine(classifier) -> Output`), confirming stock `NIR 1.0.8` cannot represent `VariableDtSpikingSSMBlock`, `LayerNorm`, or `GLU`. `lava`, `lava-dl`, and proprietary `lava-loihi` (INRC) are not installed and INRC access has not been requested. **Confidence: HIGH.**

### 3. Numerical Fidelity vs. Physical Deployment & Telemetry

| Level | Evidence Category | Wave 4 Status |
|---|---|---|
| **Level 1** | Software validation | **ESTABLISHED** |
| **Level 2** | Cross-modal validation | **ESTABLISHED** |
| **Level 3** | Fixed-point software emulation | **ESTABLISHED** |
| **Level 4** | Compiled implementation validation | **UNVERIFIED** |
| **Level 5** | Neuromorphic simulator validation | **UNVERIFIED** |
| **Level 6** | Physical silicon validation | **UNVERIFIED** |

- **Verified (Levels 1–3 Software, Cross-Modal & Fixed-Point Emulation):** Bit-accurate `FixedPointVariableDtSpikingSSM` (`INT8w/INT16s` and `INT8w/24-bit`) across `2,264` SHD test samples (`>= 99.90%` retention, `0` saturations, `100/100` determinism in `HV-02`), `10,000` N-MNIST test samples (`99.99%` / `100.00%` retention), `264` DVS128 Gesture test samples (`99.34%` retention), and `20,382` SSC test samples (`99.92%` / `99.95%` retention).
- **Blocked (Levels 4–6 Compiled Kernels, Simulators & Physical Silicon):** Zero SDK cycle-accurate simulation, zero full neurocore/chip compilation (`lava-loihi` / `py-spinnaker2`), zero physical board execution, and zero silicon $E_{\text{syn}}$ or $q_{\text{RTF}}$ measurements. Fixed-point emulation does not establish physical hardware compatibility.

---

## Part VIII — Software Quality and Reproducibility

- **Code Quality & Linter:** Clean modular separation across `data/`, `tokenization/`, `models/`, `training/`, `evaluation/`, `tracking/`, `utils/`. `ruff check src tests scripts` and `mypy src` (`84` source files) pass with `0` errors (**HIGH**).
- **Automated Testing:** `pytest -q` passes `160/160` tests across Phases 0–4.1 (including 5 Wave 4 cross-modal tests in [test_wave4_cross_modal.py](file:///d:/neuromorphic-representation-learning/tests/phase4_1/test_wave4_cross_modal.py) and `test_project_phase_status.py`) (**HIGH**).
- **Dependencies & Reproducibility:** Locked via `requirements-lock.txt` and `env_audit.json`; deterministic seeds (`42, 43, 44`), SHA-256 checkpoint/dataset manifest verification, and local MLflow tracking.
- **Technical Debt:** (1) ~~Stale `README.md`~~ *(resolved via reconciliation with `PROJECT_PHASE_STATUS.md`)*; (2) dynamic per-batch `amax` in legacy FP32 `GradedQuantizer` *(resolved in `WP1.1` via validation-calibrated `FP32-static` `87.34% ± 1.83%`, legacy checkpoints retained)*; (3) `py-spinnaker2` / `lava` SDK integration and full C/microcode compilation paths absent; (4) `ARCH-04`/`ARCH-05` omitted in original Phase 4 *(completed in `WP1.2`)*; (5) legacy Phase 4 `hv09_energy_report.json` single-seed telemetry *(3-seed telemetry completed in `WP1.3`)*; (6) legacy Wave 0 string invariants in `tests/test_project_phase_status.py`.

---

## Part IX — Research Outcomes Assessment

| Outcome | Expected Deliverable | Actual Delivered State | Verdict |
|---|---|---|---|
| **Outcome 1: Embedding Models** | Encoder library, spatio-temporal methodology, multi-modal embedding benchmark | `SigmaDelta`, `ALIF`, `BRF`, `GradedSpike`, `SpatialPatchEventTokenizer` implemented & benchmarked on `SHD`, `N-MNIST`, `DVS128 Gesture`, and `SSC` (DVS128 `max_tokens=128` saturation caveat documented). | **Delivered Across 4 Event Modalities (Software)** |
| **Outcome 2: Efficient Algorithms for Edge** | Spiking SSM family, hardware-friendly precision, quantization & training recipes | `TimeConditionedS5`, `VariableDtSpikingSSM` (`ZOH`/`Dirac`/`Bilinear`/`Euler`, Mode A/B, `graded_8bit`), STE QAT, `INT8w/INT16s` & `24-bit` + `log1p_lut` validated on `SHD`, `N-MNIST`, `DVS128`, `SSC`, and `sMNIST T=784`. Language/LRA benchmarks remain pending. | **Delivered Across 4 Event Modalities + `sMNIST` / Pending `LRA` & `Char-LM`** |
| **Outcome 3: Algorithm–Hardware Design Guidelines** | Evidence-based platform guidelines for SpiNNaker2 & Loihi 2 | 10 quantitative co-design rules ([algorithm-hardware-codesign-guidelines.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/algorithm-hardware-codesign-guidelines.md)) backed by Tier 2 bit-accurate emulation, analytical partitioning, and Tier 3 host telemetry; **0% physical silicon validation**. | **Pre-Silicon Guidelines Complete / Silicon Validation Pending** |

---

## Part X — Critical Gaps and Risks

*(Full ranked analysis in [RESEARCH_GAP_AND_NEXT_STEPS.md](file:///d:/neuromorphic-representation-learning/RESEARCH_GAP_AND_NEXT_STEPS.md).)*

1. **[CRITICAL]** Complete absence of physical **Intel Loihi 2** and **SpiNNaker2** hardware execution, compiler mapping, and silicon energy/latency measurements (`HV-02`–`HV-10` hardware tiers).
2. **[CRITICAL]** Complete absence of external SDK simulation (`lava-nc`/`lava-dl`, `py-spinnaker2`/`brian2`, Docker/WSL2 container verification).
3. **[RESOLVED FOR `N-MNIST`/`DVS128`/`SSC` IN WAVE 4; `LRA`/LANGUAGE PENDING]** Cross-modal software and fixed-point emulation evidence is now established across `SHD`, `N-MNIST`, `DVS128 Gesture` (with `max_tokens=128` cap), and `SSC`; `LRA` and `Char-LM` remain pending.
4. **[HIGH]** Remaining host tokenization bottleneck on **CUDA** (`_forward_vectorized`: `83.6%` for `ARCH-01`, `90.8%` median / `91.4%` mean for `ARCH-02`, `93.7%` for `K=100` in historical `HV-08`; **CPU-1T resolved to `28.4%–40.1%` in `WP2.1`**) and absence of a compiled end-to-end ingress + SSM kernel (including `LayerNorm`/`GLU` without host offload).
5. **[HIGH]** No language-oriented (`Char-LM` / perplexity) or `LRA` (`sCIFAR`/`ListOps`) spiking SSM evaluations yet *(note: real long-sequence `sMNIST T=784` [`95.42% ± 1.18%`] and `SHD K=512` [`99.57%` FXP retention; `99.34%` on `1,394` samples with $L \ge 512$] were completed in Phase 4.1 `WP3.3`)*.
6. **[RESOLVED IN `WP2.3`/`WP3.2`]** Phase 3 WP4 `TemporalSpikingPCN` used non-spiking `F.relu`, while `WP2.3` confirmed the `10.91 pp` matched-architecture `e-prop` gap vs `SG-BPTT`, and `WP3.2` resolved `0.5×`/`2.0×` playback speed collapse (`77.7%–82.0%` at `5.05–6.85 pp` `1.00×` trade-off).
7. **[RESOLVED IN `WP1.1`/`WP1.2`/RECONCILIATION]** `WP1.1` introduced `FP32-static` (`87.34% ± 1.83%`, 0 CPU/CUDA mismatches), `WP1.2` completed `ARCH-04`/`ARCH-05`, and root `README.md` is now synchronized with [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md).

---

## Part XI — Recommended Next Research Milestones

1. **Maintain Status Synchronization (Ongoing):** Follow the maintenance rule in [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md) — any PR closing a phase or wave updates the canonical status file. *(Previously open `WP1.1`, `WP1.2`, and `README.md` sync items are complete.)*
2. **Resolve Hardware Access & Provision Isolated Linux/Docker SDK Environment (Critical Path, Weeks 1–3):** Verify WSL2 + Docker Desktop on host outside sandbox; launch `spinnaker2/py-spinnaker2` Docker image and isolated `lava-nc`/`lava-dl` WSL2 venv; submit PI-approved INRC (Loihi 2) and SpiNNcloud/Manchester (SpiNNaker2) access requests.
3. **Run External SDK Cycle/Compiler Simulation & Minimal Physical Probe (`HV-02` Tier 3–4):** Compile and run the `7,108`-param `HV-02` tiny probe (`d=32, P=16, L=1`) in `py-spinnaker2`/`Brian2` and `lava-nc`, then on 1 physical SpiNNaker2 chip / Loihi 2 board to validate `exp()`, `LayerNorm`, and `GLU` microcode/C compilation.
4. **Full Physical Chip Deployment & Real Silicon Energy/Latency (`HV-04`–`HV-09` Tier 4–5):** Deploy `ARCH-01` (`graded_8bit`) and `ARCH-02` (`binary`) onto physical SpiNNaker2 and Loihi 2; measure true $q_{\text{RTF}}$, $E_{\text{syn}}$, NoC packet drops, and Lakemont/ARM offload latency against the ~20 W edge target.
5. **Follow-Up Cross-Modal & DVS128 Token-Cap Sweep:** *(`N-MNIST`, `DVS128 Gesture`, and `SSC` 3-seed software & FXP completed in Wave 4; `WP3.2` speed invariance completed on SHD.)* Sweep `DVS128 Gesture` `SpatialPatchEventTokenizer` `threshold`/`max_tokens` beyond `128` to eliminate truncation, and optionally add `ToFrame` fixed-window baselines for `N-MNIST`, `DVS128 Gesture`, and `SSC` to test **H1** cross-modally.
6. **Sequence Scaling & Language-Oriented Extension:** Evaluate `VariableDtSpikingSSM` + `TBPTT (W=64)` on `CharLevelLanguageDataset` / `WikiText` and `LRA` (`sCIFAR`, `ListOps`).
7. **Publication Synthesis:** Combine `SHD`, `N-MNIST`, `DVS128 Gesture`, `SSC`, and physical SpiNNaker2/Loihi 2 silicon telemetry into a target submission (e.g., *Neuromorphic Computing and Engineering*, *NeurIPS*, or *ICLR*).

---

## Part XII — Final Research Assessment

1. **What was the original research problem?** Establishing a principled, hardware-compatible front-end representation layer (`raw asynchronous spike events -> spatio-temporal tokens -> spiking sequence backbone`) and validating algorithm–hardware co-design across SpiNNaker2 and Intel Loihi 2.
2. **What has been implemented?** Complete modular Python codebase covering Phase 0–3 datasets/tokenizers/variable-$\Delta t$ SSMs/learning rules, Phase 4 bit-accurate fixed-point emulation/decay approximations/analytical partitioning/host harnesses, and Phase 4.1 Waves 0–4 (`WP1.1`–`WP1.3`, `WP2.1`–`WP2.3`, `WP3.1`–`WP3.4`, Wave 4 cross-modal runner & tests), with **`160` passing `pytest` tests** (`ruff` & `mypy` `84` files clean; see [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md)).
3. **What has been scientifically demonstrated?** On **SHD** in software/GPU/CPU simulation: (a) `SigmaDelta` and `ALIF` event-driven tokenizers strictly dominate `ToFrame(100)` across accuracy, sparsity, and analytical SynOps (`H1`, `H2`); (b) continuous-time $\bar{A}(\Delta t_k)$ conditioning and `Dirac` discretization outperform uniform discrete SSMs and scalar `logΔt` controls (`H1`, `H3`), proven causally (`-30` to `-46 pp` shuffle collapse); (c) `SG-BPTT`/`TBPTT (W=64)` outperform `e-prop` and ReLU `PCN` in supervised accuracy (`H4`, confirmed in matched-arch `WP2.3`); (d) bit-accurate `INT8w/INT16s` and `INT8w/24-bit` with `log1p_lut` preserve `99.92%–100.49%` of FP32 accuracy on **SHD** (and `99.99%–100.00%` on `N-MNIST`, `99.92%–99.95%` on `SSC`, **`99.34% ± 0.57%` on `DVS128 Gesture`**, `99.57%` on SHD `K=512`), where uniform `INT8` and `uniform_lut` collapse (`H5`). Wave 4 also demonstrates cross-modal transfer of `ARCH-01` across `N-MNIST` (`98.13% ± 0.09%`), `DVS128 Gesture` (`76.01% ± 1.53%`, `max_tokens=128` saturated), and `SSC` (`77.95% ± 0.42%`) without `ToFrame` baselines on those three datasets.
4. **What has only been demonstrated through software or analytical estimation?** All `HV-02`–`HV-10` and `HV-12` hardware/emulation claims: `11`-core SpiNNaker2 / `7`-NeuroCore Loihi 2 SRAM/NoC partitions, Horowitz `45 nm` energy estimates (`5.89–30.49 µJ`), `NIR` 4-node structural export, C kernel inner-loop template/host verification, and Tier 2 integer fixed-point accuracy across SHD, `N-MNIST`, `DVS128 Gesture`, and `SSC`.
5. **What remains blocked or unverified?** All external SDK simulators (`lava-nc`, `py-spinnaker2`, `brian2`), compiled target deployment (Level 4), physical `Loihi 2` and `SpiNNaker2` execution and silicon telemetry (Level 6 / Tier 4–5), Windows CPU RAPL energy, and `LRA`/`Char-LM` benchmarks. *(Cross-modal `N-MNIST`, `DVS128 Gesture`, and `SSC` software & FXP validation [`HV-12`] completed in Phase 4.1 Wave 4.)*
6. **What is the current project maturity?** **High software & cross-modal emulation maturity (Hardware Levels 1–3 ESTABLISHED across `SHD`, `N-MNIST`, `DVS128 Gesture`, `SSC`); pre-silicon / UNVERIFIED for Hardware Levels 4–6 and `LRA`/language scaling.**
7. **What is the single most important next milestone?** **Provisioning the isolated Linux/Docker SDK environment (`py-spinnaker2` / `lava-nc`) and securing physical SpiNNaker2 / Loihi 2 access** to run the `HV-02` tiny probe on real silicon, validating whether analytical SRAM/Lakemont/ARM assumptions hold in hardware compilation and physical energy telemetry.
8. **Is the research ready for physical neuromorphic hardware validation?** **Yes, at the checkpoint and numerical-contract level (`ARCH-01`, `ARCH-02`, and `HV-02` probe are frozen, verified, and quantized to `INT8w/INT16s` & `INT8w/24-bit`),** *provided* the team resolves the missing compiler wrappers (`LayerNorm`/`GLU`/full C kernel beyond the inner SSM loop), Linux SDK containers, and institutional board access.
9. **Is the research ready for a publication submission, or is more evidence required?** **Strong software/pre-silicon co-design evidence is now available across 4 event modalities (`SHD`, `N-MNIST`, `DVS128 Gesture`, `SSC`);** however, a flagship three-stream paper still requires **(a) actual simulator (`py-spinnaker2`/`Lava`) or physical silicon measurements on `HV-02`/`ARCH-01` (Levels 4–6)**, and **(b) resolving DVS128 `max_tokens=128` truncation (plus optional cross-modal `ToFrame` baselines for H1).**

---

## Part XIII — Evidence and Artifact Index

| Category | Key File / Artifact | Git / Verification Reference |
|---|---|---|
| **Git History** | Commits `9abd249`, `cb15e33`, `7d97c9c`, `c0ec910`, `120488b`, `13c8872` | Verified via `git log --stat --all` |
| **Phase 0 Foundations** | [problem-statement.md](file:///d:/neuromorphic-representation-learning/research/problem-statement.md), [research-gap-matrix.md](file:///d:/neuromorphic-representation-learning/research/gap-analysis/research-gap-matrix.md), [testable-hypotheses.md](file:///d:/neuromorphic-representation-learning/research/hypotheses/testable-hypotheses.md), [phase-0-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-0/phase-0-completion-report.md) | `9abd249`; `test_phase0_qa.py` (`5/5` pass) |
| **Phase 1 Baselines** | [phase-1-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/phase-1-completion-report.md), [shd aggregated](file:///d:/neuromorphic-representation-learning/results/phase-1/shd_multi_seed/aggregated_comparison.md), [smnist aggregated](file:///d:/neuromorphic-representation-learning/results/phase-1/smnist_multi_seed/aggregated_comparison.md), [reproduction-status.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/reproduction-status.md) | `cb15e33`, `7d97c9c`; `27` ckpts in `experiments/phase-1/` |
| **Phase 2 Tokenizers** | [phase-2-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-2/phase-2-completion-report.md), [aggregated_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-2/aggregated_comparison.csv), [experiment_status_audit.json](file:///d:/neuromorphic-representation-learning/results/phase-2/experiment_status_audit.json), [sigma_delta_calibrated.json](file:///d:/neuromorphic-representation-learning/configs/phase-2/tokenizer/sigma_delta_calibrated.json) | `c0ec910`; `42` ckpts in `experiments/phase-2/`; `38/38` Phase 0–2 tests pass |
| **Phase 3 Sequence Models** | [phase-3-completion-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/phase-3-completion-report.md), [month-8-learning-decision-g3.md](file:///d:/neuromorphic-representation-learning/docs/phase-3/month-8-learning-decision-g3.md), [wp2_wp3_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp2_wp3_aggregated.csv), [wp4_aggregated.csv](file:///d:/neuromorphic-representation-learning/results/phase-3/aggregated/wp4_aggregated.csv), [execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/execution_queue.json) | `120488b`; `135` ckpts in `results/phase-3/raw/`; `19/19` `tests/phase3` pass |
| **Phase 4 Audit & Reports** | [phase-4-repository-audit.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-repository-audit.md), [phase-4-protocol-clarifications.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-protocol-clarifications.md), [hardware-readiness-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/hardware-readiness-report.md), [phase-4-hardware-validation-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/phase-4-hardware-validation-report.md), [numerical-fidelity-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/numerical-fidelity-report.md), [early-hardware-probe-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/early-hardware-probe-report.md), [algorithm-hardware-codesign-guidelines.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/algorithm-hardware-codesign-guidelines.md) | `13c8872`; `14/14` `tests/phase4` pass; `ruff` clean |
| **Phase 4 JSON Artifacts** | [env_audit.json](file:///d:/neuromorphic-representation-learning/env_audit.json), [stage_a_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4/predeployment/stage_a_manifest.json), [stage_b_fidelity_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/stage_b_fidelity_report.json), [hv02_early_probe_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/probes/hv02_early_probe_report.json), [hv04_hv05_full_deployment_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv04_hv05_full_deployment_report.json), [hv08_latency_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv08_latency_report.json), [hv09_energy_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv09_energy_report.json), [hv10_hv12_stress_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv10_hv12_stress_report.json), [cpu_gpu_reference_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/baselines/cpu_gpu_reference_report.json), [phase4_master_summary.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/phase4_master_summary.json) | Directly inspected & cross-checked |
| **Phase 4.1 Wave 4** | [wave-4-initial-audit.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-initial-audit.md), [wave-4-cross-modal-results.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-cross-modal-results.md), [wave-4-final-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-final-report.md), [cross_modal_comparison.csv](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wave-4/cross_modal_comparison.csv), [execution_queue.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/wave-4/execution_queue.json) | `e1f291b`–`ab5352e`; `160/160` `pytest` pass; `ruff` & `mypy` (`84` files) clean |
