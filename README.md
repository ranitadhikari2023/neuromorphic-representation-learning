# Neuromorphic Representation Learning for Sequence Modelling

[![CI](https://github.com/ranitadhikari2023/neuromorphic-representation-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/ranitadhikari2023/neuromorphic-representation-learning/actions/workflows/ci.yml)

**Event-Driven Spatio-Temporal Tokenization, Variable-Δt Spiking State Space Models, and Pre-Silicon Algorithm–Hardware Co-Design**

- **Research Leads:** Dr Oliver Rhodes and Dr Luca Peres
- **Author:** Ranit Adhikari
- **Repository:** `ranitadhikari2023/neuromorphic-representation-learning`
- **Canonical Status Source:** [PROJECT_PHASE_STATUS.md](PROJECT_PHASE_STATUS.md) *(Last verified: `2026-12-22`, baseline commit `63245b2`)*
- **Current Development Status:** Phases 0–3 completed on Spiking Heidelberg Digits (SHD) and Sequential MNIST pilot; Phase 4 completed through Tier 1–3 software fixed-point emulation, analytical multi-core mapping, and host CPU/GPU telemetry; Phase 4.1 Waves 0–4 completed, including 3-seed cross-modal training and fixed-point emulation (`HV-12`, software-only scope) on `N-MNIST` (`98.13% ± 0.09%`), `DVS128 Gesture` (`76.01% ± 1.53%`, **capped at `max_tokens=128`**), and `SSC` (`77.95% ± 0.42%`). Hardware Readiness Levels 1–3 are **ESTABLISHED**; Levels 4–6 (SDK compilation, neuromorphic simulator execution, and physical silicon measurement on Intel Loihi 2 / SpiNNaker2) and `LRA`/language remain **UNVERIFIED** / pending.

---

## 1. Research Overview

Mainstream deep learning processes sequential inputs through a standardized three-stage pipeline:

`Raw Sensory Data -> Tokenization / Embedding -> Token Sequence -> Sequence Backbone (Transformer / SSM)`

Neuromorphic sensors—such as Dynamic Vision Sensors (DVS) and silicon cochleas—instead emit sparse, asynchronous address-event tuples $e_k = (c_k, p_k, t_k)$ at microsecond temporal resolution. Conventional neuromorphic workflows face two structural limitations:

1. **Fixed-Window Frame/Voxel Binning:** Grouping asynchronous events into fixed slices $\Delta T$ (e.g., `ToFrame`) destroys sub-window spike ordering during rapid bursts and generates overwhelmingly empty dense tensors during quiescent intervals, wasting MACs and Network-on-Chip (NoC) bandwidth.
2. **Dense Floating-Point Front-Ends & Unconstrained Models:** Learned GPU front-ends (`EST`, `Matrix-LSTM`) and unconstrained FP32 sequence models rely on dense activations, dynamic normalization, or $O(T)$ sequential backpropagation that violate the fixed-point arithmetic and on-chip SRAM budgets of neuromorphic processors.

This project investigates an end-to-end **three-level neuromorphic representation bridge**:

```text
Raw Asynchronous Spike Events (us scale)
  -> Event-Driven Spatio-Temporal Tokenization (adaptive / innovation-triggered)
  -> Variable-dt Spiking Sequence Modelling (continuous-time SSMs over irregular intervals)
  -> Hardware-Aware Numerical Representation (STE QAT & mixed-precision fixed-point)
  -> Neuromorphic Deployment Target (SpiNNaker2 / Intel Loihi 2; pre-silicon mapped)
```

---

## 2. Research Objectives

The programme is structured around three coupled research streams:

- **Stream 1 — Spatio-Temporal Representation Learning:** Formalize spike-to-token front-ends using `SigmaDelta` innovation triggers, Adaptive LIF (`ALIF`), Balanced Resonate-and-Fire (`BRF`), and multi-bit graded spike payloads (`GradedQuantizer`) to compress raw microsecond event streams into sparse tokens without fixed-window information loss.
- **Stream 2 — Efficient Spiking Sequence Modelling:** Develop continuous-time variable-$\Delta t$ sequence backbones (`TimeConditionedS5`, `VariableDtSpikingSSM`) that process irregular inter-token intervals $\Delta t_k$, and evaluate surrogate-gradient BPTT (`SG-BPTT`), truncated BPTT (`TBPTT`), causal `e-prop`, and predictive coding (`PCN`) across accuracy, memory scaling, and continual learning.
- **Stream 3 — Algorithm–Hardware Co-Design:** Enforce real hardware constraints—`INT8` weights, 16/24-bit fixed-point states, contractive decay lookup tables (`log1p_lut`), on-chip SRAM limits, and NoC packet traffic—targeting **SpiNNaker2** and **Intel Loihi 2** under dual-track NeuroBench evaluation principles.

---

## 3. Research Hypotheses

Five falsifiable hypotheses (`H1–H5`) were formulated in Phase 0 ([testable-hypotheses.md](research/hypotheses/testable-hypotheses.md)). Their current empirical status reflects completed SHD/sMNIST software experiments and Phase 4 pre-silicon validation:

| ID | Hypothesis Summary | Current Empirical Status | Primary Evidence |
|---|---|---|---|
| **H1** | **Temporal Representation Fidelity:** Timing-preserving learned/event-driven tokenizers outperform fixed-window binning at matched token budgets and depend on fine spike timing. | **Supported on SHD (Fixed-Window Binning); Cross-Modal Transfer Only (Wave 4)** | **SHD only:** `SigmaDelta K=100` (`86.70% ± 0.98%`) > `FixedFrameControl` (`79.87% ± 1.22%`); `ALIF K=64` tokenizer probe `72.38%` vs `53.27%`; $\Delta t_k$ shuffle collapses `TimeConditionedS5` by `-46.35 pp`. Wave 4 has **no fixed-window binning baseline** for `N-MNIST` (`98.13% ± 0.09%`), `DVS128` (`76.01% ± 1.53%`, `128`-token cap), or `SSC` (`77.95% ± 0.42%`). |
| **H2** | **Event-Driven Sparsity Pareto:** Innovation-triggered tokenization dominates fixed-rate tokenization across the accuracy–sparsity–SynOps frontier. | **Supported on SHD; Transfer on N-MNIST/SSC** *(with $0.5\times/2.0\times$ speed-scale caveat)* | `SigmaDelta K=16` reaches `82.39% ± 1.47%` at `16.67` tokens/sample (`493.6x` event compression, `99.17%` token sparsity, `0` front-end MACs); Wave 4 `N-MNIST` reaches `98.13% ± 0.09%` at `31.97` tokens/sample (`46.5x` compression). |
| **H3** | **Spiking SSMs for Long-Range Sequences:** Diagonal Spiking SSMs outperform SRNNs and Spiking Transformers in scaling and accuracy-per-SynOp at $L \ge 10^3$. | **Supported on `sMNIST T=784`, `SHD K=512`, & `SSC`** | On `sMNIST T=784`, `SpikingSSMBaseline` (`90.30%`) / `VariableDtSpikingSSM` (`95.42% ± 1.18%`) beat `GRUBaseline` (`36.93%`); `SHD K=512` `99.57%` FXP ret. (`99.34%` on `L>=512`); Wave 4 `SSC` (`N=20,382`) reaches `77.95% ± 0.42%`. |
| **H4** | **Free-Energy Local Learning at Sequence Scale:** Local learning (`PCN`, `e-prop`) reduces memory/forgetting but trails `SG-BPTT` on stationary sequences without hybrid modulation. | **Refuted for Supervised Parity / Supported for Memory** | `e-prop` (`66.53%`) and `PCN` (`5.34–7.67%`) cut `K=512` peak VRAM (`4.92x–8.53x`) but miss Gate G3 accuracy parity (`WP2.3` matched-arch gap `10.91 pp`) and fail `Split-SHD` retention; fallback to `SG-BPTT` + `TBPTT`. |
| **H5** | **Hardware-Aware Co-Design:** Fixed-point mixed precision, SRAM budgeting, and sparse/graded spikes retain $\ge 95\%$ FP32 accuracy while lowering physical $E_{\text{syn}}$ and achieving $q_{\text{RTF}} \le 1$. | **Verified in Software Emulation / Unvalidated on Silicon** | Bit-accurate `INT8w/INT16s` (SpiNNaker2) and `INT8w/24-bit` (Loihi 2) software emulation retain `99.92%–100.49%` on `SHD` (`N=2,264`), `99.99%–100.00%` on `N-MNIST`, `99.92%–99.95%` on `SSC`, and **`99.34% ± 0.57%` on `DVS128 Gesture`**; silicon telemetry unverified (Levels 4–6). |

---

## 4. Research Architecture

The implemented end-to-end architecture spans microsecond event ingestion, event-driven tokenization, variable-$\Delta t$ state-space sequence modelling, quantization-aware training, bit-accurate fixed-point software emulation, and pre-silicon hardware mapping:

```mermaid
flowchart LR
    A["Raw Microsecond Events: RawEventBatch (t_us int64, x uint16, p uint8)"] --> B["Event Tokenizer Families: SigmaDelta | ALIF | BRF | GradedSpike | SpatialPatch"]
    B --> C["TokenizationOutput: tokens [B, K_max, D_tok], token_timestamps_us, token_lengths"]
    C --> D["Delta-t Extractor: dt_k = clamp(t_k - t_{k-1}, 1us, 2s) + valid_mask state freeze"]
    C --> E["VariableDtSpikingSSM / TimeConditionedS5: Encoder -> LayerNorm -> Complex Diagonal SSM -> Reset -> Conv1d+GLU"]
    D --> E
    E --> F["Training and QAT: SG-BPTT / TBPTT (W=64) + STE INT8w / INT16s Fake-Quant"]
    F --> G["Tier 2 Bit-Accurate Emulation: FixedPointVariableDtSpikingSSM (INT8w/INT16s, INT8w/24b, log1p_lut, int32 LayerNorm)"]
    G --> H["Tier 2-3 Analytical Mapping & Host Benchmarks: SpiNNaker2 (11 ARM cores, C kernel template), Loihi 2 (7 NeuroCores + Lakemont, NIR 4-node audit), Host CPU/GPU Telemetry"]
```

*(Note: Node `H` represents analytical partitioning, uncompiled C kernel generation, and host CPU/GPU telemetry. External SDK simulation and physical chip execution are not yet provisioned.)*

---

## 5. Implemented Research Components

All documented components reside in [src/neuromorphic_learning/](src/neuromorphic_learning/):

### Data and Event Processing
- **Raw Event Contracts & Collation ([data/base.py](src/neuromorphic_learning/data/base.py)):** `RawEventBatch`, `SequenceDataModule`, `sparse_event_collate()`, and deterministic stratified splitting.
- **SHD CSR Pipeline ([data/datasets/shd.py](src/neuromorphic_learning/data/datasets/shd.py), [shd_raw_manifest.json](data/manifests/shd_raw_manifest.json)):** Lossless microsecond CSR `.pt` caches (`7,340` train / `816` val / `2,264` official speaker-held-out test) alongside preserved Phase 1 `ToFrame(100)` caches.
- **Dataset Registry & Loaders ([data/datasets/](src/neuromorphic_learning/data/datasets/)):** Downloaded and verified loaders for `SHD`, `Sequential MNIST`, `N-MNIST` (`nmnist_raw_events.py`), `DVS128 Gesture` (`dvs_gesture_raw_events.py`), and `SSC` (`ssc_raw_events.py`); implemented loaders (untrained) for `LRA` (`sCIFAR`, `ListOps`) and `CharLevelLanguageDataset` (`language.py`).
- **Tokenization Output & Cache ([evaluation/tokens.py](src/neuromorphic_learning/evaluation/tokens.py), [data/datasets/phase3/token_cache.py](src/neuromorphic_learning/data/datasets/phase3/token_cache.py)):** Standardized `TokenizationOutput` interface and `FrozenTokenDataset` for deterministic Phase 3/4 caching.

### Representation Learning
- **Event Tokenizers ([tokenization/](src/neuromorphic_learning/tokenization/)):**
  - `FixedFrameControlTokenizer` (`base.py`): `ToFrame(100)` control wrapper.
  - `SigmaDeltaTokenizer` (`sigma_delta.py`): Vectorized `500 us` step accumulator with `soft_reset` innovation thresholding ($\|r\|_1 \ge \theta$).
  - `ALIFTokenizer` (`alif.py`): Learnable `(700 -> 128)` Adaptive LIF population with heterogeneous $\tau_m \in [2, 20]\text{ ms}$, $\tau_a \in [50, 500]\text{ ms}$, detached reset (`z_det`), and token-budget regularization.
  - `BRFTokenizer` (`brf.py`): Damped complex harmonic oscillators with smooth refractory state (evaluated and rejected on SHD).
  - `GradedSpikeTokenizer` & `GradedQuantizer` (`graded.py`): Symmetric/asymmetric STE multi-bit (`8`/`16`-bit) payload wrapper preserving exact `0.0` sparsity.
  - `SpatialPatchEventTokenizer` (`dvs_gesture_raw_events.py`, registered in `tokenization/registry.py`): `4x4x2` spatial-polarity patch tokenizer for `32x32x2` DVS128 event streams (`64` patches, default `token_dim=64`).

### Sequence Modelling
- **Phase 1 Baselines ([models/ann/](src/neuromorphic_learning/models/ann/), [models/snn/](src/neuromorphic_learning/models/snn/), [models/spiking_ssm/](src/neuromorphic_learning/models/spiking_ssm/)):** `GRUBaseline`, `TransformerBaseline`, `S5Baseline` (HiPPO-LegS + Kogge-Stone parallel scan), `RateCodedSNN` (`snnTorch`), and `SpikingSSMBaseline` (adapted `shenshuaijie/SDN`).
- **Phase 2–3 Tokenized & Variable-$\Delta t$ Pipelines:**
  - `TokenizedSequenceClassifier` ([tokenized_pipeline.py](src/neuromorphic_learning/models/tokenized_pipeline.py)): Couples any `BaseEventTokenizer` with downstream sequence backbones and valid-length spike masking.
  - `TimeConditionedS5` ([time_conditioned_s5.py](src/neuromorphic_learning/models/ann/time_conditioned_s5.py)): Continuous-time diagonal S5 with per-step $\bar{A}(\Delta t_k)$.
  - `VariableDtSpikingSSM` ([variable_dt_ssm.py](src/neuromorphic_learning/models/spiking_ssm/variable_dt_ssm.py)): Continuous-time spiking SSM supporting `zoh`, `dirac`, `bilinear`, and `euler` discretization ([dt_discretization.py](src/neuromorphic_learning/models/spiking_ssm/dt_discretization.py)), `parallel_no_reset` (Mode A) vs. `sequential_reset` (Mode B) spiking ([spiking_resets.py](src/neuromorphic_learning/models/spiking_ssm/spiking_resets.py)), `binary` vs. `graded_8bit`/`16bit` emission, `LogDtSequenceControl` ([time_features.py](src/neuromorphic_learning/models/spiking_ssm/time_features.py)), and padding state freeze ([variable_dt_dynamics.py](src/neuromorphic_learning/models/spiking_ssm/variable_dt_dynamics.py)).

### Learning and Training
- **Standard & Truncated Training ([training/trainer.py](src/neuromorphic_learning/training/trainer.py), [tbptt.py](src/neuromorphic_learning/training/tbptt.py)):** Phase-aware `SG-BPTT` trainer with STE QAT (`variable_dt_ssm.py`) and chunked `TBPTT` (`W=8, 16, 64`) carrying detached recurrent states across chunks.
- **Local Learning & Continual Evaluation ([training/eprop.py](src/neuromorphic_learning/training/eprop.py), [predictive_coding.py](src/neuromorphic_learning/training/predictive_coding.py), [continual_learning.py](src/neuromorphic_learning/training/continual_learning.py)):** Causal forward-only `EPropSpikingSequenceModel` (`symmetric` / `random` broadcast feedback), `TemporalSpikingPCN` (D1, `F.relu` activations) and `HybridLocalPCReadout` (D2), and 4-task `Split-SHD` class-incremental evaluation.

### Hardware Co-Design & Evaluation
- **Phase 1–3 Evaluation & Tracking ([evaluation/](src/neuromorphic_learning/evaluation/), [tracking/mlflow_logger.py](src/neuromorphic_learning/tracking/mlflow_logger.py)):** Accuracy/F1, decomposed latency, masked spike sparsity, split front-end vs. backbone SynOps (`AC` vs. `MAC`), Horowitz `45 nm` analytical energy proxies, linear-probe & Fisher/SVD/PCA geometry (`embeddings.py`), `neurobench 2.4.0` integration (`neurobench_adapter.py`), and local MLflow logging.
- **Phase 4 Pre-Silicon Validation ([evaluation/phase4/](src/neuromorphic_learning/evaluation/phase4/)):**
  - `FixedPointVariableDtSpikingSSM` (`fixed_point.py`): Bit-accurate integer emulation (`INT8w/INT16s`, `INT8w/24-bit`, `INT16`, uniform `INT8` negative control, integer `fixed_point_int32` LayerNorm, `pwl_16seg` / `lut_256` GLU sigmoid).
  - `decay_approximations.py`: Contractive decay approximations (`direct_exp`, `log1p_lut`, `uniform_lut`, `pwl`, `radix2_shift`).
  - `memory_estimator.py` & `partitioning.py`: Analytical SpiNNaker2 ARM/DTCM and Loihi 2 NeuroCore/Lakemont SRAM, NoC byte, and tile partitioners.
  - `platform_adapter.py`: `nir 1.0.8` structural graph audit and ARM Cortex-M4F C kernel generator ([var_dt_ssm_spinnaker2_kernel.c](results/phase-4/spinnaker2/simulation/var_dt_ssm_spinnaker2_kernel.c)).
  - `latency_benchmark.py`, `energy_benchmark.py`, `checkpoint_validation.py`, `numerical_fidelity.py`, `provenance.py`: Host CPU/GPU latency (`HV-08`, `HV-11`), `nvidia-smi` GPU power telemetry (`HV-09`), SHA-256 checkpoint verification, and gate evaluation (`P4-HV0`–`P4-HV6`).

---

## 6. Research Progress by Phase

| Phase | Research Focus | Implemented Scope | Actual Status |
|---|---|---|---|
| **Phase 0** | Research foundations & environment | 40-entry `.bib`, literature reviews, gap matrix, problem statement, `H1–H5`, `.venv` (rebuilt to `Python 3.11.9`, CUDA `12.4` in Phase 4.1 WP0.1; Linux CI added in WP0.2), hardware access checklists | **Completed** *(hardware applications not submitted; host `_zmq` DLL blocks JupyterLab)* |
| **Phase 1** | Baselines & benchmarking | `SHD` & `sMNIST` pipelines, 5 baseline models, NeuroBench `2.4.0`, MLflow, 27 checkpoints (`SHD` 3-seed, `sMNIST` `6k/1k/2k` 3-seed) | **Completed** *(scoped to SHD + sMNIST pilot; `N-MNIST`/`DVS128`/`SSC` later validated in Phase 4.1 Wave 4; `LRA`/`Char-LM` untrained)* |
| **Phase 2** | Spatio-temporal tokenization | Raw SHD CSR cache, `SigmaDelta`, `ALIF`, `BRF`, `GradedSpike`, linear probes, jitter/shuffle across 42 SHD runs (`22` operating points) + 14 Phase 4.1 `WP3.1` secondary-seed runs | **Completed on SHD (3-seed coverage for 17/22 operating points via WP3.1)** *(`BRF` rejected; `graded_alif_16bit` & 4 ablations remain 1-seed)* |
| **Phase 3** | Variable-$\Delta t$ sequence modelling | `TimeConditionedS5`, `VariableDtSpikingSSM` (`Dirac`/`ZOH`), STE QAT, `TBPTT`/`e-prop`/`PCN` + `Split-SHD` (175 SHD runs), `SSC`/`DVS128` loaders | **Completed on SHD (Gates G1–G2 PASS, G3 Fallback)** *(Phase 3 Gate G4 blocked at Phase 3 close — superseded in Phase 4.1 Wave 4: `SSC`/`DVS128` validated in SW/FXP)* |
| **Phase 4** | Hardware readiness & co-design | `HV-01`–`HV-12` software pipeline: `ARCH-01` 3-seed QAT checkpoints, bit-accurate `INT8w/INT16s` & `24-bit` emulation, `log1p_lut`, analytical SP2/L2 partitioning, host CPU/GPU telemetry | **Verified in Software & Host Baselines / Blocked on External SDKs & Physical Silicon** *(cross-modal `HV-12` software/FXP superseded as complete in Phase 4.1 Wave 4)* |

*(Synchronized with canonical status matrix [PROJECT_PHASE_STATUS.md](PROJECT_PHASE_STATUS.md); see that file for the full work-package breakdown, dataset manifest checksums, Phase 2 seed-coverage inventory, and hardware-readiness table.)*

---

## 7. Experimental Results

> **Measurement Discipline:** All accuracies on SHD refer to the official speaker-held-out test split (`N = 2,264`; stratified `7,340` train / `816` val). All `Horowitz 45 nm` energy figures (`0.9 pJ/AC`, `4.6 pJ/MAC`) are **analytical estimates** excluding SRAM/DRAM/NoC/leakage, whereas `nvidia-smi` figures reflect **host laptop GPU board power**, and **zero physical neuromorphic silicon energy or latency measurements exist**.

### 7.1 SHD Baseline Comparison (Phase 1, `ToFrame(100)`, `N=2,264`, 3 Seeds)

| Model | Params | Test Acc (`mean ± std`) | Test F1 Macro | Spike Sparsity | Effective ACs | Dense MACs | Est. Energy (Horowitz proxy) | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `TransformerBaseline` | 357,524 | **86.26% ± 1.54%** | 0.8546 | — (ANN) | 0 | 25.35M | 116.59 uJ *(est.)* | [phase-1/shd_multi_seed](results/phase-1/shd_multi_seed/aggregated_comparison.csv) |
| `S5Baseline` | 225,300 | 84.14% ± 1.61% | 0.8376 | — (ANN) | 0 | 15.52M | 71.37 uJ *(est.)* | [phase-1/shd_multi_seed](results/phase-1/shd_multi_seed/aggregated_comparison.csv) |
| `SpikingSSMBaseline` (`sdn`) | 192,710 | 80.68% ± 2.08% | 0.8020 | 76.39% | 1.55M | 12.26M | 57.81 uJ *(est.)* | [phase-1/shd_multi_seed](results/phase-1/shd_multi_seed/aggregated_comparison.csv) |
| `GRUBaseline` | 420,628 | 78.09% ± 1.80% | 0.7778 | — (ANN) | 0 | 41.63M | 191.49 uJ *(est.)* | [phase-1/shd_multi_seed](results/phase-1/shd_multi_seed/aggregated_comparison.csv) |
| `RateCodedSNN` (`direct_spikes`) | 108,820 | 73.48% ± 1.35% | 0.7225 | 75.80% | 1.34M | 0 | 1.21 uJ *(est., AC only)* | [phase-1/shd_multi_seed](results/phase-1/shd_multi_seed/aggregated_comparison.csv) |

*(In the separate Sequential MNIST `T=784` `6,000/1,000/2,000` pilot over 3 seeds, `S5Baseline` achieved `94.02% ± 0.54%` and `SpikingSSMBaseline` achieved `90.30% ± 0.84%`, whereas `GRUBaseline` degraded to `36.93% ± 6.66%`; see [smnist_multi_seed](results/phase-1/smnist_multi_seed/aggregated_comparison.csv).)*

### 7.2 Event-Driven Tokenizer Comparison (Phase 2, Locked `SpikingSSMBaseline`, SHD `N=2,264`)

| Tokenizer & Target Budget | Seeds ($n$) | Mean Tokens | Test Acc (`mean ± std`) | Frontend MACs | Est. Energy (Horowitz) | Backbone / Tokenizer Probe | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| `FixedFrameControl` (`K=100`) | 3 | 100.00 | 79.87% ± 1.22% | 8.96M | 57.77 uJ *(est.)* | 80.08% / 53.27% | [phase-2/aggregated_comparison.csv](results/phase-2/aggregated_comparison.csv) |
| `SigmaDelta` (`K=16`, binary) | 3 | 16.67 | 82.39% ± 1.47% | **0** | **3.29 uJ** *(est.)* | 83.78% / 45.66% | [phase-2/aggregated_comparison.csv](results/phase-2/aggregated_comparison.csv) |
| `SigmaDelta` (`K=64`, binary) | 3 | 67.29 | 81.95% ± 1.80% | **0** | 12.05 uJ *(est.)* | 84.61% / 50.81% | [phase-2/aggregated_comparison.csv](results/phase-2/aggregated_comparison.csv) |
| `SigmaDelta` (`K=100`, binary) | 3 | 104.55 | **86.70% ± 0.98%** | **0** | 18.32 uJ *(est.)* | 86.28% / 52.21% | [phase-2/aggregated_comparison.csv](results/phase-2/aggregated_comparison.csv) |
| `GradedSigmaDelta` (`K=64`, 8-bit) | 3 | 67.29 | 84.45% ± 1.14% | 0.98M | 15.74 uJ *(est.)* | 84.63% / 48.13% | [phase-2/aggregated_comparison.csv](results/phase-2/aggregated_comparison.csv) |
| `ALIF` (`K=64`, binary) | 3 | 66.36 | 83.80% ± 0.22% | 0.13M | 12.50 uJ *(est.)* | **86.53% / 72.38%** | [phase-2/aggregated_comparison.csv](results/phase-2/aggregated_comparison.csv) |
| `ALIF` (`K=100`, binary) | 1 *(seed 42; 3-seed `WP3.1`: `86.25% ± 0.45%`)* | 104.69 | 86.75% | 0.13M | 18.93 uJ *(est.)* | 88.12% / 75.62% | [phase-2/aggregated_comparison.csv](results/phase-2/aggregated_comparison.csv), [wp3_1_completion_report.md](results/phase-4.1/wp3-1-phase2-secondary-seeds/reports/wp3_1_completion_report.md) |
| `BRF` (`K=64`, binary — *rejected*) | 3 | 83.90 | 70.51% ± 2.32% | 0.27M | 16.28 uJ *(est.)* | 72.66% / 65.34% | [phase-2/aggregated_comparison.csv](results/phase-2/aggregated_comparison.csv) |

*(Seed-coverage note: Phase 4.1 `WP3.1` upgraded 7 Phase 2 cells to 3 seeds [`42, 43, 44`], bringing `17/22` operating points to 3-seed coverage. Five cells remain `seed=42` only: `graded_alif_16bit_ssm`, `alif_identity_adapter_ssm`, `brf_frozen_omega_ablation_ssm`, `lif_ablation_ssm`, and `rf_hard_reset_ablation_ssm`; see [PROJECT_PHASE_STATUS.md](PROJECT_PHASE_STATUS.md).)*

### 7.3 Variable-Δt Sequence Modelling (Phase 3, SHD `N=2,264`, 3 Seeds)

| Model & Discretization | Tokenizer (`SigmaDelta`) | Params | Test Acc (`mean ± std`) | Est. Energy (Horowitz) | Key Finding | Source |
|---|---:|---:|---:|---:|---|---|
| `TimeConditionedS5` (ZOH, ANN) | `K=100` binary | 225,300 | **87.82% ± 0.85%** | 74.63 uJ *(est.)* | Surpasses `S5Baseline` (`84.97%`); `-46.35 pp` $\Delta t_k$ shuffle drop | [wp2_wp3_aggregated.csv](results/phase-3/aggregated/wp2_wp3_aggregated.csv) |
| `TimeConditionedS5` (`ARCH-04`, ZOH) | `K=64` binary | 225,300 | 86.84% ± 0.61% | 48.05 uJ *(est.)* | Beats `S5Baseline` (`84.53%`) and `S5+logΔt` (`85.38%`) | [wp2_wp3_aggregated.csv](results/phase-3/aggregated/wp2_wp3_aggregated.csv) |
| `VariableDtSpikingSSM` (ZOH) | `K=64` binary | 225,556 | 82.92% ± 1.45% | 22.55 uJ *(est.)* | Binary ZOH baseline (Phase 3 WP2; WP3 ablation rerun: `83.83% ± 2.50%`) | [wp2_wp3_aggregated.csv](results/phase-3/aggregated/wp2_wp3_aggregated.csv) |
| `VariableDtSpikingSSM` (`Dirac`, `ARCH-02`) | `K=64` binary | 225,556 | 87.59% ± 2.29% | 22.96 uJ *(est.)* | Impulse discretization adds `+4.67 pp` over WP2 ZOH | [wp2_wp3_aggregated.csv](results/phase-3/aggregated/wp2_wp3_aggregated.csv) |
| `VariableDtSpikingSSM` (`ZOH + graded_8bit`, `ARCH-01-ZOH`) | `K=64` graded 8b | 225,556 | **87.66% ± 0.11%** | 31.30 uJ *(est.)* | Matches ANN accuracy with lowest multi-seed variance | [wp2_wp3_aggregated.csv](results/phase-3/aggregated/wp2_wp3_aggregated.csv) |
| `VariableDtSpikingSSM` (`ZOH + QAT`, `ARCH-02-ZOH-QAT`) | `K=64` binary | 225,556 | 84.23% ± 0.54% | 22.58 uJ *(est.)* | STE QAT improves over non-QAT ZOH binary | [wp2_wp3_aggregated.csv](results/phase-3/aggregated/wp2_wp3_aggregated.csv) |

### 7.4 Learning-Rule Comparison & Gate G3 (Phase 3 WP4, SHD `N=2,264`, 3 Seeds)

| Learning Rule | Model / Tokenizer | Params | Test Acc (`mean ± std`) | `K=512` Peak Train Mem | `Split-SHD` BWT | Source |
|---|---|---:|---:|---:|---:|---|
| `SG-BPTT` | `VariableDtSpikingSSM` (`SD K=64`, ZOH) | 225,556 | **82.92% ± 1.45%** | 380.8 MB *(1.00x)* | -0.898 (`SD K=16`) | [wp2_wp3_aggregated.csv](results/phase-3/aggregated/wp2_wp3_aggregated.csv), [wp4_split_shd_aggregated.csv](results/phase-3/aggregated/wp4_split_shd_aggregated.csv) |
| `TBPTT (W=64)` | `VariableDtSpikingSSM` (`SD K=64`, ZOH) | 225,556 | **83.13% ± 2.80%** | 54.5 MB *(`W=16`, 6.99x less)* | — | [wp4_aggregated.csv](results/phase-3/aggregated/wp4_aggregated.csv), [wp4_memory_scaling.json](results/phase-3/manifests/wp4_memory_scaling.json) |
| `e-prop` (symmetric) | `EPropSpikingSequenceModel` (`ALIF K=64`) | 35,476 | 66.53% ± 0.67% | 77.5 MB *(4.92x less)* | — | [wp4_aggregated.csv](results/phase-3/aggregated/wp4_aggregated.csv) |
| `e-prop` (symmetric) | `EPropSpikingSequenceModel` (`SD K=16`) | 108,692 | 59.81% ± 0.73% | 77.5 MB *(4.92x less)* | -0.733 (`15.91%` final avg) | [wp4_aggregated.csv](results/phase-3/aggregated/wp4_aggregated.csv), [wp4_split_shd_aggregated.csv](results/phase-3/aggregated/wp4_split_shd_aggregated.csv) |
| `PCN D1` (`k_settle=5..20`) / `D2` | `TemporalSpikingPCN` / `HybridLocalPCReadout` (`SD K=16`, ReLU) | 92,180 / 94,760 | 5.34%–7.67% | 44.6 MB *(D1, 8.53x less)* | -0.046 (`D2`, non-conv.) | [wp4_aggregated.csv](results/phase-3/aggregated/wp4_aggregated.csv), [wp4_split_shd_aggregated.csv](results/phase-3/aggregated/wp4_split_shd_aggregated.csv) |

### 7.5 Fixed-Point Numerical Fidelity & CUDA vs. CPU Reference (Phase 4, SHD `N=2,264`, 3 Seeds)

| Candidate (`K=64`) | Reference FP32 (`mean ± std`) | SpiNNaker2 `INT8w/INT16s` Emulation | Loihi 2 `INT8w/24-bit` Emulation | Mean NoC Traffic / Sample (Est.) | Source |
|---|---:|---:|---:|---:|---|
| **`ARCH-01`** (`Dirac + Graded8b + QAT`) | **87.40% ± 1.81%** *(Stage A CUDA)* / **87.38% ± 1.79%** *(HV-04 CPU)* | **87.47% ± 1.79%** (`+0.09 pp`) | **87.49% ± 1.81%** (`+0.10 pp`) | 62,824 B | [stage_a_manifest.json](results/phase-4/predeployment/stage_a_manifest.json), [hv04_hv05_full_deployment_report.json](results/phase-4/aggregated/hv04_hv05_full_deployment_report.json) |
| `ARCH-01-ZOH` (`ZOH + Graded8b`) | 87.66% ± 0.11% | 87.59% ± 0.23% (`-0.07 pp`) | 87.59% ± 0.23% (`-0.07 pp`) | 64,531 B | [hv04_hv05_full_deployment_report.json](results/phase-4/aggregated/hv04_hv05_full_deployment_report.json) |
| `ARCH-02` (`Dirac + Binary`) | 87.59% ± 2.29% | 87.96% ± 2.27% (`+0.37 pp`) | 88.02% ± 2.30% (`+0.43 pp`) | 55,854 B | [hv04_hv05_full_deployment_report.json](results/phase-4/aggregated/hv04_hv05_full_deployment_report.json) |
| `ARCH-02-ZOH-QAT` (`ZOH + Binary + QAT`) | 84.23% ± 0.50% | 84.28% ± 0.62% (`+0.04 pp`) | 84.23% ± 0.57% (`0.00 pp`) | 49,249 B | [hv04_hv05_full_deployment_report.json](results/phase-4/aggregated/hv04_hv05_full_deployment_report.json) |

*Discrepancy Note (`ARCH-01` CUDA vs. CPU FP32):* Stage A (`device="cuda"`) records `87.40% ± 1.81%`, whereas `HV-04` (`device="cpu"`) records `87.38% ± 1.79%`. This `0.015 pp` difference comes from **1 sample out of 2,264** on `seed=44` (`2020/2264 = 89.22%` on CUDA vs. `2019/2264 = 89.18%` on CPU) caused by FP32 rounding and per-batch dynamic `amax` scaling in `GradedQuantizer`. **Subsequent Phase 4.1 updates:** `WP1.1` introduced validation-calibrated static scales (`FP32-static`: **`87.34% ± 1.83%`**, identical CPU & CUDA, `0` mismatches; [wp1-1](docs/phase-4.1/wp1-1-static-graded-quantizer-eval.md)); `WP1.2` evaluated non-spiking `ARCH-04` (`86.84% ± 0.61%`) and `ARCH-05` (`87.01% ± 0.79%` SP2 / `87.04% ± 0.72%` L2; [wp1-2](docs/phase-4.1/wp1-2-arch04-arch05-deployment.md)). In Stage B (`seed=42`, `N=2,264`), `int8_uniform_negative_control` (`8/8/8`) dropped `-8.88 pp` (`78.49%` vs `87.37%`), `log1p_lut@128/256` reached `88.34%`/`87.54%`, whereas `uniform_lut@256` (`24.91%`) and `radix2_shift` (`55.39%`) failed ([stage_b_fidelity_report.json](results/phase-4/aggregated/stage_b_fidelity_report.json)).

### 7.6 Analytical Hardware Resource Estimation (`ARCH-01`, `HV-04`/`HV-05`)

| Platform | Cores Allocated | Chip Utilization | Peak Core SRAM | Total Allocated SRAM | Off-Chip Spill / Offload | Source |
|---|---:|---:|---:|---:|---|---|
| **SpiNNaker2** (hw `Exp`) | `11 / 153` ARM M4F | 7.19% cores | `56,064 B` (`50.69%` of 108 KiB) | `455.13 KiB` (`2.34%` of 19 MiB) | `requires_lpddr4_spill: false` | [spinnaker2_probe_diagnostics.json](results/phase-4/spinnaker2/simulation/spinnaker2_probe_diagnostics.json) |
| **SpiNNaker2** (`256`-LUT) | `11 / 153` ARM M4F | 7.19% cores | `70,720 B` (`63.95%` of 108 KiB) | `579.13 KiB` (`2.98%` of 19 MiB) | `requires_lpddr4_spill: false` | [spinnaker2_probe_diagnostics.json](results/phase-4/spinnaker2/simulation/spinnaker2_probe_diagnostics.json) |
| **Intel Loihi 2** | `7 / 128` NeuroCores | 5.47% cores | `82,432 B` (`83.85%` of 96 KiB) | `349.08 KiB` NeuroCore SRAM | `LayerNorm` & `GLU` on Lakemont x86 | [loihi2_probe_diagnostics.json](results/phase-4/loihi2/simulation/loihi2_probe_diagnostics.json) |

### 7.7 Host Latency and Energy Telemetry (`HV-08`, `HV-09`, `HV-11`, `seed=42`)

Measured on Windows 11 host (`i7-12650H` 16 threads, `NVIDIA GeForce RTX 3050 Ti Laptop GPU`; `100` `B=1` runs, `20` `B=64` runs, `5x10s` GPU power reps; mean SHD duration `~731 ms`):

| Workload (`seed=42`) | Device | $B=1$ Median $T_{\text{tok}}$ (ms) | $B=1$ Median $T_{\text{model}}$ (ms) | $B=1$ Median $T_{\text{e2e}}$ (ms) | $B=1$ $q_{\text{RTF,model}}$ | $B=64$ Model / E2E (samples/s) | Tier 1 Proxy (Est.) | Tier 3 GPU Energy (Measured Host) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ARCH-01` (`K=64`, Graded8b QAT) | `cpu(t=1)` | 18.26 | **5.92** | **24.58** | **0.0081** | 355.7 / 82.5 | 30.49 uJ *(est.)* | — |
| `ARCH-01` (`K=64`, Graded8b QAT) | `cuda` | 70.13 | 12.54 | 83.90 | 0.0172 | **3,231.4 / 466.0** | 30.49 uJ *(est.)* | **40.35 ± 0.54 mJ** (`17.19 W` active) |
| `ARCH-02` (`K=64`, Binary) | `cpu(t=1)` / `cuda` | 19.47 / 85.97 | 3.48 / 6.16 | 23.39 / 94.72 | 0.0048 / 0.0084 | `cuda`: **5,912.3 / 452.8** | 22.98 uJ *(est.)* | 155.14 ± 8.45 mJ (`31.03 W` active) |
| `SigmaDelta` (`K=16`, Binary) | `cpu(t=1)` / `cuda` | 7.06 / 23.32 | 2.50 / 6.04 | 9.62 / 30.83 | 0.0034 / 0.0083 | `cuda`: **8,049.2 / 1,124.4** | 5.89 uJ *(est.)* | 129.77 ± 4.73 mJ (`30.26 W` active) |

Sources: [hv08_latency_report.json](results/phase-4/aggregated/hv08_latency_report.json), [hv09_energy_report.json](results/phase-4/aggregated/hv09_energy_report.json), [cpu_gpu_reference_report.json](results/phase-4/baselines/cpu_gpu_reference_report.json). *(Historical table above reflects single-seed Phase 4 runs. Subsequent Phase 4.1 updates: **`WP1.3`** collected 3-seed `HV-09` telemetry — `ARCH-01`: `30.90 ± 0.36 uJ` proxy / `66.07 ± 10.99 mJ` GPU gross; [wp1-3](docs/phase-4.1/wp1-3-hv09-three-seed-energy.md). **`WP2.1`** event-driven CSR `SigmaDeltaTokenizer` reduced CPU-1T `B=1` `T_tok` share from `70.9%–81.9%` down to **`28.4%–40.1%`** [`3.9x–8.6x` speedup]; [wp2-1](docs/phase-4.1/wp2-1-host-tokenization-bottleneck.md).)*

### 7.8 Cross-Modal Validation (`Phase 4.1 Wave 4` / `HV-12` Software-Only, 3 Seeds: `42, 43, 44`)

Extending beyond `SHD` using `ARCH-01` (`VariableDtSpikingSSM`, `Dirac + graded_8bit + QAT`) with modality-appropriate tokenizers (`SigmaDeltaTokenizer` `K=32` on `N-MNIST` `2,312` ch; `SpatialPatchEventTokenizer` `4x4x2 -> 64` patches on `DVS128 Gesture`; `SigmaDeltaTokenizer` `K=64` on `SSC` `700` ch):

| Modality | Mean Test Tokens | FP32 accuracy | SpiNNaker2 retention (`INT8w/INT16s`) | Loihi 2 retention (`INT8w/24-bit`) |
|---|---:|---:|---:|---:|
| **N-MNIST** (`N=10,000`) | `31.97` (`max=57`) | `98.13% ± 0.09%` | `99.99% ± 0.03%` | `100.00% ± 0.02%` |
| **DVS128 Gesture** (`N=264`) | **`128.00 ± 0.00`** *(cap hit)* | `76.01% ± 1.53%` *(late-gesture events truncated by `max_tokens=128` cap)* | `99.34% ± 0.57%` | `99.34% ± 0.57%` |
| **SSC** (`N=20,382`) | `62.76` (`max=152`) | `77.95% ± 0.42%` | `99.92% ± 0.18%` | `99.95% ± 0.18%` |

*(**Scope note:** `HV-12` is **COMPLETE in software and fixed-point emulation only** [`log1p_lut@256`], not physical hardware execution. No fixed-window binning [`ToFrame`] baseline was run in Wave 4. On `DVS128 Gesture`, `threshold=24.0` saturates `max_tokens=128` on all test samples, truncating late-gesture events; see [cross_modal_comparison.csv](results/phase-4.1/wave-4/cross_modal_comparison.csv) and [wave-4-cross-modal-results.md](docs/phase-4.1/wave-4-cross-modal-results.md).)*

---

## 8. Hardware Readiness

> **Pre-Silicon Boundary:** Software validation (Level 1), cross-modal validation (Level 2), and fixed-point software emulation (Level 3) are **ESTABLISHED** across `SHD`, `N-MNIST`, `DVS128 Gesture`, and `SSC`, whereas compiled implementation validation (Level 4), neuromorphic simulator validation (Level 5), and physical silicon validation (Level 6) remain **UNVERIFIED**.

### SpiNNaker2
- **Analytical Core & SRAM Mapping:** `ARCH-01` maps to `11 / 153` ARM Cortex-M4F cores (`7.19%` chip cores: `4` encoder MAC tiles, `4` SSM cores, `2` LayerNorm+Conv1d+GLU mixer cores, `1` readout core), peaking at `56,064 B` (`50.69%` of 108 KiB usable DTCM) with the hardware `Exp` unit (`455.13 KiB` total) or `70,720 B` (`63.95%`) with a `256`-entry `log1p_lut` (`579.13 KiB` total), with zero LPDDR4 spill. The compact `HV-02` probe (`7,108` params) fits a single core (`16.30 KiB` data SRAM).
- **Numerical Representation:** `INT8` weights (`[-127, 127]`), `INT16` recurrent complex states (`INT32` accumulators with saturating writeback), and `Q0.15` contractive decays (`max |A_bar| <= 1.0`, `0` saturation events on `ARCH-01`).
- **C Kernel & SDK Status:** Generated [var_dt_ssm_spinnaker2_kernel.c](results/phase-4/spinnaker2/simulation/var_dt_ssm_spinnaker2_kernel.c) is an uncompiled 36-line inner-loop C template for `INT16` complex SSM stepping. `py-spinnaker2` and `brian2` are not installed, Docker/WSL2 failed (`Access is denied`) inside the sandbox, and SpiNNcloud/Manchester access has not been requested ([spinnaker2 physical_access_status.json](results/phase-4/spinnaker2/physical/physical_access_status.json)).

### Intel Loihi 2
- **Analytical NeuroCore & SRAM Mapping:** `ARCH-01` maps to `7 / 128` NeuroCores (`5.47%` chip cores), peaking at `82,432 B` (`83.85%` of 96 KiB usable SRAM, `349.08 KiB` total NeuroCore SRAM). Microcode instruction-slot and axon-table limits remain unverified until `lava-loihi` compilation.
- **Numerical Representation:** `INT8` weights, `24-bit` signed compartment states, `8-bit` graded spike payloads, and `log1p_lut` / `pwl` decay evaluation (`87.49% ± 1.81%` in software emulation).
- **NIR Limitations & Lakemont Offload:** `nir 1.0.8` structural export covers only `4` static nodes (`Input -> Affine(encoder) -> Affine(classifier) -> Output`); complex $\exp(A\Delta t_k)$, `LayerNorm(128)`, `Conv1d+GLU`, and `sequential_reset` are unsupported by stock NIR. `LayerNorm` and `GLU` are flagged for offload to on-chip Lakemont x86 cores unless replaced with on-chip `fixed_point_int32` / `pwl_16seg` variants.
- **Lava SDK & Physical Status:** `lava-nc`, `lava-dl`, and proprietary `lava-loihi` are not installed, and Intel INRC access has not been requested ([loihi2 physical_access_status.json](results/phase-4/loihi2/physical/physical_access_status.json)).

---

## 9. Repository Structure

```text
neuromorphic-representation-learning/
├── configs/                        # Declarative YAML configs (base.yaml, phase-1/..phase-4/)
├── data/
│   └── manifests/                  # Tracked SHA-256/MD5 dataset manifests (raw/processed gitignored)
├── docs/
│   ├── hardware/                   # Loihi 2 (INRC) & SpiNNaker2 access requirements & checklist
│   ├── phase-0/                    # Environment audit & Phase 0 completion report
│   ├── phase-1/                    # Phase 1 plan, datasets, baselines, metrics, completion report
│   ├── phase-2/                    # Phase 2 audit, protocol, implementation plan, completion report
│   ├── phase-3/                    # Phase 3 readiness, WP1–WP5 reports, Gate G3, completion report
│   ├── phase-4/                    # Phase 4 protocol clarifications, fidelity, probe, readiness, co-design
│   └── reproducibility.md          # Seed, versioning, config, and MLflow policy
├── experiments/                    # Local experiment runs & checkpoints (gitignored except README/.gitkeep)
├── notebooks/                      # Exploratory Jupyter notebooks
├── references/                     # Reference guidance
├── research/
│   ├── gap-analysis/               # Method x Task x Hardware gap matrix
│   ├── hypotheses/                 # Testable hypotheses H1–H5
│   ├── literature-review/          # Topical reviews & 40-entry master-bibliography.bib
│   └── problem-statement.md        # Literature-grounded problem statement
├── results/                        # Generated CSVs, JSONs, figures, probes (gitignored except README/.gitkeep)
├── scripts/
│   ├── phase3/                     # Phase 3 WP1–WP8 runners & repository audit
│   ├── phase4/                     # Phase 4 HV-01..HV-12 validation & aggregation scripts
│   └── *.py                        # Environment check, dataset/CSR prep, Phase 1–2 train/eval/sweep CLIs
├── src/neuromorphic_learning/
│   ├── data/                       # Base contracts, manifests, event preprocessing, dataset loaders
│   ├── evaluation/                 # Accuracy, embeddings, SynOps, energy, latency, NeuroBench, phase3/, phase4/
│   ├── models/                     # ANN baselines, RateCodedSNN, SpikingSSM, VariableDtSpikingSSM, pipelines
│   ├── tokenization/               # SigmaDelta, ALIF, BRF, GradedSpike, SpatialPatch registry & contracts
│   ├── tracking/                   # Local MLflow logger
│   ├── training/                   # SG-BPTT trainer, TBPTT, e-prop, predictive coding, Split-SHD
│   └── utils/                      # YAML config inheritance & reproducibility helpers
├── tests/                          # Unit & integration tests (root P0–P2, phase3/, phase4/)
├── env_audit.json                  # Phase 4 HV-01 host & SDK environment snapshot
├── pyproject.toml                  # Package metadata, optional extras, pytest/ruff/mypy config
├── requirements.txt                # Core PyTorch, snnTorch, Tonic, NIR, NeuroBench, MLflow deps
├── requirements-dev.txt            # Testing, linting, type-checking, BibTeX deps
├── requirements-hw.txt             # Isolated Linux/Docker specification for Lava & py-spinnaker2
├── requirements-lock.txt           # Exact pip freeze lockfile from .venv
├── PROJECT_PHASE_STATUS.md         # Audited phase/work-package status matrix
└── RESEARCH_GAP_AND_NEXT_STEPS.md  # Prioritized gaps and dependency-aware milestones
```

---

## 10. Installation and Environment Setup

- **Python Requirement:** `>=3.10,<3.13` ([pyproject.toml](pyproject.toml)); GitHub Actions CI (`.github/workflows/ci.yml`) targets **`python-version: "3.11"`**, and the verified local `.venv` runtime is **`Python 3.11.9`** *(rebuilt from historical Phase 0–4 `Python 3.10.0` in Phase 4.1 WP0.1; core stack: `torch 2.6.0+cu124`, `CUDA 12.4`, `snntorch 1.0.0`, `tonic 1.7.0`, `nir 1.0.8`, `nirtorch 2.6`, `neurobench 2.4.0`, `mlflow 3.18.0`)*. Avoid Python `3.14+` due to wheel incompatibility.
- **Standard Software Setup (PowerShell on Windows):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel

# 1. Install CUDA-enabled PyTorch first (for NVIDIA GPU systems)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Install core and development dependencies + editable package
pip install -r requirements-dev.txt
pip install -e . --no-deps

# 3. Verify environment and CUDA visibility
.\.venv\Scripts\python.exe scripts\check_environment.py
```

- **Local Tracking Environment:** Copy `.env.example` to `.env` if customizing paths (`NRL_DATA_DIR`, `MLFLOW_TRACKING_URI`). Note that `MLflow 3.18.0` requires `$env:MLFLOW_ALLOW_FILE_STORE="true"` for local `file:///` URIs (set automatically by Phase 3–4 scripts).
- **Optional Hardware SDKs (Separate Container/Linux Env Only):** Do **not** install `lava-nc`, `lava-dl`, `lava-loihi`, `py-spinnaker2`, or `brian2` into the Windows `.venv`. Provision them in an isolated Linux/WSL2 environment or the official `spinnaker2/py-spinnaker2` Docker container as specified in [requirements-hw.txt](requirements-hw.txt).

---

## 11. Running the Project

### Lightweight Verification & Phase 4 Pre-Silicon Scripts
- **Environment & Phase 4 SDK Audit (`HV-01`):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\check_environment.py
  .\.venv\Scripts\python.exe scripts\phase4\audit_environment.py
  ```
- **Gate G1 Variable-$\Delta t$ Math Equivalence (CPU/CUDA):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\phase3\verify_dt_equivalence.py
  ```
- **Phase 4 Software Validation & Analytical Mapping (`HV-02`–`HV-11`):**
  *(Requires SHD raw CSR cache and trained Phase 3/4 checkpoints under `results/phase-3/raw/` and `results/phase-4/predeployment/`.)*
  ```powershell
  .\.venv\Scripts\python.exe scripts\phase4\run_tiny_probe.py
  .\.venv\Scripts\python.exe scripts\phase4\validate_fixed_point_luts.py
  .\.venv\Scripts\python.exe scripts\phase4\map_full_model.py
  .\.venv\Scripts\python.exe scripts\phase4\run_latency_benchmarks.py
  .\.venv\Scripts\python.exe scripts\phase4\run_energy_benchmarks.py
  .\.venv\Scripts\python.exe scripts\phase4\run_stress_tests.py
  .\.venv\Scripts\python.exe scripts\phase4\run_cpu_gpu_baselines.py
  .\.venv\Scripts\python.exe scripts\phase4\aggregate_results.py
  ```

### Dataset Preparation & Training Experiments (GPU-Intensive)
1. **Dataset & CSR Cache Prerequisites:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\prepare_dataset.py --config configs\phase-1\dataset\shd.yaml --download
   .\.venv\Scripts\python.exe scripts\prepare_raw_events.py --config configs\phase-2\dataset\shd_raw.yaml
   ```
2. **Phase 1 Baselines:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\train_baseline.py --dataset-config configs\phase-1\dataset\shd.yaml --model-config configs\phase-1\spiking_ssm\spiking_ssm.yaml --multi-seed --run-benchmark
   .\.venv\Scripts\python.exe scripts\compare_baselines.py
   ```
3. **Phase 2 Event Tokenizers (`SigmaDelta`, `ALIF`, `BRF`, `GradedSpike`):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\calibrate_sigma_delta.py
   .\.venv\Scripts\python.exe scripts\train_tokenizer.py --tokenizer-config configs\phase-2\experiments\shd_sigma_delta_ssm.yaml --multi-seed
   .\.venv\Scripts\python.exe scripts\compare_tokenizers.py
   ```
4. **Phase 3 Variable-$\Delta t$ Sequence Modelling, Ablations & Gate G3 (`WP2`–`WP4`):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\phase3\run_sequence_benchmarks.py --dataset shd --epochs 12 --seeds 42 43 44
   .\.venv\Scripts\python.exe scripts\phase3\run_ablation_studies.py --stage all --epochs 12 --seeds 42 43 44
   .\.venv\Scripts\python.exe scripts\phase3\run_learning_rule_benchmarks.py --stage all --seeds 42 43 44
   .\.venv\Scripts\python.exe scripts\phase3\analyze_phase3_results.py
   ```
5. **Phase 4 Stage A Combined Checkpoint Preparation (`ARCH-01`):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\phase4\prepare_hw_checkpoints.py --seeds 42 43 44 --epochs 12
   ```

---

## 12. Testing and Code Quality

Run the exact GitHub Actions CI validation commands (`.github/workflows/ci.yml`, `Python 3.11`):

```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
$env:MLFLOW_DISABLE_AGENT_HINT="1"
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy src
.\.venv\Scripts\python.exe -m pytest -q
```

- **Current Validation Baseline (verified at `63245b2`, `2026-12-22`, `Python 3.11.9`):**
  - `ruff check src tests scripts`: **PASS** (`All checks passed!`)
  - `python -m mypy src`: **PASS** (`Success: no issues found in 84 source files`) *(exact CI mypy target)*
  - `python -m pytest -q`: **PASS** (`160 passed`, `0` skipped, `0` failed; verified on host `Python 3.11.9`, see [PROJECT_PHASE_STATUS.md](PROJECT_PHASE_STATUS.md) Section 6)
- **Historical Test Totals (Superseded):** Phase 4 close (`Python 3.10.0`) ran `71/71` `unittest` checks (`38` root + `19` Phase 3 + `14` Phase 4) due to a `pytest 9.2.0` / `Python 3.10.0` stdlib bug; Phase 4.1 Wave 3 (`dfedaa2`) reported `155 passed` (`83` mypy files). Both are superseded by the Phase 4.1 Wave 4 `Python 3.11.9` suite.
- **Host Tooling Note:** On the Windows workstation, Windows Application Control blocks `_zmq` (`jupyterlab`); `ruff`, `mypy`, and `pytest` run cleanly on host `Python 3.11.9` (sandboxed runs may hit `WinError 4551` on `torch\lib\shm.dll`).
- **Reproducibility Controls:** Fixed seeds (`42, 43, 44`), deterministic CuDNN flags, SHA-256/MD5 dataset and checkpoint manifest verification, resolved YAML snapshots, and `requirements-lock.txt`.

---

## 13. Research Limitations

1. **Cross-Modal Scope & DVS128 Token-Cap Saturation:** `SHD`, `N-MNIST`, `DVS128 Gesture`, and `SSC` are now verified locally (MD5 `OK`) and evaluated across 3 seeds in software and fixed-point emulation (Wave 4). However: (a) on `DVS128 Gesture`, `SpatialPatchEventTokenizer` at `threshold=24.0` hits `max_tokens=128` on **all** test samples (`128.00 ± 0.00` tokens), truncating late-gesture events; (b) Wave 4 includes **no fixed-window binning (`ToFrame`) baseline** for `N-MNIST`, `DVS128 Gesture`, or `SSC`; (c) `sMNIST` was run on full `60k/10k` in `WP3.3` (`95.42% ± 1.18%`), while `LRA` (`sCIFAR`/`ListOps`) and `Char-LM` remain untrained.
2. **Zero Physical Neuromorphic Silicon Measurements (Levels 4–6 Unverified):** No models have been compiled or executed on physical **Intel Loihi 2** or **SpiNNaker2** hardware, nor in `lava` / `py-spinnaker2` / `brian2` simulators. All silicon power/energy claims remain unverified; Tier 1 `45 nm` Horowitz proxies omit SRAM/DRAM/NoC/leakage energy.
3. **Host Tokenization Latency Bottleneck (CPU-1T Resolved in `WP2.1`; CUDA Pending):** In historical Phase 4 `HV-08` (`_forward_vectorized`, $B=1$), `SigmaDelta` tokenization accounted for `74.3%` (`18.26/24.58 ms`, CPU-1T) and `83.6%` (`70.13/83.90 ms`, CUDA) for `ARCH-01`, `90.8%` median / `91.4%` mean (`85.97/94.72 ms`) for `ARCH-02` CUDA, and `60.9%–93.7%` across all `HV-08` `B=1` configs. In Phase 4.1 `WP2.1`, event-driven CSR tokenization lowered CPU-1T `B=1` share to **`28.4%–40.1%`** (`3.9x–8.6x` speedup); CUDA inputs still use `_forward_vectorized`.
4. **Non-Spiking Operators & NIR Gaps:** `LayerNorm(128)`, `Conv1d + GLU`, and continuous-time complex $\exp(A\Delta t_k)$ are unsupported by stock `nir 1.0.8` and require Lakemont x86 offload (Loihi 2) or custom ARM C microcode (SpiNNaker2). `WP3.4` evaluated norm-free `A1` (`87.09%`) and ReLU `A4` (`85.25%`) in software, pending hardware compilation.
5. **Language Modelling & Real $L \ge 1{,}000$ Scaling:** Phase 4.1 `WP3.3` added real long-sequence benchmarks (`sMNIST T=784`: `95.42% ± 1.18%`; real `SHD K=512`: `99.57%` FXP retention, `99.34%` on `1,394` samples with $L \ge 512$), superseding reliance on the `16`-sample synthetic `HV-10` numerical drift test. `CharLevelLanguageDataset` and `LRA` remain untrained.
6. **Methodological & Coverage Caveats:**
   - Zero-shot $0.5\times / 2.0\times$ playback speed scaling drops baseline continuous-time SSM accuracy (`33.6%–37.4%`); `WP3.2` speed augmentation/normalization raised this to `77.7%–82.0%` at a `5.05–6.85 pp` `1.00×` trade-off.
   - Historical Phase 3 WP4 `e-prop` (`1`-layer LIF RNN) and `TemporalSpikingPCN` (`F.relu`, non-spiking) used different topologies from `VariableDtSpikingSSM`; `WP2.3` subsequently confirmed a `10.91 pp` matched-architecture `e-prop` gap vs `SG-BPTT`.
   - `WP1.1` resolved dynamic per-batch `amax` boundary drift (`FP32-static`: `87.34% ± 1.83%`, 0 CPU/CUDA mismatches), `WP1.2` added `ARCH-04`/`ARCH-05`, and `WP1.3` added 3-seed `HV-09` telemetry (historical Phase 4 single-seed/dynamic artifacts remain frozen).
   - Fixed-point retention is **`99.34% ± 0.57%` on `DVS128 Gesture`** (lower than SHD's `99.92%–100.49%`), and should not be generalized as `99.9%` across all datasets.

---

## 14. Future Research Roadmap

| Priority | Milestone | Scope & Next Action | Dependency |
|---:|---|---|---|
| **1** | **External Neuromorphic SDK Environment** | Verify Docker Desktop + WSL2 outside sandbox; provision `spinnaker2/py-spinnaker2` container and isolated Linux `lava-nc`/`lava-dl` environment ([requirements-hw.txt](requirements-hw.txt)). | Host virtualization |
| **2** | **Institutional Hardware Access** | Obtain PI confirmation and submit INRC (Intel Loihi 2) and SpiNNcloud/Manchester (SpiNNaker2) access requests ([hardware-access-checklist.md](docs/hardware/hardware-access-checklist.md)). | PI sign-off |
| **3** | **Tiny Probe Compilation & Execution (`HV-02`)** | Compile and run the `7,108`-parameter probe in `py-spinnaker2`/`brian2` and `lava-nc`, followed by single-chip physical execution. | Milestones 1–2 |
| **4** | **Full Silicon Deployment & Telemetry (`HV-04`–`HV-09`)** | Deploy `ARCH-01` and `ARCH-02` onto physical SpiNNaker2 and Loihi 2; implement streaming AER `SigmaDelta` ingress and measure real $q_{\text{RTF}}$, $E_{\text{syn}}$, and board/chip power. | Milestone 3 |
| **5** | **Cross-Modal Event Validation (`Wave 4`)** | **COMPLETE (Levels 1–3):** 3-seed `ARCH-01` + fixed-point emulation on `N-MNIST`, `DVS128 Gesture`, and `SSC` ([wave-4-final-report.md](docs/phase-4.1/wave-4-final-report.md)). Follow-up: sweep DVS128 `max_tokens` beyond `128`. | Completed in SW / FXP |
| **6** | **Long-Range & Language Sequence Scaling** | Evaluate `VariableDtSpikingSSM` + `TBPTT (W=64)` on `LRA` (`sCIFAR`, `ListOps`), `CharLevelLanguageDataset` / `WikiText-2`, and `LayerNorm`-free / speed-normalized ablations. | Milestone 5 |
| **7** | **Research Publication Synthesis** | Combine SHD, `N-MNIST`, `DVS128`, `SSC`, and physical SpiNNaker2/Loihi 2 telemetry into final research manuscripts. | Milestones 4, 6 |

---

## 15. Important Research Documentation

- **Foundations & Hypotheses:**
  - [Research Problem Statement](research/problem-statement.md)
  - [Research Gap Matrix](research/gap-analysis/research-gap-matrix.md)
  - [Testable Hypotheses (H1–H5)](research/hypotheses/testable-hypotheses.md)
  - [Consolidated Literature Review](research/literature-review/README.md) & [Master Bibliography](research/literature-review/master-bibliography.bib)
  - [Reproducibility & Experiment Management Guide](docs/reproducibility.md)
- **Phase Completion & Technical Reports:**
  - [Phase 0 Completion Report](docs/phase-0/phase-0-completion-report.md)
  - [Phase 1 Completion Report](docs/phase-1/phase-1-completion-report.md)
  - [Phase 2 Completion Report](docs/phase-2/phase-2-completion-report.md)
  - [Phase 3 Completion Report](docs/phase-3/phase-3-completion-report.md) & [Gate G3 Decision](docs/phase-3/month-8-learning-decision-g3.md)
  - [Phase 4 Hardware Validation Report](docs/phase-4/phase-4-hardware-validation-report.md)
  - [Phase 4 Hardware Readiness Report (`HV-01`)](docs/phase-4/hardware-readiness-report.md)
  - [Phase 4 Numerical Fidelity Report (`HV-03`, `HV-06`, `HV-07`)](docs/phase-4/numerical-fidelity-report.md)
  - [Phase 4 Early Hardware Probe Report (`HV-02`)](docs/phase-4/early-hardware-probe-report.md)
  - [Phase 4 Protocol Clarifications](docs/phase-4/phase-4-protocol-clarifications.md)
  - [Algorithm–Hardware Co-Design Guidelines](docs/phase-4/algorithm-hardware-codesign-guidelines.md)
  - [Phase 4.1 Wave 4 Initial Audit](docs/phase-4.1/wave-4-initial-audit.md), [Cross-Modal Results](docs/phase-4.1/wave-4-cross-modal-results.md), & [Wave 4 Final Report](docs/phase-4.1/wave-4-final-report.md)
- **Project Status & Next Steps:**
  - [End-to-End Project Analysis](END_TO_END_PROJECT_ANALYSIS.md)
  - [Project Phase Status Matrix](PROJECT_PHASE_STATUS.md)
  - [Research Gaps and Next Steps](RESEARCH_GAP_AND_NEXT_STEPS.md)

---

## 16. Citation and Acknowledgements

- **Research Supervision & Leads:** Dr Oliver Rhodes and Dr Luca Peres.
- **Codebase Author:** Ranit Adhikari ([pyproject.toml](pyproject.toml)).
- **Third-Party Reference Adaptations:** `SpikingSSMBaseline` adapts `shenshuaijie/SDN` (Shen et al., AAAI 2025, MIT License; see [THIRD_PARTY_LICENSE_SDN.txt](src/neuromorphic_learning/models/spiking_ssm/THIRD_PARTY_LICENSE_SDN.txt)).
- **Publication Status:** This repository is an active research codebase with no peer-reviewed publication or DOI assigned yet.
