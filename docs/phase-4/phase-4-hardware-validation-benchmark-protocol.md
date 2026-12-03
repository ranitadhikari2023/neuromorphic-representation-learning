# Phase 4 — Stream 3 Hardware Validation Benchmark Protocol

## 1. Title and Project Metadata

| Field | Value |
|---|---|
| **Project** | Neuromorphic Representation Learning |
| **Phase & Stream** | Phase 4 — Stream 3: Neuromorphic Hardware Validation & Algorithm–Hardware Co-Design |
| **Target Hardware Platforms** | Intel Loihi 2 and SpiNNaker2 |
| **Research Leads** | Dr Oliver Rhodes and Dr Luca Peres |
| **Repository** | `neuromorphic-representation-learning` |
| **Repository Base Commit** | `120488b` (`Complete Phase 3 variable-dt spiking sequence modelling`) |
| **Protocol Document Path** | [phase-4-hardware-validation-benchmark-protocol.md](./phase-4-hardware-validation-benchmark-protocol.md) |
| **Document Date** | 2026-12-03 |
| **Execution Status** | **Protocol Definition Only — Zero Hardware Deployments, Compilations, or Physical Energy Measurements Performed** |

> [!IMPORTANT]
> **Epistemic Integrity Notice:** This document establishes the experimental protocol, verification gates, numerical contracts, and measurement boundaries for Phase 4 hardware validation on Intel Loihi 2 and SpiNNaker2. Per direct repository inspection on `2026-12-03`, neither physical silicon access (`lava-loihi`, SpiNNcloud board allocation) nor local neuromorphic SDKs (`lava-nc`, `lava-dl`, `py-spinnaker2`, `brian2`) are currently installed or provisioned. All Phase 3 energy figures (`e.g., 31.30 µJ`, `22.96 µJ`) are **analytical Horowitz 45 nm CMOS operation-count proxies** (`is_estimated=true, is_measured=false`), and all `~221 KiB` SRAM figures are **software-side analytical byte estimates**. No physical hardware energy, latency, compilation success, or deployment results are claimed here.

---

## 2. Executive Summary

Phases 0–3 of the Neuromorphic Representation Learning programme established an end-to-end, reproducible software pipeline bridging asynchronous microsecond spike streams (Level 1), event-driven spatio-temporal tokenizers (Level 2), and continuous-time variable-$\Delta t$ spiking state-space models (Level 3):

$$\text{Raw Events } (c_k, p_k, t_k) \xrightarrow{\text{Stream 1: GradedSigmaDelta / SigmaDelta}} \text{Tokens } (x_k, t_k) \xrightarrow{\text{Stream 2: VariableDtSpikingSSM}} \text{Classification / Sequence Output}$$

Phase 3 completed `175` full-dataset SHD runs (`132` WP2/WP3 across `44` 3-seed groups, `31` WP4 supervised runs, and `12` WP4 Split-SHD runs), resolving the Phase 2 uniform-step limitation and delivering two major algorithmic breakthroughs ([phase-3-completion-report.md](../phase-3/phase-3-completion-report.md)):

1. **Continuous-Time $\bar{A}(\Delta t_k) = \exp(A \Delta t_k)$ Conditioning with Dirac Impulse Discretization & 8-Bit Graded Payloads:** Replacing piecewise-constant Zero-Order Hold (ZOH) with Dirac impulse discretization lifts binary `VariableDtSpikingSSM` (`SigmaDelta K=64`) to `87.59% ± 2.29%` on SHD (`seed 42: 89.71%`), while pairing `GradedSigmaDelta 8-bit K=64` with `graded_8bit` spike payloads achieves `87.66% ± 0.11%` (under ZOH) at `31.30 µJ` analytical proxy energy (`221.27 KiB` analytical parameter+state footprint).
2. **Hardware Precision Contract & Learning-Rule Decision (Gate G3):** Under zero-FP32-exemption whole-model post-training quantization (PTQ), uniform `INT8` collapses continuous-time complex poles (`8.97%–17.36%` retention), whereas **`INT8` weights + `INT16` recurrent SSM states and decays** preserves `99.58%–100.31%` of FP32 probe accuracy. Under Gate G3, local learning (`e-prop`, `PCN D1/D2`) failed supervised accuracy parity, locking **`SG-BPTT`** (with `TBPTT W=64` as a memory-bounded option) as the deployment training rule.

Phase 4 (**Stream 3 — Hardware Validation**) shifts from analytical GPU proxies to **rigorous, reproducible deployment and measurement on Intel Loihi 2 and SpiNNaker2**. A critical finding of the pre-protocol repository audit is that while Phase 3 synthesized a combined target specification (`VariableDtSpikingSSM` + `Dirac` + `GradedSigmaDelta K=64` + `graded_8bit` + `INT8w/INT16s STE QAT`), **existing saved Phase 3 checkpoints implement those features separately** (`graded_sd_8b_k64` with ZOH and `qat_enabled=false`; `k64_dirac` with binary output and `qat_enabled=false`; `qat/k64_int8w_int16s` with ZOH and binary output). Phase 4 therefore freezes existing Phase 0–3 artifacts, treats the existing Phase 3 checkpoints as immediate deployment/comparison baselines, and specifies a controlled pre-deployment QAT+Dirac+Graded8b checkpoint build as an explicit Stage A prerequisite.

---

## 3. Phase 4 Objectives and Scope

### 3.1 Stream 3 Governing Objectives

Aligned with [problem-statement.md](../../research/problem-statement.md), [testable-hypotheses.md](../../research/hypotheses/testable-hypotheses.md) (**H5 / RQ5**), and [benchmark-protocol.md](../phase-3/benchmark-protocol.md), Phase 4 executes Stream 3 across eight technical objectives:

1. **Silicon Mapping:** Map trained variable-$\Delta t$ spiking sequence models (`VariableDtSpikingSSM` and `SigmaDelta`/`GradedSigmaDelta` front-ends) onto Intel Loihi 2 and SpiNNaker2 architectures.
2. **Hardware-Aware Quantization & Compilation:** Convert FP32 and STE-QAT checkpoints to fixed-point platform representations (`INT8` weights, `INT16`/24-bit states, quantized $\exp(A\Delta t_k)$ decays/LUTs) and compile through `lava`/`lava-loihi` and `py-spinnaker2`.
3. **Core-Level Memory Allocation & Partitioning:** Quantify per-core SRAM consumption, state/LUT buffers, weight tables, and multi-core partitioning requirements beyond analytical software parameter sums.
4. **Event Routing & Communication Overhead:** Measure Network-on-Chip (NoC) spike-packet traffic, graded payload bandwidth, fan-in/fan-out limits, and packet drop rates under SHD burst onsets.
5. **Measured Inference Energy, Latency, and Throughput:** Quantify physical board/chip power, energy per inference ($E_{\text{inference}}$), real-time factor ($q_{\text{RTF}}$), single-sample (`B=1`) latency, and batched throughput (`B > 1` where supported).
6. **Hardware-Induced Accuracy Degradation:** Isolate quantization error, approximation error in $\exp(A\Delta t_k)$, reset/normalization approximations (`LayerNorm`, `GLU`), and event-drop effects relative to identical-input software references.
7. **Controlled CPU and GPU Reference Comparisons:** Benchmark identical frozen checkpoints and identical test inputs on host CPU and workstation/cluster GPU against Loihi 2 and SpiNNaker2.
8. **Bidirectional Co-Design Feedback to Streams 1 & 2:** Feed measured hardware bottlenecks (e.g., `LayerNorm`/`GLU` non-spiking ops, $\exp(\cdot)$ LUT footprint, graded packet serialization, core fan-in splits) back into Stream 1 tokenizer and Stream 2 SSM architectural guidelines.

### 3.2 Preservation of the Three Overall Project Outcomes

1. **Spatio-Temporal Embedding Models (Stream 1):** Validate whether `SigmaDelta` and `GradedSigmaDelta` event-driven tokenizers retain temporal fidelity and reduce NoC packet pressure on physical silicon.
2. **Efficient Sequence Algorithms for Edge Neuromorphic Hardware (Stream 2):** Establish whether continuous-time diagonal `VariableDtSpikingSSM` backbones execute stably and efficiently within on-chip SRAM and fixed-point budgets.
3. **Algorithm–Hardware Co-Design Guidelines (Stream 3):** Deliver evidence-based design rules linking discretization (`Dirac` vs `ZOH`), payload width (`binary` vs `graded_8bit`), precision (`INT8w/INT16s`), and hardware platform architecture.

### 3.3 Scope Boundaries (In-Scope vs. Out-of-Scope)

| Classification | Items Covered |
|---|---|
| **In Scope** | Trained-model inference validation on Loihi 2 and SpiNNaker2 (plus Tier 2–3 bit-exact simulators while hardware access is pending); CPU/GPU reference baselines; `INT8w/INT16s` conversion and $\exp(A\Delta t_k)$ approximation analysis; SHD primary benchmark; conditional SSC/DVS128 extension only after archives and checkpoints exist. |
| **Out of Scope** | Modifying Phase 0–3 checkpoints, configs, or historical results; restarting `e-prop` or predictive-coding supervised training sweeps (closed by Phase 3 Gate G3); claiming simulated/Horowitz energy as physical silicon energy; fabricating missing SSC/DVS128 results from synthetic tests. |

---

## 4. Phase 3 Findings Carried Forward

All Phase 4 experiments are governed by six verified Phase 3 conclusions from [phase-3-completion-report.md](../phase-3/phase-3-completion-report.md), [wp1-variable-dt-infrastructure-report.md](../phase-3/wp1-variable-dt-infrastructure-report.md), [wp2-variable-dt-sequence-modelling-report.md](../phase-3/wp2-variable-dt-sequence-modelling-report.md), [wp3-dynamics-quantization-report.md](../phase-3/wp3-dynamics-quantization-report.md), [wp4-learning-rules-report.md](../phase-3/wp4-learning-rules-report.md), [wp5-cross-modal-generalization-report.md](../phase-3/wp5-cross-modal-generalization-report.md), and [month-8-learning-decision-g3.md](../phase-3/month-8-learning-decision-g3.md).

### 4.1 Primary and Alternative Deployment Architectures

- **Primary Deployment Architecture Specification:**
  - **Backbone:** `VariableDtSpikingSSM` (`d_model=128`, `state_dim=64`, `num_layers=2`, `pooling="mean"`, `initial_dt_mode="onset"`, `delta_t_mode="true_delta_t"`, `reference_dt_sec=0.01`)
  - **Discretization:** **Dirac impulse** ($\bar{A}_{k,p} = \exp(\lambda_p \Delta t_{k,p})$, $\bar{B}_{k,p} = B_p$), eliminating $(\bar{A}_{k,p}-1)/\lambda_p$ division and $\Delta t$-dependent input scaling.
  - **Front-End Tokenizer:** `GradedSigmaDelta` (`SigmaDeltaTokenizer` with `norm_type="l1"`, `reset_mode="soft_reset"`, `step_us=500.0`, calibrated `K=64` threshold `114.1015625` wrapped in `GradedSpikeTokenizer`, `8-bit` symmetric STE).
  - **Payload Representation:** `graded_8bit` (non-zero sparsity strictly preserved via `GradedQuantizer`).
  - **Phase 3 Empirical Reference:** `GradedSigmaDelta K=64` + `VariableDtSpikingSSM` (`zoh`, `graded_8bit`, FP32 weights/states) achieved **`87.66% ± 0.11%`** SHD test accuracy (`mean_tokens = 67.29`) and **`31.30 µJ` analytical estimated energy** (`221.27 KiB` analytical SRAM footprint; `225,556` params). *This energy value is an analytical Horowitz 45 nm CMOS operation-count estimate (`energy_estimated`), not a physical Loihi 2 or SpiNNaker2 measurement.*
- **Alternative Binary Comparison Architecture:**
  - `VariableDtSpikingSSM` (`225,556` params) + binary `SigmaDelta K=64` + **Dirac impulse** discretization + binary spike payloads achieved **`87.59% ± 2.29%`** SHD test accuracy (`seed 42: 89.71%`, `22.96 µJ` analytical estimated energy). Under ZOH, binary `SigmaDelta K=64` achieved `82.92% ± 1.45%` (`Mode A parallel_no_reset`) and `83.85% ± 2.21%` (`Mode B sequential_reset`).
- **Repository Checkpoint Audit Note (Critical):**
  Inspecting `results/phase-3/raw/` confirms that no single saved Phase 3 checkpoint simultaneously enables `Dirac` + `GradedSigmaDelta 8-bit` + `graded_8bit` + `qat_enabled=True`. Rather, Phase 3 saved:
  1. `graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit` (`zoh`, `graded_8bit`, `qat_enabled=False`)
  2. `wp3_ablations/discretization/k64_dirac` (`dirac`, `binary`, `qat_enabled=False`)
  3. `wp3_ablations/qat/k64_int8w_int16s` (`zoh`, `binary`, `qat_enabled=True`)
  Therefore, Phase 4 evaluates both the existing frozen Phase 3 checkpoints (for exact Phase 3 continuity) and a newly trained combined `Dirac + GradedSigmaDelta K=64 + graded_8bit + STE QAT (INT8w/INT16s)` checkpoint generated during Stage A without altering any historical Phase 3 directory.

### 4.2 Hardware Precision Contract

- **Primary Mixed-Precision Contract:**
  - **`INT8` synaptic weights** (`encoder`, `B_real`, `B_imag`, `C_real`, `C_imag`, `D`, `Conv1d` weights/biases, `classifier`).
  - **`INT16` recurrent SSM states** ($\operatorname{Re}(h_k), \operatorname{Im}(h_k)$) and membrane states (where Mode B sequential reset is mapped).
  - **`INT16` exponential decay factors and LUT entries** ($\operatorname{Re}(\bar{A}_k), \operatorname{Im}(\bar{A}_k)$) and threshold/timescale constants (`log_lambda_neg_real`, `lambda_imag`, `log_dt`, `ln_vth`).
  - **STE QAT-trained checkpoints** (`qat_enabled=True, qat_weight_bits=8, qat_state_bits=16` in [variable_dt_ssm.py](../../src/neuromorphic_learning/models/spiking_ssm/variable_dt_ssm.py)), where `K=64` ZOH binary QAT achieved `84.23% ± 0.54%` full SHD test accuracy (`100.31%` probe retention under `INT8w/INT16s`).
- **Why Uniform `INT8` Is Rejected:** Phase 3 zero-FP32-exemption PTQ ([quantization_metrics.py](../../src/neuromorphic_learning/evaluation/phase3/quantization_metrics.py)) proved that uniform `INT8` (`INT8w/INT8s`) collapses continuous-time complex eigenvalues (`9.77%–17.36%` retention on `TimeConditionedS5` and `VariableDtSpikingSSM`), whereas `INT8w/INT16s` retains `99.58%–100.31%`.
- **Platform Non-Interchangeability Warning:** Loihi 2 provides **24-bit integer compartment precision** (with `8–24 bit` state/mantissa microcode options), whereas SpiNNaker2 provides **16-bit/32-bit ARM Cortex-M4F integer registers** alongside **8/16-bit fixed-point MAC arrays (`29-bit` accumulator)**. `INT16` on SpiNNaker2 and 24-bit compartment arithmetic on Loihi 2 are **not numerically identical** (different bit-widths, scaling/radix shifts, overflow saturation, and rounding modes) and must be specified, converted, and verified per platform.

### 4.3 Continuous-Time Computation Cost: $\exp(A \Delta t_k)$

Each token arrival $k$ requires evaluating the complex diagonal transition across $P$ complex states per layer for $L$ layers:

$$\bar{A}_{b,k,p}^{(l)} = \exp\!\left(\lambda_p^{(l)} \cdot \widetilde{\Delta t}_{b,k} \cdot s_p^{(l)}\right) = \exp\!\left(\operatorname{Re}(\lambda_p^{(l)})\,\Delta t_{\text{eff}}\right)\left[\cos\!\left(\operatorname{Im}(\lambda_p^{(l)})\,\Delta t_{\text{eff}}\right) + j\sin\!\left(\operatorname{Im}(\lambda_p^{(l)})\,\Delta t_{\text{eff}}\right)\right]$$

For the primary `P=64, L=2` architecture, this requires **$P \times L = 128$ complex exponential evaluations per token** (`~8,613` scalar evaluations per SHD sample at mean valid length $\bar{K} = 67.29$, verified in `benchmark_report.json` under `exp_ops_per_sample = 8613.43`), plus an additional $H \times L = 256$ real decays per token if Mode B sequential membrane reset ($\alpha = \exp(-\Delta t_k / \tau_m)$) is enabled. Because transcendental functions (`exp`, `cos`, `sin`) are expensive or unsupported in neuromorphic neuron microcode, Phase 4 explicitly benchmarks five implementation strategies:

1. **Direct hardware/software exponential evaluation** (e.g., SpiNNaker2 hardware `Exp/Log` accelerator vs. ARM `libm` soft-float baseline; unavailable natively in standard Loihi 2 compartment pipelines without microcode approximation).
2. **Direct fixed-point lookup tables (LUTs)** indexed by normalized $\Delta t_{\text{eff}}$ or integer interval bins.
3. **Piecewise-linear (PWL) interpolation** over coarse interval breakpoints.
4. **Radix-2 / bit-shift decay decomposition** ($2^{-m} \cdot (1 - \epsilon)$ or power-of-two timescale quantization).
5. **Quantized LUT indexing via $\log(1 + \Delta t_k)$** (or $\log_2(\Delta t_k)$), compressing the wide SHD inter-token dynamic range (`1.0 µs` clamping floor to `~1.37 s` max duration, with `mean = 7,996 µs` at `K=64`) into uniform logarithmic LUT indices.

### 4.4 Training-Rule Decision (Gate G3) and Cross-Modal Readiness (Gate G4)

- **Gate G3 Decision Preserved:** `SG-BPTT` is the primary training reference and `TBPTT (W=64)` is the long-horizon memory-bounded alternative (`83.13% ± 2.80%` at `K=64`, `6.99×` VRAM savings at `K=512, W=16`). `e-prop` (`59.81%–66.53%`) and `PCN D1/D2` (`5.34%–7.67%`) are excluded from primary hardware inference validation and considered only if a specific future hardware on-chip adaptation probe is warranted.
- **Cross-Modal Readiness (Gate G4):** Raw `SSC` (`ssc_train.h5`, `ssc_valid.h5`, `ssc_test.h5`) and `DVS128 Gesture` archives are absent from `data/` ([execution_queue.json](../../results/phase-3/manifests/execution_queue.json)). Only code loaders (`ssc_raw_events.py`, `dvs_gesture_raw_events.py`, `SpatialPatchEventTokenizer`) and synthetic tests (`test_wp5_datasets.py`) exist. Consequently, **SHD is the sole primary confirmed Phase 4 dataset**, and **SSC / DVS128 Gesture are strictly conditional extensions** gated on archive staging, full GPU training, and checkpoint verification.

---

## 5. Phase 4 Research Questions and Hypotheses

Each research question defines a falsifiable experimental inquiry. No conclusions are pre-stated prior to hardware execution.

### RQ-HV1 — Hardware Mapping Feasibility

- **Question:** Can the Phase 3 `VariableDtSpikingSSM` architecture (`d_model=128, state_dim=64, num_layers=2`, with `SigmaDelta`/`GradedSigmaDelta K=64`) be mapped onto Intel Loihi 2 and SpiNNaker2 while respecting their computational, memory, neuron-model, routing, and numerical constraints?
- **Hypothesis ($H_{\text{HV1}}$):** `VariableDtSpikingSSM` with Dirac discretization fits within single-chip SpiNNaker2 SRAM (`19 MB`) and Loihi 2 NeuroCore SRAM (`128` NeuroCores), provided transcendental $\exp(A\Delta t_k)$, `LayerNorm`, and `GLU` operations are decomposed into fixed-point LUT/PWL approximations or host/x86/ARM-assisted stages, whereas naive unpartitioned mapping of `700 → 128` projections and complex-state updates will expose per-core fan-in or microcode instruction bottlenecks.
- **Independent Variables:** Target platform (`Loihi 2`, `SpiNNaker2`), discretization (`Dirac`, `ZOH`, `Euler`), payload (`binary`, `graded_8bit`), partitioning granularity (cores/NeuroCores allocated), non-SSM op strategy (folded/approximated vs offloaded `LayerNorm`/`GLU`).
- **Dependent Variables:** Compilation success/failure boolean, core/NeuroCore count, per-core SRAM utilization (%), total allocated memory (KiB), routing table utilization, compiler warnings/errors.
- **Required Controls:** Frozen model topology (`H=128, P=64, L=2`), identical `TokenizationOutput` input representation, identical seed (`42` for initial probe; `42, 43, 44` for multi-seed checks).
- **Experimental Procedure:** Execute Stage C mapping (`HV-01`, `HV-02`, `HV-04`) incrementally from tiny probe to full `K=64` network, logging compiler diagnostics and resource tables.
- **Required Evidence:** Successful compiler partition logs, memory/routing allocation manifests, and documented failure logs for any unmappable subgraph.
- **Success / Failure Interpretation:** *Success:* Full `K=64` model compiles and executes without silent operator omission or fatal overflow. *Failure:* Compilation fails due to microcode instruction limits, SRAM spill, or unsupported `LayerNorm`/`GLU`/complex dynamics—triggering documented architectural simplification or hybrid partitioning.

### RQ-HV2 — Numerical Fidelity

- **Question:** How much accuracy and numerical precision are lost when moving from the trained FP32 software model to fixed-point (`INT8w/INT16s`, `24-bit` Loihi 2 compartments) or hardware-native inference?
- **Hypothesis ($H_{\text{HV2}}$):** Retaining `≥ 16-bit` state/decay precision (`INT16` on SpiNNaker2; `24-bit` compartments on Loihi 2) combined with `INT8` STE-QAT weights and $\log(1+\Delta t_k)$-indexed $\exp(A\Delta t_k)$ LUTs limits software-to-hardware SHD test accuracy degradation to `≤ 2.0 pp` (provisional, pending approval), whereas coarse linear LUTs or `INT8` state truncation cause measurable state drift and accuracy collapse.
- **Independent Variables:** Precision regime (`FP32`, `INT8w/INT16s` SW fake-quant, platform-native fixed point), $\exp(A\Delta t_k)$ method (direct/accelerator vs LUT vs PWL vs radix-2 vs $\log(1+\Delta t_k)$ LUT), normalization/gating approximation.
- **Dependent Variables:** $\Delta \text{Acc} = \text{Acc}_{\text{HW}} - \text{Acc}_{\text{SW}}$ (pp), retention ratio ($\text{Acc}_{\text{HW}} / \text{Acc}_{\text{FP32}}$), per-layer state MSE/MAE/cosine similarity, logit $L_\infty$ / $L_2$ deviation, prediction agreement (%), overflow/saturation counts.
- **Required Controls:** Identical frozen checkpoint, identical `2,264` SHD test samples (`seed=42` split policy), identical pre-extracted `TokenizationOutput` timestamps and payloads.
- **Experimental Procedure:** Execute Stage B and Stage D (`HV-03`, `HV-06`, `HV-07`) step-by-step comparing FP32 -> Quantized SW -> Simulator -> Physical Hardware on matched inputs.
- **Required Evidence:** Confusion matrices, layer-wise state-trace diffs on probe batches, overflow/saturation logs, and paired McNemar/exact agreement statistics.
- **Success / Failure Interpretation:** *Success:* Verified numerical agreement within approved gate tolerances and no unexplained divergence or saturation. *Failure:* Accuracy collapse (`> gate threshold`) or unbounded drift across $K$ steps, identifying which tensor or approximation caused divergence.

### RQ-HV3 — Energy Efficiency

- **Question:** What is the actual measured energy per inference on Intel Loihi 2 and SpiNNaker2, and how does it compare with CPU and GPU reference implementations?
- **Hypothesis ($H_{\text{HV3}}$):** On sparse asynchronous SHD (`K=64`), physical neuromorphic execution (`Loihi 2` and `SpiNNaker2`) achieves lower dynamic energy per inference than CPU and RTX-class GPU baselines at batch size `1`, while absolute measured energy diverges significantly from Phase 3 Horowitz 45 nm analytical proxies (`31.30 µJ` / `22.96 µJ`) due to real SRAM access, NoC routing, `exp()` evaluation, and static/idle board power.
- **Independent Variables:** Execution platform (`CPU`, `GPU`, `Loihi 2`, `SpiNNaker2`), payload (`binary` vs `graded_8bit`), token budget ($K \in \{16, 64, 100\}$), DVFS/power mode (SpiNNaker2 ABB/DVFS if accessible).
- **Dependent Variables:** Measured energy per inference ($E_{\text{inference}}$ in mJ or µJ), active power (mW/W), idle/static baseline power, dynamic energy ($E_{\text{dyn}}$), energy per synaptic event ($E_{\text{syn}}$ where derivable), energy per correct prediction, host I/O overhead energy.
- **Required Controls:** Identical frozen model weights and input workload, steady-state warm-up, matched repetition counts, explicit idle-baseline measurement under identical ambient/board state.
- **Experimental Procedure:** Execute `HV-09` and `HV-11` using calibrated platform power telemetry or external shunt/meter instrumentation with separated model-only vs system-level boundaries.
- **Required Evidence:** Raw time-series power logs, idle baselines, sample counts, timestamps, and transparent attribution separating chip/board power from host CPU overhead.
- **Success / Failure Interpretation:** *Success:* Reproducible, calibrated energy attribution comparing Loihi 2, SpiNNaker2, CPU, and GPU. *Failure:* Measurement instrumentation unavailable or uncalibrated (gate remains `BLOCKED` for Tier 5 physical energy; simulator/telemetry never substituted).

### RQ-HV4 — Latency and Throughput

- **Question:** How do token rate ($K$), sequence length, batch size ($B$), and event sparsity affect end-to-end latency and inference throughput across platforms?
- **Hypothesis ($H_{\text{HV4}}$):** At edge batch size `B=1`, neuromorphic platforms avoid GPU kernel-launch and sequential Python unrolling overheads (`10–126 ms` observed in GPU Phase 2/3) and achieve competitive real-time factors ($q_{\text{RTF}} \le 1.0$), whereas batched throughput (`B=32/64`) favors GPU parallelism unless multi-instance/pipelined execution is used on SpiNNaker2/Loihi 2.
- **Independent Variables:** Platform (`CPU`, `GPU`, `Loihi 2`, `SpiNNaker2`), token budget ($K \in \{16, 64, 100, 128, 512\}$), batch size (`B=1` vs `B ∈ {16, 32, 64}`), payload sparsity (`binary` vs `graded_8bit`).
- **Dependent Variables:** Preprocessing latency, tokenization latency, model-only execution latency, output decoding latency, total end-to-end latency (median, P95, P99 in ms), samples/s, tokens/s, events/s, $q_{\text{RTF}} = T_{\text{wall}} / T_{\text{bio}}$.
- **Required Controls:** Identical input samples (`SHD test`), fixed warm-up iterations, synchronized timing barriers (`torch.cuda.synchronize` on GPU; hardware host/chip timestamps on Loihi 2 / SpiNNaker2).
- **Experimental Procedure:** Execute `HV-08`, `HV-10`, and `HV-11` isolating front-end tokenization vs backbone inference vs host I/O latency.
- **Required Evidence:** Per-iteration raw latency distributions (not averages alone), host-transfer timing logs, and explicit batch-size metadata.
- **Success / Failure Interpretation:** *Success:* Complete latency decomposition (median, P95, P99) and throughput scaling curves across $B$ and $K$. *Failure:* Host-to-chip I/O bottleneck obscures chip execution time unless separated by on-chip vs off-chip instrumentation.

### RQ-HV5 — Hardware-Specific Optimisation

- **Question:** Which architectural components of `VariableDtSpikingSSM` require fundamentally different implementation strategies on Intel Loihi 2 versus SpiNNaker2?
- **Hypothesis ($H_{\text{HV5}}$):** Loihi 2 and SpiNNaker2 diverge primarily on four structural axes: (1) $\exp(A\Delta t_k)$ execution (Loihi 2 microcode LUT/shift-add vs. SpiNNaker2 hardware `Exp/Log` accelerators + ARM Cortex-M4F C kernels), (2) graded payload transmission (Loihi 2 native `up to 32-bit` graded spikes vs. SpiNNaker2 hybrid packetized payloads + `64×` MAC arrays), (3) non-spiking layers (`LayerNorm`, `Conv1d+GLU`, `mean` pooling via microcode/Lakemont x86 vs. ARM M4F fixed-point C), and (4) memory hierarchy (Loihi 2 strict on-chip SRAM vs. SpiNNaker2 `19 MB` SRAM + `2 GB` LPDDR4 fallback).
- **Independent Variables:** Target platform (`Loihi 2` vs `SpiNNaker2`), implementation strategy per operator (`LUT` vs `Exp/Log` hardware unit; `1-core` vs `multi-core` partition; `graded_8bit` vs `binary`).
- **Dependent Variables:** Core utilization, instruction cycle count / timestep duration, NoC packet drops, LPDDR4 spill count (SpiNNaker2), Lakemont host overhead (Loihi 2), $\Delta \text{Acc}$, $E_{\text{inference}}$, latency.
- **Required Controls:** Identical trained `VariableDtSpikingSSM` checkpoint and identical SHD test inputs across both platforms.
- **Experimental Procedure:** Execute `HV-04`, `HV-05`, `HV-07` in parallel platform tracks and perform structural operator-by-operator bottleneck comparison.
- **Required Evidence:** Platform profiling traces, compiler partition maps, and documented workarounds per unsupported operator.
- **Success / Failure Interpretation:** *Success:* Quantitative attribution explaining performance differences via concrete architectural mechanisms rather than aggregate black-box numbers. *Failure:* Opaque black-box runs lacking per-stage profiling.

### RQ-HV6 — Generalisable Co-Design Guidelines

- **Question:** Which algorithmic and numerical design choices provide the best measured accuracy–energy–latency–resource trade-off across Intel Loihi 2 and SpiNNaker2?
- **Hypothesis ($H_{\text{HV6}}$):** Across both platforms, **Dirac impulse discretization** + **event-driven `SigmaDelta` / `GradedSigmaDelta` tokenization at `K=64`** + **STE-QAT `INT8` weights / `INT16+` states** + **$\log(1+\Delta t_k)$-indexed decay approximations** forms the Pareto-optimal co-design regime, whereas replacing `LayerNorm`/`GLU` with hardware-native spiking/fixed-point normalizers may be required to eliminate non-neuromorphic bottlenecks.
- **Independent Variables:** Tokenizer mode (`binary` vs `graded_8bit`), discretization (`Dirac` vs `ZOH` vs `Euler`), budget ($K$), state precision, `exp` approximation strategy.
- **Dependent Variables:** Measured Pareto frontier (`SHD Test Accuracy` vs `Measured E_inference` vs `Latency / q_RTF` vs `Core/SRAM Footprint`).
- **Required Controls:** All points drawn from verified hardware runs (or strictly tagged Tier 2–3 simulations when hardware access is blocked) on identical SHD splits.
- **Experimental Procedure:** Aggregate `HV-04` through `HV-12` outputs into cross-platform Pareto tables and feed concrete operator/precision recommendations back to Streams 1 & 2 (**Gate P4-HV6**).
- **Required Evidence:** Multi-metric Pareto tables, statistical dispersion across repetitions/seeds, and traceable bottleneck evidence linking each guideline to measured hardware data.
- **Success / Failure Interpretation:** *Success:* Falsifiable, platform-grounded co-design guidelines separating universal rules from platform-specific rules. *Failure:* Extrapolating guidelines from unverified analytical estimates or failing to disclose platform-specific compromises.

---

## 6. Hardware Platform Descriptions and Mapping Analysis

### 6.1 Architectural Decomposition of the Phase 3 Model

Before detailing each platform, Table 6.1 decomposes the exact computational graph of `VariableDtSpikingSSM` ([variable_dt_ssm.py](../../src/neuromorphic_learning/models/spiking_ssm/variable_dt_ssm.py)) + `GradedSigmaDelta` ([sigma_delta.py](../../src/neuromorphic_learning/tokenization/sigma_delta.py), [graded.py](../../src/neuromorphic_learning/tokenization/graded.py)) to expose every hardware-critical operation:

| Pipeline Stage | Module & Shape (`SHD K=64`) | Exact Mathematical Operation | Parameter Count | Hardware Mapping Sensitivity |
|---|---|---|---:|---|
| **0. Front-End Tokenizer** | `SigmaDeltaTokenizer` (`700` ch, `step_us=500.0`, `θ=114.1015625`, `soft_reset`) + `GradedQuantizer` (`8-bit` sym) | Sparse event accumulation $r_s$; L1 norm trigger $\|r_s - \hat{z}\|_1 \ge \theta$; binary `{0,1}` or `8-bit` quantized residual emission + exact `token_timestamps_us` | `0` (frozen threshold) | **High fit** (integer residual accumulation; zero MACs for binary; sparse `8-bit` packets for graded). |
| **1. Input Encoder** | `nn.Linear(700, 128)` | $h^{(0)}_k = W_{\text{enc}} u_k + b_{\text{enc}}$ (`u_k` sparse `700`-d vector) | `89,728` | Sparse `AC` (`binary`) or sparse `MAC` (`graded_8bit`). `700` fan-in requires synaptic table sizing/splitting on NeuroCores. |
| **2. Pre-SSM Norm (×2)** | `nn.LayerNorm(128)` (`L=2`) | $z_k = \gamma \odot \frac{h_k - \mu_k}{\sqrt{\sigma_k^2 + \epsilon}} + \beta$ | `512` (`256 × 2`) | **CRITICAL BOTTLENECK:** Requires per-step mean, variance, and inverse square root (`rsqrt`), which are non-native on neuromorphic cores. |
| **3. $\Delta t_k$ & Decay Gen (×2)** | `extract_inter_token_intervals` + `compute_discretization_factors` | $\Delta t_k = \text{clip}(t_k - t_{k-1}, 1\,\mu\text{s}, 2\,\text{s})/10^4$; $\bar{A}_{k,p} = \exp(\lambda_p \widetilde{\Delta t}_k s_p)$ (`Dirac`: $\bar{B}=B$) | `384` (`192 × 2`: `log_lambda_neg_real`, `lambda_imag`, `log_dt`) | **CRITICAL BOTTLENECK:** `128` complex `exp()` evaluations per token (`P=64, L=2`). Requires LUT / PWL / radix-2 / `Exp` accelerator. |
| **4. Complex SSM Scan (×2)** | `B_real/imag` (`64×128`), complex state `h_k` (`64` cpx), `C_real/imag` (`128×64`), `D` (`128`) | $h_k = \bar{A}_k \odot h_{k-1} + B u_k$; $y_k = \operatorname{Re}(C h_k) + D \odot u_k$ | `65,792` (`32,896 × 2`) | Complex multiply-accumulate (`16-bit`+ state precision mandatory). Fits fixed-point complex MACs if states ≥ 16-bit. |
| **5. Post-SSM Neuron (×2)** | `SpikingSSMResetNeuron` (`parallel_no_reset` or `sequential_reset`) | Mode A: $s_k = \Theta(y_k/\theta - 1)$ (or `graded_8bit` $\cdot(1+\text{ReLU}(y_k/\theta - 1))$). Mode B: leaky $\alpha(\Delta t_k) u_{k-1} + y_k - \theta s_{k-1}$ | `512` (`256 × 2`: `ln_vth`, `log_tau_m`) | Mode B matches stateful neuromorphic LIF reset; `graded_8bit` requires graded spike support or integer payload scaling. |
| **6. Channel Mixer (×2)** | `Conv1d(128, 256, k=1)` + `GLU(dim=-2)` | $[a_k, g_k] = W_{\text{mix}} s_k + b_{\text{mix}}$; $\text{out}_k = a_k \odot \sigma(g_k)$ | `66,048` (`33,024 × 2`) | `Conv1d(k=1)` is a pointwise `128→256` projection (sparse AC/MAC), but **$\sigma(g_k)$ sigmoid + elementwise multiply (`GLU`)** requires LUT/piecewise approximation or host/ARM/x86 execution. |
| **7. Pooling & Head** | `pool_sequence(..., "mean")` + `Linear(128, 20)` | $\bar{h} = \frac{1}{K_b}\sum_{k=0}^{K_b-1} h_k$; $\text{logits} = W_{\text{clf}} \bar{h} + b_{\text{clf}}$ | `2,580` | `1/K_b` division (or argmax over summed logits if bias scaled by $K_b$!) + compact `128→20` readout. |
| **Total Model** | `VariableDtSpikingSSM` (`H=128, P=64, L=2`) | Full End-to-End Sequence Classifier | **`225,556`** | `~221.27 KiB` analytical weight (`INT8`) + state (`INT16`) estimate (excludes code, LUTs, norm/activation buffers, routing). |

---

### 6.2 Intel Loihi 2

Grounded in Orchard et al. (2022), Davies et al. (2021), [loihi2-access-requirements.md](../hardware/loihi2-access-requirements.md), and [stream-3-neuromorphic-hardware.md](../../research/literature-review/stream-3-neuromorphic-hardware.md):

#### 6.2.1 Platform Architecture & Software Stack
- **Access & Hardware:** Physical Loihi 2 silicon (`Intel 4` process, `~31 mm²` die, `128` asynchronous NeuroCores + `6` embedded Lakemont x86 cores, up to `1M` neurons and `~120M` synapses in on-chip SRAM) is gated by the **Intel Neuromorphic Research Community (INRC)**. **Current Status:** `NOT REQUESTED / PENDING HARDWARE ACCESS` (no INRC submission initiated; requires PI sign-off).
- **Framework & Toolchain:** Open-source **Lava** (`lava-nc`, `lava-dl` for SLAYER/fixed-point training, `lava-optimization`) targets Linux `x86_64` (or WSL2 on Windows 11); the hardware backend (`lava-loihi`) is proprietary to INRC members. Neither `lava` nor `lava-loihi` is installed in the project `.venv` (Section 7).
- **Neuron & Compartment Representation:** Loihi 2 supports standard fixed-function CUBA LIF compartments as well as **programmable microcode neuron pipelines** capable of multi-state oscillatory / resonate-and-fire dynamics (Orchard et al., 2022). Compartments operate in fixed-point integer arithmetic (up to **24-bit** compartment state/mantissa precision; exact register bit-widths and instruction-slot limits per microcode kernel remain `UNVERIFIED` pending `lava-loihi` SDK access).
- **Synaptic Weights & Graded Spikes:** Supports low-bitwidth integer weights (including **`INT8`** synaptic weights) and **graded spike payloads up to 32-bit integer** (`graded_8bit` fits cleanly inside Loihi 2's graded event packet format without unary spike bursting).
- **Recurrent Connections, Routing, & Memory:** All synaptic weights, compartment states, and routing tables must fit strictly inside **distributed on-chip NeuroCore SRAM** (no per-NeuroCore high-bandwidth off-chip DRAM). Inter-core communication uses an asynchronous packetized Network-on-Chip (NoC).
- **Runtime & Energy Instrumentation:** Executed via Lava `RunContinuous`/`RunSteps` on `Loihi2HwCfg` (cloud/board) or bit-accurate `Loihi2SimCfg` (local simulation). Board/chip energy and power measurement interfaces (e.g., Loihi 2 power/energy probes isolating NeuroCore/chip power vs. host/Lakemont overhead) are `PENDING HARDWARE ACCESS` and must be verified against exact INRC board documentation (`Oheo Gulch`, `Kapoho Point`, or cloud partition).

#### 6.2.2 Mapping `VariableDtSpikingSSM` onto Loihi 2
- **Natively / Cleanly Mappable Operations:**
  - `SigmaDeltaTokenizer` / `GradedSigmaDelta`: Integer residual accumulation and threshold crossing (`0` MACs), emitting sparse binary or `8-bit` graded spikes (either directly on host-to-chip spike injectors or as input NeuroCore microcode).
  - `encoder` (`700→128`) and `Conv1d(k=1)` (`128→256`): Standard event-driven sparse synaptic matrices (`INT8` weights) triggered by incoming binary or `8-bit` graded spikes.
  - Diagonal complex SSM state update $h_k = \bar{A}_k h_{k-1} + B u_k$ (with **Dirac** $\bar{B}=B$): Mappable to **paired real/imaginary 2-state compartments** in Loihi 2 programmable microcode (`24-bit` fixed-point mantissa preserves the Phase 3 `≥ 16-bit` state precision contract).
  - `SpikingSSMResetNeuron` (Mode B sequential reset): Directly maps to programmable leaky integrate-and-reset microcode emitting binary or `8-bit` graded spikes.
- **Unsupported or Expensive Operations Requiring Approximation / Redesign:**
  1. **Continuous-Time $\exp(\lambda_p \Delta t_k)$ & $\cos/\sin$ Evaluation:** Loihi 2 NeuroCore microcode lacks native floating-point `exp`, `cos`, `sin`. Must be implemented via (a) quantized LUT indexed by $\log(1+\Delta t_k)$ or discrete tick-delta step, (b) radix-2 bit-shift decay + small-angle PWL rotation, or (c) **Lakemont x86 core / host pre-computation** of $\bar{A}_k$ injected per token step (which must be explicitly measured and reported as hybrid x86/host-assisted execution rather than pure NeuroCore execution).
  2. **`nn.LayerNorm(128)`:** Requires global cross-channel mean, variance, and `rsqrt` at every token step—unsupported in local NeuroCore microcode. Requires Lakemont/host execution, replacement with fixed-point static affine scaling (`BatchNorm`/affine folding in a Phase 4 ablation), or multi-compartment global synchronization barrier.
  3. **`nn.GLU` ($\sigma(g_k) \odot a_k$):** Requires sigmoid non-linearity and elementwise state-to-state multiplication. Requires PWL/LUT sigmoid in custom microcode or Lakemont execution.
  4. **Complex `B` & `C` Projections (`64 × 128`):** Standard neuromorphic synapses accumulate real currents; complex projections split into separate real and imaginary synaptic matrices ($B_{\text{re}}, B_{\text{im}}, C_{\text{re}}, C_{\text{im}}$), doubling synaptic fan-out relative to real-valued layers.
  5. **Global Time-Step Synchronization ($\Delta t_k$ Distribution):** Asynchronous Loihi 2 runs on barrier-synchronized algorithmic timesteps or event-driven ticks; irregular continuous $\Delta t_k$ values must either be mapped to variable-tick idle periods (risking latency inflation on `1.37 s` utterances) or transmitted as explicit $\Delta t_k$ graded/control messages to the SSM microcode.

---

### 6.3 SpiNNaker2

Grounded in Gonzalez et al. (2024), Senk et al. (2026), Pedersen et al. (2024), [spinnaker2-access-requirements.md](../hardware/spinnaker2-access-requirements.md), and [stream-3-neuromorphic-hardware.md](../../research/literature-review/stream-3-neuromorphic-hardware.md):

#### 6.3.1 Platform Architecture & Software Stack
- **Access & Hardware:** SpiNNaker2 (`22nm` FDSOI `22FDX`, `153` ARM Cortex-M4F cores per chip connected by a Globally Asynchronous Locally Synchronous [GALS] NoC, `19 MB` distributed on-chip SRAM [`~124 KB` per core], `2 GB` external LPDDR4 DRAM, `64×` `8/16-bit` fixed-point MAC units per core with `29-bit` accumulators, dedicated fixed-point **`Exp`/`Log` accelerators**, Adaptive Body Biasing [ABB], and per-core DVFS). **Current Status:** `NOT REQUESTED / PENDING HARDWARE ACCESS` (requires PI coordination via University of Manchester / SpiNNcloud / TU Dresden allocation).
- **Framework & Toolchain:** `py-spinnaker2` (PyNN-inspired Python interface supporting `snnTorch`/`NIR`, **Brian2** local simulation fallback, and custom ARM C neuron/application kernels) distributed via official Linux Docker containers (`spinnaker2/py-spinnaker2`) and requiring `spinnaker2_network_config.yml` for physical Ethernet/UDP boards. On Windows 11 host, `docker` (`29.9.3`) and `wsl.exe` were detected in Phase 0, but `py-spinnaker2` and `brian2` are **not installed** in the local `.venv` and container execution remains `UNVERIFIED`.
- **Arithmetic, State Storage, & Memory:**
  - `64× 8/16-bit` fixed-point MAC array (`29-bit` accumulator; verified analytically in Phase 3 `phase3_quantization.json` to hold `13` headroom bits = `8,192` accumulated `INT8×INT8` terms without overflow, safely covering `D=700`).
  - ARM Cortex-M4F cores support `INT16` / `Q15` / `Q31` (`INT32`) integer arithmetic in C kernels, allowing `INT16` recurrent SSM states ($\operatorname{Re}(h_k), \operatorname{Im}(h_k)$) and `INT16` decay factors without hardware-imposed `INT8` state truncation.
  - Per-core SRAM is modest (`~124 KB` average out of `19 MB` chip total; exact usable application SRAM after RTOS/packet-buffer reservation is `UNVERIFIED` pending SDK inspection). If weights or LUTs exceed local core SRAM, they must be partitioned across multiple ARM cores or spilled to `2 GB` LPDDR4 DRAM (at substantial energy/latency penalty).
- **Communication & Energy Instrumentation:** Multicast and point-to-point GALS NoC packets (supporting hybrid SNN/ANN integer payloads for `graded_8bit`). Energy/power measurement options include board-level/cluster power telemetry (e.g., SpiNNaker2 PCB power rails / SpiNNcloud telemetry) and Senk et al. (2026) metrics ($q_{\text{RTF}}$, $E_{\text{syn}}$), whose exact APIs on the target board revision remain `PENDING HARDWARE ACCESS`.

#### 6.3.2 Mapping `VariableDtSpikingSSM` onto SpiNNaker2
- **Natively / Cleanly Mappable Operations:**
  - `encoder` (`700→128`), `B_re/im`, `C_re/im`, `Conv1d(k=1)` (`128→256`), `classifier` (`128→20`): Map directly onto the **64-unit `8/16-bit` fixed-point MAC arrays** (or sparse event-indexed accumulates for binary inputs).
  - **Continuous-Time Decay $\exp(\lambda_p \Delta t_k)$:** SpiNNaker2's dedicated **fixed-point `Exp/Log` hardware accelerators** can compute real exponential decay magnitudes $\exp(\operatorname{Re}(\lambda_p)\Delta t_{\text{eff}})$ directly in ARM C kernels, while oscillatory phase $\cos/\sin(\operatorname{Im}(\lambda_p)\Delta t_{\text{eff}})$ uses compact `Q15` trig LUTs or CORDIC/PWL approximations.
  - `GradedSigmaDelta` (`8-bit`) & `SpikingSSMResetNeuron` (`Mode A/B`): Hybrid packetized events carry `8-bit` integer payloads between cores; ARM Cortex-M4F C kernels execute `INT16` membrane decay and subtractive reset cleanly.
  - `LayerNorm` and `GLU`: Unlike Loihi 2 NeuroCores, ARM Cortex-M4F cores **can** execute `LayerNorm` (`mean`, `var`, `rsqrt` via fixed-point Newton-Raphson or LUT) and `GLU` (`sigmoid` via hardware `Exp` accelerator: $\sigma(x) = (1 + \exp(-x))^{-1}$!) locally on-core in C—though at measurable ARM instruction-cycle overhead that Phase 4 must benchmark against folded/spiking alternatives.
- **Unsupported / Constrained Operations Requiring Partitioning or Approximation:**
  1. **Per-Core SRAM Partitioning (`~124 KB/core`):** Although the whole model's analytical weight+state sum (`221.27 KiB`) is only `1.14%` of the chip's `19 MB` SRAM, it **exceeds a single core's `~124 KB` SRAM**. Therefore, `VariableDtSpikingSSM` **cannot run on 1 core**; it must be partitioned across multiple ARM Cortex-M4F cores (e.g., splitting the `700→128` encoder, Layer 0, Layer 1, and head across `4–16` cores) to avoid LPDDR4 DRAM traffic.
  2. **Standard `py-spinnaker2` / `NIR` Graph Coverage:** Stock `py-spinnaker2` built-in populations (`LIF`, `LIF_curr_exp`, `conv2d`, `dense`) do not natively expose `VariableDtSpikingSSM` complex diagonal recurrences or `GLU`. Deployment therefore requires either (a) custom SpiNNaker2 C/C++ application kernels wrapped in `py-spinnaker2` or (b) decomposing the graph into hybrid ANN/SNN cores if supported by the installed `py-spinnaker2` release (`UNVERIFIED` until SDK inspection).
  3. **Event-Driven Timing Overhead:** Synchronizing irregular $\Delta t_k$ across distributed cores requires encoding $\Delta t_k$ in packet payloads or synchronizing timestep tick grids (`step_us = 500 µs` vs. event-arrival timestamps).

---

## 7. Toolchain and Environment Requirements

### 7.1 Local Software Environment Baseline (Verified `2026-12-03`)

Direct inspection of `D:\neuromorphic-representation-learning\.venv\Scripts\python.exe` confirms:
- **Verified Installed:** `Python 3.10.0`, `torch 2.6.0+cu124`, `snntorch 1.0.0`, `tonic 1.7.0`, `nir 1.0.8`, `nirtorch 2.6`, `neurobench 2.4.0`, `mlflow 3.18.0`, `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4.0 GiB` VRAM, Windows 10/11).
- **Verified Absent:** `lava` (`None`), `py_spinnaker2` (`None`), `spinnaker2` (`None`), `brian2` (`None`).

### 7.2 Intel Loihi 2 Environment Specification Table

| Category | Required / Verified Specification |
|---|---|
| **Hardware** | Intel Loihi 2 (`Intel 4`, `128` NeuroCores + `6` Lakemont x86 cores/chip; board/revision e.g. `Oheo Gulch` / `Kapoho Point` / INRC cloud partition: `PENDING HARDWARE ACCESS`) |
| **Runtime** | Loihi 2 runtime, chip firmware, and NxCore/NxSDK runtime versions: `PENDING HARDWARE ACCESS` (requires INRC Linux/cloud node) |
| **SDK** | `lava-nc`, `lava-dl` (open-source, Linux/WSL2): `UNVERIFIED` (not installed locally); `lava-loihi` (INRC proprietary): `PENDING HARDWARE ACCESS` |
| **Compiler** | Lava Loihi 2 graph compiler (`nxcompiler` / `lava-loihi` partitioner) & microcode assembler flags: `PENDING HARDWARE ACCESS` |
| **Model mapping** | `SigmaDelta`/`VariableDtSpikingSSM` (`H=128, P=64, L=2`) NeuroCore partitioning, microcode kernel assignment, Lakemont/host boundary: `PENDING HARDWARE ACCESS` |
| **Precision** | `INT8` weights (`1–8 bit` supported); `up to 24-bit` compartment state/mantissa (`UNVERIFIED` exact microcode register modes); `8-bit` graded spikes (`up to 32-bit` supported) |
| **Memory** | Distributed on-chip NeuroCore SRAM (`~1M` neurons, `~120M` synapses/chip; per-NeuroCore exact KB budget: `UNVERIFIED` pending INRC docs); zero per-core DRAM |
| **Routing** | Asynchronous NoC axon/synapse fan-in & packet-routing allocation: `PENDING HARDWARE ACCESS` |
| **Measurement** | Loihi 2 energy probes (`E_syn`, chip/board active & idle power) and wall-clock execution timers: `PENDING HARDWARE ACCESS` |

### 7.3 SpiNNaker2 Environment Specification Table

| Category | Required / Verified Specification |
|---|---|
| **Hardware** | SpiNNaker2 (`22nm` FDSOI `22FDX`, `153` ARM Cortex-M4F cores/chip, `64×` 8/16-bit MAC + `Exp/Log` per core; exact single-chip vs. 48-chip board / SpiNNcloud partition revision: `PENDING HARDWARE ACCESS`) |
| **Runtime** | SpiNNaker2 chip firmware, SCAMP/S2-runtime, and host Ethernet/UDP config (`spinnaker2_network_config.yml`): `PENDING HARDWARE ACCESS` |
| **SDK** | `py-spinnaker2` (`spinnaker2/py-spinnaker2` Docker image; `Brian2` local sim backend; `nir 1.0.8` / `nirtorch 2.6` installed locally): `UNVERIFIED` locally (Docker `29.9.3` & `wsl.exe` detected; container unpulled) |
| **Compiler** | ARM GCC (`arm-none-eabi-gcc`) cross-compiler version and `-O2`/`-O3` fixed-point flags inside `py-spinnaker2` container: `UNVERIFIED` |
| **Model mapping** | Multi-core `py-spinnaker2` / custom C kernel partitioning across `4–16+` ARM M4F cores (`~124 KB` SRAM/core nominal): `UNVERIFIED` |
| **Precision** | `INT8` weights (`64×` MAC array, `29-bit` accumulator verified analytically); `INT16` / `INT32` (`Q15`/`Q31`) ARM state & decay arithmetic; `8-bit` hybrid event payloads |
| **Memory** | `19 MB` distributed on-chip SRAM (`~124 KB`/core nominal; exact OS-free user SRAM per core: `UNVERIFIED`) + `2 GB` external LPDDR4 DRAM (to be avoided for weights/states) |
| **Routing** | GALS NoC multicast/point-to-point routing keys & packet-buffer quotas: `UNVERIFIED` |
| **Measurement** | Physical board/cluster power rail telemetry (SpiNNcloud / external INA/PMIC probes) + Senk et al. (2026) timers ($q_{\text{RTF}}$, $E_{\text{syn}}$): `PENDING HARDWARE ACCESS` |

---

## 8. Primary Deployment Architecture and Benchmark Matrix

### 8.1 Benchmark Architecture Matrix

Table 8.1 preserves the five Phase 4 benchmark candidates (`HV-01` through `HV-05`) aligned to actual repository configurations and checkpoints (`d_model=128, state_dim=64, num_layers=2` unless noted).

| ID | Architecture | Tokenizer | Payload | Discretization & Precision | Purpose |
|---|---|---|---|---|---|
| **HV-01** | `VariableDtSpikingSSM` | `GradedSigmaDelta K=64` | `graded_8bit` | **Dirac** (target) & **ZOH** (existing ckpt); `INT8` weights / `INT16` states (STE QAT) | **Primary deployment candidate** |
| **HV-02** | `VariableDtSpikingSSM` | `SigmaDelta K=64` | `binary` | **Dirac** (`k64_dirac` ckpt) & **ZOH** (`qat/k64_int8w_int16s` ckpt); hardware-compatible `INT8w/INT16s` | **Binary spike payload & Dirac vs ZOH comparison** |
| **HV-03** | `VariableDtSpikingSSM` | `GradedSigmaDelta K=64` | `graded_8bit` | **ZOH** / **Dirac**; `FP32` and `INT16` uniform (`INT16w/INT16s`) | **Higher-precision numerical fidelity reference** |
| **HV-04** | `TimeConditionedS5` | `SigmaDelta K=64` (`K=100` secondary) | Continuous (`FP32`) | **ZOH**; `FP32` software reference | **Continuous ANN accuracy/reference upper bound** |
| **HV-05** | `TimeConditionedS5` | `SigmaDelta K=64` | Continuous (`INT8` / `INT16` sim) | **ZOH**; `INT8w/INT16s` quantized reference (non-spiking MAC/ANN core path where feasible on SpiNNaker2) | **Quantized non-spiking SSM hardware comparison** |

> [!NOTE]
> **Combined Primary Checkpoint Requirement (`HV-01`):** As verified in `results/phase-3/raw/`, Phase 3 produced separate 3-seed checkpoints for `GradedSigmaDelta K=64 + ZOH + graded_8bit` (`87.66% ± 0.11%`), `SigmaDelta K=64 + Dirac + binary` (`87.59% ± 2.29%`), and `SigmaDelta K=64 + ZOH + binary + STE QAT` (`84.23% ± 0.54%`). Before hardware deployment of `HV-01` (`Dirac + GradedSigmaDelta K=64 + graded_8bit + STE QAT INT8w/INT16s`), Phase 4 Stage A must train and freeze that combined 3-seed (`42, 43, 44`) checkpoint under identical Phase 3 hyperparameters (`epochs=12, AdamW lr=1e-3, wd=1e-4`), while simultaneously deploying the already-frozen `ZOH + graded_8bit` and `Dirac + binary` Phase 3 checkpoints as immediate baselines.

### 8.2 Quantitative Resource, Workload, and Readiness Specification

All parameter counts, analytical workloads, analytical SRAM footprints, and software accuracies below are taken directly from verified Phase 3 artifacts ([wp2_wp3_aggregated.csv](../../results/phase-3/aggregated/wp2_wp3_aggregated.csv), `benchmark_report.json`, and `phase3_sram.json` in `results/phase-3/raw/`):

| Metric / Property | HV-01 (Primary: Target Dirac+QAT / Existing ZOH) | HV-02 (Dirac Binary / ZOH QAT Binary) | HV-03 (High-Precision Reference) | HV-04 (FP32 ANN Reference) | HV-05 (Quantized ANN Reference) |
|---|---|---|---|---|---|
| **Parameter Count** | `225,556` | `225,556` | `225,556` | `225,300` | `225,300` |
| **Model Size (`FP32` / `INT8w`)** | `881.08 KiB` / `220.27 KiB` | `881.08 KiB` / `220.27 KiB` | `881.08 KiB` / `440.54 KiB` (`INT16`) | `880.08 KiB` (`FP32`) | `880.08 KiB` / `220.02 KiB` |
| **State Size / Sample (`INT16` / `Complex64`)** | `1,024 B` (`INT16` est.) / `1,024 B` (`c64`, `Mode A`) | `1,024 B` (`INT16` est.) / `1,024 B` (`c64`, `Mode A`) | `1,024 B` (`INT16`) | `1,024 B` (`c64`) | `1,024 B` (`INT16` est.) |
| **Token Budget ($K$ / Mean $\bar{K}$)** | `K=64` (`67.29` tokens) | `K=64` (`67.29` tokens) | `K=64` (`67.29` tokens) | `K=64` (`67.29` tokens; `K=100`: `104.55`) | `K=64` (`67.29` tokens) |
| **Neuron & State Config** | `H=128, P=64, L=2`; post-SSM `SpikingSSMResetNeuron` (`graded_8bit`) | `H=128, P=64, L=2`; post-SSM `SpikingSSMResetNeuron` (`binary`) | Same as `HV-01` (`INT16` states & `INT16`/`FP32` weights) | `H=128, P=64, L=2`; non-spiking GELU+GLU blocks | Same as `HV-04` (`INT8w/INT16s` PTQ/QAT) |
| **Weight / State Precision** | `INT8` weights / `INT16` (SpiNN2) or `24-bit` (Loihi 2) states | `INT8` weights / `INT16` (SpiNN2) or `24-bit` (Loihi 2) states | `FP32` or `INT16` uniform | `FP32` | `INT8` weights / `INT16` states |
| **LUT / `exp()` Requirements** | `128` cpx `exp()`/tok (`~8,613`/sample); `+256`/tok if Mode B reset | `128` cpx `exp()`/tok (`~8,613`/sample); `+256`/tok if Mode B reset | Same (`128`/tok) | `128` cpx `exp()`/tok (`ZOH` also needs `(exp-1)/λ`) | Same (`128`/tok + `ZOH` div) |
| **Est. Workload / Sample (AC / MAC)** | ZOH ckpt: `12.9k` AC + `6.80M` MAC (`31.30 µJ` est.) | Dirac ckpt: `2.60M` AC + `4.48M` MAC (`22.96 µJ` est.) | Same as `HV-01` (`~6.81M` total ops) | `12.9k` AC + `10.44M` MAC + `~6.9M` supp. (`48.05 µJ` est.) | Same op counts as `HV-04` |
| **Expected SRAM (Analytical Est.)** | `221.27 KiB` (params+states; excludes code/LUT/buffers) | `221.27 KiB` (params+states; excludes code/LUT/buffers) | `441.54 KiB` (`INT16`) / `882.08 KiB` (`FP32`) | `881.08 KiB` (`FP32`) | `221.02 KiB` (`INT8w/INT16s`) |
| **Trained Checkpoint Availability** | **ZOH+Graded8b:** Available (`wp2_shd/graded_sd_8b_k64/...`, seeds `42–44`). **Dirac+Graded8b+QAT:** **Must train in Stage A** | **Dirac+Binary:** Available (`wp3_ablations/discretization/k64_dirac`, seeds `42–44`). **ZOH+QAT+Binary:** Available (`wp3_ablations/qat/k64_int8w_int16s`, seeds `42–44`) | **Available** (`graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit`, seeds `42–44`) | **Available** (`wp2_shd/sigma_delta_k64/time_conditioned_s5`, seeds `42–44`) | **PTQ from HV-04 available** (no separate S5 QAT ckpt; `99.75%–100.18%` PTQ retention) |
| **Software Ref. Accuracy (SHD)** | ZOH+Graded8b: **`87.66% ± 0.11%`** (PTQ `INT8w/INT16s` probe: `99.58%` ret.) | Dirac: **`87.59% ± 2.29%`**; ZOH QAT: **`84.23% ± 0.54%`** | `87.66% ± 0.11%` (`FP32`); `99.88%` `INT16` ret. | `86.84% ± 0.61%` (`K=64`); `87.82% ± 0.85%` (`K=100`) | `85.26%` probe (`100.18%` `INT8w/INT16s` ret.) |
| **Deployment Readiness** | **Code Ready / Combined QAT+Dirac Build Needed + HW Access Pending** | **Checkpoints Ready / Compilation & HW Access Pending** | **Checkpoints Ready / Reference Baseline** | **Software CPU/GPU Ready** (not primary neuromorphic target) | **Feasible on SpiNNaker2 hybrid MACs; low priority on Loihi 2** |

---

## 9. Model Mapping Protocol (Stages A–D)

Every hardware deployment candidate must progress sequentially through Stages A–D with signed verification artifacts at each boundary.

### Stage A — Software Model Preparation

1. **Select and Lock Checkpoint:** Record exact checkpoint path (e.g., `results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit/seed_42/checkpoints/best_model.pt`) and compute its SHA-256 digest. If running the combined `HV-01` target (`Dirac + GradedSigmaDelta K=64 + graded_8bit + STE QAT`), first train and archive the 3-seed checkpoints under a dedicated Phase 4 pre-deployment directory without mutating `results/phase-3/`.
2. **Verify Checkpoint Integrity:** Load `best_model.pt` in `torch 2.6.0+cu124` (`map_location="cpu"`), assert zero `NaN`/`Inf` tensors, and verify exact key parity against `VariableDtSpikingSSM.state_dict()`.
3. **Load Exact Model Configuration:** Parse `config.resolved.yaml` (`d_model=128, state_dim=64, num_layers=2, pooling="mean", initial_dt_mode="onset", delta_t_mode="true_delta_t", reference_dt_sec=0.01`) and cross-check `discretization`, `spiking_mode`, `output_mode`, and `qat_enabled`.
4. **Freeze Trained Parameters:** Set `model.eval()` and `requires_grad_(False)` across all parameters and tokenizer buffers.
5. **Record Exact Tokenizer Settings (Critical Config Verification):** Load calibrated `SigmaDeltaTokenizer` thresholds directly from [sigma_delta_calibrated.json](../../configs/phase-2/tokenizer/sigma_delta_calibrated.json) keyed by `target_tokens` (e.g., `K=64` → `114.1015625`), rather than blindly trusting the static `tokenizer.threshold` field in `config.resolved.yaml` (which Phase 3's `deep_merge` kept at the `sigma_delta.yaml` `71.240234375` default while `_load_frozen_tokenizer()` loaded the calibrated threshold). Verify reproduced token lengths match `mean_tokens = 67.2924` on SHD test.
6. **Record `token_timestamps_us` and Variable-$\Delta t_k$ Handling:** Enforce `extract_inter_token_intervals()` contract ([variable_dt_dynamics.py](../../src/neuromorphic_learning/models/spiking_ssm/variable_dt_dynamics.py)):
   - $\Delta t_{b,0} = \max(t_{b,0}, 1.0\,\mu\text{s})$ (`initial_dt_mode="onset"`)
   - $\Delta t_{b,k} = \operatorname{clip}(t_{b,k} - t_{b,k-1},\ 1.0\,\mu\text{s},\ 2{,}000{,}000.0\,\mu\text{s})$ for $1 \le k < K_b$
   - $\Delta t_{b,k}^{(s)} = 10^{-6}\Delta t_{b,k}$ and $\widetilde{\Delta t}_{b,k} = \Delta t_{b,k}^{(s)} / 0.01$
   - Identity-freeze padding rule ($m_{b,k} = 0 \implies \bar{A}_{b,k}=1+0j, (\bar{B}u)_{b,k}=0$).
7. **Verify Dirac Impulse Discretization:** Confirm $\bar{A}_{k,p} = \exp(\lambda_p \widetilde{\Delta t}_k s_p)$ and $\bar{B}_{k,p} = B_p$ (`b_scale = 1 + 0j`) for Dirac variants (or ZOH $(\bar{A}-1)/\lambda$ with Taylor threshold `1e-5` for ZOH baselines).
8. **Record Graded Payload Representation:** Verify `GradedSpikeTokenizer` (`8-bit`, `symmetric=True`) and `SpikingSSMResetNeuron` `GradedQuantizer` preserve exact zero sparsity (`0.0 → 0.0`) and record exact dynamic scale factors `max_abs / 127` (or calibrate static hardware fixed-point scale factors on the training/validation split—never on the test split).
9. **Generate Reproducible Software Inference Reference:** Run deterministic FP32 inference over all `2,264` SHD test samples, saving `logits`, `argmax` predictions, `spike_records`, `delta_t_us`, and intermediate layer tensors on a canonical `32`-sample diagnostic probe batch.

### Stage B — Numerical Conversion

1. **Preserve Continuous-Time Variable-$\Delta t$ Dynamics:** Hardware conversion must preserve:
   $$\bar{A}_{k,p}(\Delta t_k) = \exp\!\left(\lambda_p \widetilde{\Delta t}_k s_p\right), \qquad h_{k,p} = \bar{A}_{k,p}(\Delta t_k) h_{k-1,p} + B_p u_k$$
   Fixed-step substitution (setting $\Delta t_k \equiv \Delta t_{\text{ref}}$) is **strictly prohibited** outside explicit `HV-07` negative control ablations, because Phase 3 proved uniform replacement collapses `VariableDtSpikingSSM` (`Dirac`) accuracy from `87.19%` to `25.94%` (`-61.25 pp`).
2. **Conversion Specifications by Tensor Class:**
   - **Synaptic Weights (`encoder`, `B_re/im`, `C_re/im`, `D`, `Conv1d`, `classifier`):** Symmetric per-tensor (or per-channel where supported) `INT8` (`[-127, 127]` or `[-128, 127]`) quantization with power-of-two or fixed-point Q-format scale multipliers ($S_W = 2^{-q_w}$ or explicit `INT16` rescaling factor).
   - **Complex Recurrent States ($h_{\text{re}}, h_{\text{im}}$) & Membrane States ($V_m$):**
     - *SpiNNaker2:* `INT16` (`Q1.14` / `Q3.12`, calibrated on train/val state maxima) or `INT32` accumulator intermediate before `INT16` writeback; saturating arithmetic mandatory.
     - *Loihi 2:* `24-bit` fixed-point compartment state/mantissa (`UNVERIFIED` exact bit-shift alignment pending `lava-loihi`); scale calibrated to prevent overflow under worst-case `K=128/512` sequences.
   - **Decay Coefficients ($\bar{A}_{k,p} = \exp(\lambda_p \Delta t_{\text{eff}})$) & LUTs:** Represent real/imaginary decay factors in `INT16` (`Q1.14` / `Q0.15`, since contractive $|\bar{A}_{k,p}| < 1.0 \implies \operatorname{Re}(\bar{A}), \operatorname{Im}(\bar{A}) \in (-1, 1)$!) or platform-native fixed-point mantissa. Evaluate:
     - *SpiNNaker2:* Hardware `Exp` unit for $|\bar{A}| = \exp(\operatorname{Re}(\lambda)\Delta t_{\text{eff}})$ + `Q15` LUT for $\cos/\sin(\theta)$ vs. unified $\log(1+\Delta t_k)$-indexed `INT16` LUT vs. PWL/radix-2.
     - *Loihi 2:* Quantized LUT indexed by $\log(1+\Delta t_k)$ or $\log_2(\Delta t_k)$ vs. piecewise-linear / radix-2 shift-add decay in microcode vs. Lakemont pre-computed $\bar{A}_k$.
   - **Input Event Representations:** Convert `SigmaDelta` binary events to address-event spike packets; convert `GradedSigmaDelta 8-bit` active residuals to `INT8` (`[-127, 127]`) graded event payloads using static `train/val`-calibrated scale (replacing per-batch dynamic `amax` in software `GradedQuantizer` to avoid test-batch leakage and runtime `amax` scans).
   - **Intermediate Activations (`LayerNorm`, `GLU`, `SpikingSSMResetNeuron`):**
     - `SpikingSSMResetNeuron`: Convert $y_k / \theta$ division into pre-multiplied reciprocal weight/bias scaling ($C / \theta, D / \theta$) so threshold comparison becomes integer $y'_k \ge \text{TH}_{\text{int}}$.
     - `LayerNorm` & `GLU`: Evaluate (i) integer/fixed-point `LayerNorm` + LUT `sigmoid` (`ARM M4F` or `Lakemont`), vs. (ii) static variance/affine folding or hardware-friendly replacement in a controlled co-design ablation (clearly tagged as an architectural modification if weights are re-tuned).
   - **Output Decoding:** Accumulate post-residual activations across valid steps $k < K_b$; replace `mean` division by $K_b$ with sum-pooling + scaled readout threshold or integer multiply by precomputed $1/K_b$ in `Q15`.
3. **Four-Tier Conversion Verification Chain:** Evaluate identically on `(1) FP32 reference` → `(2) Quantized software (fixed-point bit-accurate Python/NumPy/PyTorch)` → `(3) Hardware-compatible simulator (Lava CPU / Brian2 py-spinnaker2)` → `(4) Physical hardware (Loihi 2 / SpiNNaker2)`.
4. **Required Numerical Error Measures:**
   - Weight quantization SQNR (dB) and max absolute error.
   - Decay approximation error: $\max |\bar{A}_{\text{approx}} - \bar{A}_{\text{FP32}}|$ and spectral radius violation check ($\max |\bar{A}_{\text{approx}}| \le 1.0$, mandatory for stability!).
   - Per-layer state trajectory relative L2 error: $\frac{\|h^{\text{HW}}_{:,:,:} - h^{\text{FP32}}_{:,:,:}\|_2}{\|h^{\text{FP32}}_{:,:,:}\|_2}$.
   - Logit cosine similarity, MAE, and $L_\infty$ norm on the `32`-sample probe batch.

### Stage C — Hardware Partitioning and Mapping

1. **Map Input Front-End / Event Injector:** Configure host-to-chip or on-chip `SigmaDelta`/`GradedSigmaDelta` event injection preserving microsecond `token_timestamps_us` and channel indices (`0..699`).
2. **Allocate Recurrent SSM States:** Reserve `2 × P = 128` real state variables per layer (`256` total across `L=2`) plus `128` membrane states per layer if `Mode B` sequential reset is active.
3. **Map Synaptic Operations:** Split `encoder (700→128)`, complex `B (128→128)` / `C (128→128)`, `Conv1d (128→256)`, and `classifier (128→20)` weight matrices into core-sized tiles obeying per-core fan-in and SRAM limits.
4. **Allocate Decay Lookup Tables:** Place quantized $\exp(A\Delta t_k)$ / $\cos\sin$ LUTs in local core SRAM (or shared chip SRAM on SpiNNaker2); record exact LUT byte footprint (e.g., `256`-entry × `64` states × `2` complex components × `2 B` = `64 KiB`/layer).
5. **Configure Inter-Neuron & Inter-Core Communication:** Assign multicast routing keys (SpiNNaker2) or NoC axon tables (Loihi 2) and configure `8-bit` graded payload packet formats.
6. **Multi-Core Partitioning Analysis:** Explicitly determine whether the network fits on 1 core, 1 cluster, or multi-core partition:
   - *Critical Boundary Caveat:* The Phase 3 estimate of **`221.27 KiB`** covers **only** `225,556` quantized `INT8` weights (`220.27 KiB`) + `1,024 B` state vector. It **excludes** compiled C/microcode instructions, RTOS/Lava runtime buffers, decay LUTs, `LayerNorm`/`GLU` intermediate buffers, input token buffers, and NoC routing tables.
   - On **SpiNNaker2**, `~124 KB` nominal SRAM per ARM core guarantees that a `221+ KiB` model **cannot fit on a single core** and requires multi-core partitioning across `4–16+` cores (still easily fitting within the `19 MB` chip SRAM budget if LUTs and buffers stay bounded).
   - On **Loihi 2**, synapse fan-in (`700→128`), complex `B/C` projections, and microcode instruction slots must be explicitly mapped across multiple NeuroCores within the `128`-NeuroCore chip budget (`UNVERIFIED` exact core count until `lava-loihi` compilation).
7. **Compile Model:** Run platform compiler with `-O` / mapping logs archived verbatim.
8. **Verify Routing:** Confirm zero unrouted axons/keys, zero multicast table overflows, and bounded packet-queue depth under peak SHD burst rate.
9. **Functional Smoke Execution:** Execute `HV-02` probe and `32`-sample `HV-04` batch and verify non-trivial, deterministic outputs.
10. **Preserve All Mapping Diagnostics:** Archive compiler warnings, failed partitioning attempts, DRAM spill counts (SpiNNaker2), and exact per-core resource tables.

### Stage D — Inference Validation

1. **Identical Input Replay:** Feed the exact same pre-tokenized `TokenizationOutput` (or raw CSR events processed through the exact verified tokenizer) for all `2,264` SHD test samples to both software reference and hardware runtime.
2. **Recorded Outputs per Sample:** Predicted class ID, raw integer/rescaled logit vector (where readout exposes scores), emitted layer spike counts, and per-sample execution status.
3. **Diagnostic State Evolution Check:** On the canonical `32`-sample SHD test subset, dump step-by-step intermediate SSM states $h_k$ and membrane potentials $V_m[k]$ from simulator and hardware (via probes/memory readback) to detect numerical drift or silent saturation.
4. **Error & Anomaly Logging:** Log output mismatch rate (`1 - agreement`), $\Delta \text{Acc}$, dropped or late NoC event packets, timeout/overflow flags, and hardware runtime exceptions.
5. **Deterministic Repeatability:** Repeat inference `3` times on the identical `32`-sample diagnostic batch and full test set (`1` determinism check + `N_rep` latency/energy runs), verifying `0` prediction variance for deterministic integer hardware execution (or documenting any asynchronous race variance if non-deterministic NoC arrival occurs).

---

## 10. Dataset and Workload Definitions

### 10.1 Primary Dataset: Spiking Heidelberg Digits (SHD)

- **Version & Source:** Zenke Lab / `tonic-1.7.0` (`Tonic.datasets.SHD`, Cramer et al., 2020, CC BY 4.0), stored in `data/raw/SHD/` and cached losslessly in CSR format in `data/processed/shd_raw_events_csr/`.
- **Splits (Leakage-Quarantined):** `7,340` train / `816` validation (stratified `val_fraction=0.1, split_seed=42`) / `2,264` official speaker-held-out test (`20` classes, `700` cochlear channels). Test set is strictly quarantined from weight quantization scale calibration and LUT breakpoint tuning.
- **Verified File Hashes ([shd_raw_manifest.json](../../data/manifests/shd_raw_manifest.json)):**
  - `shd_train.h5`: SHA-256 `2bddb4bd46732f09982b7d1631b7c29c19853c73d3d240e3eb32bba909bdd6c1` | MD5 `8e9877c85f29a28dd353ea6a54402667`
  - `shd_test.h5`: SHA-256 `47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3` | MD5 `207ad1295a0ab611e22d1734989c254e`
  - `shd_train_raw.pt` (`704,127,620 B`): SHA-256 `837ba74bc65f7d05deed3e55c3730def5ca9b8ff94440a6d5c0b80b47626e688`
  - `shd_test_raw.pt` (`205,002,938 B`): SHA-256 `af912d1917675ae10111508f1e337316d2dd30989e98eecdb6c11f693529a42e`
- **Event Preprocessing & Tokenizer Configuration:**
  - Raw microsecond events `(t_us, x, p=1)` with `duration_us` in `[315,917 µs, 1,169,921 µs]` on test split (`18,631,462` total test events).
  - `SigmaDeltaTokenizer`: `input_channels=700, token_dim=700, norm_type="l1", reset_mode="soft_reset", step_us=500.0, max_tokens=256`.
  - Calibrated thresholds (`sigma_delta_calibrated.json`): `K=16: 472.578125`, `K=32: 238.7890625`, **`K=64: 114.1015625`**, `K=100: 71.240234375`, `K=128: 51.7578125`.
  - `GradedSigmaDelta`: Wraps `SigmaDeltaTokenizer(binary_output=False)` with `GradedSpikeTokenizer(payload_bits=8, symmetric=True, qat_enabled=True)`.
- **Timestamp & Variable-$\Delta t$ Handling:** `token_timestamps_us` (`int64/float64 µs`), `initial_dt_mode="onset"`, `dt_min_us=1.0`, `dt_max_us=2_000_000.0`, `reference_dt_sec=0.01`, `delta_t_mode="true_delta_t"`.
- **Evaluation Procedure:** Evaluate all `2,264` official test samples using identical pre-extracted tokens (`TokenizationOutput`) when isolating backbone deployment, plus end-to-end raw-event → tokenizer → backbone evaluation when benchmarking the full pipeline.

### 10.2 Conditional Secondary Datasets: SSC and DVS128 Gesture

- **Status (`2026-12-03`):** Raw archives for **SSC** (`ssc_train.h5`, `ssc_valid.h5`, `ssc_test.h5`) and **DVS128 Gesture** (`data/raw/dvs_gesture`) are **absent** from `data/` ([execution_queue.json](../../results/phase-3/manifests/execution_queue.json)).
- **Mandatory Prerequisites Before Phase 4 Hardware Benchmarking (`HV-12`):**
  1. Stage verified raw archives and generate SHA-256/MD5 CSR manifests (`ssc_raw_events.py`, `dvs_gesture_raw_events.py`).
  2. Train full-dataset 3-seed Phase 3 checkpoints (`VariableDtSpikingSSM` + `SigmaDelta` / `SpatialPatchEventTokenizer` for DVS128 `32×32×2` `4×4×2` patches) on an institutional GPU (`≥ 16 GiB` VRAM recommended for `~104k` SSC sequences).
  3. Record full FP32 and `INT8w/INT16s` software reference baselines.
- **Strict Epistemic Rule:** Synthetic tests in `test_wp5_datasets.py` validate code contracts only and must **never** be presented as cross-modal hardware validation results.

### 10.3 Workload Matrix

| Budget $K$ | Mean SHD Tokens (Verified Phase 3) | Mean $\Delta t$ ($\mu\text{s}$) | Phase 3 Checkpoints Available? | Phase 4 Hardware Role |
|---|---:|---:|---|---|
| **`K=16`** | `16.67` | `25,621` | **Yes** (`SigmaDelta`, `VariableDtSpikingSSM` Mode A/B, `TimeConditionedS5`) | Ultra-low-token / ultra-low-energy edge regime (`HV-08`, `HV-09`) |
| **`K=64`** | `67.29` | `7,996` | **Yes** (`GradedSD 8b`, `Dirac`, `ZOH`, `QAT`, `ALIF`, `TimeConditionedS5`) | **Primary full-deployment operating point (`HV-04`..`HV-09`)** |
| **`K=100`** | `104.55` | `5,569` | **Yes** (`SigmaDelta`, `QAT`, `TimeConditionedS5`) | High-budget reference operating point matching Phase 1/2 `100`-bin anchor |
| **`K=128`** | `140.75` | `4,352` | **Yes** (`SigmaDelta`, `VariableDtSpikingSSM`, `TimeConditionedS5`) | Token-rate scaling & NoC congestion stress test (`HV-10`) |
| **`K=512`** | Synthetic / `SSC`-scale (`L ≥ 512`) | — | **Memory profile only** (`wp4_memory_scaling.json`, no SHD `K=512` ckpt) | **Long-sequence stability & memory/drift stress test (`HV-10`)** using synthetic variable-$\Delta t$ streams or `SSC` (if staged) |

### 10.4 Batch Sizes and Inference Regimes

- **Primary Edge Inference (`B = 1`):** Prioritized across all platforms to measure true single-stream real-time latency, per-sample energy, and streaming responsiveness.
- **Batched / Pipelined Throughput (`B ∈ {16, 32, 64}`):** Evaluated on CPU, GPU, and neuromorphic platforms *only where supported* (e.g., multi-instance chip replicas or time-multiplexed batching on SpiNNaker2/Loihi 2).
- **Mandatory Separation:** Single-sample (`B=1`) latency, batched (`B=32/64`) throughput, and sustained continuous-stream throughput must be reported in separate table columns and **never** compared directly as equivalent measurements.

---

## 11. Benchmark Baseline Definitions

All platforms execute identical model definitions, frozen checkpoints, and SHD `2,264`-sample test inputs (`token_timestamps_us` and `TokenizationOutput` preserved identically):

| Baseline ID | Platform & Execution Mode | Software / Hardware Stack | Precision | Role |
|---|---|---|---|---|
| **Baseline A** | **CPU Software Inference** (`x86_64` host) | Python `3.10.0`, `PyTorch 2.6.0` (single-thread `torch.set_num_threads(1)` for edge parity AND multi-thread full-CPU reported separately) | `FP32` | Conventional edge-CPU reference |
| **Baseline B** | **GPU Software Inference** | `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4 GiB` VRAM, CUDA `12.4`, `PyTorch 2.6.0+cu124`) + institutional GPU if available | `FP32` & `AMP FP16` (with FP32 `exp` enforced) | Accelerator throughput/latency/host-power reference |
| **Baseline C** | **Quantised Software Inference** | CPU/GPU `PyTorch` fake-quant & bit-accurate fixed-point Python/NumPy (`INT8w/INT16s`, quantized $\exp$ LUT) | `INT8` weights / `INT16` states & decays | **Isolates quantization/LUT error from hardware-mapping effects** |
| **Baseline D1** | **Intel Loihi 2** (`Sim` → `Physical`) | `lava-nc` / `lava-dl` fixed-point sim (`Tier 2–3`) → `lava-loihi` physical silicon (`Tier 4–5`, pending INRC) | `INT8` weights / `24-bit` compartments / `8-bit` graded spikes | Primary asynchronous neuromorphic hardware target |
| **Baseline D2** | **SpiNNaker2** (`Sim` → `Physical`) | `py-spinnaker2` (`Brian2` sim, `Tier 2–3`) → physical SpiNNaker2 board (`Tier 4–5`, pending access) | `INT8` weights / `INT16` states / `Exp/Log` + `Q15` LUT / `8-bit` packets | Primary hybrid MAC+Exp/Log neuromorphic target |

> [!WARNING]
> **Cross-Architecture Comparison Rule:** Comparisons between `VariableDtSpikingSSM` (`HV-01`/`HV-02`) and `TimeConditionedS5` (`HV-04`/`HV-05`) or Phase 1/2 `Transformer`/`GRU` references must explicitly state parameter differences, spiking vs. non-spiking activation differences, and whether `LayerNorm`/`GLU` ran on-chip or host-offloaded. Never present cross-architecture results as pure hardware efficiency differences.

---

## 12. Measurement Methodology

Every metric requires an explicit mathematical definition, physical unit, measurement boundary, and collection procedure.

### 12.1 Task Performance

- **Metrics:** Top-1 classification accuracy (%), Macro-F1, per-class accuracy (`20` SHD digits), `20×20` confusion matrix, prediction agreement (%) vs. FP32 software, and output logit MAE / cosine similarity.
- **Degradation Formula:**
  $$\Delta\text{Accuracy} = \text{Accuracy}_{\text{hardware}} - \text{Accuracy}_{\text{software}} \quad (\text{percentage points, pp})$$
  $$\text{Retention Ratio} = 100\% \times \frac{\text{Accuracy}_{\text{hardware}}}{\text{Accuracy}_{\text{software}}}$$

### 12.2 Latency

- **Required Decomposition (in `ms`, per sample):**
  1. $T_{\text{prep}}$: Raw CSR/HDF5 loading and formatting latency.
  2. $T_{\text{tok}}$: Front-end `SigmaDelta`/`GradedSigmaDelta` tokenization latency (on host vs. on-chip if mapped).
  3. $T_{\text{io}}$: Host-to-chip spike injection and chip-to-host readout transfer latency (neuromorphic platforms).
  4. $T_{\text{model}}$: Pure model execution latency on target compute substrate (excluding $T_{\text{io}}$ and $T_{\text{prep}}$).
  5. $T_{\text{decode}}$: Output pooling and classification argmax latency.
  6. $T_{\text{e2e}} = T_{\text{prep}} + T_{\text{tok}} + T_{\text{io}} + T_{\text{model}} + T_{\text{decode}}$: Total end-to-end application latency.
- **Distribution Statistics:** Report **median**, **P95**, **P99**, mean, and std across sufficient timed runs (`≥ 100` single-sample inferences for `B=1` P95/P99 stability, after `≥ 10` warm-up inferences; `torch.cuda.synchronize()` mandatory on GPU).
- **Real-Time Factor (Senk et al., 2026):**
  $$q_{\text{RTF}} = \frac{T_{\text{model}}}{T_{\text{bio}}}$$
  where $T_{\text{bio}}$ is the SHD utterance duration (`sample_durations_us` $\times 10^{-6}$, mean `~0.7 s`). Report both $q_{\text{RTF}}^{\text{model}}$ and $q_{\text{RTF}}^{\text{e2e}}$.

### 12.3 Throughput

- **Metrics:** Samples/s ($\text{N}_{\text{samples}} / T_{\text{wall}}$), Tokens/s ($\sum K_b / T_{\text{wall}}$), and Raw Events/s ($\sum N_{\text{events},b} / T_{\text{wall}}$).
- **Regimes:** Report sustained throughput (continuous stream over full `2,264`-sample test pass), `B=1` sequential throughput, and `B ∈ {16, 32, 64}` batched throughput separately.

### 12.4 Energy and Power

- **Core Formula:**
  $$E_{\text{inference}} = \frac{E_{\text{measured workload}}}{N_{\text{completed inferences}}} = \frac{\int_{t_0}^{t_1} P_{\text{active}}(t)\,dt}{N_{\text{completed inferences}}}$$
  $$E_{\text{dynamic}} = \frac{\int_{t_0}^{t_1} \left(P_{\text{active}}(t) - P_{\text{idle}}\right) dt}{N_{\text{completed inferences}}}$$
  Also report **Energy per Correctly Classified Sample** ($E_{\text{inference}} / \text{Accuracy}_{\text{hardware}}$) and **Energy per Synaptic Event** ($E_{\text{syn}} = E_{\text{dynamic}} / \text{SOP}_{\text{measured}}$ in `pJ`).
- **Two Mandatory Measurement Boundaries:**
  1. **Model-Only Hardware Energy:** Neuromorphic chip/die or target core-cluster power rails only (excluding host workstation and Ethernet/USB bridge).
  2. **End-to-End System Energy:** Includes board peripherals, host data transfer, input encoding, output decoding, and inter-board communication (where applicable).
- **Instrumentation & Procedure (Protocol Specification):**
  - Record exact instrumentation (e.g., Loihi 2 integrated energy probes, SpiNNaker2 board PMIC/INA power monitors, or external calibrated power analyzer; `nvidia-smi` / NVML `pynvml` for GPU host telemetry; Intel RAPL / wall meter for CPU—never equating GPU/CPU host power with neuromorphic silicon).
  - Specify warm-up duration (`≥ 5 s` thermal/clock stabilization), measurement window (`≥ 10 s` or looped `2,264`-sample passes to span multiple telemetry samples), sampling frequency (Hz), and idle-baseline capture (`≥ 10 s` idle board with model loaded vs. unloaded).
  - **Prohibition:** Never derive "measured" hardware energy from Horowitz 45 nm proxies, SOP counts, model size, or theoretical datasheet TDP.

### 12.5 Spike, Operation, and Communication Metrics

- **Metrics:** Input raw events/sample, emitted token count $K_b$, emitted backbone spikes/layer, spike sparsity ($1 - \text{nnz} / \text{total}$), neuron firing rate (Hz), Synaptic Operations (`SOPs` / `ACs`), dense/sparse `MACs`, $\exp(\cdot)$ evaluations/sample, NoC packet count & bytes/sample, and dropped/overflowed event count.
- **Distinction Rule:** Label hardware performance-counter values (`counter_source="hardware_telemetry"`) separately from analytical software counts (`counter_source="analytical_synops"`).

### 12.6 Memory and Resource Utilisation

- **Metrics:** Weight memory (B), recurrent-state memory (B), decay LUT memory (B), activation/norm/FIFO buffer memory (B), peak memory per core/NeuroCore (KiB), total allocated chip SRAM (KiB and % of chip SRAM), external LPDDR4 DRAM allocation & traffic bytes (SpiNNaker2), number of active cores / NeuroCores, compartment utilization (%), and routing-key / axon utilization (%).

### 12.7 Numerical Precision and Robustness

- **Metrics:** FP32 vs. quantized vs. hardware logit MAE / $L_\infty$ / cosine similarity, fixed-point overflow & saturation event counts, $\exp(A\Delta t_k)$ LUT/PWL max error, long-sequence numerical drift across $K \in \{64, 128, 512\}$, and `2 ms` / `10 ms` input timestamp jitter sensitivity on hardware.
- **Integrity Rule:** Successful compilation or zero runtime crashes never implies numerical correctness; Stage D state/logit checks are mandatory.

---

## 13. Experimental Matrix

### 13.1 Master Experiment Table (`HV-01` through `HV-12`)

| Exp ID | Objective | Platform | Primary Output |
|---|---|---|---|
| **HV-01** | Hardware environment & SDK readiness | Loihi 2, SpiNNaker2 | Verified access, SDK/firmware versions, instrumentation check |
| **HV-02** | Early tiny embedding & recurrent-layer probe | Loihi 2, SpiNNaker2 (Sim + HW) | Initial mapping feasibility & failure taxonomy |
| **HV-03** | Numerical conversion & LUT validation | Software Fixed-Point, Sim, Both HW | FP32 → INT8w/INT16s → HW numerical error curves |
| **HV-04** | Primary `K=64` full-model deployment | Loihi 2, SpiNNaker2 (Sim + HW) | Full-model compilation, mapping, & SHD test accuracy |
| **HV-05** | Binary vs. graded (`8-bit`) payload comparison | Loihi 2, SpiNNaker2 | Accuracy, NoC packet traffic, SRAM, energy/latency trade-off |
| **HV-06** | `INT8` weights / `INT16` (and `24-bit`) state precision validation | Software, Loihi 2, SpiNNaker2 | Precision floor verification & saturation audit |
| **HV-07** | Variable-$\Delta t$ & $\exp(A\Delta t_k)$ implementation validation | Software, Loihi 2, SpiNNaker2 | LUT vs PWL vs radix-2 vs `Exp` accelerator accuracy & cycle cost |
| **HV-08** | Latency & throughput benchmarking | CPU, GPU, Loihi 2, SpiNNaker2 | Model-only & end-to-end latency (med/P95/P99), throughput, $q_{\text{RTF}}$ |
| **HV-09** | Energy & power benchmarking | CPU, GPU, Loihi 2, SpiNNaker2 | Calibrated $E_{\text{inference}}$, active/idle/dynamic power, $E_{\text{syn}}$ |
| **HV-10** | Long-sequence & resource stress test (`K=128 / K=512`) | CPU, GPU, Loihi 2, SpiNNaker2 | Stability, drift, NoC drops, & SRAM/DRAM scaling |
| **HV-11** | Controlled CPU/GPU reference benchmarking | CPU (`x86_64`), GPU (`RTX 3050 Ti`+) | Standardized software reference across `B=1` and `B=32/64` |
| **HV-12** | Conditional cross-modal validation (`SSC` / `DVS128`) | CPU, GPU, Loihi 2, SpiNNaker2 | Conditional multi-modal HW validation *only if archives & ckpts exist* |

### 13.2 Detailed Experiment Specifications

#### Experiment HV-01 — Hardware Environment Readiness
- **RQ:** Prerequisite for `RQ-HV1`–`RQ-HV6` | **Hypothesis:** Isolated Linux/Docker toolchains (`lava-nc`, `py-spinnaker2`) can be verified locally via simulation (`Tier 2–3`) prior to physical board provisioning (`Tier 4–5`).
- **Dataset / Checkpoint:** Synthetic test tensors + `SHD` `32`-sample probe | **Platform:** Host Linux/WSL2, Loihi 2, SpiNNaker2.
- **Independent / Controlled Vars:** Toolchain versions, container images, board configs (`Loihi2HwCfg`, `spinnaker2_network_config.yml`).
- **Procedure:** Execute environment diagnostics (`python -c` imports, `Brian2`/`Lava` hello-world SNN, board ping/telemetry query once access granted), populate Section 7 environment tables.
- **Output Metrics:** Version inventory, board health status, power-probe sampling rate & resolution.
- **Required Artifacts:** Locked `requirements-hw.txt`, `env_audit.json`, board capability log.
- **Pass / Failure:** *Pass:* All fields in Section 7 verified or explicitly logged. *Fail / Blocked:* Missing INRC/SpiNNcloud credentials (`BLOCKED` at Gate `P4-HV0`). **Dependencies:** PI approval for hardware access.

#### Experiment HV-02 — Early Tiny Embedding & Recurrent-Layer Probe
- **RQ:** `RQ-HV1`, `RQ-HV2` | **Hypothesis:** A compact `1`-layer probe exposes operator/precision/routing incompatibilities (`exp`, graded spikes, recurrent states) without waiting for full-model compilation.
- **Dataset / Checkpoint:** `SHD` `256`-sample subset (`K=64`); freshly trained compact probe checkpoint (`d=32, P=16, L=1`) | **Platform:** Both (Sim + HW).
- **Independent / Controlled Vars:** Payload (`binary`, `graded_8bit`), $\exp(\Delta t)$ method, `1-core` vs `multi-core` mapping.
- **Procedure:** Execute Section 14 Early Hardware Probe end-to-end.
- **Output Metrics:** Compilation status, spike correlation, logit error, SRAM bytes, cycle/step latency.
- **Required Artifacts:** Probe checkpoint, compiler logs, failure taxonomy report.
- **Pass / Failure:** *Pass:* Compiles, executes deterministically, numerical error within Gate `P4-HV1`. *Fail:* Unhandled overflow, dropped packets, or compiler rejection triggers Stage B/C redesign. **Dependencies:** `HV-01`.

#### Experiment HV-03 — Numerical Conversion & LUT Validation
- **RQ:** `RQ-HV2` | **Hypothesis:** Fixed-point `INT8w/INT16s` conversion with calibrated static graded scales and $\log(1+\Delta t_k)$ decay LUTs matches FP32 outputs within `≤ 1.0 pp` on SHD.
- **Dataset / Checkpoint:** `SHD` (`2,264` test; `32`-sample trace probe) | Frozen `HV-01`–`HV-05` checkpoints | **Platform:** Software Fixed-Point (`Baseline C`), Loihi 2 Sim/HW, SpiNNaker2 Sim/HW.
- **Independent / Controlled Vars:** Quantization scheme, scaling calibration (`train/val`), `LayerNorm`/`GLU` integerization.
- **Procedure:** Run Stage B conversion across all tensor classes; compare FP32 vs. Fixed-Point SW vs. Hardware Simulator vs. Silicon on identical inputs.
- **Output Metrics:** Per-layer state L2 error, logit MAE/$L_\infty$, $\Delta \text{Acc}$, overflow counts.
- **Required Artifacts:** Conversion calibration JSON, `stage_b_fidelity_report.json`, trace diffs.
- **Pass / Failure:** *Pass:* Zero unexplained divergence or overflow; Gate `P4-HV2` satisfied. *Fail:* Accuracy collapse or saturation triggers bit-width/scale adjustment. **Dependencies:** `HV-01`, `HV-02`.

#### Experiment HV-04 — Primary `K=64` Model Deployment
- **RQ:** `RQ-HV1`, `RQ-HV2` | **Hypothesis:** `HV-01` (`VariableDtSpikingSSM`, `GradedSigmaDelta K=64`, `Dirac`, `graded_8bit`, `INT8w/INT16s`) compiles and executes across multiple cores on both Loihi 2 and SpiNNaker2 with `< 3.0 pp` accuracy loss vs. FP32.
- **Dataset / Checkpoint:** `SHD` full test (`2,264` samples) | `HV-01` (combined `Dirac+QAT+Graded8b` + existing `ZOH+Graded8b` ckpts, seeds `42–44`) | **Platform:** Loihi 2, SpiNNaker2.
- **Independent / Controlled Vars:** Platform (`Loihi 2` vs `SpiNNaker2`), discretization (`Dirac` vs `ZOH`), partitioning map.
- **Procedure:** Execute Stages A–D on full SHD test set; repeat `3` runs for determinism check on `seed 42` and evaluate seeds `43, 44` for multi-seed consistency.
- **Output Metrics:** Test accuracy, Macro-F1, $\Delta \text{Acc}$, core/NeuroCore count, allocated SRAM, NoC drops.
- **Required Artifacts:** Compiled binaries/graphs, resource allocation tables, raw predictions & confusion matrices.
- **Pass / Failure:** *Pass:* Valid full-test execution and complete resource audit (Gate `P4-HV3`). *Fail:* SRAM overflow, unroutable graph, or silent accuracy collapse. **Dependencies:** `HV-02`, `HV-03`.

#### Experiment HV-05 — Binary vs. Graded (`8-bit`) Payload Comparison
- **RQ:** `RQ-HV5`, `RQ-HV6` | **Hypothesis:** `graded_8bit` improves SHD accuracy over ZOH binary while keeping total NoC packet count comparable (`~67` tokens/sample), whereas `Dirac` binary (`HV-02`) may narrow the accuracy gap at lower MAC/routing cost.
- **Dataset / Checkpoint:** `SHD` (`2,264` test) | `HV-01` (`graded_8bit`) vs. `HV-02` (`binary` Dirac & ZOH QAT) | **Platform:** Loihi 2, SpiNNaker2.
- **Independent / Controlled Vars:** Payload mode (`binary` vs `graded_8bit`), discretization (`Dirac` vs `ZOH`).
- **Procedure:** Deploy `HV-01` and `HV-02` under identical partitioning and measure accuracy, NoC packet bytes, active spikes, latency, and energy.
- **Output Metrics:** Accuracy, $\Delta \text{Acc}$, packet volume (KB/sample), AC vs. MAC count, energy/inference.
- **Required Artifacts:** Paired binary vs. graded comparison table & packet logs.
- **Pass / Failure:** *Pass:* Statistically quantified accuracy–bandwidth–energy trade-off across both platforms. *Fail:* Graded packets dropped/truncated silently by NoC/SDK. **Dependencies:** `HV-04`.

#### Experiment HV-06 — `INT8` Weights / `INT16` (and `24-bit`) State Precision Validation
- **RQ:** `RQ-HV2`, `RQ-HV5` | **Hypothesis:** Hardware execution confirms Phase 3's finding that `INT8` weights + `≥ 16-bit` states (`INT16` SpiNNaker2; `24-bit` Loihi 2) preserves accuracy while `INT8` state truncation fails.
- **Dataset / Checkpoint:** `SHD` (`512`-sample probe + `2,264` full test for passing configs) | `HV-01`, `HV-02`, `HV-03` | **Platform:** Software (`Baseline C`), Loihi 2, SpiNNaker2.
- **Independent / Controlled Vars:** Weight precision (`INT8` vs `INT16`), state precision (`INT8` vs `INT16` vs `24-bit` Loihi 2), PTQ vs. STE QAT.
- **Procedure:** Compile and evaluate matched precision variants; log compartment saturation/wrap events.
- **Output Metrics:** Retention ratio, state MSE vs. FP32, overflow event rate.
- **Required Artifacts:** Precision sensitivity curves (`SW` vs `Loihi 2` vs `SpiNNaker2`).
- **Pass / Failure:** *Pass:* Clear empirical separation between `INT8` state failure and `≥ 16-bit` fidelity on silicon/bit-exact sim. *Fail:* Unexplained divergence between `INT16` SpiNNaker2 and `24-bit` Loihi 2 without bit-width attribution. **Dependencies:** `HV-03`.

#### Experiment HV-07 — Variable-$\Delta t$ & $\exp(A\Delta t_k)$ Implementation Validation
- **RQ:** `RQ-HV2`, `RQ-HV5` | **Hypothesis:** Hardware-approximated $\exp(A\Delta t_k)$ preserves causal $\Delta t_k$ sensitivity (`shuffled_delta_t` collapse preserved), with SpiNNaker2's `Exp/Log` unit outperforming software `libm` and $\log(1+\Delta t_k)$-indexed LUTs matching direct `exp` at lower SRAM/cycle cost.
- **Dataset / Checkpoint:** `SHD` (`2,264` test + `512`-sample causal `shuffled_delta_t` & `2 ms/10 ms` jitter probe) | `HV-01`, `HV-02` | **Platform:** Software, Loihi 2, SpiNNaker2.
- **Independent / Controlled Vars:** $\exp(A\Delta t_k)$ mechanism (direct/`Exp` unit vs. uniform LUT vs. $\log(1+\Delta t_k)$ LUT vs. PWL vs. radix-2), $\Delta t_k$ mode (`true_delta_t` vs `shuffled_delta_t` vs `uniform_reference`).
- **Procedure:** Benchmark accuracy, LUT SRAM footprint, cycle count/latency, and causal drop across all five $\exp(\cdot)$ strategies.
- **Output Metrics:** $\bar{A}$ approximation error, accuracy, causal $\Delta_{\text{shuf}}$, LUT bytes, latency/token, energy/token.
- **Required Artifacts:** $\exp(\cdot)$ ablation dataset & causal intervention proof on hardware.
- **Pass / Failure:** *Pass:* `true_delta_t` significantly beats `uniform_reference` and `shuffled_delta_t` on hardware while keeping $\exp(\cdot)$ overhead quantified. *Fail:* Hardware silently falls back to uniform step dynamics. **Dependencies:** `HV-04`.

#### Experiment HV-08 — Latency and Throughput Benchmarking
- **RQ:** `RQ-HV4` | **Hypothesis:** Hardware latency scales linearly with valid token count $\bar{K}$ (`K=16` vs `64` vs `100`), achieving $q_{\text{RTF}} \le 1.0$ at `B=1` while exposing host-I/O vs. on-chip compute boundaries.
- **Dataset / Checkpoint:** `SHD` (`2,264` test; `K ∈ {16, 64, 100}`) | `HV-01`, `HV-02`, `HV-04` | **Platform:** CPU, GPU, Loihi 2, SpiNNaker2.
- **Independent / Controlled Vars:** Platform, batch size (`B=1`, `B=32/64` where supported), token budget $K$, payload (`binary` vs `graded_8bit`).
- **Procedure:** Run `10` warm-up + `≥ 100` single-sample timed runs (`B=1`) and full-dataset sustained streams, logging decomposed timings ($T_{\text{prep}}, T_{\text{tok}}, T_{\text{io}}, T_{\text{model}}, T_{\text{decode}}, T_{\text{e2e}}$).
- **Output Metrics:** Median, P95, P99, mean/std latency (ms), samples/s, tokens/s, events/s, $q_{\text{RTF}}$.
- **Required Artifacts:** Raw per-sample timing CSVs, latency CDF/percentile summaries.
- **Pass / Failure:** *Pass:* Complete separation of model-only vs. end-to-end latency at matched batch sizes. *Fail:* Conflating `B=1` hardware latency with `B=64` GPU throughput. **Dependencies:** `HV-04`, `HV-11`.

#### Experiment HV-09 — Energy and Power Benchmarking
- **RQ:** `RQ-HV3` | **Hypothesis:** Physical Loihi 2 and SpiNNaker2 achieve lower measured model-only $E_{\text{inference}}$ than CPU and GPU baselines at `B=1`, while exposing static power and host-I/O overheads relative to analytical Horowitz proxies.
- **Dataset / Checkpoint:** `SHD` looped test workload (`≥ 10 s` sustained steady-state) | `HV-01`, `HV-02`, `HV-04` | **Platform:** CPU, GPU, Loihi 2, SpiNNaker2.
- **Independent / Controlled Vars:** Platform, payload (`binary` vs `graded_8bit`), token budget ($K \in \{16, 64\}$), DVFS/power profile (if available).
- **Procedure:** Execute Section 16 Energy Measurement Protocol: capture idle baseline, execute repeated inferences, record power telemetry/shunt logs, compute $E_{\text{inference}}$ and $E_{\text{dynamic}}$.
- **Output Metrics:** Active power, idle power, peak power, $E_{\text{inference}}$, $E_{\text{dynamic}}$, $E_{\text{syn}}$, host vs. board attribution.
- **Required Artifacts:** Raw timestamped power traces, calibration certificates/docs, energy attribution JSON.
- **Pass / Failure:** *Pass:* Calibrated, repeatable measurements with transparent host/board separation (Gate `P4-HV4`). *Fail / Blocked:* Missing instrumentation or uncalibrated estimates. **Dependencies:** `HV-04`, `HV-08`, `HV-11`.

#### Experiment HV-10 — Long-Sequence and Resource Stress Test (`K=128 / K=512`)
- **RQ:** `RQ-HV1`, `RQ-HV4` | **Hypothesis:** `K=128` SHD executes cleanly within SRAM, whereas `K=512` synthetic variable-$\Delta t$ sequences stress fixed-point numerical drift, NoC packet queues, and Mode B membrane reset stability.
- **Dataset / Checkpoint:** `SHD` `K=128` (`sigma_delta_k128` ckpts) + synthetic `K=512` variable-$\Delta t$ probe (`test_variable_dt_scan.py` generator) | **Platform:** CPU, GPU, Loihi 2, SpiNNaker2.
- **Independent / Controlled Vars:** Sequence length (`K=128` vs `K=512`), spike density, discretization (`Dirac` vs `ZOH` vs `Euler`).
- **Procedure:** Deploy `K=128` and `K=512` workloads; track numerical drift across token steps $k=1 \dots 512$, event drops, and memory/queue high-water marks.
- **Output Metrics:** Step-wise state error drift, dropped packets, SRAM/DRAM traffic, latency scaling slope.
- **Required Artifacts:** Long-sequence drift plots & resource overflow logs.
- **Pass / Failure:** *Pass:* Bounded state error (`< threshold`), zero fatal overflows at `K=128`; failure modes at `K=512` explicitly documented. **Dependencies:** `HV-04`, `HV-08`.

#### Experiment HV-11 — CPU / GPU Software Reference Benchmarking
- **RQ:** `RQ-HV3`, `RQ-HV4` | **Hypothesis:** GPU excels at batched `B=32/64` throughput (`HV-04` ANN & `HV-01` SSM), while single-sample (`B=1`) host latency and board idle/active power overhead favor neuromorphic silicon.
- **Dataset / Checkpoint:** `SHD` (`2,264` test) | `HV-01`–`HV-05` | **Platform:** Host `x86_64` CPU (`1`-thread & multi-thread), `RTX 3050 Ti` GPU (+ institutional GPU if used).
- **Independent / Controlled Vars:** Device (`CPU-1T`, `CPU-MT`, `GPU`), precision (`FP32`, `AMP FP16`, `INT8` dynamic/sim), batch size (`B=1`, `32`, `64`).
- **Procedure:** Benchmark exact Phase 3 checkpoints using [latency.py](../../src/neuromorphic_learning/evaluation/latency.py) and host power meters (RAPL / NVML), logging `5`+ warm-up and `≥ 100` timed `B=1` iterations.
- **Output Metrics:** Accuracy, median/P95/P99 latency, throughput, host power/energy (`tagged host_baseline`).
- **Required Artifacts:** `cpu_gpu_reference_report.json` & raw timing CSVs.
- **Pass / Failure:** *Pass:* Reproducible baselines completed immediately (executable even prior to hardware access). **Dependencies:** Stage A.

#### Experiment HV-12 — Conditional Cross-Modal Validation (`SSC` / `DVS128 Gesture`)
- **RQ:** `RQ-HV1`, `RQ-HV6` | **Hypothesis:** `SpatialPatchEventTokenizer` (`4×4×2` patches → `64` patches) on `DVS128` keeps front-end fan-in tractable for neuromorphic SRAM compared to `2,048`-channel flattened inputs, while `SSC` stresses `L ≥ 1000` streaming execution.
- **Dataset / Checkpoint:** **CONDITIONAL:** `SSC` (`20,382` test) and `DVS128 Gesture` (`~264` test) **only after raw archives are staged and 3-seed Phase 3/4 checkpoints are trained** | **Platform:** Both (once prerequisites met).
- **Independent / Controlled Vars:** Modality (`SSC` audio vs `DVS128` vision), DVS tokenizer (`2048`-ch flattened vs `64`-patch spatial), platform.
- **Procedure:** Re-run `HV-03`, `HV-04`, `HV-08`, `HV-09` pipeline on verified `SSC`/`DVS128` checkpoints.
- **Output Metrics:** Cross-modal $\Delta \text{Acc}$, SRAM/core scaling, $E_{\text{inference}}$, $q_{\text{RTF}}$.
- **Required Artifacts:** Dataset SHA-256 manifests, trained checkpoints, cross-modal HW reports.
- **Pass / Failure:** *Blocked by default* until archives and trained checkpoints exist (`Gate G4` dependency). **Dependencies:** `HV-04`, `HV-09`, staged `SSC`/`DVS128` archives.

---

## 14. Early Hardware Probe Protocol

Aligned with the overall research roadmap (early hardware probes in Months 4–5 before full-model lock-in), this minimal probe validates end-to-end hardware compilation, arithmetic, and measurement tooling on the smallest representative subgraph. **Status: `NOT DEPLOYED — PENDING SDK SETUP / HARDWARE ACCESS`.**

### 14.1 Minimal Probe Architecture
- **Input Stage:** `SigmaDeltaTokenizer` (`binary` and `graded_8bit` variants) on a `64`-channel downsampled slice (or `700 → 32` linear projection) over `K=32` tokens on a `256`-sample stratified SHD probe.
- **Recurrent Spiking Layer:** `1`-layer `VariableDtSpikingSSMBlock` (`d_model=32`, `state_dim=16`, `L=1`, **Dirac** discretization, `Mode B` sequential reset) + `32 → 20` linear readout (`~2,000` backbone params; `< 25 KiB` total with encoder).
- **Variable-$\Delta t$ Computation:** Representative real-world SHD intervals $\Delta t_k \in [500\,\mu\text{s}, 150{,}000\,\mu\text{s}]$ mapped via `INT16`/24-bit fixed-point $\exp(A\Delta t_k)$ LUT (`64` entries × `16` states).
- **State Update & Output:** Complex diagonal state update $h_k = \bar{A}_k h_{k-1} + B u_k$, threshold firing $s_k$, and `20`-class logit accumulation.

### 14.2 Eight Mandatory Probe Investigations
1. **Neuron & State Representations:** Confirm 2-state real/imaginary complex compartment support (`Loihi 2` microcode; `SpiNNaker2` `INT16` C struct) without precision loss.
2. **Fixed-Point Accuracy:** Measure logit MAE and spike-count correlation ($r$) vs. PyTorch FP32 reference on the `256`-sample probe.
3. **Memory Allocation:** Measure actual compiled per-core SRAM bytes (code + weights + LUT + state + routing) vs. analytical estimate.
4. **Event Routing:** Verify sparse spike-packet routing (`binary` vs. `graded_8bit`) across ≥ 2 cores/NeuroCores without drops.
5. **Recurrent Connection Feasibility:** Verify feedback state carry ($h_{k-1} \to h_k$) and `Mode B` subtractive reset across irregular $\Delta t_k$.
6. **Lookup-Table Implementation:** Benchmark $\log(1+\Delta t_k)$-indexed LUT (`Loihi 2` & `SpiNNaker2`) vs. hardware `Exp` unit (`SpiNNaker2`).
7. **Runtime Stability:** Confirm `100` repeated probe runs execute without timeouts, hangs, or NaN/overflow exceptions.
8. **Measurable Energy & Latency:** Verify that hardware timer and power-telemetry APIs return valid non-zero readings on a real workload before scaling to `HV-04`.

---

## 15. Precision and Numerical Fidelity Protocol

1. **Zero-Exemption Tensor Audit:** Extending [quantization_metrics.py](../../src/neuromorphic_learning/evaluation/phase3/quantization_metrics.py), **every** runtime quantity—weights (`encoder, B, C, D, Conv1d, classifier`), biases, `LayerNorm` stats/affine scales, `GLU` sigmoid activations, complex states ($h_{\text{re}}, h_{\text{im}}$), decay factors ($\bar{A}_{\text{re}}, \bar{A}_{\text{im}}$), thresholds ($v_{\text{th}}$), time constants ($\tau_m$), graded payloads, and MAC accumulators—must be explicitly converted to its hardware-native fixed-point representation. Zero silent FP32 fallbacks are permitted unless explicitly tagged as `host_fp32_offload`.
2. **$\exp(A\Delta t_k)$ Error Budget & Contraction Guarantee:**
   - Quantize decay LUT / PWL outputs such that $|\bar{A}_{\text{quant}}| \le 1.0$ strictly holds for every valid $\Delta t_k \in [1\,\mu\text{s}, 2\,\text{s}]$ (rounding magnitude downward toward zero if rounding up would yield $|\bar{A}| > 1$, preventing exponential blow-up on `K=128/512`!).
   - Compare LUT grid sizes $N_{\text{lut}} \in \{64, 128, 256, 512\}$ under linear vs. $\log(1+\Delta t_k)$ indexing.
3. **Overflow & Saturation Policy:** Configure saturating arithmetic (never wrap-around two's-complement overflow!) on all `INT16` / `24-bit` state accumulators and `29-bit` SpiNNaker2 MAC accumulators; log every saturation event during `HV-03` and `HV-06`.
4. **Long-Horizon Drift Check (`HV-10`):** Measure $\|h^{\text{HW}}_k - h^{\text{FP32}}_k\|_2$ as a function of step index $k \in [1, 512]$ to verify fixed-point rounding errors remain contractive rather than accumulating secular drift.

---

## 16. Energy Measurement Protocol

1. **Strict Evidence Hierarchy (Adapted from Phase 3 Benchmark Protocol):**
   - **Tier 1 (Analytical Proxy):** Horowitz 45 nm CMOS (`0.9 pJ/AC`, `4.6 pJ/MAC`), `is_estimated=True, is_measured=False`. *Baseline analytical reference only.*
   - **Tier 2 (Software / Simulator Energy):** `Brian2` / `Lava` energy models (`is_estimated=True, is_measured=False`). *Never reported as physical silicon energy.*
   - **Tier 3 (Host CPU / GPU Telemetry):** Intel RAPL / NVML (`nvidia-smi`), tagged `scope="host_compute_baseline"`.
   - **Tier 4–5 (Physical Silicon Measured Energy):** Calibrated Loihi 2 or SpiNNaker2 board/chip instrumentation (`is_measured=True`).
2. **Measurement Procedure (`HV-09`):**
   - **Warm-Up:** Run `≥ 5 s` of representative SHD inferences prior to opening the power integration window so clocks, caches, voltage regulators, and temperature stabilize.
   - **Idle Baseline (`P_idle`):** Measure `≥ 10 s` with model compiled and loaded onto the board, zero input spikes arriving. Record ambient room/chassis temperature where accessible.
   - **Active Workload Window:** Loop the `2,264`-sample SHD test workload (`N_completed >= 2,264`, or `>= 10 s` continuous execution, whichever is longer) to ensure ≥ `100` power-telemetry samples at instrument sampling rate $f_s$ (record $f_s$ in Hz).
   - **Repetition:** Execute `5` independent measurement runs per configuration on the frozen checkpoint; report mean, std, and 95% confidence interval (explicitly noting these reflect *measurement/hardware repeatability* across repeated runs of one frozen checkpoint, not independent training seeds).
   - **Attribution Separation:** Report **Model-Only Chip/Board Power** separately from **Host CPU + USB/Ethernet I/O Power** (`total_system_energy` vs `chip_energy`).

---

## 17. Reproducibility Requirements

Extending [reproducibility.md](../reproducibility.md) and [benchmark_protocol.yaml](../../configs/phase-3/benchmark_protocol.yaml), every Phase 4 experiment run must archive a complete provenance bundle:

1. **Code & Artifact Hashes:** Git commit SHA (`120488b` or successor Phase 4 commit), `git status --porcelain` dirty flag, SHA-256 of `best_model.pt`, SHA-256 of resolved YAML config, and dataset manifest (`shd_raw_manifest.json`).
2. **Platform & Toolchain Provenance:** Exact hardware board/chip revision, firmware version, SDK (`lava-loihi`, `py-spinnaker2`, `nir`, `torch`), compiler version + optimization flags, and `pip freeze` lockfile (`requirements-lock.txt`).
3. **Experimental Controls:** Numerical precision contract, `SigmaDelta` threshold source (`sigma_delta_calibrated.json`), `initial_dt_mode`, `delta_t_mode`, training seed (`42, 43, 44`), batch size, warm-up count, repetition count, and measurement instrumentation metadata (model, serial/driver, sampling frequency, calibration status).
4. **Statistical Reporting Rules:**
   - **Accuracy Across Training Variation:** Use the `3` Phase 3 training seeds (`42, 43, 44`), reporting `mean ± std` and range.
   - **Latency & Energy Across Repeated Executions:** Run `≥ 5` repeated workload passes (energy) and `≥ 100` single-sample passes (latency) on a frozen checkpoint (`seed 42` primary, verified on `43, 44` for accuracy parity); report `mean ± std`, `median`, `P95`, `P99`, and `95%` t-interval CIs—**never** presenting repeated runs of a single checkpoint as independent training seeds.
5. **Raw Data Preservation:** Preserve raw per-sample predictions, raw latency vectors, and raw timestamped power logs alongside aggregated CSV/JSON summaries in MLflow (`MLFLOW_ALLOW_FILE_STORE=true`).

---

## 18. Hardware-Specific Risks

### 18.1 Intel Loihi 2 Risk Register

| Risk | Probability | Impact | Detection Method | Mitigation | Fallback |
|---|---|---|---|---|---|
| **R-L1: INRC / `lava-loihi` access delayed beyond Phase 4 window** | `HIGH` *(per Phase 0–3 status)* | `HIGH` (Tier 4–5 blocked) | Monthly access tracker (`P4-HV0`) | Submit PI-approved INRC proposal early; run `lava-nc`/`lava-dl` CPU sim (`Tier 2–3`) | Complete `Tier 2–3` bit-accurate sim & mark physical Loihi 2 `BLOCKED` |
| **R-L2: Microcode instruction/register limit exceeded by complex SSM + `exp()`** | `UNKNOWN` | `HIGH` | `HV-02` probe compilation (`nxcompiler`) | Use **Dirac** ($\bar{B}=B$), $\log(1+\Delta t_k)$ LUT, or radix-2 decay | Offload $\bar{A}_k$ generation to Lakemont x86 or simplify to real-diagonal LIF |
| **R-L3: `LayerNorm` & `GLU` unsupported in NeuroCore microcode** | `HIGH` *(architectural)* | `MEDIUM–HIGH` | Stage C graph lowering / `HV-02` | Execute `LayerNorm`/`GLU` on Lakemont x86 cores & profile overhead separately | Train hardware-native Phase 4 variant replacing `LayerNorm`/`GLU` with static affine + spiking/ReLU gate |
| **R-L4: `24-bit` compartment scaling mismatch vs. `INT16` QAT** | `UNKNOWN` | `MEDIUM` | `HV-03` layer-wise trace MSE & saturation logs | Calibrate bit-shift scales on `train/val` probes; enforce saturating ops | Re-run QAT targeting exact Loihi 2 compartment bit-shift contract |
| **R-L5: `700→128` + complex `B/C` fan-in exceeds per-NeuroCore SRAM/axon tables** | `UNKNOWN` | `MEDIUM` | Stage C partitioning & core-utilization log | Split `700`-ch input across multiple NeuroCores; prune or low-rank factorize | Deploy `ALIF K=64` (`128`-d token output) or `P=32` (`188.8 KiB` est.) |
| **R-L6: Graded `8-bit` spike NoC congestion or payload truncation** | `UNKNOWN` | `MEDIUM` | `HV-05` packet drop counter & $\Delta \text{Acc}$ | Cap burst rate (`K=64` mean `67.3` tokens); verify `8-bit` scale alignment | Fall back to `HV-02` `Dirac` binary payloads (`87.59%` SHD) |
| **R-L7: Board power telemetry unavailable or cannot isolate Lakemont vs. NeuroCores** | `UNKNOWN` | `MEDIUM–HIGH` | `HV-01` instrumentation audit | Document exact telemetry rail scope; use differential idle subtraction | Report whole-board power transparently without fabricated chip-only claims |

### 18.2 SpiNNaker2 Risk Register

| Risk | Probability | Impact | Detection Method | Mitigation | Fallback |
|---|---|---|---|---|---|
| **R-S1: SpiNNcloud / Manchester board access delayed** | `MEDIUM–HIGH` *(per Phase 0–3 status)* | `HIGH` (Tier 4–5 blocked) | `P4-HV0` access tracker | Confirm internal Manchester/SpiNNcloud path with PIs; run `py-spinnaker2` Docker + `Brian2` (`Tier 2–3`) | Complete `Tier 2–3` sim + static SRAM/NoC model; mark Tier 4–5 `BLOCKED` |
| **R-S2: `VariableDtSpikingSSM` exceeds single-core `~124 KB` SRAM** | `HIGH` *(verified: `221 KiB > 124 KB`)* | `MEDIUM` | Stage C core-memory map | Partition `encoder`, Layer 0, Layer 1, and `classifier` across `4–16` ARM cores | Spill cold weights to LPDDR4 only as last resort with explicit DRAM energy accounting |
| **R-S3: `INT16` complex state overflow or rounding drift across `K=128/512`** | `UNKNOWN` | `MEDIUM–HIGH` | `HV-03`, `HV-06`, `HV-10` overflow & drift checks | Use saturating `Q3.12`/`Q1.14` arithmetic; promote intermediate accumulators to `INT32` | Use `29-bit` MAC accumulators + `INT32` state carry on ARM M4F (`32-bit` CPU) |
| **R-S4: ARM M4F cycle overhead for `cos`/`sin`, `LayerNorm`, & `GLU`** | `MEDIUM` | `MEDIUM` | `HV-07`, `HV-08` per-core cycle profiling | Use hardware `Exp/Log` unit for $|\bar{A}|$ & `sigmoid`; `Q15` LUT for `cos`/`sin` | Parallelize across more cores (`P`-sharded across `153` cores) or simplify norm/gate |
| **R-S5: Custom C kernel required because stock `py-spinnaker2` / `NIR` lacks SSM** | `HIGH` *(verified in Phase 3)* | `MEDIUM–HIGH` | `HV-01` / `HV-02` SDK operator check | Author lightweight ARM C neuron/SSM kernel inside `py-spinnaker2` | Validate standard `LIF` / `RateCodedSNN` via `NIR` as `HV-02` minimal control |
| **R-S6: Irregular $\Delta t_k$ synchronization overhead across GALS NoC cores** | `UNKNOWN` | `MEDIUM` | `HV-07`, `HV-08` multi-core latency breakdown | Pack quantized $\Delta t_k$ (or $\log(1+\Delta t_k)$ index) in sync/event packets | Use `500 µs` (`step_us`) global tick barrier with event-skipping on silent ticks |
| **R-S7: Board-level PMIC telemetry coarse sampling rate or host power bleed** | `UNKNOWN` | `MEDIUM` | `HV-01` telemetry frequency audit | Run sustained `≥ 10 s` looped inference workloads; isolate host Ethernet/PC | Report sustained board-rail energy with explicit sampling error bars |

---

## 19. Phase 4 Validation Gates

Phase 4 uses independent gate identifiers **`P4-HV0` through `P4-HV6`** (distinct from Phase 3 Gates `G0–G7`). Where numerical acceptance thresholds were not fixed in the Phase 0–3 plans, they are explicitly marked `PROPOSED — REQUIRES RESEARCH-LEAD APPROVAL`.

| Gate | Entry Requirements | Required Experiments | Evidence Artifacts | Exit Criteria | Current Status (`2026-12-03`) | Responsible Next Action |
|---|---|---|---|---|---|---|
| **P4-HV0: Hardware Readiness** | Phase 3 complete (`120488b`) | `HV-01` | Signed access approvals, Section 7 env tables, `env_audit.json`, Stage A frozen checkpoints | Hardware/simulator access verified; SDK/compiler/firmware versions logged; Stage A `HV-01` combined ckpt trained & verified | **BLOCKED (Physical HW Access)** / **READY TO START (Local Sim & Stage A)** | Confirm INRC & SpiNNcloud pathways with Dr Rhodes & Dr Peres; set up WSL2/Docker `lava` & `py-spinnaker2` |
| **P4-HV1: Minimal Mapping Feasibility** | `P4-HV0` passed (Sim or HW) | `HV-02` | Probe compiler logs, core/SRAM map, probe state & spike traces | Tiny probe compiles & runs; recurrent state & $\Delta t_k$ verified; $\Delta \text{Acc} \le 3.0\%$ vs. FP32 ref (`PROPOSED` from Phase 3 WP6) | **NOT STARTED** | Execute `HV-02` in `Brian2`/`Lava` sim first, then silicon |
| **P4-HV2: Quantised Numerical Fidelity** | `P4-HV1` passed | `HV-03`, `HV-06`, `HV-07` | `stage_b_fidelity_report.json`, $\exp(\cdot)$ error tables, saturation logs | `INT8w/INT16s` (and `24-bit` Loihi 2) retention `≥ 95.0%` of FP32 (`Phase 3` Gate G5 floor); zero unexplained instability or contraction violation ($\max|\bar{A}| \le 1$) | **NOT STARTED** | Run Stage B fixed-point conversion & `exp()` LUT ablations |
| **P4-HV3: Full Model Execution** | `P4-HV2` passed | `HV-04`, `HV-05` | Full `2,264`-sample SHD predictions, confusion matrices, compiler core/routing maps, failed attempt logs | Primary `K=64` (`HV-01` & `HV-02`) compiles & executes end-to-end on target platform; $\Delta \text{Acc}$ threshold: `TBD / PROPOSED ≤ 3.0 pp` | **NOT STARTED** | Execute Stage C–D full `K=64` deployment |
| **P4-HV4: Performance & Energy Benchmarking** | `P4-HV3` passed + `HV-11` | `HV-08`, `HV-09`, `HV-11` | Raw latency CSVs (`B=1` & batched), calibrated raw power logs, idle baselines, CPU/GPU reports | Median/P95/P99 latency, $q_{\text{RTF}}$, $E_{\text{inference}}$, and $E_{\text{syn}}$ measured with calibrated instrumentation (`≥ 5` energy reps); $q_{\text{RTF}} \le 1.0$ (`Hypothesis H5`) | **NOT STARTED (Physical)** / **READY (CPU/GPU `HV-11`)** | Run `HV-11` CPU/GPU baseline immediately; run `HV-08`/`HV-09` on provisioned HW |
| **P4-HV5: Cross-Platform & Cross-Modal Evaluation** | `P4-HV4` passed (`HV-12` conditional on archives) | `HV-10`, `HV-12` (if staged) | Cross-platform Loihi 2 vs. SpiNNaker2 tables, `K=128/512` stress logs, conditional `SSC`/`DVS128` reports | Platform differences attributed to concrete HW mechanisms; `K=128` stability verified; `SSC`/`DVS128` evaluated if archives staged | **NOT STARTED** | Execute `HV-10`; verify `SSC`/`DVS128` archive status before `HV-12` |
| **P4-HV6: Research Synthesis** | `P4-HV4` & `P4-HV5` complete | Meta-analysis of `HV-01`–`HV-12` | Phase 4 Final Validation Report, Co-Design Guidelines, reproducible MLflow/artifact index | All HW limitations, negative findings, and evidence-based Stream 1–3 design rules documented; historical artifacts preserved | **NOT STARTED** | Synthesize final empirical hardware–algorithm co-design guidelines |

---

## 20. Timeline and Milestones

### 20.1 Alignment with Overall Research Schedule

- **Original Roadmap Targets:** Early hardware probes (`Months 4–5`), main hardware mapping and validation (`Months 8–14`), full hardware evaluation target (`Month 14`), final synthesis (`Months 14–16`).
- **Actual Status (`2026-12-03`):** Phase 3 (`WP0–WP4`, `WP8`) is complete in software (`commit 120488b`). Because physical Loihi 2 and SpiNNaker2 hardware access was scoped outside Stream 2 ([execution_queue.json](../../results/phase-3/manifests/execution_queue.json)), **all physical hardware milestones (`P4-HV0`–`P4-HV6`) remain outstanding**.

### 20.2 Dependency-Aware Execution Sequence

```mermaid
flowchart LR
    S0["1. HW Access & Toolchain Setup (P4-HV0)"] --> S1["2. Tiny Probe HV-02 (P4-HV1)"]
    S1 --> S2["3. Numerical Conversion HV-03/06/07 (P4-HV2)"]
    S2 --> S3["4. Full K=64 Mapping HV-04/05 (P4-HV3)"]
    S3 --> S4["5. Energy & Latency HV-08/09 (P4-HV4)"]
    S4 --> S5["6. Cross-Platform & Stress HV-10 (P4-HV5)"]
    S5 --> S6["7. Conditional SSC/DVS128 HV-12 (P4-HV5)"]
    S6 --> S7["8. Co-Design Synthesis (P4-HV6)"]
    S0 -. "Executable Immediately Without HW" .-> SIM["Stage A Combined Ckpt + HV-11 CPU/GPU + Fixed-Pt SW + Tier 2-3 Lava/Brian2 Sim"]
    SIM -.-> S2
```

### 20.3 Work Executable Immediately While Physical Hardware Access Is Pending

1. **Stage A Pre-Deployment Training:** Train and freeze the 3-seed combined `HV-01` checkpoint (`VariableDtSpikingSSM` + `Dirac` + `GradedSigmaDelta K=64` + `graded_8bit` + `STE QAT INT8w/INT16s`) on local GPU.
2. **Baseline A/B/C Execution (`HV-11`, `HV-03` SW):** Execute single-thread/multi-thread CPU (`Baseline A`), RTX 3050 Ti GPU (`Baseline B`), and bit-accurate fixed-point Python/NumPy (`Baseline C` + $\exp(\cdot)$ LUT/PWL/radix-2 error sweep in `HV-07`).
3. **Isolated Linux/WSL2 Simulator Environments:** Provision `spinnaker2/py-spinnaker2` (`Brian2` backend) in Docker/WSL2 and `lava-nc`/`lava-dl` in an isolated Linux venv; execute Tier 2–3 simulation probes (`HV-02` & `HV-03` sim) without modifying `.venv`.
4. **Static Core-Partitioning & Memory Modelling:** Implement exact static per-core memory/LUT/routing calculators for `153`-core SpiNNaker2 (`~124 KB`/core) and `128`-NeuroCore Loihi 2.

---

## 21. Expected Deliverables

All Phase 4 outputs must remain isolated from `results/phase-1/`, `results/phase-2/`, and `results/phase-3/`. Future result directories listed below are **PLANNED — NOT YET CREATED**:

- **Protocol Document (Created):** [phase-4-hardware-validation-benchmark-protocol.md](./phase-4-hardware-validation-benchmark-protocol.md)
- **Planned Configurations (`PLANNED — NOT YET CREATED`):** `configs/phase-4/benchmark_protocol.yaml`, `configs/phase-4/loihi2_mapping.yaml`, `configs/phase-4/spinnaker2_mapping.yaml`
- **Planned Scripts (`PLANNED — NOT YET CREATED`):** `scripts/phase4/prepare_hw_checkpoints.py`, `scripts/phase4/run_cpu_gpu_baselines.py`, `scripts/phase4/validate_fixed_point_luts.py`, `scripts/phase4/probe_loihi2.py`, `scripts/phase4/probe_spinnaker2.py`
- **Planned Results (`PLANNED — NOT YET CREATED`):**
  - `results/phase-4/baselines/` (CPU, GPU, and bit-accurate fixed-point SW reference logs)
  - `results/phase-4/loihi2/` (simulator & physical hardware logs, compiler maps, power traces)
  - `results/phase-4/spinnaker2/` (`Brian2` & physical hardware logs, core maps, power traces)
  - `results/phase-4/aggregated/` (cross-platform accuracy, latency, $q_{\text{RTF}}$, $E_{\text{inference}}$, $E_{\text{syn}}$ Pareto tables)
- **Planned Final Reports (`PLANNED — NOT YET CREATED`):** `docs/phase-4/early-hardware-probe-report.md`, `docs/phase-4/phase-4-hardware-validation-report.md`, and `docs/phase-4/algorithm-hardware-codesign-guidelines.md`.

---

## 22. Limitations and Unresolved Questions

1. **Pending Physical Hardware Access:** Neither INRC (Intel Loihi 2) nor SpiNNcloud/Manchester (SpiNNaker2) access has been requested or provisioned as of `2026-12-03`. All physical silicon capabilities marked `UNVERIFIED` or `PENDING HARDWARE ACCESS` cannot be resolved until onboarding completes.
2. **Combined `Dirac + GradedSigmaDelta + QAT` Checkpoint Gap:** Phase 3 verified `Dirac` (`87.59%`), `GradedSigmaDelta 8-bit` (`87.66%`), and `INT8w/INT16s STE QAT` (`84.23%`) in separate runs; whether combining all three simultaneously improves or degrades `INT8w/INT16s` accuracy on SHD must be measured empirically in Stage A before hardware deployment.
3. **Non-Spiking Normalization & Gating (`LayerNorm`, `GLU`):** `VariableDtSpikingSSM` relies on `nn.LayerNorm(128)` and `Conv1d + nn.GLU` inside every block. How much latency and energy `LayerNorm` and `GLU` add on Lakemont x86 (Loihi 2) or ARM Cortex-M4F (SpiNNaker2)—and whether replacing them in a Stream 2 follow-up preserves `87%+` SHD accuracy—is an open co-design question.
4. **24-Bit Loihi 2 vs. 16-Bit SpiNNaker2 State Parity:** Numerical equivalence between Loihi 2's 24-bit integer compartment pipeline and SpiNNaker2's `INT16`/ARM `INT32` state arithmetic remains unverified until bit-accurate SDK tests run.
5. **Cross-Modal Archive Absence (`SSC` & `DVS128 Gesture`):** Full-dataset cross-modal hardware validation (`HV-12`) is blocked until raw archives are staged and trained on an institutional GPU (`≥ 16 GiB` VRAM).
6. **Timescale Lock-In Under Speed Scaling:** Phase 3 WP3 observed that zero-shot `0.5×` and `2.0×` playback speed scaling drops `VariableDtSpikingSSM` (`Dirac`) to `34.79%` and `34.58%` because eigenvalues learn physical millisecond phoneme timescales. Real-time hardware deployments facing variable playback speeds will require explicit rate normalization or multi-speed augmentation.

---

## 23. References and Repository Artifact Index

### 23.1 Key Literature References
- **Cramer et al. (2020):** *The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks*, IEEE TNNLS (SHD & SSC datasets).
- **Davies et al. (2021):** *Advancing Neuromorphic Computing With Loihi: A Survey of Results and Outlook*, Proc. IEEE 109(5), 911–934.
- **Gonzalez et al. (2024):** *SpiNNaker2: A Large-Scale Neuromorphic System for Event-Based and Asynchronous Machine Learning*, `arXiv:2401.04491`.
- **Horowitz (2014):** *1.1 Computing's Energy Problem (and What We Can Do About It)*, IEEE ISSCC (45 nm CMOS analytical proxy constants only: `0.9 pJ/AC`, `4.6 pJ/MAC`).
- **Orchard et al. (2022):** *Efficient Neuromorphic Signal Processing with Resonator Neurons*, J. Signal Processing Systems (Loihi 2 architecture, microcode, graded spikes).
- **Pedersen et al. (2024):** *Neuromorphic intermediate representation: A unified instruction set for interoperable brain-inspired computing*, Nature Communications 15, 8122.
- **Schöne et al. (2024):** *Scalable Event-by-Event Processing of Neuromorphic Sensory Signals With Deep State-Space Models*, IROS (`arXiv:2404.18508`).
- **Senk et al. (2025/2026):** *Constructive community race: full-density spiking neural network model drives neuromorphic computing*, Neuromorphic Computing and Engineering 6(1), 012001 ($q_{\text{RTF}}$, $E_{\text{syn}}$ methodology).
- **Stan & Rhodes (2024):** *Learning long sequences in spiking neural networks*, Scientific Reports (Binary-S4D).
- **Yik et al. (2025):** *The NeuroBench framework for benchmarking neuromorphic computing algorithms and systems*, Nature Communications 16, 1545.

### 23.2 Verified Repository Artifact Index

| Category | Repository File (Relative Link) | Role in Phase 4 |
|---|---|---|
| **Overall Research Plan** | [problem-statement.md](../../research/problem-statement.md), [testable-hypotheses.md](../../research/hypotheses/testable-hypotheses.md), [research-gap-matrix.md](../../research/gap-analysis/research-gap-matrix.md) | Governing hypotheses (`H5`) & research outcomes |
| **Hardware Dossiers** | [hardware-access-checklist.md](../hardware/hardware-access-checklist.md), [loihi2-access-requirements.md](../hardware/loihi2-access-requirements.md), [spinnaker2-access-requirements.md](../hardware/spinnaker2-access-requirements.md), [stream-3-neuromorphic-hardware.md](../../research/literature-review/stream-3-neuromorphic-hardware.md) | Verified access status & hardware specs |
| **Phase 3 Synthesis** | [phase-3-completion-report.md](../phase-3/phase-3-completion-report.md), [phase-3-readiness-report.md](../phase-3/phase-3-readiness-report.md), [month-8-learning-decision-g3.md](../phase-3/month-8-learning-decision-g3.md), [benchmark-protocol.md](../phase-3/benchmark-protocol.md) | Carried-forward findings & Gate G3 fallback |
| **Phase 3 WP Reports** | [wp1-variable-dt-infrastructure-report.md](../phase-3/wp1-variable-dt-infrastructure-report.md), [wp2-variable-dt-sequence-modelling-report.md](../phase-3/wp2-variable-dt-sequence-modelling-report.md), [wp3-dynamics-quantization-report.md](../phase-3/wp3-dynamics-quantization-report.md), [wp4-learning-rules-report.md](../phase-3/wp4-learning-rules-report.md), [wp5-cross-modal-generalization-report.md](../phase-3/wp5-cross-modal-generalization-report.md) | $\Delta t$ contract, Dirac/Graded8b results, PTQ/QAT, WP5 status |
| **Phase 3 Data & Manifests** | [wp2_wp3_aggregated.csv](../../results/phase-3/aggregated/wp2_wp3_aggregated.csv), [wp4_aggregated.csv](../../results/phase-3/aggregated/wp4_aggregated.csv), [execution_queue.json](../../results/phase-3/manifests/execution_queue.json), [wp1_gate_g1_equivalence.json](../../results/phase-3/manifests/wp1_gate_g1_equivalence.json), [wp4_memory_scaling.json](../../results/phase-3/manifests/wp4_memory_scaling.json) | Verified multi-seed metrics & blocked archive queue |
| **Configs & Calibrations** | [benchmark_protocol.yaml](../../configs/phase-3/benchmark_protocol.yaml), [variable_dt_spiking_ssm.yaml](../../configs/phase-3/models/variable_dt_spiking_ssm.yaml), [time_conditioned_s5.yaml](../../configs/phase-3/models/time_conditioned_s5.yaml), [graded_sigma_delta.yaml](../../configs/phase-3/tokenizer/graded_sigma_delta.yaml), [sigma_delta.yaml](../../configs/phase-3/tokenizer/sigma_delta.yaml), [sigma_delta_calibrated.json](../../configs/phase-2/tokenizer/sigma_delta_calibrated.json) | Exact hyperparameters & calibrated `K=64` threshold (`114.1015625`) |
| **Dataset Manifests** | [shd_raw_manifest.json](../../data/manifests/shd_raw_manifest.json), [shd.yaml](../../configs/phase-3/data/shd.yaml), [ssc.yaml](../../configs/phase-3/data/ssc.yaml), [dvs128.yaml](../../configs/phase-3/data/dvs128.yaml) | SHD SHA-256 hashes & conditional SSC/DVS128 configs |
| **Model & Eval Source** | [variable_dt_ssm.py](../../src/neuromorphic_learning/models/spiking_ssm/variable_dt_ssm.py), [variable_dt_dynamics.py](../../src/neuromorphic_learning/models/spiking_ssm/variable_dt_dynamics.py), [dt_discretization.py](../../src/neuromorphic_learning/models/spiking_ssm/dt_discretization.py), [spiking_resets.py](../../src/neuromorphic_learning/models/spiking_ssm/spiking_resets.py), [time_conditioned_s5.py](../../src/neuromorphic_learning/models/ann/time_conditioned_s5.py), [sigma_delta.py](../../src/neuromorphic_learning/tokenization/sigma_delta.py), [graded.py](../../src/neuromorphic_learning/tokenization/graded.py) | Reference architectures, STE QAT, and $\Delta t_k$ dynamics |
| **Benchmarking Source** | [energy.py](../../src/neuromorphic_learning/evaluation/energy.py), [latency.py](../../src/neuromorphic_learning/evaluation/latency.py), [synops.py](../../src/neuromorphic_learning/evaluation/synops.py), [neurobench_adapter.py](../../src/neuromorphic_learning/evaluation/neurobench_adapter.py), [quantization_metrics.py](../../src/neuromorphic_learning/evaluation/phase3/quantization_metrics.py), [variable_dt_metrics.py](../../src/neuromorphic_learning/evaluation/phase3/variable_dt_metrics.py), [reproducibility.md](../reproducibility.md) | Energy tier guardrails, latency harness, and quantization audit |
| **Phase 3 Runners** | [run_sequence_benchmarks.py](../../scripts/phase3/run_sequence_benchmarks.py), [run_ablation_studies.py](../../scripts/phase3/run_ablation_studies.py) | Exact training & checkpoint generation reference |
