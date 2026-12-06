# WP1.3 HV-09 Energy Measurement Protocol (Three-Seed Evaluation)

**Work Package:** Wave 1 — WP1.3 (HV-09 Energy to Three Seeds)
**Date:** 2026-12-07
**Status:** Active Measurement Protocol

---

## 1. Objective & Scope

This protocol governs the reproducible three-seed HV-09 energy evaluation across seeds **42, 43, and 44** for three neuromorphic configurations:

1. **ARCH-01** (`results/phase-4/predeployment/arch01_dirac_graded8b_qat`): Variable-$\Delta t$ Spiking SSM, Dirac discretization, 8-bit graded spikes with QAT, target token budget $K=64$ (calibrated threshold `114.1015625`).
2. **ARCH-02** (`results/phase-3/raw/wp3_ablations/discretization/k64_dirac`): Variable-$\Delta t$ Spiking SSM, Dirac discretization, binary spikes, target token budget $K=64$ (calibrated threshold `114.1015625`).
3. **K=16** (`results/phase-3/raw/wp2_shd/sigma_delta_k16/variable_dt_spiking_ssm`): Variable-$\Delta t$ Spiking SSM, ZOH discretization, binary spikes, target token budget $K=16$ (calibrated threshold `472.578125`).

All checkpoints are evaluated **as-trained** from their existing `best_model.pt` files without retraining, weight modification, or architecture changes.

---

## 2. Historical Seed-42 Audit & Rerun Decision

The historical Phase 4 HV-09 report ([hv09_energy_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv09_energy_report.json), SHA-256 `eaf16679cbc3115a67dbc1b0f8d81d12e149bd952fce8ea711b724de08202512`) is preserved untouched as historical evidence. An audit of that artifact identified four comparability issues for multi-seed GPU telemetry aggregation:

1. **No pre-measurement thermal idle verification:** Recorded `idle_power_w` drifted across consecutive historical runs (`6.995 W` on ARCH-01, `8.882 W` on ARCH-02, `9.046 W` on K=16), and no GPU temperature, utilization, SM/memory clocks, P-state, or start/end timestamps were recorded.
2. **Warm-up executed before idle baseline:** In the legacy protocol, warm-up ran immediately before the idle baseline window, heating the GPU before `idle_power_w` was sampled.
3. **Different Python/runtime session:** Historical seed-42 was measured on `2026-12-03` under Python `3.10.0` (git `120488b`) prior to the WP0.1 `Python 3.11.9` environment standardization, whereas the laptop GPU idle baseline under the current system state is ~`11.3 W` at ~`41.2 °C`.

**Protocol Decision:** Historical Phase 4 seed-42 results are **preserved unchanged** and reported alongside WP1.3 for transparency, while **all three seeds (42, 43, and 44)** are measured freshly under this single uniform WP1.3 protocol so that 3-seed mean ± std reflects seed variance without mixing incompatible hardware/thermal sessions.

---

## 3. Separate Energy Methodologies

WP1.3 reports two strictly separated energy evidence streams and never conflates them with neuromorphic silicon energy:

### 3.1 Tier 1 Energy Proxy (`TIER_1_ENERGY_PROXY`)

Analytical operation-count energy proxy using Horowitz (2014) 45nm CMOS operation costs via `estimate_theoretical_synops()` and `estimate_split_operation_energy()`:

- **Accumulate (AC):** `0.9 pJ` per synaptic operation
- **Multiply-Accumulate (MAC):** `4.6 pJ` per MAC operation
- **Dataset Scope:** Full SHD test split ($N = 2,264$ samples, batch size `64`, exact spike counts recorded across all test batches)
- **Reported Breakdown:** `tokenizer` / input projection vs. `ssm_dynamics`, plus `ac_ops_per_sample`, `mac_ops_per_sample`, `ac_energy_uj`, `mac_energy_uj`, and `total_energy_uj`.

> **Interpretation:** Tier 1 values are **analytical 45nm CMOS operation proxies**, not physically measured silicon energy.

### 3.2 Tier 3 NVIDIA GPU Power Telemetry (`NVIDIA_GPU_POWER_TELEMETRY`)

Host GPU board-level energy measured during CUDA `eval()` inference using `nvidia-smi` polling:

- **Device:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (driver `621.47`)
- **Polled Fields:** `power.draw` (W), `temperature.gpu` (°C), `utilization.gpu` (%), `utilization.memory` (%), `clocks.sm` (MHz), `clocks.mem` (MHz), `pstate`, `power.limit` (W or `N/A`), plus monotonic `t_rel_sec` and UTC ISO-8601 timestamps.
- **Polling Interval:** `0.08 s` target wait interval (~`6–7 Hz` realized polling rate on Windows due to `nvidia-smi` subprocess latency).

> **Interpretation:** NVIDIA GPU telemetry measures **host laptop GPU inference baseline power/energy**, not neuromorphic chip energy (Loihi 2 / SpiNNaker2 hardware access remains blocked / absent).

---

## 4. Thermally Idle GPU Verification & Run Sequence

Every GPU measurement session (one `(architecture, seed)` pair) executes sequentially with mandatory pre-run thermal verification:

1. **Idle GPU Check & Cooldown (`wait_for_thermal_idle`):**
   - Release PyTorch CUDA cache (`torch.cuda.empty_cache()`, `torch.cuda.synchronize()`).
   - Verify no external CUDA compute processes via `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`.
   - Poll GPU telemetry every `2.0 s` (up to `max_cooldown_sec = 240.0 s`) until a contiguous stability window of `5` samples (~`10 s`) satisfies all criteria:
     - Active compute apps count `== 0`
     - `utilization.gpu <= 5.0%`
     - `temperature.gpu <= 51.0 °C`
     - Temperature drift `max(temp_c) - min(temp_c) <= 1.0 °C`
     - `power.draw <= 6.0 W` (ensuring low-power `P8` idle baseline rather than `P0` boost state)
     - Power spread `max(power_w) - min(power_w) <= 3.0 W`
   - If thermal idle stability is not reached within `240 s`, the run is explicitly marked `BLOCKED` / rejected (never estimated or backfilled).
2. **Pre-Warmup Thermally-Idle Baseline (`idle_sec = 10.0 s`):**
   - Immediately after thermal idle passes, sample GPU power and thermal state for `10.0 s` with zero inference workload running.
   - Integrate idle power over `[0, idle_duration_sec]` via trapezoidal rule to obtain `idle_energy_j` and `idle_power_w = idle_energy_j / idle_duration_sec`.
3. **Workload Initialization & Warm-up (`warmup_sec = 5.0 s`):**
   - Load pre-tokenized/batched SHD test tensors on CUDA and run continuous forward passes for at least `5.0 s` with `torch.cuda.synchronize()`.
4. **Isolated Active Repetitions (`repetitions = 5`):**
   - Execute `5` independent repetitions. Each repetition runs full test passes until both `elapsed >= 10.0 s` and `samples_completed >= 2264`, bounded by `torch.cuda.synchronize()` before and after timing.
   - Telemetry sampling starts strictly after synchronization of prior work and stops immediately after post-rep synchronization.
5. **Post-Run Thermal Snapshot:**
   - Record post-run GPU temperature, power, utilization, and clocks for audit traceability before entering cooldown for the next run.

---

## 5. Energy Calculation & Telemetry Validation Formulas

For any telemetry window of duration $T = \text{duration\_sec}$ and samples $\{ (t_i, P_i) \}$ anchored to $[0, T]$ by clamping first/last power values to endpoints $0$ and $T$:

- **Gross Energy (J):** $E_{\text{gross}} = \int_0^T P(t)\,dt$ via `numpy.trapezoid`.
- **Gross Energy per Sample (mJ):** $e_{\text{gross}} = \frac{E_{\text{gross}}}{N_{\text{samples}}} \times 1000$.
- **Idle Baseline Energy (J):** $E_{\text{base}} = P_{\text{idle}} \cdot T$.
- **Raw Dynamic Delta (J):** $\Delta E_{\text{raw}} = E_{\text{gross}} - E_{\text{base}}$.
- **Dynamic / Incremental Energy (J):** $E_{\text{dyn}} = \max(0.0, \Delta E_{\text{raw}})$ (reported alongside $\Delta E_{\text{raw}}$ so clamping never masks telemetry anomalies).
- **Dynamic Energy per Sample (mJ):** $e_{\text{dyn}} = \frac{E_{\text{dyn}}}{N_{\text{samples}}} \times 1000$.
- **Mean Active Power (W):** $P_{\text{active}} = E_{\text{gross}} / T$.
- **Throughput (samples/sec):** $\text{SPS} = N_{\text{samples}} / T$.

### Acceptance & Rejection Criteria (`validate_telemetry_trace`)

An idle window or active repetition is accepted only if all checks pass:

- At least `50` valid telemetry samples collected (`>= 5.0 Hz` effective sampling rate for a `10 s` window).
- Zero `NaN`, infinite, or negative power readings.
- Maximum inter-sample polling gap `<= 1.0 s`.
- Zero external GPU compute apps active at capture boundaries.
- For idle baselines: mean utilization `<= 5.0%`, max temperature `<= 55.0 °C`.
- For active repetitions: `samples_completed >= 2264`, duration `>= 10.0 s`, and non-zero active power/compute telemetry.

If any repetition fails validation, that repetition is logged as rejected with its rejection reason and retried after cooldown (up to 1 retry per repetition before failing the run).

---

## 6. Statistical Aggregation

- **Within-Seed Repeatability:** For each `(config, seed)`, summarize the 5 accepted active repetitions using `rep_mean` and `rep_std` (`ddof=1`). Within-seed repetition variance reflects hardware telemetry repeatability and is kept separate from cross-seed variance.
- **Cross-Seed Summary (Three Seeds):** Compute unrounded `mean = np.mean(seed_means)` and sample standard deviation `std = np.std(seed_means, ddof=1)` across seeds `[42, 43, 44]` independently for:
  - Tier 1 energy proxy (`total_energy_uj`, `ac_ops_per_sample`, `mac_ops_per_sample`)
  - Tier 3 NVIDIA GPU gross energy (`gross_energy_per_sample_mj`)
  - Tier 3 NVIDIA GPU dynamic/incremental energy (`dynamic_energy_per_sample_mj`)
  - Tier 3 NVIDIA GPU idle power, active mean power, throughput, and temperature.
