# HV-09 Energy Evaluation Report — Three Seeds (`42`, `43`, `44`)

**Work Package:** Wave 1 — WP1.3 (`HV-09` Energy to Three Seeds)
**Generated:** `2026-12-06T20:00:26Z`
**Git Baseline:** `7d0c87bbb99f181d5e59dee2dd8a3fdcd8fd2a0e` (WP1.1 + WP1.2 preserved)
**Primary Machine-Readable Report:** [hv09_energy_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.3/hv09_energy_report.json)
**Manifest:** [wp1.3_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.3/wp1.3_manifest.json)
**Protocol:** [hv09_measurement_protocol.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.3/protocol/hv09_measurement_protocol.md)

> **Evidence Boundary Statement:**
> This report documents **two independent evaluation streams** that must **never** be conflated with neuromorphic hardware silicon measurements:
> 1. **Tier 1 Analytical Proxy (`TIER_1_ENERGY_PROXY`):** Horowitz (2014) 45nm CMOS operation-count estimates (`0.9 pJ/AC`, `4.6 pJ/MAC`), excluding SRAM/DRAM movement, NoC routing, and leakage.
> 2. **NVIDIA GPU Power Telemetry (`NVIDIA_GPU_POWER_TELEMETRY`):** Host laptop board-level power telemetry via `nvidia-smi` on `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (driver `621.47`, CUDA `12.4`), excluding CPU/RAM/wall power.
> 3. **Physical Neuromorphic Silicon (Tier 4–5):** **BLOCKED** — `Loihi 2` and `SpiNNaker2` physical silicon hardware and vendor probes are absent in this environment. No silicon energy figures are estimated or substituted.

---

## 1. Tier 1 Analytical Energy Proxy (`TIER_1_ENERGY_PROXY`)

Analytical operation-count proxy evaluated over the full SHD test split ($N = 2,264$ samples) using existing frozen `best_model.pt` checkpoints. Cross-seed Mean and Std (`ddof=1`) are computed from unrounded per-seed values.

### 1.1 Total Analytical Energy Proxy (µJ / sample)

| Config | Seed 42 (µJ) | Seed 43 (µJ) | Seed 44 (µJ) | Mean (µJ) | Std (`ddof=1`, µJ) | Test Acc Mean ± Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ARCH-01** | 30.4876 | 31.1763 | 31.0298 | **30.8979** | **0.3628** | 87.38% ± 1.79% |
| **ARCH-02** | 22.9810 | 22.9420 | 22.9527 | **22.9586** | **0.0202** | 87.59% ± 2.29% |
| **K=16** | 5.8903 | 5.9112 | 5.8997 | **5.9004** | **0.0105** | 82.95% ± 2.10% |

### 1.2 Analytical Operation Counts & Energy Breakdown (3-Seed Mean ± Std)

| Config | AC Ops / Sample | MAC Ops / Sample | AC Energy (µJ) | MAC Energy (µJ) | Mean Tokens / Sample |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ARCH-01** | 12,939.9 ± 0.0 | 6,714,408.2 ± 78,872.2 | 0.0116 ± 0.0000 | 30.8863 ± 0.3628 | 67.2924 ± 0.0000 |
| **ARCH-02** | 2,603,876.9 ± 22,396.1 | 4,481,542.3 ± 0.0 | 2.3435 ± 0.0202 | 20.6151 ± 0.0000 | 67.2924 ± 0.0000 |
| **K=16** | 870,647.6 ± 11,646.9 | 1,112,353.9 ± 0.0 | 0.7836 ± 0.0105 | 5.1168 ± 0.0000 | 16.6736 ± 0.0000 |

*Key observation:* `ARCH-01` converts post-spike SSM projections from binary AC operations into 8-bit graded MAC operations, reducing AC count (`12,940` vs. `2.60M`) while increasing total Horowitz 45nm proxy energy (`30.90 µJ` vs. `22.96 µJ`), whereas reducing the token budget to `K=16` lowers proxy energy by ~`3.89×` relative to `ARCH-02` (`5.90 µJ` vs. `22.96 µJ`). Across all three seeds (`42, 43, 44`), Tier 1 seed-42 values match Phase 4 seed-42 historical Tier 1 figures to four decimal places (`30.4876`, `22.9810`, `5.8903 µJ`).

---

## 2. Tier 3 Host NVIDIA GPU Power Telemetry (`NVIDIA_GPU_POWER_TELEMETRY`)

Measured on `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (driver `621.47`) with mandatory pre-run thermal cooldown and idle verification (`P8` low-power idle state: `power.draw <= 6.0 W`, `temperature.gpu <= 51.0 °C`, `|ΔT| <= 1.0 °C`, `utilization.gpu <= 5.0%`, `0` external CUDA processes) followed by a `10 s` pre-warmup idle baseline, `5 s` warm-up, and `5` isolated active repetitions (`>= 10 s` and `>= 2,264` samples each).

### 2.1 Gross GPU Energy per Inference (mJ / sample)

| Config | Seed 42 (mJ) | Seed 43 (mJ) | Seed 44 (mJ) | Mean (mJ) | Std (`ddof=1`, mJ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ARCH-01** | 53.9712 | 75.4257 | 68.8238 | **66.0736** | **10.9885** |
| **ARCH-02** | 44.1550 | 45.0494 | 45.0676 | **44.7573** | **0.5217** |
| **K=16** | 22.6716 | 23.4354 | 22.8710 | **22.9927** | **0.3962** |

### 2.2 Baseline-Subtracted (Dynamic / Incremental) GPU Energy per Inference (mJ / sample)

| Config | Seed 42 (mJ) | Seed 43 (mJ) | Seed 44 (mJ) | Mean (mJ) | Std (`ddof=1`, mJ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ARCH-01** | 44.8892 | 68.5803 | 60.3274 | **57.9323** | **12.0258** |
| **ARCH-02** | 33.1227 | 34.1293 | 34.1184 | **33.7901** | **0.5780** |
| **K=16** | 18.3644 | 18.9270 | 18.3680 | **18.5531** | **0.3238** |

### 2.3 GPU Idle Power, Active Power, Throughput, Temperature & Within-Seed Repeatability

| Config | Idle Power (W) | Active Power (W) | Throughput (samples/s) | Idle Temp (°C) | Active Temp (°C) | Within-Seed 5-Rep Gross Std (mJ) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **ARCH-01** | 3.2315 ± 0.0027 | 27.5193 ± 8.1769 | 407.25 ± 59.44 | 45.51 ± 1.66 | 56.44 ± 3.74 | `42`: 4.54, `43`: 2.16, `44`: 12.99 |
| **ARCH-02** | 3.5377 ± 0.0205 | 14.5358 ± 0.2417 | 325.41 ± 3.65 | 49.85 ± 1.39 | 54.84 ± 1.05 | `42`: 2.40, `43`: 2.31, `44`: 2.45 |
| **K=16** | 3.5218 ± 0.0360 | 18.3418 ± 0.1870 | 796.08 ± 12.77 | 49.58 ± 0.48 | 55.89 ± 0.96 | `42`: 1.93, `43`: 1.12, `44`: 1.13 |

*Laptop GPU DVFS / Clock Observation:* Even under uniform `P8` idle starts (`3.23 W` across all 3 seeds of `ARCH-01`), NVIDIA GPU Boost on the RTX 3050 Ti Laptop GPU dynamically modulates SM frequency (`615–1957 MHz`) during active `ARCH-01` runs: seed `43` remained at peak boost (`1860–1957 MHz`, `35.64 W`, `472.5 sps`, `75.43 mJ`), whereas seeds `42` and `44` stepped down mid-run (`840–1957 MHz` / `19.29 W` and `615–1957 MHz` / `27.63 W`), explaining the larger cross-seed (`10.99 mJ`) and within-seed (`12.99 mJ` on seed `44`) GPU variance on `ARCH-01`. By contrast, `ARCH-02` (`44.76 ± 0.52 mJ`) and `K=16` (`22.99 ± 0.40 mJ`) exhibit `< 1.8%` cross-seed coefficient of variation.

---

## 3. Thermal Idle Verification Audit

All **9 / 9** GPU measurement sessions passed `THERMAL_IDLE_VERIFIED` and all telemetry QA gates (`>= 50` samples per active rep, zero external CUDA compute apps, zero NaN/negative power samples, max polling gap `<= 1.0 s`):

- **Session Idle Power Range:** `3.2292 W` to `3.5609 W` (`mean = 3.4304 W`, `std = 0.1507 W`) — eliminating the historical Phase 4 `idle_power_w` drift (`6.995 W` to `9.046 W`).
- **Session Idle Temperature Range:** `43.77 °C` to `50.72 °C` (mean before active execution).

---

## 4. Historical Phase 4 Seed-42 Comparison & Preservation

The original Phase 4 single-seed report ([hv09_energy_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv09_energy_report.json), SHA-256 `eaf16679cbc3115a67dbc1b0f8d81d12e149bd952fce8ea711b724de08202512`) was preserved untouched:

| Config | Metric Stream | Phase 4 Hist Seed-42 | WP1.3 Seed-42 | WP1.3 3-Seed Mean ± Std |
| --- | --- | ---: | ---: | ---: |
| **ARCH-01** | Tier 1 Proxy (µJ) | 30.4876 | 30.4876 | 30.8979 ± 0.3628 |
| **ARCH-01** | GPU Gross (mJ) / Idle (W) | 40.3480 / 6.995 W | 53.9712 / 3.229 W | 66.0736 ± 10.9885 |
| **ARCH-02** | Tier 1 Proxy (µJ) | 22.9810 | 22.9810 | 22.9586 ± 0.0202 |
| **ARCH-02** | GPU Gross (mJ) / Idle (W) | 155.1387 / 8.882 W | 44.1550 / 3.561 W | 44.7573 ± 0.5217 |
| **K=16** | Tier 1 Proxy (µJ) | 5.8903 | 5.8903 | 5.9004 ± 0.0105 |
| **K=16** | GPU Gross (mJ) / Idle (W) | 129.7686 / 9.046 W | 22.6716 / 3.481 W | 22.9927 ± 0.3962 |

Historical GPU telemetry was not merged directly with new seeds `43` and `44` because historical runs lacked pre-run thermal idle verification (`idle_power_w` drifted by `> 2 W` across configs), sampled warm-up before idle baseline, and executed under an earlier `Python 3.10.0` session prior to the WP0.1 `Python 3.11.9` rebuild.

---

## 5. Hardware Blockers & Host Instrumentation Limitations

- **CPU Package Energy (RAPL):** Unavailable (`UNAVAILABLE_WINDOWS_NO_RAPL_SYSFS` — Windows lacks Linux `/sys/class/powercap/intel-rapl`).
- **Loihi 2 / SpiNNaker2 Physical Silicon:** `BLOCKED_REQUIRES_PHYSICAL_HARDWARE` — no physical neuromorphic hardware or vendor power probes are connected; Tier 1 analytical proxies and RTX 3050 Ti GPU telemetry are never used as substitutes.

