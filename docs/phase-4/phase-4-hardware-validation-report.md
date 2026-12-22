# Phase 4 Hardware Validation & Pre-Silicon Evidence Report (`HV-01`–`HV-12`)

**Programme:** Stream 3 — Neuromorphic Hardware Validation & Algorithm–Hardware Co-Design  
**Primary Deployment Architecture (`ARCH-01`):** `VariableDtSpikingSSM` (`d_model=128`, `state_dim=64`, `num_layers=2`, `Dirac`, `GradedSigmaDelta K=64`, `graded_8bit`, `STE QAT INT8w/INT16s`, calibrated $\theta = 114.1015625$)  
**Master Aggregated Summary:** [phase4_master_summary.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/phase4_master_summary.json)  
**Detailed Fidelity Report:** [numerical-fidelity-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/numerical-fidelity-report.md)  
**Early Probe Report:** [early-hardware-probe-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4/early-hardware-probe-report.md)

> **Superseded (Phase 4.1 Wave 4):** This report preserves the original Phase 4 close snapshot (2026-12-04). Subsequent Phase 4.1 work superseded five historical items: (1) `WP1.1` established `FP32-static` (`87.34% ± 1.83%`, 0 CPU/CUDA mismatches); (2) `WP1.2` evaluated `ARCH-04`/`ARCH-05`; (3) `WP1.3` collected 3-seed `HV-09` GPU telemetry; (4) `WP2.1` reduced CPU-1T `B=1` tokenization share to `28.4%–40.1%` (historical `HV-08` `90.8%` med / `91.4%` mean came from `ARCH-02` CUDA, not `ARCH-01`); and (5) **Wave 4 completed cross-modal `HV-12` in software & fixed-point emulation only** (`N-MNIST`, `DVS128 Gesture`, `SSC`, seeds `42, 43, 44`; [wave-4-final-report.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wave-4-final-report.md)). Hardware Levels 4–6 remain unverified. Canonical status: [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md).

---

## 1. Boundary Declaration: Verified Software/Host Evidence vs. Blocked Hardware Evidence

In accordance with strict experimental attribution rules:
- **Verified in Execution:** Tier 2 bit-accurate integer/fixed-point arithmetic (`FixedPointVariableDtSpikingSSM`, `INT8w/INT16s` and `INT8w/24-bit` contracts on full `2,264`-sample SHD test), analytical neuromorphic core partitioning/SRAM/NoC sizing, NIR v1.0.8 graph auditing, SpiNNaker2 ARM C fixed-point kernel emission (`var_dt_ssm_spinnaker2_kernel.c`), Tier 3 host CPU (`1T` / `MT`) & NVIDIA RTX 3050 Ti GPU (`FP32` / `AMP-FP16`) wall-clock latency (`HV-08`, `HV-11`), and Tier 3 `nvidia-smi` GPU power telemetry (`HV-09`).
- **Blocked (Not Executed / Never Substituted):** External neuromorphic simulators (`lava-nc`, `lava-dl`, `py-spinnaker2`, `brian2`), physical Intel Loihi 2 silicon (`INRC` pending), physical SpiNNaker2 silicon (`SpiNNcloud` pending), physical silicon energy/latency (`Tier 4–5`), host CPU RAPL energy (unavailable under Windows PowerShell sandbox), and cross-modal `HV-12` (raw SSC/DVS128 archives absent).

---

## 2. Stage A — Combined Pre-Deployment Checkpoint Preparation

Stage A trained and froze three reproducible seeds (`42, 43, 44`) of the previously missing combined candidate `ARCH-01` (`Dirac + GradedSigmaDelta K=64 + graded_8bit + STE QAT INT8w/INT16s`) alongside 12 carried-forward Phase 3 comparison checkpoints (`ARCH-01-ZOH`, `ARCH-02`, `ARCH-02-ZOH-QAT`, `ARCH-04`) verified from [stage_a_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4/predeployment/stage_a_manifest.json):

- **`ARCH-01` Combined SHD Full Test (`N = 2,264`):** Seed `42`: `87.37%` (`0.8737`), Seed `43`: `85.60%` (`0.8560`), Seed `44`: `89.22%` (`0.8922`) -> **Mean `87.40% ± 1.81%`** at **`67.29` mean valid tokens/sample** (using validation-calibrated $\theta = 114.1015625$).
- All checkpoints passed finite-tensor, SHA-256 digest, `state_dict` parity (`32` keys), frozen `eval()`, and `requires_grad=False` audits.

---

## 3. Full-Model Bit-Accurate Fixed-Point & Partitioning (`HV-03`, `HV-04`, `HV-05`, `HV-06`)

Results across **all 4 candidate architectures × 3 seeds (`N = 2,264` SHD test each)** from [hv04_hv05_full_deployment_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv04_hv05_full_deployment_report.json):

| Arch ID | Configuration (`K=64` SHD) | Seeds | FP32 Acc (Mean ± Std) | SpiNNaker2 `INT8w/INT16s` Acc | Loihi 2 `INT8w/24b` Acc | $\Delta$ SP2 / L2 (pp) | Mean NoC Bytes / Sample |
|---|---|---|---|---|---|---:|---:|
| **`ARCH-01`** | `Dirac + Graded8b + STE QAT` | 3 | `87.38% ± 1.79%` | `87.47% ± 1.79%` | `87.49% ± 1.81%` | `+0.09` / `+0.10` | `62,824 B` |
| `ARCH-01-ZOH` | `ZOH + Graded8b` | 3 | `87.66% ± 0.11%` | `87.59% ± 0.23%` | `87.59% ± 0.23%` | `-0.07` / `-0.07` | `64,531 B` |
| `ARCH-02` | `Dirac + Binary` | 3 | `87.59% ± 2.29%` | `87.96% ± 2.27%` | `88.02% ± 2.30%` | `+0.37` / `+0.43` | `55,854 B` |
| `ARCH-02-ZOH-QAT` | `ZOH + Binary + QAT` | 3 | `84.23% ± 0.50%` | `84.28% ± 0.62%` | `84.23% ± 0.57%` | `+0.04` / `0.00` | `49,249 B` |

### Static Architectural Mapping Footprint (`RQ-HV1`, `HV-04`, `HV-05`)
- **SpiNNaker2 Partition (`ARCH-01`):** `11 / 153` ARM cores (`7.19%` chip cores), peak core SRAM `56,064 B` (`50.69%` of 108 KiB usable DTCM with hardware `Exp` unit; `70,720 B` / `63.95%` with `256`-entry `log1p_lut`), total `781.9 KiB` SRAM (`3.98%` of 19 MiB chip SRAM), `requires_lpddr4_spill = false`. Generated ARM C kernel: [var_dt_ssm_spinnaker2_kernel.c](file:///d:/neuromorphic-representation-learning/results/phase-4/spinnaker2/simulation/var_dt_ssm_spinnaker2_kernel.c).
- **Intel Loihi 2 Partition (`ARCH-01`):** `7 / 128` NeuroCores (`5.47%` chip cores), peak NeuroCore SRAM `82,432 B` (`83.85%` of 96 KiB usable SRAM), total `349.08 KiB` NeuroCore SRAM; `LayerNorm(128)` and `GLU sigmoid` offloaded to on-chip Lakemont x86 management cores.
- **Spiking Activity & Packets (`ARCH-01` Seed 42):** `67.29` valid tokens/sample (`7,685.2` active input events/sample), `2,181.0` Layer 0 spikes/sample, `2,350.1` Layer 1 spikes/sample.

---

## 4. Controlled Host Latency, Throughput & Real-Time Factor (`HV-08`, `HV-11`)

Measured on Windows 11 host (`i7-12650H`, 16 logical threads; `RTX 3050 Ti Laptop GPU`, 4 GiB VRAM), mean SHD sample duration `730.5 ms` at `B=1` (`732.3 ms` at `B=64`), `100` timed `B=1` iterations and `20` `B=64` iterations ([hv08_latency_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv08_latency_report.json), [cpu_gpu_reference_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/baselines/cpu_gpu_reference_report.json)):

| Workload / Model (`HV-08`) | Host Device | $B=1$ Median $T_{\text{tok}}$ (ms) | $B=1$ Median $T_{\text{model}}$ (ms) | $B=1$ P95 $T_{\text{model}}$ (ms) | $B=1$ Median $T_{\text{e2e}}$ (ms) | $B=1$ $q_{\text{RTF,model}}$ | $B=64$ Model Throughput (samples/s) | $B=64$ E2E Throughput (samples/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `K=16 (SigmaDelta Binary)` | `cpu(t=1)` | 7.06 | **2.50** | 5.42 | **9.62** | **0.0034** | 1,846.1 | 101.3 |
| `K=16 (SigmaDelta Binary)` | `cpu(t=16)` | 12.27 | 7.06 | 10.96 | 20.15 | 0.0097 | 2,529.1 | 392.2 |
| `K=16 (SigmaDelta Binary)` | `cuda` | 23.32 | 6.04 | 13.08 | 30.83 | 0.0083 | **8,049.2** | **1,124.4** |
| `K=64 (ARCH-01 Dirac Graded8b QAT)` | `cpu(t=1)` | 18.26 | **5.92** | 12.20 | **24.58** | **0.0081** | 355.7 | 82.5 |
| `K=64 (ARCH-01 Dirac Graded8b QAT)` | `cpu(t=16)` | 34.83 | 13.97 | 20.93 | 49.42 | 0.0191 | 955.1 | 217.0 |
| `K=64 (ARCH-01 Dirac Graded8b QAT)` | `cuda` | 70.13 | 12.54 | 22.39 | 83.90 | 0.0172 | **3,231.4** | **466.0** |
| `K=64 (ARCH-02 Dirac Binary)` | `cpu(t=1)` | 19.47 | **3.48** | 7.92 | **23.39** | **0.0048** | 447.0 | 81.4 |
| `K=64 (ARCH-02 Dirac Binary)` | `cuda` | 85.97 | 6.16 | 13.77 | 94.72 | 0.0084 | **5,912.3** | **452.8** |
| `K=100 (SigmaDelta Binary)` | `cpu(t=1)` | 29.97 | **4.75** | 10.53 | **35.21** | **0.0065** | 280.1 | 71.8 |
| `K=100 (SigmaDelta Binary)` | `cuda` | 130.34 | 7.19 | 14.91 | 139.08 | 0.0098 | **3,779.9** | **306.3** |

In `HV-11` (`T_tok` excluded for pure model forward): `ARCH-01` `CPU-1T` achieves `4.70 ms` median (`q_RTF = 0.0064`), outperforming `CPU-MT` (`7.14 ms`) and `GPU-FP32` (`9.98 ms`), whereas `GPU-AMP-FP16` (`4,355.2` samples/s) and `GPU-FP32` (`4,309.0` samples/s) lead batched inference. Furthermore, **tokenization dominated historical `HV-08` host latency (`74.3%` CPU-1T / `83.6%` CUDA for `ARCH-01`; `90.8%` med / `91.4%` mean for `ARCH-02` CUDA; `60.9%–93.7%` across all `B=1` configs)** — **Superseded (Phase 4.1 `WP2.1`):** event-driven CSR tokenization lowered CPU-1T `B=1` share to `28.4%–40.1%` ([wp2-1-host-tokenization-bottleneck.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wp2-1-host-tokenization-bottleneck.md)), while CUDA still runs `_forward_vectorized`.

---

## 5. Multi-Tier Energy & Power Evidence (`HV-09`)

Recorded in [hv09_energy_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv09_energy_report.json):

| Workload | SHD Test Acc | Tier 1 Horowitz Analytical Proxy (`is_estimated=true`) | Tier 3 Host GPU `nvidia-smi` Idle / Active Power (5 reps) | Tier 3 Measured GPU Energy / Sample (Mean ± Std, 95% CI) | Tier 3 Dynamic GPU Energy / Sample | Tier 4–5 Physical Silicon |
|---|---:|---:|---:|---:|---:|---|
| `ARCH-01 (K=64 Dirac Graded8b QAT)` | 87.37% | `30.49 uJ` (`0.01 uJ` AC + `30.48 uJ` MAC) | `7.00 W` / `17.19 W` | `40.35 ± 0.54 mJ` (±`0.67 mJ`) | `23.83 mJ` | `BLOCKED` |
| `ARCH-02 (K=64 Dirac Binary)` | 89.71% | `22.98 uJ` (`2.37 uJ` AC + `20.62 uJ` MAC) | `8.88 W` / `31.03 W` | `155.14 ± 8.45 mJ` (±`10.49 mJ`) | `110.71 mJ` | `BLOCKED` |
| `K=16 (SigmaDelta Binary)` | 82.33% | `5.89 uJ` (`0.77 uJ` AC + `5.12 uJ` MAC) | `9.05 W` / `30.26 W` | `129.77 ± 4.73 mJ` (±`5.87 mJ`) | `90.99 mJ` | `BLOCKED` |

> **Methodology Notes:** (1) On laptop GPU (`RTX 3050 Ti`), power boost state transitions raised board draw from `~15.8–18.9 W` (`ARCH-01`, `~4,000–4,720` samples per 10s rep) to `~30.3–31.0 W` (`ARCH-02` & `K=16`, slower sustained rate during prolonged GPU activity). (2) Tier 1 Horowitz analytical proxies (`5.89–30.49 uJ`) reflect `45 nm` compute-only arithmetic operations and are **never** compared directly as physical silicon measurements against Tier 3 board-level telemetry.

---

## 6. Long-Sequence Stress & Cross-Modal Validation (`HV-10`, `HV-12`)

Recorded in [hv10_hv12_stress_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv10_hv12_stress_report.json):
- **`HV-10` SHD `K=128` Stress (`N = 2,264` real test samples):** FP32 baseline `81.32%`. `spinnaker2_int16` achieves `81.18%` (`-0.13 pp`, `99.84%` retention, `0` saturations, `max |A_bar| = 1.0`); `loihi2_24bit` achieves `81.40%` (`+0.09 pp`, `100.11%` retention, `0` saturations).
- **`HV-10` Numerical Drift Test (Synthetic) (`K=512`, `N = 16` synthetic sequences — numerical stability contract test, NOT real-data task accuracy):** Relative hidden-state L2 drift stays strictly bounded without exponential growth from `k=64` to `k=512` (`spinnaker2_int16`: `0.2123 -> 0.2119 -> 0.2099 -> 0.2108`; `loihi2_24bit`: `0.2123 -> 0.2119 -> 0.2099 -> 0.2108`), with logit cosine similarity `0.999996`, `0` saturations, and contraction satisfied.
- **`HV-12` Cross-Modal (SSC / DVS128):** `BLOCKED_MISSING_ARCHIVE` (raw SSC and DVS128 archives and full checkpoints absent).

---

## 7. Validation Gates Summary (`P4-HV0`–`P4-HV6`)

| Gate | Software / Fixed-Point / Analytical Status | External SDK Simulator & Physical Silicon Status | Key Governing Evidence |
|---|---|---|---|
| `P4-HV0` | `PASS` | `BLOCKED` | `env_audit.json`, 3/3 `ARCH-01` checkpoints & SHA-256 verified (`stage_a_manifest.json`) |
| `P4-HV1` | `PASS` (SW/Analytical) | `BLOCKED` | `HV-02` `r>=0.9993`, `100/100` deterministic, `16.30 KiB` SRAM, NIR 4 nodes |
| `P4-HV2` | `PASS` | `BLOCKED` (chip execution) | Min retention `99.90%`, `max |A_bar|=1.0`, `log1p_lut@256` `+0.18pp`, INT8 negative control `-8.88pp` |
| `P4-HV3` | `PASS` (SW/Analytical) | `BLOCKED` | 12/12 models (`N=2264`), `ARCH-01` SP2 `+0.09pp`, L2 `+0.10pp`, `11` SP2 / `7` L2 cores |
| `P4-HV4` | `PASS` (Tier 1–3 Host) | `BLOCKED` (Tier 4–5 Silicon) | `q_RTF_model=0.0081` (`CPU-1T`), `100` `B=1` runs, `5×10s` GPU power traces |
| `P4-HV5` | `PASS` (`HV-10`); `BLOCKED` (`HV-12`) | `BLOCKED` | `K=128` `99.84%–100.11%` retention, `K=512` bounded drift (`0.211`), `0` saturations |
| `P4-HV6` | `PASS` | — | Synthesis, co-design guidelines, and automated unittest/ruff verification complete |
