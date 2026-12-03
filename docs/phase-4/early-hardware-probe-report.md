# Phase 4 Early Hardware Probe Report (`HV-02`, Gate `P4-HV1`)

**Experiment ID:** `HV-02`  
**Stage:** Early Tiny Embedding & Recurrent-Layer Hardware Probe  
**Gate:** `P4-HV1`  
**Source Data:** [hv02_early_probe_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/probes/hv02_early_probe_report.json)  
**Probe Script & Config:** [run_tiny_probe.py](file:///d:/neuromorphic-representation-learning/scripts/phase4/run_tiny_probe.py), [early_probe.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-4/probe/early_probe.yaml)  
**Generated Artifacts:** [spinnaker2_probe_binary_kernel.c](file:///d:/neuromorphic-representation-learning/results/phase-4/probes/spinnaker2_probe_binary_kernel.c), [spinnaker2_probe_graded_8bit_kernel.c](file:///d:/neuromorphic-representation-learning/results/phase-4/probes/spinnaker2_probe_graded_8bit_kernel.c)

---

## 1. Execution Status & Platform Separation

- **Bit-Accurate Software & Analytical Probes:** `EXECUTED` (`256` stratified SHD test samples + `100` repeated single-sample stability runs per variant).
- **External SDK Simulators (`lava`, `py-spinnaker2`, `brian2`):** `BLOCKED` — not installed in `.venv` (`simulator_sdk_available: false`).
- **Physical Neuromorphic Chips (Loihi 2 / SpiNNaker2):** `BLOCKED` — awaiting INRC / SpiNNcloud access (`physical_board_available: false`).

---

## 2. Compact Probe Architecture & Memory Footprint

Both probes use a compact 1-layer `VariableDtSpikingSSM` (`input_dim=64`, `d_model=32`, `state_dim=16`, `num_layers=1`, `Dirac` discretization, Mode B `sequential_reset`, STE QAT `INT8w/INT16s`, `K=32` calibrated threshold `238.7890625`, `64`-entry `log1p_lut`):

- **Parameter Count:** `7,108` (`7,284 B` weights + `128 B` dynamic state = `7.24 KiB` core tensor footprint).
- **Analytical Data SRAM (incl. LUT + buffers + routing):** `16,692 B` (`16.30 KiB`) -> **`fits_single_spinnaker2_core: true`** (`0.084%` of SpiNNaker2 19 MiB chip SRAM).
- **SpiNNaker2 4-Core Partition:** `4 / 153` ARM cores (`2.61%`), peak core SRAM `23,968 B` (`21.67%`), zero LPDDR4 spill.
- **Loihi 2 4-NeuroCore Partition:** `4 / 128` NeuroCores (`3.13%`), peak NeuroCore SRAM `5,248 B` (`5.34%`); `LayerNorm` & `GLU` mapped cleanly to Lakemont x86 cores.
- **Stock NIR v1.0.8 Audit:** `4` static nodes supported (`Input`, `Affine(encoder)`, `Affine(classifier)`, `Output`); custom continuous-time `exp(A * dt_k)`, `LayerNorm`, `GLU`, and `sequential_reset` require native SpiNNaker2 ARM C / Loihi 2 microcode kernels.

---

## 3. Probe Fidelity, Determinism & Spike-Count Alignment (`N = 256`, 100 Repeated Runs)

| Output Mode | Platform Contract | FP32 Acc | Fixed-Point Acc | $\Delta$ Acc (pp) | Retention | Pred Agree | Spike Corr ($r$) | Sat Events | 100-Run Deterministic | SW Step (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `binary` | `spinnaker2_int16` | 64.84% | 64.45% | -0.39 | 99.40% | 92.97% | 0.9995 | 0 | `true` | 3.16 |
| `binary` | `loihi2_24bit` | 64.84% | 64.06% | -0.78 | 98.80% | 93.36% | 0.9995 | 0 | `true` | 4.28 |
| `graded_8bit` | `spinnaker2_int16` | 76.95% | 74.22% | -2.73 | 96.45% | 96.09% | 0.9993 | 2 | `true` | 3.98 |
| `graded_8bit` | `loihi2_24bit` | 76.95% | 74.22% | -2.73 | 96.45% | 96.09% | 0.9993 | 2 | `true` | 5.32 |

**Diagnostic Takeaways:**
1. Both `binary` and `graded_8bit` probes exhibit near-unity spike-count correlation (`r >= 0.9993`) and **100/100 exact determinism** across repeated runs, satisfying the Gate `P4-HV1` software & mapping criteria within the proposed `<= 3.0 pp` tiny-probe bound (`-0.39` to `-2.73 pp`).
2. `graded_8bit` gains `+12.11 pp` FP32 accuracy (`76.95%` vs `64.84%`) over `binary` on the compact 1-layer model, while incurring only `2` saturation events across `256` samples and zero hardware compilation warnings in static checks.
3. Physical `P4-HV1` silicon/SDK probe confirmation remains `BLOCKED` pending `lava-loihi` / `py-spinnaker2` toolchain provisioning.
