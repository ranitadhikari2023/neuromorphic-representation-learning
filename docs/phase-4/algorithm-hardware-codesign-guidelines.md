# Algorithm–Hardware Co-Design Guidelines (`RQ-HV5`, `RQ-HV6`)

**Derived From:** Phase 4 Pre-Silicon Validation Evidence (`HV-01`–`HV-11`)  
**Last Verified Date:** 2026-12-22 | **Canonical Status:** [PROJECT_PHASE_STATUS.md](file:///d:/neuromorphic-representation-learning/PROJECT_PHASE_STATUS.md)  
**Target Platforms:** Intel Loihi 2 (event-driven NeuroCores + Lakemont x86) & SpiNNaker2 (ARM M4F cores + MAC array + Hardware `Exp` unit)  
**Supporting Data:** [stage_b_fidelity_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/stage_b_fidelity_report.json), [hv04_hv05_full_deployment_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv04_hv05_full_deployment_report.json), [hv08_latency_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv08_latency_report.json)

---

## 1. Ten Quantitative Co-Design Rules for Variable-$\Delta t$ Spiking SSMs

1. **Enforce Asymmetric Mixed-Precision (`INT8` Weights / $\ge 16$-Bit Recurrent State & Decay):**  
   Uniform `INT8` weights + `INT8` states + `8`-bit decay (`HV-03`) degrades Dirac complex-state accuracy by `-8.88 pp` (`78.49%` vs `87.37%`) and inflates hidden-state L2 error to `0.3601`. Raising recurrent state and decay precision to `INT16` (`SpiNNaker2`) or `24-bit` (`Loihi 2`) restores `100.20%` FP32 retention (`87.54%`) across all `2,264` SHD test samples with `0` saturations.

2. **Pair Dirac Discretization with `QAT` (`ARCH-01`) vs. ZOH (`ARCH-01-ZOH`) Deliberately:**  
   Dirac (`ARCH-01`) responds sharply to state quantization unless trained quantization-aware, whereas ZOH low-pass smooths inputs and naturally exhibits `5x` lower hidden-state relative L2 perturbation (`0.0326` vs `0.1613`). When deploying Dirac on integer hardware, train with STE QAT (`INT8w/INT16s`); when training capacity is limited and graded payloads are tolerated, ZOH offers higher intrinsic post-training robustness (`87.68%`, `99.90%` retention without QAT).

3. **Use `log1p`-Spaced Decay LUTs or Hardware `Exp` — Never Uniform $\Delta t$ LUTs or Bit-Shift Decay:**  
   SHD inter-token $\Delta t_k$ spans microsecond bursts and multi-millisecond silences. In `HV-07`:
   - `log1p_lut` ($N=128$ or $N=256$ entries, `32–64 KiB`) achieves `88.34%` / `87.54%` (`101.11%` / `100.20%` retention) at `0.41 us/token`.
   - `uniform_lut@256` drops `-62.46 pp` (`24.91%`) due to sub-millisecond resolution starvation.
   - `radix2_shift` drops `-31.98 pp` (`55.39%`).
   On SpiNNaker2, prefer the native hardware `Exp` unit (`0 KiB` LUT overhead, `50.69%` peak core SRAM vs `63.95%` with 256-entry LUT).

4. **Strictly Enforce Eigenvalue Contraction ($\max |\bar{A}(\Delta t)| \le 1.0$) on Quantized Decays:**  
   Guaranteeing $\text{Re}(\lambda) < 0$ prior to LUT/fixed-point rounding and clamping $|\bar{A}| \le 1.0$ yields **zero overflow/saturation events** across `K=64`, `K=128` (`N=2,264`, `99.84%–100.11%` retention), and `K=512` stress sequences (`bounded` relative state L2 `~0.211` from $k=64$ to $k=512$).

5. **Eliminate Host `LayerNorm` & `GLU` Offload via Integer `INT32` Standardization + `16`-Segment PWL Sigmoid:**  
   In `HV-07` non-spiking ablations, replacing FP32 host `LayerNorm` with exact integer `fixed_point_int32` mean/variance standardization and `GLU sigmoid` with `pwl_16seg` preserves **`87.54%`** accuracy (`100.20%` retention, zero accuracy loss) and runs self-contained on SpiNNaker2 ARM cores without NoC offload roundtrips. Conversely, naively folding dynamic LayerNorm stats (`static_affine_folded`) collapses accuracy (`27.47%`) and must not be applied post-hoc.

6. **Trade `graded_8bit` Payload Richness Against `binary` Event Rate & NoC Bandwidth (`HV-04`, `HV-05`, `HV-09`):**  
   - `ARCH-01` (`graded_8bit + QAT`) transmits graded 8-bit event payloads (`62,824 B/sample` estimated NoC traffic, `2,181` Layer 0 + `2,350` Layer 1 spikes/sample), achieving higher accuracy at compact depths (`+12.11 pp` over binary on the 1-layer tiny probe `HV-02`).
   - `ARCH-02` (`binary`) eliminates payload bitwidth (`55,854 B/sample`, `-11.1%` NoC traffic) and reduces Tier 1 analytical Horowitz compute energy from `30.49 uJ` to `22.98 uJ` (`-24.6%`), while matching full-depth SHD accuracy (`87.59%` FP32, `87.96%` `INT16`).

7. **Co-Design Token Budget $K$ to the Latency-Accuracy-SRAM Pareto Frontier:**  
   Reducing budget from $K=100 \rightarrow 64 \rightarrow 16$ scales `CPU-1T` end-to-end $B=1$ latency from `35.21 ms -> 24.58 ms -> 9.62 ms` (`3.66x` speedup) and Tier 1 Horowitz energy from `30.49 uJ` (`K=64`) to `5.89 uJ` (`K=16`, `-80.7%`), at `-5.04 pp` SHD accuracy (`87.37%` -> `82.33%`). Choose `K=64` as default and `K=16` for ultra-low-latency / ultra-low-energy event detection.

8. **Offload Frontend `SigmaDelta` Tokenization from Host CPU/GPU (`HV-08`, Updated Post-`WP2.1`):**  
   In historical `HV-08` (step-unrolled `_forward_vectorized`, `B=1`), `SigmaDelta` tokenization consumed `74.3%` (`18.26/24.58 ms`, CPU-1T) and `83.6%` (`70.13/83.90 ms`, CUDA) for `ARCH-01`, `90.8%` median / `91.4%` mean (`85.97/94.72 ms`) for `ARCH-02` CUDA, and `60.9%–93.7%` across all `HV-08` `B=1` configs. **Superseded (Phase 4.1 `WP2.1`):** Event-driven CSR `SigmaDeltaTokenizer` ([wp2-1-host-tokenization-bottleneck.md](file:///d:/neuromorphic-representation-learning/docs/phase-4.1/wp2-1-host-tokenization-bottleneck.md)) reduced CPU-1T `B=1` share from `70.9%–81.9%` down to **`28.4%–40.1%`** (`3.9×–8.6×` speedup); CUDA still runs `_forward_vectorized`. For physical hardware deployments, delta-thresholding should still execute at the AER sensor interface or dedicated ingress core rather than on a host CPU/GPU.

9. **Match Execution Device to Batch Regime ($B=1$ Single-Core vs. $B=64$ GPU):**  
   At $B=1$ streaming latency (`HV-08`, `HV-11`), single-thread `CPU-1T` (`4.70–5.92 ms` model forward, `q_RTF = 0.0064–0.0081`) consistently beats both 16-thread `CPU-MT` (`7.14–13.97 ms`) and `RTX 3050 Ti GPU` (`9.98–12.54 ms`) by eliminating OpenMP barrier and CUDA kernel-launch overheads. GPUs become optimal only for batched throughput ($B=64$: `3,231–8,049` model samples/s).

10. **Partition Wide Layers Along Channels Within Chip SRAM Budgets (`HV-04`, `HV-05`):**  
    Tiling `VariableDtSpikingSSM` (`d_model=128`, `state_dim=64`, `2` layers) across **11 SpiNNaker2 ARM cores** (`7.19%` of chip, peak `50.69%` DTCM) or **7 Loihi 2 NeuroCores** (`5.47%` of chip, peak `83.85%` SRAM) eliminates off-chip DRAM (`LPDDR4`) spill entirely, fitting comfortably on a **single neuromorphic chip**.

---

## 2. Platform-Specific Engineering Blueprint

| Architectural Component | Intel Loihi 2 Allocation | SpiNNaker2 Allocation |
|---|---|---|
| `SigmaDelta` / `GradedSigmaDelta` | Ingress spike generator / host AER | Ingress ARM core / DVS AER interface (`theta = 114.1015625` at `K=64`) |
| `Encoder (700 -> 128)` | Fan-in split across `2` NeuroCores (16-bit signed graded payloads) | `2` MAC array / ARM cores (`64` ch/core tile, INT8 weights) |
| `SSM State & Decay (Layer 0, 1)` | Microcoded 24-bit complex compartment + `log1p_lut@128/256` | `2` ARM M4F cores/layer + hardware `Exp` unit (or `log1p_lut@128`) in `INT16` state |
| `LayerNorm` & `Conv1d + GLU` | Offloaded to on-chip Lakemont x86 (`fixed_point_int32` + `pwl_16seg`) | Dedicated ARM M4F mixer core per layer (`fixed_point_int32` + `pwl_16seg`) |
| `Mean Pool + Readout (128 -> 20)` | Final NeuroCore (`classifier` affine) | Single ARM M4F readout core (`Q15` accumulator) |
