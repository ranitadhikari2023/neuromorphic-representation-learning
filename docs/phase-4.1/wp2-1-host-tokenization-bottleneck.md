# WP2.1: Removing the Host Tokenization Bottleneck

**Work Package:** WP2.1 (Wave 2 — High-Value Engineering)  
**Status:** COMPLETE  
**Primary Artifacts:**
- Implementation: [sigma_delta.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/tokenization/sigma_delta.py)
- Differential Validation: [differential_validation_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP2.1/differential_validation_report.json)
- Benchmark Summary: [wp2.1_benchmark_summary.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP2.1/wp2.1_benchmark_summary.json)
- Baseline HV-08: [hv08_latency_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP2.1/baseline/hv08_latency_report.json)
- Optimized HV-08: [hv08_latency_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP2.1/hv08/hv08_latency_report.json)
- Manifest: [wp2.1_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP2.1/wp2.1_manifest.json)

---

## 1. Original Host Tokenization Bottleneck

On the CPU-1T `B=1` host path, `SigmaDeltaTokenizer` originally consumed **70.9%–81.9%** of end-to-end latency (`T_tok = 7.624–26.301 ms` vs `T_model = 2.953–7.139 ms` in same-machine baseline HV-08 runs).

## 2. Why the Original Implementation Required Repeated Time-Step Processing

`_forward_vectorized` (and `_accumulate_step_inputs`) allocated a dense `(B, n_steps, D_tok)` float32 tensor (e.g., `(1, ~1462, 700)` ≈ 4.1 MB per sample for 730 ms SHD audio at `step_us = 500.0`), scattered events into it, and in `_forward_vectorized_l1_fast` computed a full `torch.cumsum` and `sum` over >1M elements followed by `K` Python-looped PyTorch dispatch iterations (`searchsorted`, `_quantize_emission`, `torch.where`).

## 3. Event-Driven CSR Design

`SigmaDeltaTokenizer` now defaults to `mode="event_driven"` (and routes `mode="vectorized"` on CPU to the same path), operating directly on the CSR `RawEventBatch` arrays (`t_us`, `x`, `p`, `event_counts`, `durations_us`) via NumPy C-backed primitives without allocating `(B, n_steps, D_tok)` grids:

- **L1 Pure-Integrator CSR Path (`_forward_event_driven_l1_fast`):** For `tau_r_us is None`, `norm_type == "l1"`, `use_identity_proj=True`, and `p >= 0`, events are sorted (if needed) by 500 µs micro-slice index `s = floor(t_us / step_us)`, prefix-summed in `O(N_events)`, and token emission steps are located via `np.searchsorted` over unique active step boundaries. Channel state `r_state` is updated incrementally only across the `[prev_ev : ev_end]` event slices via `np.bincount`.
- **General Event-Driven CSR Path (`_forward_event_driven_general`):** For leaky (`tau_r_us is not None`), projected (`use_identity_proj=False`), signed-polarity, or `l2`/`linf`/`per_channel` configurations, processing iterates only over active micro-slices `s`, applying exact `decay ** (s - prev_s)` across silent gaps.

Numba was evaluated but blocked on this Windows host by Application Control policy (`DLL load failed while importing _dispatcher`); the NumPy CSR implementation achieves the CPU-1T `B=1` target with zero new dependencies.

## 4. Preservation of Elapsed-Time and State Semantics

- Micro-slice binning (`floor(t_us / step_us)` clamped to `[0, n_steps - 1]` with `n_steps = min(ceil(max_dur / step_us) + 1, 4096)`), `float32` accumulation, `soft_reset` / `error_feedback` updates, `empty_trig` fallback, and `(s + 1) * step_us` output timestamps match `_forward_vectorized` bit-for-bit.
- For `B > 1` in general mode, the active-step union across the batch is traversed so batch-coupled decay/emission timing matches the reference oracle identically.

## 5. Reference Oracle Retention

The original 500 µs step-unrolled implementation (`_forward_vectorized`, `_forward_vectorized_l1_fast`, `_accumulate_step_inputs`) is preserved intact and independently callable via `mode="reference"` or `SigmaDeltaTokenizer.forward_reference(...)`, never delegating to the event-driven path.

## 6. Differential Validation Methodology

`scripts/phase4_1/validate_wp2_1_tokenizer_equivalence.py` evaluates all **2,264 SHD test samples** across all 4 HV-08 workloads (`K=16 Binary`, `K=64 ARCH-01 Graded8b QAT`, `K=64 ARCH-02 Binary`, `K=100 Binary`), checking exact `torch.equal`, shape, and dtype on `tokens`, `token_timestamps_us`, and `token_lengths`. Result: **0 mismatches across all 9,056 workload-sample evaluations**. Automated unit tests in `tests/phase4_1/test_wp2_1_event_driven_tokenizer.py` (38 cases) also verify empty sequences, single/few events, simultaneous timestamps, out-of-order events, 500 µs boundaries, partial windows, negative polarities, `tau_r_us` decay, all norms, and `max_tokens` truncation.

## 7. Before / After Latency Measurements (CPU-1T, B=1, median ms)

| Workload | Ref `T_tok` (ms) | Opt `T_tok` (ms) | Speedup | Opt `T_model` (ms) | `T_tok <= T_model` | Share (Ref -> Opt) |
|---|---:|---:|---:|---:|:---:|:---:|
| K=16 (SigmaDelta Binary) | 7.624 | 1.978 | 3.9x | 4.805 | PASS | 70.9% -> 29.7% |
| K=64 (ARCH-01 Dirac Graded8b QAT) | 19.482 | 4.042 | 4.8x | 10.164 | PASS | 71.7% -> 28.4% |
| K=64 (ARCH-02 Dirac Binary) | 17.845 | 2.536 | 7.0x | 3.821 | PASS | 81.5% -> 36.8% |
| K=100 (SigmaDelta Binary) | 26.301 | 3.056 | 8.6x | 4.408 | PASS | 81.9% -> 40.1% |

## 8. HV-08 Results

HV-08 was re-run using `scripts/phase4/run_latency_benchmarks.py --out-dir results/phase-4.1/WP2.1/hv08 --timed-iters 100` without modifying historical `results/phase-4/aggregated/hv08_latency_report.json`. All 4 workloads satisfy `T_tok <= T_model` on CPU-1T at `B=1` while producing bit-identical tokens and timestamps.

## 9. Remaining Limitations

- Host-side CPU optimization does not constitute physical neuromorphic hardware (Loihi 2 / SpiNNaker 2) validation.
- The event-driven implementation is a candidate host-side ingress design for the streaming AER roadmap, not a hardware-deployed streaming kernel.
- Non-CPU (`cuda`) inputs continue to use `_forward_vectorized` on GPU.
