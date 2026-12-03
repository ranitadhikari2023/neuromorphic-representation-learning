# WP1 Report — Variable-$\Delta t$ Mathematical Infrastructure & Gate G1 Verification

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 3 — Stream 2 (WP1)  
**Date:** 2026-12-03  
**Gate:** **G1 — Variable-$\Delta t$ Validity (`PASSED`)**  
**Verification Artifact:** [wp1_gate_g1_equivalence.json](file:///d:/neuromorphic-representation-learning/results/phase-3/manifests/wp1_gate_g1_equivalence.json)

---

## 1. Scientific Objective & Research Question

WP1 resolves the principal Phase 2 architectural limitation: `TokenizedSequenceClassifier` previously discarded `TokenizationOutput.token_timestamps_us` and `sample_durations_us`, forcing downstream LTI sequence backbones to treat asynchronous event tokens as uniformly spaced steps.

**Research Question (RQ-P3.1 / H1 & H2):** How should microsecond inter-token intervals $\Delta t_k$, edge-case clamping, padding-state freezing, time normalization, and parallel/sequential continuous-time recurrences be standardized so irregular event streams flow accurately and stably into downstream SSMs?

---

## 2. Mathematical Formulation

Given valid timestamps $t_{b,k} = \text{token\_timestamps\_us}[b, k]$ and valid lengths $K_b = \text{token\_lengths}[b]$:

1. **Inter-Token Intervals ($\mu\text{s}$):**
   - Configurable first step `initial_dt_mode`:
     - `"onset"` (primary): $\Delta t_{b,0} = \max(t_{b,0}, \Delta t_{\min})$
     - `"reference"` (WP1 ablation): $\Delta t_{b,0} = \Delta t_{\text{ref}}^{(\mu\text{s})} = 10{,}000\,\mu\text{s}$
   - Subsequent steps ($k \ge 1$): $\Delta t_{b,k} = t_{b,k} - t_{b,k-1}$.
   - Safe clamping on valid positions $m_{b,k} = \mathbb{I}[k < \max(1, K_b)]$:
     $$\Delta t_{b,k}^{\text{clamped}} = \operatorname{clip}(\Delta t_{b,k},\ \Delta t_{\min} = 1.0\,\mu\text{s},\ \Delta t_{\max} = 2{,}000{,}000.0\,\mu\text{s})$$
   - Seconds & normalized time ($\Delta t_{\text{ref}} = 0.01\,\text{s}$):
     $$\Delta t_{b,k}^{(s)} = 10^{-6}\Delta t_{b,k}^{\text{clamped}}, \qquad \widetilde{\Delta t}_{b,k} = \frac{\Delta t_{b,k}^{(s)}}{\Delta t_{\text{ref}}}$$

2. **Identity-Freeze Padding Rule:**
   For padded steps ($m_{b,k} = 0$), enforce:
   $$\bar{A}_{b,k,p} = 1 + 0j, \qquad (\bar{B}u)_{b,k,p} = 0 + 0j$$
   so $h_{b,k} = h_{b,K_b-1}$ for all $k \ge K_b$ without decaying the valid terminal state.

3. **Stable Continuous-Time Eigenvalues & Discretization (FP32 / Complex64):**
   $$\lambda_p = -\exp(\text{log\_lambda\_neg\_real}_p) + j\,\lambda_{\text{imag},p}, \qquad \operatorname{Re}(\lambda_p) < 0$$
   All exponential and division operations execute inside `torch.amp.autocast("cuda", enabled=False)` in FP32/Complex64:
   - **ZOH:** $\bar{A}_{k,p} = \exp(\lambda_p \Delta t_{k,p})$, $\bar{B}_{k,p} = \frac{\bar{A}_{k,p}-1}{\lambda_p} B_p$ with first-order Taylor fallback $\Delta t_{k,p}(1 + \frac{1}{2}\lambda_p \Delta t_{k,p})$ for $|\lambda_p \Delta t_{k,p}| < 10^{-5}$.
   - **Dirac Impulse:** $\bar{A}_{k,p} = \exp(\lambda_p \Delta t_{k,p})$, $\bar{B}_{k,p} = B_p$.
   - **Bilinear (Tustin):** $\bar{A}_{k,p} = \frac{1 + \frac{1}{2}\lambda_p \Delta t_{k,p}}{1 - \frac{1}{2}\lambda_p \Delta t_{k,p}}$, $\bar{B}_{k,p} = \frac{\Delta t_{k,p}}{1 - \frac{1}{2}\lambda_p \Delta t_{k,p}} B_p$.
   - **Fixed-Point Euler (Stabilized):** Magnitude decay $\operatorname{clip}(1 + \operatorname{Re}(\lambda_p)\Delta t_{k,p}, 0, 1)$ paired with unit-circle phase rotation and bounded effective step $\min(\Delta t_{k,p}, |\operatorname{Re}(\lambda_p)|^{-1})$.

4. **Log-Interval Feature Projection (Group 3 Controls):**
   $$\phi(\Delta t_k) = \log(1 + \Delta t_k^{\text{ms}})$$

---

## 3. Implemented Modules & Interface Updates

- [variable_dt_dynamics.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/variable_dt_dynamics.py): `DeltaTInfo`, `build_valid_mask`, `extract_inter_token_intervals` (`true_delta_t`, `constant_mean_delta_t`, `shuffled_delta_t`, `uniform_reference`, `time_scaled`), `apply_padding_state_freeze`, `variable_dt_parallel_scan`, `variable_dt_sequential_recurrence`, `check_ssm_numerical_stability`.
- [dt_discretization.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/dt_discretization.py): `parameterize_stable_eigenvalues`, `compute_discretization_factors`.
- [time_features.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/time_features.py): `compute_log_dt_feature`, `LogDeltaTInputProjector`.
- Backward-compatible pipeline updates:
  - [base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/base.py): added `supports_timestamps: bool = False`.
  - [tokenized_pipeline.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/tokenized_pipeline.py), [embeddings.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/embeddings.py), [latency.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/latency.py): route `token_timestamps_us` and `sample_durations_us` when `supports_timestamps == True` while leaving Phase 1/2 call paths unchanged.
  - [reproducibility.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/utils/reproducibility.py) & [trainer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/training/trainer.py): added optional `learning_rule` run-ID tag and Phase 3 MLflow metadata fields.

---

## 4. Quantitative Verification & Gate G1 Results

Executed [verify_dt_equivalence.py](file:///d:/neuromorphic-representation-learning/scripts/phase3/verify_dt_equivalence.py) (`B=8, K_max=128, P=64, H=128` with duplicate timestamps `dt=0` and `1.5 s` silent gaps) and WP1 unit tests ([test_dt_extraction.py](file:///d:/neuromorphic-representation-learning/tests/phase3/test_dt_extraction.py), [test_variable_dt_scan.py](file:///d:/neuromorphic-representation-learning/tests/phase3/test_variable_dt_scan.py)):

| Device | Discretization | Max Abs Diff (`complex64`) | Max Abs Diff (`complex128`) | Seq Padding Drift | Par Padding Drift | Finite Grads | Status |
|---|---|---:|---:|---:|---:|---|---|
| CPU | `zoh` | `4.92e-7` | `1.35e-15` | `0.0` | `4.77e-7` | Yes | **PASS** |
| CPU | `dirac` | `7.18e-7` | `1.78e-15` | `0.0` | `5.96e-7` | Yes | **PASS** |
| CPU | `bilinear` | `2.25e-6` | `3.88e-15` | `0.0` | `1.44e-6` | — | **PASS** |
| CPU | `euler` | `7.25e-7` | `9.93e-16` | `0.0` | `8.60e-7` | — | **PASS** |
| CUDA | `zoh` | `4.92e-7` | `8.88e-16` | `0.0` | `3.21e-7` | Yes | **PASS** |
| CUDA | `dirac` | `9.54e-7` | `1.78e-15` | `0.0` | `7.15e-7` | Yes | **PASS** |
| CUDA | `bilinear` | `1.35e-6` | `1.94e-15` | `0.0` | `9.50e-7` | — | **PASS** |
| CUDA | `euler` | `5.33e-7` | `1.26e-15` | `0.0` | `5.33e-7` | — | **PASS** |

- **WP1 Unit Tests:** `6 / 6` passed in `1.740s`.
- **Gate G1 Decision:** **PASSED** (`max_abs_diff < 1e-4` across all 4 discretizations on CPU and CUDA, exact `0.0` sequential padding drift, finite gradients, contractive $|\bar A| \le 1.0$).

---

## 5. Limitations & Next Research Decision

- The `1.44e-6` parallel-scan padding discrepancy vs. `0.0` sequential padding drift in `bilinear` arises from different Kogge-Stone floating-point associativity trees in `complex64` (verified `~10^-15` in `complex128`).
- Proceed to **WP2**: implement `TimeConditionedS5`, `VariableDtSpikingSSM`, `spiking_resets.py`, and Group 3 `log_dt` controls.
