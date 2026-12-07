# WP2.3 Experimental Protocol — Gate G3 Matched Architectures

**Work Package:** WP2.3 (Wave 2 — High-Value Engineering)  
**Status:** FROZEN PRIOR TO TRAINING  
**Date:** 2026-12-08

---

## 1. Research Question & Pre-Registered Decision Rule

**Question:** Does the observed performance difference between e-prop (`66.53% ± 0.67%` on `ALIF K=64`) and supervised SG-BPTT (`80.04%–87.66%` on `VariableDtSpikingSSM`) in Gate G3 arise from the learning rule itself, or from differences in the underlying neural architectures?

**Pre-Registered Gate G3 Decision Rule (Control A):**
Let $\Delta_{\text{pp}} = |\text{mean\_acc}_{\text{e-prop}} - \text{mean\_acc}_{\text{SG-BPTT}}|$ on the matched 1-layer ALIF RNN (`35,476` params, `ALIF K=64`, seeds `42, 43, 44`):
- **Case 1 ($\Delta_{\text{pp}} \le 2.0\text{ pp}$):** The earlier gap is substantially explained by architecture differences; H4 must be reconsidered and reworded to reflect matched-architecture parity.
- **Case 2 ($\Delta_{\text{pp}} > 2.0\text{ pp}$):** The architectural confound has been removed and the SG-BPTT advantage persists on the matched ALIF RNN; H4's conclusion regarding supervised parity remains supported under controlled architecture.

---

## 2. Frozen Training & Evaluation Matrix

| Experiment | Model / Topology | Learning Rule | Tokenizer & Cache | Params | Seeds |
|---|---|---|---|---:|---|
| **Reference** | `EPropSpikingSequenceModel` (1-layer ALIF RNN, `d_model=128`, `use_recurrent=True`) | e-prop (`symmetric`) | `alif` K=64 (`shd_alif_k64_s{42,43,44}.pt`) | 35,476 | 42, 43, 44 (existing) |
| **Control A** | `EPropSpikingSequenceModel` (exact same 1-layer ALIF RNN) | **SG-BPTT** (`surrogate_piecewise_derivative`) | `alif` K=64 (`shd_alif_k64_s{42,43,44}.pt`) | 35,476 | 42, 43, 44 |
| **Control B1** | `TemporalSpikingPCN` (`d_model=128`, `k_settle=10`, ReLU) | **SG-BPTT** | `sigma_delta` K=16 (`shd_sigma_delta_k16_s42.pt`) | 92,180 | 42, 43, 44 |
| **Control B2** | `BinarySpikingPCN` (`d_model=128`, `k_settle=10`, binary spike `vth=0.5`) | **SG-BPTT** (`surrogate_piecewise_derivative`) | `sigma_delta` K=16 (`shd_sigma_delta_k16_s42.pt`) | 92,180 | 42, 43, 44 |

---

## 3. Shared Hyperparameters & Evaluation Conditions

- **Dataset:** SHD (`data/shd`), official speaker-held-out test split (`2,264` samples), stratified `val_fraction=0.1` (`seed=42`).
- **Batch Size:** `32` (train), `64` (val/test).
- **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-4)`.
- **Loss:** `nn.CrossEntropyLoss()`.
- **Epochs:** `12` (matching `run_learning_rule_benchmarks.py`).
- **Checkpoint Selection:** Best validation accuracy across epochs; final test accuracy evaluated once on the selected best-validation checkpoint.
- **Metrics:** Mean ± sample standard deviation (`ddof=1`) across seeds `42, 43, 44`, plus per-seed paired differences.
