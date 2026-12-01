# Phase 1 Experimental Protocol

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 1 — Baselines and Metrics  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  

---

## 1. Fair Comparison Principles

Every baseline comparison in Phase 1 records and controls:
- **Dataset & deterministic split:** Stratified 90/10 train/validation split (`seed=42`) preserving official test splits (`SHD`: 7,340 / 816 / 2,264; `sMNIST`: 54,001 / 5,999 / 10,000). Validation metrics (`best_val_accuracy`) are strictly separated from held-out test metrics (`test_metrics`).
- **Input representation:** Explicitly documented per dataset (`ToFrame(n_time_bins=100, normalize="binary")` for SHD; normalized pixel sequences for sMNIST; `rate_bernoulli` vs. `direct_spikes` for `RateCodedSNN`).
  - **SHD Phase 1 Control Limitation:** `ToFrame(100, normalize="binary")` is a fixed-window control baseline that discards sub-window ($\mu\text{s}$) spike timing; it must never be substituted silently for native raw SHD events in Phase 2.
- **Training configuration:** Optimizer (`AdamW`), learning rate (`1e-3`, or `5e-4` for Transformer), weight decay (`1e-4`), gradient clipping (`1.0`), batch size (`32` on SHD, `64` on sMNIST), epoch count, and checkpoint selection (`best_validation_accuracy`).
- **Multi-seed protocol:** Minimum 3 random seeds (`[42, 43, 44]`) reporting mean and standard deviation.
- **Hardware & tracking:** Executed inside `.venv` (`Python 3.10.0`, `PyTorch 2.6.0+cu124`, `CUDA 12.4`, `RTX 3050 Ti Laptop GPU 4 GB VRAM`), logged locally via MLflow (`MLFLOW_ALLOW_FILE_STORE=true`, `file:///D:/neuromorphic-representation-learning/mlruns`), with `config.resolved.yaml`, `requirements-lock.txt`, Git SHA, hardware info, and checkpoints archived per run.

For Phase 2 tokenizer comparisons, see [Phase 2 Benchmark Protocol](file:///d:/neuromorphic-representation-learning/docs/phase-2/benchmark-protocol.md) and [benchmark_protocol.yaml](file:///d:/neuromorphic-representation-learning/configs/phase-2/benchmark_protocol.yaml).

---

## 2. Reproduction Classification Taxonomy

All Phase 1 experiments are classified strictly under one of four labels:
1. **Exact reproduction** — Matches published architecture, dataset split, preprocessing, hyperparameters, and training schedule.
2. **Protocol-adjusted reproduction** — Uses the published model/algorithm under adjusted batch size, epoch budget, or hardware-constrained dimensions (e.g., 4 GB VRAM).
3. **Reference implementation adaptation** — Adapts an official external codebase (`shenshuaijie/SDN`) into our unified framework interface while preserving core mathematical operators.
4. **New baseline experiment** — Controlled baseline built within our unified framework for cross-family comparison under matched Phase 1 protocols.

No protocol-adjusted experiment or new baseline is represented as an exact paper reproduction.
