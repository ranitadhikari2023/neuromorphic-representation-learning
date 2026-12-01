# Phase 1 Plan & Environment Verification Report

**Project:** Neuromorphic Representation Learning  
**Phase:** Phase 1 — Baseline Implementation and Benchmarking Framework (Weeks 4–8)  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Workspace:** `D:\neuromorphic-representation-learning`

---

## 1. Stage 1 Environment Verification Report

Executed inside the existing Phase 0 virtual environment (`D:\neuromorphic-representation-learning\.venv\Scripts\python.exe`):

| Verification Check | Observed Result | Notes |
|---|---|---|
| Python Runtime | `Python 3.10.0` | Verified inside `.venv`; matches Phase 0 fallback runtime |
| PyTorch & CUDA | `torch 2.6.0+cu124`, `torch.cuda.is_available() == True`, `CUDA 12.4` | Verified on `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (4096 MiB VRAM) |
| Core Scientific Stack | `numpy 2.2.6`, `scipy 1.15.3`, `pandas 2.3.3`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `scikit-learn 1.7.2` | All imported cleanly via `scripts/check_environment.py` |
| Neuromorphic & Benchmarking Stack | `snntorch 1.0.0`, `tonic 1.7.0`, `nir 1.0.8`, `nirtorch 2.6`, `neurobench 2.4.0` | All imported cleanly; NeuroBench `Benchmark`, `SNNTorchModel`, `TorchModel`, and metric APIs inspected |
| Tracking & Config Stack | `mlflow 3.18.0`, `PyYAML 6.0.4`, `pydantic 2.14.4`, `python-dotenv 1.2.4` | Verified cleanly |
| Phase 0 QA Suite | `5/5` tests passed (`Ran 5 tests in 0.906s`) | Executed via `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v` |
| Disk Free Space | `D:\` `179.14 GiB` free; `C:\` `18.00 GiB` free | All datasets, checkpoints, and MLflow logs must stay on `D:\` |
| Linters & Type Checkers | `ruff 0.17.6`, `mypy 2.4.1` | `ruff` verified with `0` errors after Phase 1 audit cleanup; `mypy` (`mypyc` C-extension DLL) is blocked by local Windows Application Control policy during Phase 1 update audit |

### Identified Package / API Incompatibilities

1. **`pytest 9.2.0` on `Python 3.10.0` (`INTERNALERROR`):** Running `python -m pytest` fails during `pytest_sessionstart` with `AttributeError: 'NodeId' object has no attribute '_str_cache'` inside `_pytest/nodeid.py` because `pytest 9.2.0` decorates `NodeId` with `@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)` and uses `dataclasses.field(default=None, init=False)` — a pattern affected by a known stdlib `dataclasses` bug in `Python 3.10.0` (resolved in `3.10.1+`). **Mitigation:** Keep `unittest`-compatible test classes across `tests/` and execute the full QA suite with `python -m unittest discover -s tests -p "test_*.py" -v` without mutating the verified `.venv` packages.
2. **JupyterLab `_zmq` DLL Host Restriction:** Preserved from Phase 0; all Phase 1 workflows run as modular Python modules and CLI scripts.
3. **NeuroBench 2.4.0 Layer Coverage:** Inspection of `neurobench.blocks.layer.SUPPORTED_LAYERS` and `single_layer_MACs` confirms native hook support for `nn.Linear`, `nn.Conv1d/2d/3d`, `nn.RNNBase` (`GRU`, `LSTM`, `RNN`), and `nn.RNNCellBase`. Custom attention (`nn.MultiheadAttention`) and FFT/scan SSM blocks (`S5`, `SS4D`) are not covered natively by `SUPPORTED_LAYERS` and require explicit documented custom SynOps/MAC accounting alongside NeuroBench metrics.
4. **Missing `einops` in Core `.venv`:** Candidate Spiking SSM repo `shenshuaijie/SDN` imports `einops`. Rather than modifying `.venv` unnecessarily, our adapter replaces `einops.rearrange`/`repeat` with standard PyTorch tensor operations and verifies numerical equivalence.
5. **Phase 1 Audit Resolutions (2026-12-01):**
   - Fixed `load_config` / `save_resolved_config` so `config.resolved.yaml` artifacts no longer retain broken relative `base_config` paths when reloaded by `evaluate_baseline.py` or `run_benchmark.py`.
   - Fixed `benchmark_runner.py` SynOps aggregation so per-layer and component breakdowns are sample-weighted across all test batches rather than overwritten by the final batch.
   - Separated front-end (`encoder` / `input_proj`), downstream backbone, and head operations (`synops.py`, `energy.py`) and added Phase 2 evaluation interfaces (`embeddings.py`, `tokens.py`) without altering historical Phase 1 benchmark outputs.

---

## 2. Phase 1 Staged Execution Plan

1. **Stage 1 — Environment Verification:** Complete (this report + Phase 0 QA preservation).
2. **Stage 2 — Dataset Pipeline:** Implement common dataset interface (`BaseSequenceDataset`, `SequenceDataModule`, `DatasetMetadata`), manifests, checksums, and loaders starting with Sequential MNIST, SHD, N-MNIST, DVS Gesture, plus LRA/SSC/SpeechCommands/Language extension points.
3. **Stage 3 — ANN Baselines:** Implement `GRUBaseline`, `TransformerBaseline`, and `S5Baseline` (with pure-PyTorch S5 compatibility verification).
4. **Stage 4 — Rate-Coded SNN Baseline:** Implement `RateCodedSNN` using `snnTorch` (`snn.Leaky`, surrogate gradient, documented rate-coding input encoder, full spike recording).
5. **Stage 5 — Spiking SSM Investigation:** Audit `Binary-S4D`, `SpikingSSMs` (`shenshuaijie/SDN`), `SPikE-SSM`, and `P-SpikeSSM` (`NeuroCompLab-psu/PSpikeSSMs`); build verified adapter for `SpikingSSMs` (`SS4D` + `SDNNeuron` / `BPTTNueron`).
6. **Stage 6 — Unified Benchmark & MLflow:** Implement accuracy, latency/throughput, spike sparsity, SynOps, estimated/measured energy guardrails, memory footprint, quantization sensitivity, and NeuroBench 2.4.0 adapter + MLflow tracking.
7. **Stage 7 — Controlled Baseline Experiments:** Execute pilot runs followed by 3-seed comparisons (`seeds: [42, 43, 44]`) on Sequential MNIST and SHD (plus additional datasets as verified).
8. **Stage 8 — Final Verification & Reporting:** Run full unit/integration tests, verify MLflow and checkpoints, complete all 7 `docs/phase-1/` deliverables, and prepare the Phase 2 handoff.
