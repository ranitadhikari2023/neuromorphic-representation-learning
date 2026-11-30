# Phase 1 Completion Report — Baseline Implementation and Benchmarking Framework

**Project:** Neuromorphic Representation Learning  
**Research Leads:** Dr Oliver Rhodes and Dr Luca Peres  
**Phase:** Phase 1 — Baselines and Metrics (Weeks 4–8)  
**Report Date:** 2026-11-30  
**Workspace:** `D:\neuromorphic-representation-learning`  

---

## 1. Executive Summary

Phase 1 established the reproducible dataset pipelines, reference baseline architectures (conventional ANNs, rate-coded `snnTorch` SNN, and adapted `SpikingSSMs`), unified evaluation and NeuroBench 2.4.0 benchmarking harness, local MLflow experiment tracking, and multi-seed experimental baselines prior to introducing novel Phase 2 spatio-temporal tokenizers.

- **Verified Dataset Infrastructure:** Implemented unified dataset interfaces and manifests ([base.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/data/base.py)), downloaded and checksum-verified **Sequential MNIST** (`54,001 / 5,999 / 10,000`, `T=784`) and **Spiking Heidelberg Digits (SHD)** (`7,340 / 816 / 2,264`, `T=100` binary frames), and implemented documented loaders for N-MNIST, DVS128 Gesture, LRA sCIFAR, LRA ListOps, SSC, and a character-level language extension point.
- **Verified Multi-Seed Baselines (`seeds = [42, 43, 44]`):**
  - On **SHD** (`15` full multi-seed runs, `12` epochs each on `RTX 3050 Ti`): `TransformerBaseline` achieved `86.26% ± 1.54%` (`1.91 ms` latency, `116.59 µJ` est.), `S5Baseline` achieved `84.14% ± 1.61%` (`71.37 µJ` est.), `SpikingSSMBaseline` (`SDN-SS4D`) achieved `80.68% ± 2.08%` (`76.39%` spike sparsity, `57.81 µJ` est.), `GRUBaseline` achieved `78.09% ± 1.80%` (`191.49 µJ` est.), and `RateCodedSNN` (`snnTorch` LIF, `direct_spikes`) achieved `73.48% ± 1.35%` (`75.80%` spike sparsity, `1.34M` ACs, `0` MACs, `1.21 µJ` est.).
  - On **Sequential MNIST** (`T=784`, explicitly documented `6,000 / 1,000 / 2,000` pilot split, `9` multi-seed runs, `8` epochs each): `S5Baseline` achieved `94.02% ± 0.54%` and `SpikingSSMBaseline` achieved `90.30% ± 0.84%` (`74.92%` spike sparsity), whereas `GRUBaseline` degraded to `36.93% ± 6.66%` (`40.61 ms` latency) — empirically illustrating long-horizon RNN degradation motivating Hypothesis H3.
- **Standardized Metrics, NeuroBench & MLflow:** Implemented accuracy, separated preprocessing/inference/end-to-end latency, spike vs. ANN sparsity, SynOps, analytical energy estimation with strict silicon-measurement separation, memory footprint, quantization sensitivity (`FP32`, `FP16`, `INT8`, `INT4` simulated), `neurobench 2.4.0` integration, and local MLflow tracking (`56` recorded runs on `D:\`).

---

## 2. Phase 1 Objectives and Scope

| Objective | Scope & Outcome |
|---|---|
| **Objective 1 — Dataset infrastructure** | Common dataset API, deterministic splits, variable-length collation, SHA-256/MD5 manifests; Sequential MNIST and SHD downloaded and verified; N-MNIST, DVS Gesture, LRA sCIFAR/ListOps, SSC, and LM extension loaders implemented. |
| **Objective 2 — Reference baselines** | Implemented `GRUBaseline`, `TransformerBaseline`, `S5Baseline`, `RateCodedSNN` (`snnTorch`), and `SpikingSSMBaseline` (`shenshuaijie/SDN` adapter). |
| **Objective 3 — Standardized metrics** | Unified evaluation suite covering task performance, latency/throughput, spike/ANN sparsity, SynOps, estimated vs. measured energy, memory, quantization, and NeuroBench 2.4.0. |
| **Objective 4 — Reference experiments** | Executed 3-seed SHD full comparison (`15` runs), 3-seed sMNIST pilot comparison (`9` runs), `SDN` vs. `BPTT` SHD comparison (`1` run), and `rate_bernoulli` sMNIST pilot (`1` run), plus initial smoke check. |
| **Objective 5 — Extensible framework** | YAML config inheritance, CLI scripts (`prepare_dataset.py`, `train_baseline.py`, `evaluate_baseline.py`, `run_benchmark.py`, `compare_baselines.py`), MLflow logging, and automated test suite. |

---

## 3. Phase 0 Environment Verification

Verified inside `D:\neuromorphic-representation-learning\.venv\Scripts\python.exe`:

| Component | Verified Value | Status |
|---|---|---|
| Python / OS | `Python 3.10.0` on `Windows-11-10.0.26300-SP0` | Verified |
| GPU & CUDA | `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4096 MiB` VRAM), `torch 2.6.0+cu124`, `CUDA 12.4` | Verified |
| Neuromorphic & ML Stack | `snntorch 1.0.0`, `tonic 1.7.0`, `nir 1.0.8`, `nirtorch 2.6`, `neurobench 2.4.0`, `mlflow 3.18.0` | Verified |
| Disk Space (`D:\` vs `C:\`) | `D:\` `179.14 GiB` free; `C:\` `18.00 GiB` free | All artifacts stored on `D:\` |
| Phase 0 QA Suite | `5/5` tests passed (`test_phase0_qa.py`) | Preserved |
| Identified Package Incompatibilities | (1) `pytest 9.2.0` fails on `Python 3.10.0` (`NodeId._str_cache` stdlib dataclass slots bug) — `unittest` passes cleanly; (2) MLflow 3.18.0 requires `MLFLOW_ALLOW_FILE_STORE=true` for `file:///` URIs; (3) JupyterLab `_zmq` DLL restriction persists on host. | Documented in [phase-1-plan.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/phase-1-plan.md) |

---

## 4. Dataset Infrastructure and Availability

Detailed in [dataset-documentation.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/dataset-documentation.md).

| Dataset | Official Source & License | Verified Status | Manifest / Checksums |
|---|---|---|---|
| **Sequential MNIST** | `torchvision.datasets.MNIST` (CVDF mirror, CC BY-SA 3.0) | Downloaded & Verified on `D:\` | [sequential_mnist_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/sequential_mnist_manifest.json) (8 SHA-256 & MD5 hashes recorded) |
| **SHD** | Zenke Lab / `tonic.datasets.SHD` (CC BY 4.0) | Downloaded & Verified on `D:\` | [shd_manifest.json](file:///d:/neuromorphic-representation-learning/data/manifests/shd_manifest.json) (train MD5 `f3252aeb598ac776c1b526422d90eecb`, test MD5 `1503a5064faa34311c398fb0a1ed0a6f`) |
| **N-MNIST** | `tonic.datasets.NMNIST` (CC BY-SA 4.0) | Loader implemented; download deferred per staged priority (~6–9 GB raw) | N/A |
| **DVS128 Gesture** | `tonic.datasets.DVSGesture` (CC BY 4.0) | Loader implemented; download deferred (~3 GB archives) | N/A |
| **LRA sCIFAR** | `torchvision.datasets.CIFAR10` (MIT/Academic) | Loader implemented; download deferred | N/A |
| **LRA ListOps** | Official LRA `basic_*.tsv` (Apache 2.0) | Loader implemented; external LRA archive not downloaded | N/A |
| **SSC** | `tonic.datasets.SSC` (CC BY 4.0) | Loader implemented; large archive deferred | N/A |
| **Char-Level LM** | `CharLevelLanguageDataset` (`language.py`) | Documented Phase 2+ extension point | N/A |

---

## 5. Dataset Preprocessing and Split Verification

- **Sequential MNIST (`T=784, C=1`):** Z-scored (`mean=0.1307, std=0.3081`), row-major `784 × 1` pixel sequence. Stratified 90/10 split (`seed=42`) yields `54,001` train / `5,999` val / `10,000` test. For pilot resource bounds, `sMNIST` multi-seed runs used an explicitly configured `6,000 / 1,000 / 2,000` subset, and the `rate_bernoulli` pilot used `window_size=7, stride=7` (`T=112`).
- **SHD (`T=100, C=700`):** Native microsecond cochlear spike streams (`700` channels, `20` classes) converted via documented `tonic.transforms.ToFrame(sensor_size=(700, 1, 1), n_time_bins=100, normalize="binary")` and cached into a single compact `uint8` tensor archive (`data/processed/`) to eliminate NTFS per-file HDF5 overhead. Stratified 90/10 split yields `7,340` train / `816` val alongside the official `2,264` speaker-held-out test set.

---

## 6. ANN Baseline Implementations

Detailed in [baseline-architectures.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/baseline-architectures.md):
- **`GRUBaseline`** ([gru.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/gru.py)): 2-layer GRU (`hidden_dim=128`, `dropout=0.1`, `LayerNorm`, `last` pooling), `420,628` params (SHD) / `150,922` params (sMNIST).
- **`TransformerBaseline`** ([transformer.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/transformer.py)): Pre-norm 2-layer `TransformerEncoder` (`d_model=128, nhead=4, dim_feedforward=256, ReLU`, sinusoidal PE, `mean` pooling), `357,524` params (SHD).
- **`S5Baseline`** ([s5.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/ann/s5.py)): Pure-PyTorch 2-layer diagonalized MIMO S5 (`d_model=128, state_dim=64`, HiPPO-LegS init, ZOH discretization, Kogge-Stone parallel prefix scan, GELU+GLU blocks), `225,300` params (SHD) / `134,538` params (sMNIST).

---

## 7. Rate-Coded SNN Implementation

Implemented in [rate_snn.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/snn/rate_snn.py) using `snnTorch 1.0.0` (`snn.Leaky`, `beta=0.9`, `threshold=1.0`, `reset_mechanism="subtract"`, `fast_sigmoid(slope=25.0)`, `hidden_dims=[128, 128]`, `readout_mode="membrane"`):
- **Input Rate Coding (Not Event Tokenization):**
  - `direct_spikes`: Passes pre-binned `{0, 1}` SHD frames (`100` simulation steps).
  - `rate_bernoulli`: Maps continuous inputs through `sigmoid(x)` into `[0, 1]` firing probabilities and samples binary Bernoulli spike trains (`snntorch.spikegen.rate` / `torch.bernoulli`).
- **Parameter Count:** `108,820` params (SHD) / `18,058` params (sMNIST scalar `input_dim=1`).

---

## 8. Spiking SSM Reproducibility Assessment

Full audit documented in [reproduction-status.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/reproduction-status.md):
- **`SpikingSSMs` (`shenshuaijie/SDN`, Shen et al., AAAI 2025, MIT License):** Verified compatible on `PyTorch 2.6.0+cu124` CUDA after replacing `einops` with native PyTorch ops. Adapted as `SpikingSSMBaseline` ([spiking_ssm_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/models/spiking_ssm/spiking_ssm_adapter.py), `192,710` params on SHD; `101,948` params on sMNIST) supporting both `neuron_type="sdn"` (parallel TorchScript `mem_pred_d8k8_125.pkl`) and `neuron_type="bptt"` (sequential reset LIF).
- **`P-SpikeSSM` (`NeuroCompLab-psu/PSpikeSSMs`, MIT License):** Blocked on local Windows host due to missing `nvcc` for `extensions/kernels/` and `pytorch-lightning==1.7.0` / `PyTorch 1.13.1` dependency mismatch.
- **`Binary-S4D` (Stan & Rhodes, 2024):** No primary official GitHub repository indexed during web audit; `SDN-SS4D` serves as the verified Spiking SSM baseline.

---

## 9. Experimental Configurations

All configs reside under `configs/phase-1/` and extend [configs/base.yaml](file:///d:/neuromorphic-representation-learning/configs/base.yaml):
- **SHD Multi-Seed Suite (`seeds: [42, 43, 44]`):** `batch_size=32`, `epochs=12`, `AdamW` (`lr=1e-3`, `5e-4` for Transformer), `weight_decay=1e-4`, `grad_clip=1.0`, best validation checkpoint selection.
- **Sequential MNIST Multi-Seed Pilot (`seeds: [42, 43, 44]`):** Native `T=784`, explicitly bounded `6,000 / 1,000 / 2,000` train/val/test split, `batch_size=64`, `epochs=8`, `AdamW(lr=1e-3)`.
- **Additional Pilots:** (a) SHD `SpikingSSM (bptt)` vs. `(sdn)` (`seed=42, epochs=12`); (b) sMNIST `RateCodedSNN (rate_bernoulli, window_size=7 -> T=112, 6000/1000/2000, seed=42, epochs=6)`.

---

## 10. Training and Validation Results

- **SHD Generalization Gap (`val_acc` vs. `test_acc`):** Because SHD's official test split holds out two unseen speakers while our validation split stratifies across training speakers, all models achieve higher validation accuracy than test accuracy (`S5` seed 42: `97.06%` val vs. `85.91%` test; `Transformer` seed 42: `95.34%` val vs. `86.75%` test; `SpikingSSM` seed 42: `94.36%` val vs. `80.08%` test; `GRU` seed 42: `92.65%` val vs. `79.51%` test; `RateCodedSNN` seed 42: `88.60%` val vs. `75.04%` test).
- **Parallel `SDN` vs. Sequential `BPTT` on SHD (`seed=42, 12 epochs`):** `SpikingSSM (sdn)` trained in `53.4 s` (`80.08%` test acc) vs. `297.3 s` (`79.37%` test acc) for `SpikingSSM (bptt)` — a `5.57×` training speedup.
- **Sequential MNIST (`T=784`, 8 epochs):** `S5` (`95.30%` val seed 42) and `SpikingSSM` (`91.20%` val seed 42) converged rapidly, whereas `GRU` struggled (`46.70%` val seed 42).

---

## 11. Accuracy and Task Performance Comparison

### Table A — SHD Full Dataset (`3` Seeds: `42, 43, 44`; Mean ± Std)

| Model | Classification | Params | Test Acc (Mean ± Std) | Test F1 Macro (Mean) |
|---|---|---|---|---|
| `TransformerBaseline` | New baseline | `357,524` | **`0.8626 ± 0.0154`** | **`0.8546`** |
| `S5Baseline` | New baseline | `225,300` | `0.8414 ± 0.0161` | `0.8376` |
| `SpikingSSMBaseline` (`sdn`) | Ref. impl. adaptation | `192,710` | `0.8068 ± 0.0208` | `0.8020` |
| `GRUBaseline` | New baseline | `420,628` | `0.7809 ± 0.0180` | `0.7778` |
| `RateCodedSNN` (`direct_spikes`) | New baseline | `108,820` | `0.7348 ± 0.0135` | `0.7225` |

### Table B — Sequential MNIST (`T=784`, Pilot `6,000 / 1,000 / 2,000` Split, `3` Seeds: `42, 43, 44`)

| Model | Classification | Params | Test Acc (Mean ± Std) | Test F1 Macro (Mean) |
|---|---|---|---|---|
| `S5Baseline` | Protocol-adjusted pilot | `134,538` | **`0.9402 ± 0.0054`** | **`0.9397`** |
| `SpikingSSMBaseline` (`sdn`) | Protocol-adjusted pilot | `101,948` | `0.9030 ± 0.0084` | `0.9013` |
| `GRUBaseline` | Protocol-adjusted pilot | `150,922` | `0.3693 ± 0.0666` | `0.2839` |

*Single-seed sMNIST `RateCodedSNN` (`rate_bernoulli`, `window_size=7`, `T=112`, `seed=42`, `18,058` params):* `17.50%` val acc / `15.20%` test acc (`14.45%` benchmark re-sample), reflecting extreme information loss from scalar pixel-window averaging followed by 1-channel stochastic Bernoulli bit encoding.

---

## 12. Latency and Throughput Analysis

Measured on `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`cuda`) with `5` warm-up + `15` timed iterations and `torch.cuda.synchronize()`:

| Dataset | Model | Single-Sample Latency Mean (ms) | Batched Throughput Mean (samples/s) |
|---|---|---|---|
| **SHD (`T=100`)** | `TransformerBaseline` | **`1.91`** | **`14,746.1`** |
| **SHD (`T=100`)** | `SpikingSSMBaseline` (`sdn`) | `4.53` | `7,090.0` |
| **SHD (`T=100`)** | `GRUBaseline` | `5.08` | `9,800.6` |
| **SHD (`T=100`)** | `S5Baseline` | `5.87` | `9,545.8` |
| **SHD (`T=100`)** | `RateCodedSNN` (`direct_spikes`) | `153.01` | `428.3` |
| **SHD (`T=100`, s42)** | `SpikingSSMBaseline` (`bptt`) | `37.91` | — |
| **sMNIST (`T=784`)** | `SpikingSSMBaseline` (`sdn`) | **`3.53`** | `1,037.9` |
| **sMNIST (`T=784`)** | `S5Baseline` | `5.27` | `1,351.1` |
| **sMNIST (`T=784`)** | `GRUBaseline` | `40.61` | **`3,112.9`** (batched cuDNN) |

Python-loop sequential unrolling in `RateCodedSNN` (`153.0 ms`) and `BPTTNeuron` (`37.9 ms`) incurs a `8–80×` single-sample GPU latency penalty compared to parallel `Transformer`/`SS4D` execution.

---

## 13. Spike Sparsity and SynOps Analysis

| Dataset | Model | Spike Sparsity (Mean) | Effective ACs / Sample | Dense MACs / Sample |
|---|---|---|---|---|
| **SHD** | `RateCodedSNN` | `0.7580` (`75.80%`) | `1,343,641` (`87.6%` vs `10.85M` dense) | `0` |
| **SHD** | `SpikingSSMBaseline` (`sdn`) | **`0.7639`** (`76.39%`) | `1,547,445` (`Conv1d` post-spike) | `12,264,960` (`8.96M` encoder + `3.30M` SSM) |
| **SHD** | `S5Baseline` | N/A (ANN) | `0` | `15,516,160` |
| **SHD** | `TransformerBaseline` | N/A (ANN) | `0` | `25,346,560` |
| **SHD** | `GRUBaseline` | N/A (ANN) | `0` | `41,628,160` |
| **sMNIST** | `SpikingSSMBaseline` (`sdn`) | `0.7492` (`74.92%`) | `12,886,234` | `25,992,448` |
| **sMNIST** | `S5Baseline` | N/A (ANN) | `0` | `51,481,856` |
| **sMNIST** | `GRUBaseline` | N/A (ANN) | `0` | `115,907,840` |

**Critical Insight:** In `SpikingSSMBaseline` on SHD, `73.0%` of its dense MACs (`8.96M / 12.26M`) originate in the dense `Linear(700, 128)` front-end over `100` frames — directly validating the missing sparse event-tokenizer motivation (Gaps #1 and #4).

---

## 14. Energy Estimation and Measurement Limitations

- **Estimated Energy (`Horowitz 2014 45nm CMOS Proxy`: `0.9 pJ/AC`, `4.6 pJ/MAC`; NOT measured silicon energy):**
  - On SHD: `RateCodedSNN` = **`1.21 µJ`** (`96×` lower analytical op energy than `Transformer` at `116.59 µJ` and `158×` lower than `GRU` at `191.49 µJ`); `SpikingSSM` = `57.81 µJ` (`99.5%` dominated by dense encoder/SSM MACs); `S5` = `71.37 µJ`.
  - On sMNIST (`T=784`): `SpikingSSM` = `131.16 µJ` vs. `S5` = `236.82 µJ` vs. `GRU` = `533.18 µJ`.
- **Measured Neuromorphic Energy (`status: "unavailable"`):** Neither Intel Loihi 2 nor SpiNNaker2 hardware is locally connected or provisioned during Phase 1. Host `nvidia-smi` telemetry (`8.29 W` idle board reading on `RTX 3050 Ti`) reflects laptop GPU board power only and is strictly excluded from neuromorphic silicon claims.

---

## 15. Memory Footprint Analysis

Measured at `seed=42` on `cuda`:

| Dataset | Model | Checkpoint Size (KB) | Peak Train GPU Alloc (MiB) | Peak Inference GPU Alloc (MiB) |
|---|---|---|---|---|
| **SHD** | `RateCodedSNN` | **`1,288.7`** | `147.80` | `130.80` |
| **SHD** | `SpikingSSMBaseline` | `2,290.4` | `222.94` | `202.55` |
| **SHD** | `S5Baseline` | `2,676.8` | `160.20` | **`126.36`** |
| **SHD** | `TransformerBaseline` | `4,227.3` | **`131.75`** | `133.66` |
| **SHD** | `GRUBaseline` | `4,943.8` | `145.06` | `151.67` |
| **sMNIST (`T=784`)** | `GRUBaseline` | `1,783.2` | **`486.77`** | **`216.99`** |
| **sMNIST (`T=784`)** | `S5Baseline` | `1,613.2` | `1,657.27` | `612.69` |
| **sMNIST (`T=784`)** | `SpikingSSMBaseline` | **`1,226.8`** | `2,168.11` | `1,794.06` |

Note: At `T=784` (`batch_size=128` eval), `SpikingSSM` peaks at `1.79 GiB` inference VRAM (from `TorchScript` `SDNNeuron` + `rfft` intermediates), staying safely inside the `4 GiB` RTX 3050 Ti budget.

---

## 16. Quantization Sensitivity Results

Evaluated on `seed=42` (`FP32` native, `FP16` native CUDA AMP, `INT8` native PyTorch dynamic CPU where supported, and `INT8`/`INT4` **simulated** symmetric weight-only quantization):

| Dataset | Model | FP32 | FP16 (AMP) | INT8 (Dyn CPU) | INT8 (Sim) | INT4 (Sim) |
|---|---|---|---|---|---|---|
| **SHD** | `TransformerBaseline` | `0.8675` | `0.8679` | *unsupported* | `0.8675` | `0.8569` (`-1.06%`) |
| **SHD** | `S5Baseline` | `0.8591` | `0.8595` | *unsupported* | `0.8587` | `0.8626` (`+0.35%`) |
| **SHD** | `SpikingSSMBaseline` | `0.8008` | `0.8008` | *unsupported* | `0.8065` | **`0.6175` (`-18.33%`)** |
| **SHD** | `GRUBaseline` | `0.7951` | `0.7955` | `0.7955` | `0.7946` | `0.8012` |
| **SHD** | `RateCodedSNN` | `0.7504` | `0.7500` | `0.7513` | `0.7527` | **`0.6762` (`-7.42%`)** |
| **sMNIST** | `S5Baseline` | `0.9425` | `0.9425` | *unsupported* | `0.9420` | `0.9350` (`-0.75%`) |
| **sMNIST** | `SpikingSSMBaseline` | `0.9105` | `0.9100` | *unsupported* | `0.8895` (`-2.10%`) | **`0.1070` (`-80.35%`)** |

Both `SpikingSSM` and `RateCodedSNN` suffer severe post-training `INT4` accuracy degradation (`-18.33%` on SHD and `-80.35%` collapse on sMNIST for `SpikingSSM`), motivating hardware-aware QAT and mixed 8/16-bit precision in Phase 2/3 (**H5**).

---

## 17. NeuroBench Integration Status

Integrated `neurobench 2.4.0` in [neurobench_adapter.py](file:///d:/neuromorphic-representation-learning/src/neuromorphic_learning/evaluation/neurobench_adapter.py):
- **`RateCodedSNN` (`SNNTorchModel`):** Verified **exact numerical parity** on full SHD (`seed=42`: `ClassificationAccuracy = 0.7504`, `ActivationSparsity = 0.7667`, `Effective_ACs = 1,318,917`, `Effective_MACs = 0.0`, `Dense = 10,854,400`, `Footprint = 461,836 B`).
- **`GRUBaseline` (`TorchModel`):** Verified `Footprint = 1,682,512 B`, `ClassificationAccuracy = 0.7951`; discovered that NeuroBench 2.4.0 `single_layer_MACs` skips `nn.GRU` when passed a `PackedSequence` (reporting only `2,560` classifier MACs), which our custom analytical estimator complements (`41.63M` MACs).
- **`TransformerBaseline`, `S5Baseline`, `SpikingSSMBaseline`:** Not natively covered by NeuroBench 2.4.0 `SUPPORTED_LAYERS` (`Linear`, `Conv`, `RNNBase`, `RNNCellBase`); transparently flagged as unsupported and evaluated via our unified custom hooks.

---

## 18. MLflow Experiment Tracking

- **Backend:** Local MLflow (`MLFLOW_ALLOW_FILE_STORE=true`, `file:///D:/neuromorphic-representation-learning/mlruns`).
- **Verified Records:** `56` total runs recorded in experiment `neuromorphic-representation-learning` (`54` `FINISHED`, `2` `RUNNING`/interrupted from canceled long sMNIST/pilot runs cleanly flagged, `0` `FAILED`), archiving `config.resolved.yaml`, `requirements-lock.txt`, `training_summary.json`, `benchmark_report.json`, and `best_model.pt`.

---

## 19. Testing and Quality Assurance

- **Unit & Integration Suite (`python -m unittest discover -s tests -p "test_*.py" -v`):** Preserves all `5/5` Phase 0 QA tests ([test_phase0_qa.py](file:///d:/neuromorphic-representation-learning/tests/test_phase0_qa.py)) plus Phase 1 data/config ([test_phase1_data_and_config.py](file:///d:/neuromorphic-representation-learning/tests/test_phase1_data_and_config.py)), models/metrics/NeuroBench ([test_phase1_models_and_metrics.py](file:///d:/neuromorphic-representation-learning/tests/test_phase1_models_and_metrics.py)), and end-to-end training/MLflow integration ([test_phase1_integration.py](file:///d:/neuromorphic-representation-learning/tests/test_phase1_integration.py)).
- **Static Checks:** `ruff check src tests scripts` and `mypy src` verified with `0` errors.

---

## 20. Research Limitations, Unresolved Issues & Hardware Access Coordination

### Research Limitations
1. **Local VRAM & Compute Bounds (`4 GB` RTX 3050 Ti):** Full-dataset training at `T=784` (`sMNIST`) and larger datasets (`N-MNIST`, `DVS128 Gesture`, `SSC`, `LRA ListOps`) requires either documented pilot subsampling (used for `sMNIST`) or institutional GPU cluster scaling.
2. **Dense Linear Front-End in `SpikingSSMBaseline`:** Accounts for `73%` of MACs on SHD (`8.96M / 12.26M`), confirming the need for sparse event-driven tokenizers in Phase 2.
3. **`pytest 9.2.0` + `Python 3.10.0` Bug:** `unittest` is the verified runner on `.venv`.

### Hardware Access Readiness Checklist (Section 12)
Reviewed [hardware-access-checklist.md](file:///d:/neuromorphic-representation-learning/docs/hardware/hardware-access-checklist.md), [loihi2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/loihi2-access-requirements.md), and [spinnaker2-access-requirements.md](file:///d:/neuromorphic-representation-learning/docs/hardware/spinnaker2-access-requirements.md). **No applications or registrations were submitted.**
- [x] Baseline hardware-independent pipelines remain runnable locally via Python CLI.
- [x] Candidate transfer experiments identified: SHD `RateCodedSNN` (`108.8k` params, `snnTorch -> NIR -> py-spinnaker2`) and quantized `SpikingSSM` diagonal layers (SpiNNaker2 Exp/Log + 8/16-bit MAC arrays; Loihi 2 graded spikes).
- [ ] **PI Action Required:** Confirm University of Manchester / SpiNNcloud internal access pathway with Dr Oliver Rhodes & Dr Luca Peres; confirm INRC membership sponsorship for Intel Loihi 2.
- [ ] **Local Host Action (Phase 2):** Verify WSL2 + Docker Desktop (`spinnaker2/py-spinnaker2` with `Brian2` fallback) before hardware booking.

---

## 21. Hypothesis Readiness Assessment

| Hypothesis | Phase 1 Readiness Status | Evidence Foundation Established |
|---|---|---|
| **H1 (Temporal Fidelity)** | **Ready** | Fixed-window `ToFrame` SHD baselines (`73.48%–86.26%`) and `sMNIST` baselines established as controls for future learned tokenizers. |
| **H2 (Event-Driven Sparsity Pareto)** | **Ready** | `SpikeStatsAccumulator`, NeuroBench `ActivationSparsity`, and `SynapticOperations` verified (`~76%` sparsity, `1.34M` ACs on SHD). |
| **H3 (Spiking SSMs at $L \ge 10^3$)** | **Ready** | Verified `SpikingSSMBaseline` (`90.30%` on `T=784` sMNIST vs. `36.93%` GRU) and `S5Baseline` (`94.02%`) upper bound. |
| **H4 (Free-Energy Local Learning)** | **Ready** | Reliable SG-BPTT (`RateCodedSNN`) and parallel SSM supervised baselines established for Phase 2/3 `e-prop` / predictive-coding comparison. |
| **H5 (Hardware-Aware Co-Design)** | **Ready** | Quantization framework uncovered `-18.33%` (SHD) and `-80.35%` (sMNIST) `INT4` collapse in `SpikingSSM`, establishing a clear QAT target. |

---

## 22. Phase 2 Readiness Assessment & Handoff Recommendations

1. **Most Suitable Baseline for First Embedding Experiments:** **`SpikingSSMBaseline` (`SDN-SS4D`)** paired with **`S5Baseline`** as the non-spiking upper bound and **`RateCodedSNN`** as the pure AC-only reference. `SpikingSSMBaseline` trains `5.6×` faster than sequential `BPTT`, achieves `80.68%` (SHD) and `90.30%` (sMNIST `T=784`), and clearly exposes the dense front-end MAC bottleneck (`73%` of MACs on SHD) that Phase 2 tokenizers target.
2. **Primary Benchmark for Spatio-Temporal Embedding Research:** **Spiking Heidelberg Digits (SHD)** at native sub-millisecond/microsecond resolution (beyond the `100`-frame `ToFrame` Phase 1 baseline), because its `700` cochlear channels contain rich onset/timing structure and fast training turnaround (`~50–65 s` per 12-epoch SSM run on RTX 3050 Ti).
3. **Second Modality for Cross-Modal Robustness:** **Event Vision (`N-MNIST` -> `DVS128 Gesture`)**, testing 2D spatial-polarity event streams where asynchronous spatial-temporal patches matter.
4. **Mandatory Metrics in Phase 2:** Top-1 test accuracy & macro F1; spike sparsity & firing rate; separated **front-end MACs/ACs vs. backbone MACs/ACs** (`SynapticOperations`); token emission rate (tokens/s); peak GPU VRAM & parameter/state footprint; `FP32` vs. `INT8`/`INT16` accuracy retention; and `NeuroBench` Algorithm Track verification.
5. **Hardware Constraints Shaping the First Learnable Tokenizer:** Target **$\le 19\text{ MB}$ on-chip SRAM** (SpiNNaker2) and **Loihi 2 NeuroCore SRAM**, avoid dense floating-point frame projections, constrain fan-out, use **8/16-bit QAT** (given observed `INT4` collapse), and emit **sparse graded/binary event packets** (`ALIF` / `BRF` / $\Sigma\Delta$ triggers) to minimize NoC traffic.
6. **Baseline Weaknesses Motivating H1 & H2:** (a) Scalar rate-coding (`RateCodedSNN` on windowed sMNIST: `15.20%`, `171 ms` latency) fails on continuous sequences; (b) `SpikingSSMBaseline`'s dense `Linear(700, 128)` front-end generates `73%` of its dense MACs (`8.96M/sample`) even when downstream layers spike sparsely; (c) coarse `ToFrame(100)` discards sub-10ms cochlear spike ordering (**H1/H2**).
7. **Prioritized Experiments for Months 3–6 (Phase 2):**
   - Implement **ALIF / Balanced Resonate-and-Fire (BRF)** and **$\Sigma\Delta$ / residual-triggered event-driven tokenizers** directly on raw SHD microsecond events (vs. `ToFrame`/`ToVoxelGrid`/`ToTimesurface` at matched token budgets — **H1**).
   - Trace **Accuracy vs. Token Rate / SynOps Pareto curves** across emission thresholds (**H2**), including intra-window spike-time permutation ablations.
   - Integrate **variable-$\Delta t$ spiking S5 / SS4D** for asynchronous irregular tokens (**H3**) and add **QAT (INT8/INT16)** (**H5**).
   - Escalate `SSC`, `DVS128 Gesture`, and `LRA` sweeps to institutional GPUs while onboarding **SpiNNaker2 (`py-spinnaker2`)** and **Loihi 2 (`INRC`)**.

---

## 23. Final Task-by-Task Status Classification

| Stage / Deliverable | Status | Supporting Evidence |
|---|---|---|
| Stage 1: Environment & Phase 0 QA | **Completed** | `Python 3.10.0`, `PyTorch 2.6.0+cu124`, `CUDA 12.4`, `5/5` Phase 0 QA tests; documented in [phase-1-plan.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/phase-1-plan.md). |
| Stage 2: Unified Dataset Pipeline | **Completed** (with staged downloads) | `Sequential MNIST` & `SHD` downloaded, checksummed, and manifested; `N-MNIST`, `DVS Gesture`, `sCIFAR`, `ListOps`, `SSC`, and `Language` loaders implemented & documented in [dataset-documentation.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/dataset-documentation.md). |
| Stage 3: Conventional ANN Baselines | **Completed** | `GRUBaseline`, `TransformerBaseline`, `S5Baseline` implemented, unit-tested, and benchmarked across 3 seeds. |
| Stage 4: Rate-Coded SNN Baseline | **Completed** | `RateCodedSNN` (`snnTorch`) implemented with documented `direct_spikes` and `rate_bernoulli` encodings; 3-seed SHD + sMNIST pilot executed. |
| Stage 5: Spiking SSM Investigation | **Completed** | Audited `SpikingSSMs`, `SPikE-SSM`, `P-SpikeSSM`, `Binary-S4D`; adapted & verified `SpikingSSMBaseline` (`sdn` & `bptt`) in [reproduction-status.md](file:///d:/neuromorphic-representation-learning/docs/phase-1/reproduction-status.md). |
| Stage 6: Unified Benchmark & NeuroBench + MLflow | **Completed** | All evaluation modules + `neurobench 2.4.0` adapter + local MLflow (`56` runs) + comparison/plotting scripts verified. |
| Stage 7: Multi-Seed Experiments | **Completed** (scoped to SHD + sMNIST pilot) | `15` 3-seed SHD runs + `9` 3-seed sMNIST pilot runs + `2` single-seed pilots executed and exported to `results/phase-1/`. |
| Stage 8: Tests, QA & Documentation | **Completed** | Full `unittest` suite, `ruff`, `mypy`, and all 7 `docs/phase-1/` deliverables verified. |
| Physical Neuromorphic Hardware Access | **Not Started** *(Prep Checklist Updated)* | No Loihi 2 / SpiNNaker2 applications submitted per PI authorization policy; not required for Phase 1 completion. |
