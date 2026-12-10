"""WP3.3 Real Long-Sequence Evidence: Full sMNIST (T=784), SHD K=128/K=512, and Fixed-Point Emulation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuromorphic_learning.data.base import RawEventBatch, sparse_event_collate  # noqa: E402
from neuromorphic_learning.data.datasets.phase3.token_cache import (  # noqa: E402
    FrozenTokenDataset,
    frozen_token_collate,
)
from neuromorphic_learning.data.datasets.sequential_mnist import build_sequential_mnist_datamodule  # noqa: E402
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import load_and_verify_checkpoint  # noqa: E402
from neuromorphic_learning.evaluation.phase4.decay_approximations import DecayApproximationConfig  # noqa: E402
from neuromorphic_learning.evaluation.phase4.fixed_point import (  # noqa: E402
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
)
from neuromorphic_learning.evaluation.phase4.numerical_fidelity import compute_fidelity_metrics  # noqa: E402
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM  # noqa: E402
from neuromorphic_learning.tokenization.sigma_delta import (  # noqa: E402
    SigmaDeltaTokenizer,
    calibrate_sigma_delta_threshold,
)
from neuromorphic_learning.utils.reproducibility import set_seed  # noqa: E402

WP3_3_ROOT = Path("results/phase-4.1/wp3-3-real-long-sequence")
SMNIST_ROOT = WP3_3_ROOT / "sequential_mnist"
SHD_ROOT = WP3_3_ROOT / "shd"
PLOTS_ROOT = WP3_3_ROOT / "plots"
REPORTS_ROOT = WP3_3_ROOT / "reports"

BASELINE_AUDIT_PATH = WP3_3_ROOT / "baseline_audit.json"
QUEUE_PATH = WP3_3_ROOT / "execution_queue_wp3_3.json"
MANIFEST_PATH = WP3_3_ROOT / "manifest.json"
REPORT_PATH = REPORTS_ROOT / "wp3_3_completion_report.md"

PHASE3_K128_ROOT = Path("results/phase-3/raw/wp2_shd/sigma_delta_k128/variable_dt_spiking_ssm")
CAL_PATH = Path("configs/phase-2/tokenizer/sigma_delta_calibrated.json")
SEEDS = (42, 43, 44)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _ensure_dirs() -> None:
    for p in (
        WP3_3_ROOT,
        SMNIST_ROOT,
        SMNIST_ROOT / "checkpoints",
        SMNIST_ROOT / "logs",
        SHD_ROOT,
        SHD_ROOT / "per_sample_results",
        SHD_ROOT / "checkpoints",
        SHD_ROOT / "logs",
        PLOTS_ROOT,
        REPORTS_ROOT,
    ):
        p.mkdir(parents=True, exist_ok=True)


def run_baseline_audit() -> dict[str, Any]:
    """Phase A: Verify Phase 3 K=128 checkpoints, Phase 4 synthetic K=512 report, and datasets."""
    _ensure_dirs()
    k128_seeds: list[dict[str, Any]] = []
    all_k128_ok = True
    for s in SEEDS:
        ckpt_p = PHASE3_K128_ROOT / f"seed_{s}" / "checkpoints" / "best_model.pt"
        sum_p = PHASE3_K128_ROOT / f"seed_{s}" / "training_summary.json"
        ok = ckpt_p.is_file() and sum_p.is_file()
        if not ok:
            all_k128_ok = False
        ts = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {}
        k128_seeds.append(
            {
                "seed": s,
                "valid": ok,
                "checkpoint_path": str(ckpt_p).replace("\\", "/"),
                "checkpoint_sha256": _sha256_file(ckpt_p),
                "best_val_accuracy": ts.get("best_val_accuracy"),
                "test_accuracy": ts.get("test_metrics", {}).get("accuracy"),
            }
        )

    hv10_p = Path("results/phase-4/aggregated/hv10_hv12_stress_report.json")
    hv10_ok = hv10_p.is_file()
    audit = {
        "work_package": "WP3.3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "phase3_k128_all_valid": all_k128_ok,
        "phase3_k128_seeds": k128_seeds,
        "historical_synthetic_k512_report_present": hv10_ok,
        "historical_synthetic_k512_note": (
            "Relabeled as 'Numerical Drift Test (Synthetic)' (16 synthetic sequences). "
            "Preserved intact as regression test; NOT real-data task evidence."
        ),
    }
    BASELINE_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def build_execution_queue() -> dict[str, Any]:
    """Phase G: Create reproducible execution queue for WP3.3."""
    _ensure_dirs()
    jobs: list[dict[str, Any]] = []

    for s in SEEDS:
        res_p = SMNIST_ROOT / f"seed_{s}_eval.json"
        ckpt_p = SMNIST_ROOT / "checkpoints" / f"smnist_t784_s{s}_best.pt"
        jobs.append(
            {
                "experiment_id": f"wp3_3_smnist_t784_s{s}",
                "dataset": "sequential_mnist",
                "split": "54001_train / 5999_val (60000 pool) / 10000_test",
                "sequence_length": 784,
                "k_value": 784,
                "seed": s,
                "checkpoint_path": str(ckpt_p).replace("\\", "/"),
                "result_path": str(res_p).replace("\\", "/"),
                "status": "COMPLETED" if res_p.is_file() and ckpt_p.is_file() else "PENDING",
            }
        )

    cal_p = SHD_ROOT / "tokenizer_calibration.json"
    jobs.append(
        {
            "experiment_id": "wp3_3_shd_k512_calibrate",
            "dataset": "shd",
            "split": "816_val_only",
            "k_value": 512,
            "seed": 42,
            "result_path": str(cal_p).replace("\\", "/"),
            "status": "COMPLETED" if cal_p.is_file() else "PENDING",
        }
    )

    for s in SEEDS:
        ckpt_p = SHD_ROOT / "checkpoints" / f"shd_k512_dirac_s{s}_best.pt"
        sum_p = SHD_ROOT / f"shd_k512_train_s{s}.json"
        jobs.append(
            {
                "experiment_id": f"wp3_3_shd_k512_train_s{s}",
                "dataset": "shd",
                "split": "7340_train / 816_val / 2264_test",
                "k_value": 512,
                "seed": s,
                "checkpoint_path": str(ckpt_p).replace("\\", "/"),
                "result_path": str(sum_p).replace("\\", "/"),
                "status": "COMPLETED" if sum_p.is_file() and ckpt_p.is_file() else "PENDING",
            }
        )

    for k_val in (128, 512):
        for s in SEEDS:
            fxp_p = SHD_ROOT / "per_sample_results" / f"shd_k{k_val}_s{s}_fp_fxp.json"
            jobs.append(
                {
                    "experiment_id": f"wp3_3_shd_k{k_val}_s{s}_fp_and_fxp_eval",
                    "dataset": "shd",
                    "split": "2264_official_test",
                    "k_value": k_val,
                    "seed": s,
                    "result_path": str(fxp_p).replace("\\", "/"),
                    "status": "COMPLETED" if fxp_p.is_file() else "PENDING",
                }
            )

    queue = {
        "work_package": "WP3.3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "total_jobs": len(jobs),
        "jobs": jobs,
    }
    QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue


def run_full_sequential_mnist(device: torch.device) -> list[dict[str, Any]]:
    """Phase B: Train and evaluate VariableDtSpikingSSM on full 60k/10k Sequential MNIST (T=784)."""
    dm = build_sequential_mnist_datamodule(
        data_root="data",
        batch_size=64,
        eval_batch_size=128,
        val_fraction=0.1,
        seed=42,
        download=False,
        permuted=False,
        window_size=None,
        num_workers=0,
        pin_memory=False,
    )
    train_n = len(dm.train_dataset)
    val_n = len(dm.val_dataset)
    test_n = len(dm.test_dataset)
    assert train_n + val_n == 60000, f"Expected 60000 train+val, got {train_n + val_n}"
    assert test_n == 10000, f"Expected 10000 test, got {test_n}"

    ds_audit = {
        "dataset": "sequential_mnist",
        "train_size": train_n,
        "val_size": val_n,
        "train_plus_val_size": train_n + val_n,
        "test_size": test_n,
        "sequence_length": 784,
        "input_shape": [784, 1],
        "normalization": "z-score (mean=0.1307, std=0.3081)",
    }
    (SMNIST_ROOT / "dataset_audit.json").write_text(json.dumps(ds_audit, indent=2), encoding="utf-8")

    results: list[dict[str, Any]] = []
    for seed in SEEDS:
        eval_p = SMNIST_ROOT / f"seed_{seed}_eval.json"
        ckpt_p = SMNIST_ROOT / "checkpoints" / f"smnist_t784_s{seed}_best.pt"
        if eval_p.is_file() and ckpt_p.is_file():
            print(f"[SKIP] sMNIST T=784 seed={seed} already completed", flush=True)
            results.append(json.loads(eval_p.read_text(encoding="utf-8")))
            continue

        set_seed(seed, deterministic_cudnn=True, warn_only=True)
        model = VariableDtSpikingSSM(
            input_dim=1,
            d_model=128,
            num_classes=10,
            state_dim=64,
            num_layers=2,
            dropout=0.1,
            pooling="mean",
            discretization="dirac",
            spiking_mode="parallel_no_reset",
            output_mode="binary",
            recurrence_mode="parallel",
            initial_dt_mode="onset",
            delta_t_mode="true_delta_t",
            reference_dt_sec=0.01,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        train_loader = dm.train_dataloader()
        val_loader = dm.val_dataloader()
        test_loader = dm.test_dataloader()

        best_val = -1.0
        best_epoch = 0
        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for epoch in range(1, 13):
            model.train()
            ep_loss, ep_correct, ep_total = 0.0, 0, 0
            for x_b, y_b, _lengths in train_loader:
                x_dev = x_b.to(device)
                y_dev = y_b.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model.forward_with_stats(x_dev)
                loss = criterion(out.logits, y_dev)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ep_loss += float(loss.item()) * y_dev.size(0)
                ep_correct += int((out.logits.argmax(dim=-1) == y_dev).sum().item())
                ep_total += int(y_dev.size(0))

            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for x_b, y_b, _lengths in val_loader:
                    x_dev, y_dev = x_b.to(device), y_b.to(device)
                    out = model.forward_with_stats(x_dev)
                    val_loss += float(criterion(out.logits, y_dev).item()) * y_dev.size(0)
                    val_correct += int((out.logits.argmax(dim=-1) == y_dev).sum().item())
                    val_total += int(y_dev.size(0))

            val_acc = val_correct / max(1, val_total)
            tr_acc = ep_correct / max(1, ep_total)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": ep_loss / max(1, ep_total),
                    "train_acc": tr_acc,
                    "val_loss": val_loss / max(1, val_total),
                    "val_acc": val_acc,
                }
            )
            if val_acc > best_val:
                best_val = val_acc
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "seed": seed,
                        "best_val_accuracy": best_val,
                        "model_state_dict": model.state_dict(),
                    },
                    ckpt_p,
                )
            print(f"[sMNIST s={seed} ep={epoch:02d}/12] tr_acc={tr_acc:.4f} val_acc={val_acc:.4f}", flush=True)

        dur = time.perf_counter() - t0
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        y_true: list[int] = []
        y_pred: list[int] = []
        with torch.no_grad():
            for x_b, y_b, _lengths in test_loader:
                logits = model(x_b.to(device))
                y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
                y_true.extend(y_b.tolist())
        test_metrics = compute_classification_metrics(y_true, y_pred, include_confusion_matrix=False)

        rec = {
            "seed": seed,
            "train_samples": train_n,
            "val_samples": val_n,
            "test_samples": test_n,
            "sequence_length": 784,
            "parameter_count": model.count_parameters(),
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val,
            "test_accuracy": float(test_metrics["accuracy"]),
            "test_f1_macro": float(test_metrics["f1_macro"]),
            "duration_sec": round(dur, 2),
            "checkpoint_path": str(ckpt_p).replace("\\", "/"),
            "checkpoint_sha256": _sha256_file(ckpt_p),
            "history": history,
        }
        eval_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        results.append(rec)
        print(f"[DONE] sMNIST T=784 seed={seed} ({dur:.1f}s) | test_acc={rec['test_accuracy']:.4f}", flush=True)

    df = pd.DataFrame(
        [
            {
                "seed": r["seed"],
                "train_samples": r["train_samples"],
                "val_samples": r["val_samples"],
                "test_samples": r["test_samples"],
                "sequence_length": r["sequence_length"],
                "best_val_accuracy": r["best_val_accuracy"],
                "test_accuracy": r["test_accuracy"],
                "test_f1_macro": r["test_f1_macro"],
                "duration_sec": r["duration_sec"],
            }
            for r in results
        ]
    )
    df.to_csv(SMNIST_ROOT / "evaluation_results.csv", index=False)

    accs = [r["test_accuracy"] for r in results]
    summary = {
        "dataset": "sequential_mnist",
        "sequence_length": 784,
        "train_plus_val": 60000,
        "test": 10000,
        "test_acc_mean": statistics.mean(accs),
        "test_acc_std_sample": statistics.stdev(accs),
        "seeds": results,
    }
    (SMNIST_ROOT / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return results


def calibrate_shd_k512(raw_dm: Any) -> dict[str, Any]:
    """Phase C: Calibrate smaller Sigma-Delta threshold for K=512 on val_dataset only (zero test leakage)."""
    cal_p = SHD_ROOT / "tokenizer_calibration.json"
    if cal_p.is_file():
        loaded: dict[str, Any] = json.loads(cal_p.read_text(encoding="utf-8"))
        return loaded

    cal_k64 = json.loads(CAL_PATH.read_text(encoding="utf-8"))["budgets"]["64"]
    cal_k128 = json.loads(CAL_PATH.read_text(encoding="utf-8"))["budgets"]["128"]
    val_loader = raw_dm.val_dataloader()

    # Calibrate on val_dataset only with max_tokens=1024 so lengths >= 512 are not capped
    cal_k512 = calibrate_sigma_delta_threshold(
        val_dataloader=val_loader,
        target_tokens=512.0,
        input_channels=700,
        token_dim=700,
        norm_type="l1",
        tau_r_us=None,
        step_us=500.0,
        reset_mode="soft_reset",
        max_tokens=1024,
        max_iters=20,
        low_thresh=1.0,
        high_thresh=200.0,
        device="cpu",
    )
    payload = {
        "calibration_split": "validation_only (816 samples, zero test leakage)",
        "norm_type": "l1",
        "step_us": 500.0,
        "reset_mode": "soft_reset",
        "binary_output": True,
        "k64_reference": cal_k64,
        "k128_reference": {**cal_k128, "max_tokens": 256},
        "k512_calibrated": {**cal_k512, "max_tokens": 1024},
    }
    cal_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[CAL] K=512 theta={cal_k512['calibrated_threshold']:.4f} | "
        f"val_mean={cal_k512['actual_mean_tokens']:.2f} | p95={cal_k512['p95_tokens']:.1f}",
        flush=True,
    )
    return payload


@torch.no_grad()
def _tokenize_shd_split(
    loader: DataLoader[Any],
    tokenizer: SigmaDeltaTokenizer,
    max_tokens: int,
) -> tuple[dict[str, Any], np.ndarray]:
    tokens_list: list[torch.Tensor] = []
    timestamps_list: list[torch.Tensor] = []
    raw_event_counts: list[int] = []
    sample_durations_us: list[float] = []
    targets: list[int] = []
    lengths_all: list[int] = []

    for batch in loader:
        assert isinstance(batch, RawEventBatch)
        tok_out = tokenizer(batch, max_tokens=max_tokens)
        bsz = batch.batch_size
        for i in range(bsz):
            k_i = int(tok_out.token_lengths[i].item())
            lengths_all.append(k_i)
            k_slice = max(1, k_i)
            tokens_list.append(tok_out.tokens[i, :k_slice].to(torch.uint8).cpu().clone())
            timestamps_list.append(tok_out.token_timestamps_us[i, :k_slice].cpu().clone())
            raw_event_counts.append(int(batch.event_counts[i].item()))
            sample_durations_us.append(float(batch.durations_us[i].item()))
            targets.append(int(batch.targets[i].item()))

    payload = {
        "tokens_list": tokens_list,
        "timestamps_list": timestamps_list,
        "raw_event_counts": torch.tensor(raw_event_counts, dtype=torch.long),
        "sample_durations_us": torch.tensor(sample_durations_us, dtype=torch.float64),
        "targets": torch.tensor(targets, dtype=torch.long),
        "is_graded": False,
        "token_dim": int(tokenizer.token_dim),
    }
    return payload, np.asarray(lengths_all, dtype=np.int64)


def _length_stats(lengths: np.ndarray) -> dict[str, Any]:
    n = int(lengths.size)
    n128 = int(np.sum(lengths >= 128))
    n512 = int(np.sum(lengths >= 512))
    return {
        "num_samples": n,
        "mean": float(np.mean(lengths)),
        "median": float(np.median(lengths)),
        "std": float(np.std(lengths, ddof=1)),
        "min": int(np.min(lengths)),
        "max": int(np.max(lengths)),
        "p25": float(np.percentile(lengths, 25)),
        "p75": float(np.percentile(lengths, 75)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "count_ge_128": n128,
        "pct_ge_128": 100.0 * n128 / max(1, n),
        "count_ge_512": n512,
        "pct_ge_512": 100.0 * n512 / max(1, n),
    }


def train_shd_k512(
    train_payload: dict[str, Any],
    val_payload: dict[str, Any],
    device: torch.device,
) -> None:
    """Train VariableDtSpikingSSM (dirac) on real SHD K=512 tokens for seeds 42, 43, 44."""
    train_ds = FrozenTokenDataset(train_payload)
    val_ds = FrozenTokenDataset(val_payload)

    for seed in SEEDS:
        sum_p = SHD_ROOT / f"shd_k512_train_s{seed}.json"
        ckpt_p = SHD_ROOT / "checkpoints" / f"shd_k512_dirac_s{seed}_best.pt"
        if sum_p.is_file() and ckpt_p.is_file():
            print(f"[SKIP] SHD K=512 train seed={seed} already completed", flush=True)
            continue

        set_seed(seed, deterministic_cudnn=True, warn_only=True)
        model = VariableDtSpikingSSM(
            input_dim=700,
            d_model=128,
            num_classes=20,
            state_dim=64,
            num_layers=2,
            dropout=0.1,
            pooling="mean",
            discretization="dirac",
            spiking_mode="parallel_no_reset",
            output_mode="binary",
            recurrence_mode="parallel",
            initial_dt_mode="onset",
            delta_t_mode="true_delta_t",
            reference_dt_sec=0.01,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        dl_gen = torch.Generator(device="cpu").manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, generator=dl_gen, collate_fn=frozen_token_collate)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=frozen_token_collate)

        best_val = -1.0
        best_epoch = 0
        t0 = time.perf_counter()

        for epoch in range(1, 13):
            model.train()
            for batch in train_loader:
                b_dev = batch.to(device)
                safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
                optimizer.zero_grad(set_to_none=True)
                out = model.forward_with_stats(b_dev.tokens.float(), lengths=safe_l, timestamps_us=b_dev.token_timestamps_us)
                loss = criterion(out.logits, b_dev.targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            val_correct, val_total = 0, 0
            with torch.no_grad():
                for batch in val_loader:
                    b_dev = batch.to(device)
                    safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
                    preds = model(b_dev.tokens.float(), lengths=safe_l, timestamps_us=b_dev.token_timestamps_us).argmax(dim=-1)
                    val_correct += int((preds == b_dev.targets).sum().item())
                    val_total += int(b_dev.targets.size(0))
            val_acc = val_correct / max(1, val_total)
            if val_acc > best_val:
                best_val = val_acc
                best_epoch = epoch
                torch.save(
                    {"epoch": epoch, "seed": seed, "best_val_accuracy": best_val, "model_state_dict": model.state_dict()},
                    ckpt_p,
                )
        dur = time.perf_counter() - t0
        rec = {
            "seed": seed,
            "k_value": 512,
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val,
            "duration_sec": round(dur, 2),
            "checkpoint_path": str(ckpt_p).replace("\\", "/"),
            "checkpoint_sha256": _sha256_file(ckpt_p),
        }
        sum_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"[DONE] SHD K=512 train seed={seed} ({dur:.1f}s) | best_val={best_val:.4f}", flush=True)


def _cohort_metrics(
    *,
    y_true: np.ndarray,
    fp_logits: np.ndarray,
    fx_logits: np.ndarray,
    lengths: np.ndarray,
    min_len: int | None,
) -> dict[str, Any]:
    mask = np.ones_like(lengths, dtype=bool) if min_len is None else (lengths >= min_len)
    n = int(np.sum(mask))
    if n == 0:
        return {"available": False, "num_samples": 0}
    fid = compute_fidelity_metrics(y_true=y_true[mask], fp32_logits=fp_logits[mask], test_logits=fx_logits[mask])
    fp_preds = np.argmax(fp_logits[mask], axis=-1)
    fx_preds = np.argmax(fx_logits[mask], axis=-1)
    changed = int(np.sum(fp_preds != fx_preds))
    return {
        "available": True,
        "fp32_correct": int(np.sum(fp_preds == y_true[mask])),
        "fxp_correct": int(np.sum(fx_preds == y_true[mask])),
        "changed_predictions": changed,
        **fid,
    }


def evaluate_shd_fp_and_fxp(
    *,
    k_val: int,
    seed: int,
    model: VariableDtSpikingSSM,
    val_payload: dict[str, Any],
    test_payload: dict[str, Any],
    test_lengths: np.ndarray,
    ckpt_path: Path,
) -> dict[str, Any]:
    """Phases D & E: Run FP32 and fixed-point emulation on exact same real SHD test samples."""
    out_p = SHD_ROOT / "per_sample_results" / f"shd_k{k_val}_s{seed}_fp_fxp.json"
    if out_p.is_file():
        loaded_fxp: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8"))
        return loaded_fxp

    model.eval().cpu()
    val_loader = DataLoader(FrozenTokenDataset(val_payload), batch_size=32, shuffle=False, collate_fn=frozen_token_collate)
    cal_batches = []
    for idx, vb in enumerate(val_loader):
        if idx >= 6:
            break
        safe_l = vb.token_lengths.clamp(min=1, max=max(1, int(vb.tokens.shape[1])))
        cal_batches.append((vb.tokens.float(), safe_l, vb.token_timestamps_us))
    cal_stats = calibrate_fixed_point_scales(model, cal_batches)

    test_loader = DataLoader(FrozenTokenDataset(test_payload), batch_size=32, shuffle=False, collate_fn=frozen_token_collate)
    fp_logits_list, y_list, test_batches_np = [], [], []
    t_fp0 = time.perf_counter()
    with torch.no_grad():
        for tb in test_loader:
            safe_l = tb.token_lengths.clamp(min=1, max=max(1, int(tb.tokens.shape[1])))
            fp_logits_list.append(model(tb.tokens.float(), lengths=safe_l, timestamps_us=tb.token_timestamps_us).numpy())
            y_list.append(tb.targets.numpy())
            test_batches_np.append((tb.tokens.numpy().astype(np.float32), safe_l.numpy(), tb.token_timestamps_us.numpy()))
    fp_dur = time.perf_counter() - t_fp0

    fp_logits = np.concatenate(fp_logits_list, axis=0)
    y_true = np.concatenate(y_list, axis=0)

    platforms: dict[str, Any] = {}
    for pname, contract in (
        ("spinnaker2_int16", PlatformPrecisionContract.spinnaker2_int16()),
        ("loihi2_24bit", PlatformPrecisionContract.loihi2_24bit()),
    ):
        fx = FixedPointVariableDtSpikingSSM(
            fp32_model=model,
            contract=contract,
            decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16),
            calibration=cal_stats,
        )
        t_fx0 = time.perf_counter()
        fx_l, sat_tot, max_a = [], 0, 0.0
        for t_a, l_a, ts_a in test_batches_np:
            res = fx.forward_numpy(t_a, l_a, ts_a)
            fx_l.append(res["logits"])
            sat_tot += int(res["saturation_events"])
            max_a = max(max_a, float(res["max_a_bar_abs"]))
        fx_dur = time.perf_counter() - t_fx0
        fx_logits = np.concatenate(fx_l, axis=0)

        platforms[pname] = {
            "contract": {
                "weight_bits": contract.weight_bits,
                "state_bits": contract.state_bits,
                "lut_bits": 16,
                "decay_method": "log1p_lut(256)",
            },
            "duration_sec": round(fx_dur, 2),
            "saturation_events": sat_tot,
            "max_a_bar_abs": max_a,
            "contraction_satisfied": bool(max_a <= 1.0 + 1e-6),
            "full_test": _cohort_metrics(y_true=y_true, fp_logits=fp_logits, fx_logits=fx_logits, lengths=test_lengths, min_len=None),
            "cohort_ge_128": _cohort_metrics(y_true=y_true, fp_logits=fp_logits, fx_logits=fx_logits, lengths=test_lengths, min_len=128),
            "cohort_ge_512": _cohort_metrics(y_true=y_true, fp_logits=fp_logits, fx_logits=fx_logits, lengths=test_lengths, min_len=512),
        }

    payload = {
        "k_value": k_val,
        "seed": seed,
        "checkpoint_path": str(ckpt_path).replace("\\", "/"),
        "fp32_duration_sec": round(fp_dur, 2),
        "num_test_samples": int(y_true.size),
        "platforms": platforms,
    }
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sp2 = platforms["spinnaker2_int16"]["full_test"]
    l2 = platforms["loihi2_24bit"]["full_test"]
    print(
        f"[FXP] K={k_val} s={seed} | FP32={sp2['fp32_accuracy']:.4f} | "
        f"SP2={sp2['target_accuracy']:.4f} ({sp2['retention_pct']:.2f}%) | "
        f"L2={l2['target_accuracy']:.4f} ({l2['retention_pct']:.2f}%)",
        flush=True,
    )
    return payload


def execute_all() -> None:
    """Execute full WP3.3 pipeline."""
    run_baseline_audit()
    build_execution_queue()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Objective A: Full Sequential MNIST
    run_full_sequential_mnist(device)

    # 2. Objective B & C: SHD K=128 and K=512
    raw_dm = build_shd_datamodule(
        data_root="data",
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        num_workers=0,
        pin_memory=False,
        representation_mode="raw_events",
    )
    cal = calibrate_shd_k512(raw_dm)
    theta_128 = float(cal["k128_reference"]["calibrated_threshold"])
    theta_512 = float(cal["k512_calibrated"]["calibrated_threshold"])

    tok_128 = SigmaDeltaTokenizer(
        input_channels=700,
        token_dim=700,
        threshold=theta_128,
        norm_type="l1",
        step_us=500.0,
        reset_mode="soft_reset",
        binary_output=True,
        max_tokens=256,
        mode="event_driven",
    )
    tok_512 = SigmaDeltaTokenizer(
        input_channels=700,
        token_dim=700,
        threshold=theta_512,
        norm_type="l1",
        step_us=500.0,
        reset_mode="soft_reset",
        binary_output=True,
        max_tokens=1024,
        mode="event_driven",
    )

    val_loader = DataLoader(raw_dm.val_dataset, batch_size=16, shuffle=False, collate_fn=sparse_event_collate)
    test_loader = DataLoader(raw_dm.test_dataset, batch_size=16, shuffle=False, collate_fn=sparse_event_collate)

    print("[TOK] Tokenizing SHD val/test at K=128 (max_tokens=256)...", flush=True)
    val_128, _ = _tokenize_shd_split(val_loader, tok_128, max_tokens=256)
    test_128, len_128 = _tokenize_shd_split(test_loader, tok_128, max_tokens=256)

    for seed in SEEDS:
        ckpt_128 = PHASE3_K128_ROOT / f"seed_{seed}" / "checkpoints" / "best_model.pt"
        m128, _, _ = load_and_verify_checkpoint(ckpt_128, expected_budget=128, expected_graded_bits=None)
        evaluate_shd_fp_and_fxp(
            k_val=128,
            seed=seed,
            model=m128,
            val_payload=val_128,
            test_payload=test_128,
            test_lengths=len_128,
            ckpt_path=ckpt_128,
        )
    del val_128, test_128

    print("[TOK] Tokenizing SHD train/val/test at K=512 (max_tokens=1024)...", flush=True)
    train_loader = DataLoader(raw_dm.train_dataset, batch_size=16, shuffle=False, collate_fn=sparse_event_collate)
    train_512, _ = _tokenize_shd_split(train_loader, tok_512, max_tokens=1024)
    val_512, _ = _tokenize_shd_split(val_loader, tok_512, max_tokens=1024)
    test_512, len_512 = _tokenize_shd_split(test_loader, tok_512, max_tokens=1024)

    len_stats = {
        "k128_test": _length_stats(len_128),
        "k512_test": _length_stats(len_512),
    }
    (SHD_ROOT / "token_length_statistics.json").write_text(json.dumps(len_stats, indent=2), encoding="utf-8")
    print(f"[LEN] K=128 test stats: {len_stats['k128_test']}", flush=True)
    print(f"[LEN] K=512 test stats: {len_stats['k512_test']}", flush=True)

    train_shd_k512(train_512, val_512, device=device)

    for seed in SEEDS:
        ckpt_512 = SHD_ROOT / "checkpoints" / f"shd_k512_dirac_s{seed}_best.pt"
        m512 = VariableDtSpikingSSM(
            input_dim=700,
            d_model=128,
            num_classes=20,
            state_dim=64,
            num_layers=2,
            dropout=0.1,
            pooling="mean",
            discretization="dirac",
            spiking_mode="parallel_no_reset",
            output_mode="binary",
            recurrence_mode="parallel",
            initial_dt_mode="onset",
            delta_t_mode="true_delta_t",
            reference_dt_sec=0.01,
        )
        sd512 = torch.load(ckpt_512, map_location="cpu", weights_only=False)["model_state_dict"]
        m512.load_state_dict(sd512, strict=True)
        evaluate_shd_fp_and_fxp(
            k_val=512,
            seed=seed,
            model=m512,
            val_payload=val_512,
            test_payload=test_512,
            test_lengths=len_512,
            ckpt_path=ckpt_512,
        )

    aggregate_and_plot(len_128=len_128, len_512=len_512)


def aggregate_and_plot(len_128: np.ndarray | None = None, len_512: np.ndarray | None = None) -> dict[str, Any]:
    """Generate CSVs, JSON summaries, plots, and manifest."""
    audit = run_baseline_audit()
    queue = build_execution_queue()

    smnist_sum = json.loads((SMNIST_ROOT / "training_summary.json").read_text(encoding="utf-8"))
    len_stats = json.loads((SHD_ROOT / "token_length_statistics.json").read_text(encoding="utf-8"))

    fp_rows, fxp_rows = [], []
    for k_val in (128, 512):
        for seed in SEEDS:
            p = SHD_ROOT / "per_sample_results" / f"shd_k{k_val}_s{seed}_fp_fxp.json"
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            sp2 = d["platforms"]["spinnaker2_int16"]
            fp_rows.append(
                {
                    "k_value": k_val,
                    "seed": seed,
                    "full_test_acc": sp2["full_test"]["fp32_accuracy"],
                    "cohort_ge_128_n": sp2["cohort_ge_128"]["num_samples"],
                    "cohort_ge_128_acc": sp2["cohort_ge_128"].get("fp32_accuracy"),
                    "cohort_ge_512_n": sp2["cohort_ge_512"]["num_samples"],
                    "cohort_ge_512_acc": sp2["cohort_ge_512"].get("fp32_accuracy"),
                }
            )
            for pname in ("spinnaker2_int16", "loihi2_24bit"):
                pl = d["platforms"][pname]
                for cname in ("full_test", "cohort_ge_128", "cohort_ge_512"):
                    co = pl[cname]
                    if not co.get("available"):
                        continue
                    fxp_rows.append(
                        {
                            "k_value": k_val,
                            "seed": seed,
                            "platform": pname,
                            "cohort": cname,
                            "num_samples": co["num_samples"],
                            "fp32_acc": co["fp32_accuracy"],
                            "fxp_acc": co["target_accuracy"],
                            "retention_pct": co["retention_pct"],
                            "delta_pp": co["delta_accuracy_pp"],
                            "agreement_pct": co["prediction_agreement_pct"],
                            "changed_predictions": co["changed_predictions"],
                            "saturation_events": pl["saturation_events"],
                            "logit_mae": co["logit_mae"],
                            "logit_cos_sim": co["logit_cosine_similarity_mean"],
                        }
                    )

    pd.DataFrame(fp_rows).to_csv(SHD_ROOT / "floating_point_results.csv", index=False)
    df_fxp = pd.DataFrame(fxp_rows)
    df_fxp.to_csv(SHD_ROOT / "fixed_point_results.csv", index=False)

    ret_summary: dict[str, Any] = {}
    for (k_val, pname, cname), grp in df_fxp.groupby(["k_value", "platform", "cohort"]):
        key = f"k{k_val}_{pname}_{cname}"
        ret_summary[key] = {
            "n_seeds": int(len(grp)),
            "num_samples": int(grp["num_samples"].iloc[0]),
            "fp32_acc_mean": float(grp["fp32_acc"].mean()),
            "fxp_acc_mean": float(grp["fxp_acc"].mean()),
            "retention_pct_mean": float(grp["retention_pct"].mean()),
            "agreement_pct_mean": float(grp["agreement_pct"].mean()),
            "saturation_events_total": int(grp["saturation_events"].sum()),
        }
    (SHD_ROOT / "fixed_point_retention.json").write_text(json.dumps(ret_summary, indent=2), encoding="utf-8")

    # Plots
    # 1. Sequential MNIST T=784
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    s_seeds = [str(r["seed"]) for r in smnist_sum["seeds"]]
    s_accs = [r["test_accuracy"] * 100.0 for r in smnist_sum["seeds"]]
    ax.bar(s_seeds, s_accs, color="#2563eb", alpha=0.85)
    ax.axhline(smnist_sum["test_acc_mean"] * 100.0, color="#dc2626", linestyle="--", label=f"Mean: {smnist_sum['test_acc_mean']*100:.2f}%")
    ax.set_title("Full Sequential MNIST (60k/10k, T=784) — VariableDtSpikingSSM")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Official Test Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_ROOT / "sequential_mnist_full_t784.png", dpi=180)
    plt.close(fig)

    # 2. SHD token length distribution (if arrays provided)
    if len_128 is not None and len_512 is not None:
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        ax.hist(len_128, bins=30, alpha=0.6, label=f"K=128 (mean={np.mean(len_128):.1f})")
        ax.hist(len_512, bins=35, alpha=0.6, label=f"K=512 (mean={np.mean(len_512):.1f})")
        ax.axvline(512, color="black", linestyle="--", label="L=512 threshold")
        ax.set_title("SHD Official Test Set (N=2,264) Effective Token Lengths")
        ax.set_xlabel("Effective Token Length (excluding padding)")
        ax.set_ylabel("Sample Count")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS_ROOT / "shd_token_length_distribution.png", dpi=180)
        plt.close(fig)

    # 3. SHD accuracy vs token budget
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    k_vals = [128, 512]
    fp_means = [
        ret_summary["k128_spinnaker2_int16_full_test"]["fp32_acc_mean"] * 100.0,
        ret_summary["k512_spinnaker2_int16_full_test"]["fp32_acc_mean"] * 100.0,
    ]
    sp2_means = [
        ret_summary["k128_spinnaker2_int16_full_test"]["fxp_acc_mean"] * 100.0,
        ret_summary["k512_spinnaker2_int16_full_test"]["fxp_acc_mean"] * 100.0,
    ]
    l2_means = [
        ret_summary["k128_loihi2_24bit_full_test"]["fxp_acc_mean"] * 100.0,
        ret_summary["k512_loihi2_24bit_full_test"]["fxp_acc_mean"] * 100.0,
    ]
    x_pos = np.arange(len(k_vals))
    w = 0.25
    ax.bar(x_pos - w, fp_means, width=w, label="FP32")
    ax.bar(x_pos, sp2_means, width=w, label="SpiNNaker2 INT16")
    ax.bar(x_pos + w, l2_means, width=w, label="Loihi2 24-bit")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"K={k}" for k in k_vals])
    ax.set_title("SHD Real-Data Accuracy vs. Token Budget (FP32 vs. Fixed-Point)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_ROOT / "shd_accuracy_vs_token_budget.png", dpi=180)
    plt.close(fig)

    # 4. Fixed-point retention vs length cohort
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    cohorts = ["k128_spinnaker2_int16_full_test", "k512_spinnaker2_int16_full_test", "k512_spinnaker2_int16_cohort_ge_512"]
    c_labels = ["K=128 Full", "K=512 Full", "K=512 (L≥512)"]
    rets = [ret_summary[c]["retention_pct_mean"] for c in cohorts if c in ret_summary]
    ax.bar(c_labels[: len(rets)], rets, color="#16a34a", alpha=0.85)
    ax.axhline(95.0, color="#dc2626", linestyle="--", label="95% H5 threshold")
    ax.set_title("Fixed-Point Retention (SpiNNaker2 INT8w/INT16s) on Real SHD")
    ax.set_ylabel("Retention (% of FP32)")
    ax.set_ylim(85, 105)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_ROOT / "fixed_point_retention_vs_length.png", dpi=180)
    plt.close(fig)

    shd_manifest_p = Path("data/manifests/shd_raw_manifest.json")
    manifest = {
        "work_package": "WP3.3",
        "description": "Real Long-Sequence Evidence: Full sMNIST (T=784) + SHD K=128/K=512 FP32 & Fixed-Point",
        "repository": "neuromorphic-representation-learning",
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "datasets": {
            "sequential_mnist": {"train_plus_val": 60000, "test": 10000, "sequence_length": 784},
            "shd": {
                "train": 7340,
                "val": 816,
                "test": 2264,
                "manifest_path": str(shd_manifest_p).replace("\\", "/"),
                "manifest_sha256": _sha256_file(shd_manifest_p),
            },
        },
        "token_length_statistics": len_stats,
        "fixed_point_retention_summary": ret_summary,
        "all_phase3_k128_valid": audit["phase3_k128_all_valid"],
        "queue_summary": {"total_jobs": queue["total_jobs"], "completed_jobs": sum(1 for j in queue["jobs"] if j["status"] == "COMPLETED")},
        "known_limitations": [
            "Fixed-point emulation is software-level validation (not physical Loihi 2 or SpiNNaker2 silicon).",
            "K=128 reuses Phase 3 ZOH checkpoints; K=512 trains Dirac checkpoints.",
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="WP3.3 Real Long-Sequence Evidence orchestrator.")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--prepare-queue", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.audit_only:
        a = run_baseline_audit()
        print(f"Baseline audit -> {BASELINE_AUDIT_PATH} (k128_valid={a['phase3_k128_all_valid']})")
        return 0
    if args.prepare_queue:
        run_baseline_audit()
        q = build_execution_queue()
        print(f"Execution queue -> {QUEUE_PATH} (total_jobs={q['total_jobs']})")
        return 0
    if args.execute:
        execute_all()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
