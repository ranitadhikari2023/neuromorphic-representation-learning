"""Wave 4 Cross-Modal Data Validation Runner (Phase 4.1)."""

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
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from neuromorphic_learning.data.base import RawEventBatch  # noqa: E402
from neuromorphic_learning.data.datasets.phase3.dvs_gesture_raw_events import (  # noqa: E402
    SpatialPatchEventTokenizer,
    build_dvs_gesture_raw_datamodule,
)
from neuromorphic_learning.data.datasets.phase3.nmnist_raw_events import (  # noqa: E402
    build_nmnist_raw_datamodule,
)
from neuromorphic_learning.data.datasets.phase3.ssc_raw_events import (  # noqa: E402
    build_ssc_raw_datamodule,
)
from neuromorphic_learning.data.datasets.phase3.token_cache import (  # noqa: E402
    frozen_token_collate,
)
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.decay_approximations import DecayApproximationConfig  # noqa: E402
from neuromorphic_learning.evaluation.phase4.fixed_point import (  # noqa: E402
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM  # noqa: E402
from neuromorphic_learning.tokenization.graded import GradedQuantizer  # noqa: E402
from neuromorphic_learning.tokenization.sigma_delta import (  # noqa: E402
    SigmaDeltaTokenizer,
    calibrate_sigma_delta_threshold,
)
from neuromorphic_learning.utils.reproducibility import set_seed  # noqa: E402

WAVE4_ROOT = Path("results/phase-4.1/wave-4")
QUEUE_PATH = WAVE4_ROOT / "execution_queue.json"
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


def _env_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def _aggregate_seeds(values: list[float]) -> dict[str, Any]:
    if len(values) < 3:
        return {
            "n_valid": len(values),
            "values": values,
            "mean": None,
            "std": None,
            "note": "Mean ± std omitted because fewer than 3 valid independent seeds exist.",
        }
    return {
        "n_valid": len(values),
        "values": values,
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
    }


def _inspect_raw_dataset_integrity(
    dm: Any,
    *,
    max_channel: int,
    dataset_name: str,
) -> dict[str, Any]:
    """Validate raw event splits: counts, class distribution, timestamps, channels, polarities."""
    splits: dict[str, Any] = {}
    for split_name, ds in (
        ("train", dm.train_dataset),
        ("val", dm.val_dataset),
        ("test", dm.test_dataset),
    ):
        n = len(ds)
        ev_counts: list[int] = []
        durs: list[float] = []
        class_counts: Counter[int] = Counter()
        empty_samples = 0
        invalid_ts = 0
        invalid_ch = 0
        invalid_pol = 0

        for idx in range(n):
            item, lbl = ds[idx]
            class_counts[int(lbl)] += 1
            t_us = item["t_us"]
            x = item["x"]
            p = item["p"]
            cnt = int(t_us.numel())
            ev_counts.append(cnt)
            durs.append(float(item["duration_us"]))
            if cnt == 0:
                empty_samples += 1
                continue
            if bool((t_us[1:] < t_us[:-1]).any().item()) or bool((t_us < 0).any().item()):
                invalid_ts += 1
            if bool((x < 0).any().item()) or bool((x >= max_channel).any().item()):
                invalid_ch += 1
            if bool((p < 0).any().item()) or bool((p > 1).any().item()):
                invalid_pol += 1

        ev_arr = np.asarray(ev_counts, dtype=np.int64)
        dur_arr = np.asarray(durs, dtype=np.float64)
        splits[split_name] = {
            "num_samples": n,
            "empty_samples": empty_samples,
            "invalid_timestamp_samples": invalid_ts,
            "invalid_channel_samples": invalid_ch,
            "invalid_polarity_samples": invalid_pol,
            "class_distribution": {str(k): int(v) for k, v in sorted(class_counts.items())},
            "event_count_stats": {
                "min": int(ev_arr.min()) if n > 0 else 0,
                "median": float(np.median(ev_arr)) if n > 0 else 0.0,
                "mean": float(ev_arr.mean()) if n > 0 else 0.0,
                "p95": float(np.percentile(ev_arr, 95)) if n > 0 else 0.0,
                "max": int(ev_arr.max()) if n > 0 else 0,
            },
            "duration_us_stats": {
                "min": float(dur_arr.min()) if n > 0 else 0.0,
                "median": float(np.median(dur_arr)) if n > 0 else 0.0,
                "mean": float(dur_arr.mean()) if n > 0 else 0.0,
                "max": float(dur_arr.max()) if n > 0 else 0.0,
            },
        }
    return {
        "dataset": dataset_name,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "splits": splits,
    }


def _tokenize_split_to_payload(
    loader: DataLoader[Any],
    tokenizer: torch.nn.Module,
    *,
    max_tokens: int,
    quantizer: GradedQuantizer | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    row_list: list[torch.Tensor] = []
    col_list: list[torch.Tensor] = []
    val_list: list[torch.Tensor] = []
    ts_list: list[torch.Tensor] = []
    len_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []
    token_dim: int = 0

    tokenizer.eval()
    with torch.no_grad():
        for batch in loader:
            assert isinstance(batch, RawEventBatch)
            out = tokenizer(batch, max_tokens=max_tokens)
            tokens = out.tokens
            if quantizer is not None:
                tokens = quantizer(tokens)
            token_dim = int(tokens.shape[2])
            # Store sparse non-zero coordinates to avoid 20+ GB dense RAM allocation
            for b in range(int(tokens.shape[0])):
                l_b = int(out.token_lengths[b].item())
                l_safe = max(1, l_b)
                t_slice = tokens[b, :l_safe].cpu()
                nz = torch.nonzero(t_slice != 0, as_tuple=False)
                row_list.append(nz[:, 0].to(torch.int16))
                col_list.append(nz[:, 1].to(torch.int16))
                val_list.append(t_slice[nz[:, 0], nz[:, 1]].to(torch.float32))
                ts_list.append(out.token_timestamps_us[b, :l_safe].cpu().to(torch.float64))
                len_list.append(torch.tensor(l_b, dtype=torch.long))
                if batch.targets is not None:
                    tgt_list.append(batch.targets[b].cpu().to(torch.long))

    lengths_np = torch.stack(len_list).numpy()
    payload = {
        "rows": row_list,
        "cols": col_list,
        "vals": val_list,
        "token_dim": token_dim,
        "timestamps_us": ts_list,
        "token_lengths": torch.stack(len_list),
        "targets": torch.stack(tgt_list),
        "is_graded": quantizer is not None,
    }
    return payload, lengths_np


class _VariableLenTokenDataset(torch.utils.data.Dataset[tuple[dict[str, Any], int]]):
    """Memory-efficient sparse variable-length token dataset."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.rows: list[torch.Tensor] = payload["rows"]
        self.cols: list[torch.Tensor] = payload["cols"]
        self.vals: list[torch.Tensor] = payload["vals"]
        self.token_dim: int = int(payload["token_dim"])
        self.timestamps_us: list[torch.Tensor] = payload["timestamps_us"]
        self.token_lengths: torch.Tensor = payload["token_lengths"]
        self.targets: torch.Tensor = payload["targets"]
        self.is_graded: bool = bool(payload.get("is_graded", False))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[dict[str, Any], int]:
        l_actual = int(self.token_lengths[idx].item())
        l_safe = max(0, l_actual)
        dense = torch.zeros((l_safe, self.token_dim), dtype=torch.float32)
        r = self.rows[idx].to(torch.long)
        c = self.cols[idx].to(torch.long)
        if r.numel() > 0 and l_safe > 0:
            dense[r, c] = self.vals[idx]
        return (
            {
                "tokens": dense,
                "timestamps_us": self.timestamps_us[idx][:l_safe],
                "token_length": l_actual,
                "raw_event_count": 0,
                "duration_us": float(self.timestamps_us[idx][-1].item()) if self.timestamps_us[idx].numel() > 0 else 0.0,
                "is_graded": self.is_graded,
                "ac_ops": 0.0,
                "mac_ops": 0.0,
            },
            int(self.targets[idx].item()),
        )


def _train_arch01_on_tokens(
    *,
    modality_dir: Path,
    dataset_name: str,
    input_dim: int,
    num_classes: int,
    train_payload: dict[str, Any],
    val_payload: dict[str, Any],
    test_payload: dict[str, Any],
    seeds: tuple[int, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    tokenizer_cfg: dict[str, Any],
    dataset_manifest_sha256: str | None,
    command_str: str,
) -> list[dict[str, Any]]:
    runs_dir = modality_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    train_ds = _VariableLenTokenDataset(train_payload)
    val_ds = _VariableLenTokenDataset(val_payload)
    test_ds = _VariableLenTokenDataset(test_payload)

    results: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = runs_dir / f"seed_{seed}"
        ckpt_dir = seed_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = ckpt_dir / "best_model.pt"
        eval_p = seed_dir / "fp32_eval.json"
        if eval_p.is_file() and ckpt_p.is_file():
            print(f"[SKIP] {dataset_name} seed={seed} already trained.", flush=True)
            results.append(json.loads(eval_p.read_text(encoding="utf-8")))
            continue

        set_seed(seed, deterministic_cudnn=True, warn_only=True)
        g_train = torch.Generator()
        g_train.manual_seed(seed)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, generator=g_train, collate_fn=frozen_token_collate
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=frozen_token_collate)
        test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=frozen_token_collate)

        model_cfg = {
            "architecture": "variable_dt_spiking_ssm",
            "input_dim": input_dim,
            "d_model": 128,
            "num_classes": num_classes,
            "state_dim": 64,
            "num_layers": 2,
            "dropout": 0.1,
            "pooling": "mean",
            "discretization": "dirac",
            "spiking_mode": "parallel_no_reset",
            "output_mode": "graded_8bit",
            "recurrence_mode": "parallel",
            "initial_dt_mode": "onset",
            "delta_t_mode": "true_delta_t",
            "reference_dt_sec": 0.01,
            "learnable_vth": True,
            "qat_enabled": True,
            "qat_weight_bits": 8,
            "qat_state_bits": 16,
        }
        model = VariableDtSpikingSSM(
            input_dim=input_dim,
            d_model=128,
            num_classes=num_classes,
            state_dim=64,
            num_layers=2,
            dropout=0.1,
            pooling="mean",
            discretization="dirac",
            spiking_mode="parallel_no_reset",
            output_mode="graded_8bit",
            recurrence_mode="parallel",
            initial_dt_mode="onset",
            delta_t_mode="true_delta_t",
            reference_dt_sec=0.01,
            learnable_vth=True,
            qat_enabled=True,
            qat_weight_bits=8,
            qat_state_bits=16,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        best_val = -1.0
        best_epoch = 0
        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss, tr_corr, tr_tot = 0.0, 0, 0
            for tb in train_loader:
                tok = tb.tokens.to(device)
                ts = tb.token_timestamps_us.to(device)
                lens = tb.token_lengths.clamp(min=1, max=max(1, int(tok.shape[1]))).to(device)
                y = tb.targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model.forward_with_stats(tok, lengths=lens, timestamps_us=ts)
                loss = criterion(out.logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tr_loss += float(loss.item()) * int(y.size(0))
                tr_corr += int((out.logits.argmax(dim=-1) == y).sum().item())
                tr_tot += int(y.size(0))
            scheduler.step()

            model.eval()
            va_loss, va_corr, va_tot = 0.0, 0, 0
            with torch.no_grad():
                for vb in val_loader:
                    tok = vb.tokens.to(device)
                    ts = vb.token_timestamps_us.to(device)
                    lens = vb.token_lengths.clamp(min=1, max=max(1, int(tok.shape[1]))).to(device)
                    y = vb.targets.to(device)
                    logits = model(tok, lengths=lens, timestamps_us=ts)
                    va_loss += float(criterion(logits, y).item()) * int(y.size(0))
                    va_corr += int((logits.argmax(dim=-1) == y).sum().item())
                    va_tot += int(y.size(0))

            tr_acc = tr_corr / max(1, tr_tot)
            va_acc = va_corr / max(1, va_tot)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": tr_loss / max(1, tr_tot),
                    "train_acc": tr_acc,
                    "val_loss": va_loss / max(1, va_tot),
                    "val_acc": va_acc,
                }
            )
            if va_acc > best_val:
                best_val = va_acc
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "seed": seed,
                        "best_val_accuracy": best_val,
                        "model_config": model_cfg,
                        "tokenizer_config": tokenizer_cfg,
                        "model_state_dict": model.state_dict(),
                    },
                    ckpt_p,
                )
            print(f"[{dataset_name} s={seed} ep={epoch:02d}/{epochs}] tr_acc={tr_acc:.4f} val_acc={va_acc:.4f}", flush=True)

        train_dur = time.perf_counter() - t0
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
            if device.type == "cuda"
            else 0.0
        )

        # Evaluate best checkpoint on test split
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        test_lens: list[int] = []
        with torch.no_grad():
            for tb in test_loader:
                tok = tb.tokens.to(device)
                ts = tb.token_timestamps_us.to(device)
                lens = tb.token_lengths.clamp(min=1, max=max(1, int(tok.shape[1]))).to(device)
                logits = model(tok, lengths=lens, timestamps_us=ts)
                y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
                y_true.extend(tb.targets.tolist())
                test_lens.extend(tb.token_lengths.tolist())

        metrics = compute_classification_metrics(y_true, y_pred, include_confusion_matrix=False)
        len_arr = np.asarray(test_lens, dtype=np.float64)
        eval_rec = {
            "dataset": dataset_name,
            "seed": seed,
            "parameter_count": model.count_parameters(),
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val,
            "test_accuracy": float(metrics["accuracy"]),
            "test_f1_macro": float(metrics["f1_macro"]),
            "num_test_samples": len(y_true),
            "test_token_length_mean": float(len_arr.mean()),
            "test_token_length_std": float(len_arr.std()),
            "test_token_length_max": int(len_arr.max()),
            "duration_sec": round(train_dur, 2),
            "peak_vram_mb": peak_vram_mb,
            "checkpoint_path": str(ckpt_p).replace("\\", "/"),
            "checkpoint_sha256": _sha256_file(ckpt_p),
        }
        (seed_dir / "config.json").write_text(
            json.dumps({"model": model_cfg, "tokenizer": tokenizer_cfg, "epochs": epochs, "batch_size": batch_size, "lr": lr}, indent=2),
            encoding="utf-8",
        )
        (seed_dir / "training_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        eval_p.write_text(json.dumps(eval_rec, indent=2), encoding="utf-8")
        (seed_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "experiment_id": f"wave4_{dataset_name}_s{seed}",
                    "dataset": dataset_name,
                    "seed": seed,
                    "git_commit": _git_commit(),
                    "environment": _env_info(),
                    "dataset_manifest_sha256": dataset_manifest_sha256,
                    "command": command_str,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "checkpoint_sha256": eval_rec["checkpoint_sha256"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        results.append(eval_rec)
        print(f"[DONE] {dataset_name} s={seed} test_acc={eval_rec['test_accuracy']:.4f} ({train_dur:.1f}s)", flush=True)
    return results


def _run_fxp_eval_for_modality(
    *,
    modality_dir: Path,
    dataset_name: str,
    val_payload: dict[str, Any],
    test_payload: dict[str, Any],
    seeds: tuple[int, ...],
) -> list[dict[str, Any]]:
    runs_dir = modality_dir / "runs"
    val_ds = _VariableLenTokenDataset(val_payload)
    test_ds = _VariableLenTokenDataset(test_payload)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=frozen_token_collate)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=frozen_token_collate)

    cal_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for idx, vb in enumerate(val_loader):
        if idx >= 6:
            break
        safe_l = vb.token_lengths.clamp(min=1, max=max(1, int(vb.tokens.shape[1])))
        cal_batches.append((vb.tokens.float(), safe_l, vb.token_timestamps_us))

    fxp_results: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = runs_dir / f"seed_{seed}"
        ckpt_p = seed_dir / "checkpoints" / "best_model.pt"
        out_p = seed_dir / "fixed_point_report.json"
        if out_p.is_file():
            print(f"[SKIP] {dataset_name} FXP seed={seed} already evaluated.", flush=True)
            fxp_results.append(json.loads(out_p.read_text(encoding="utf-8")))
            continue

        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        m_cfg = ckpt["model_config"]
        model = VariableDtSpikingSSM(
            input_dim=int(m_cfg["input_dim"]),
            d_model=int(m_cfg["d_model"]),
            num_classes=int(m_cfg["num_classes"]),
            state_dim=int(m_cfg["state_dim"]),
            num_layers=int(m_cfg["num_layers"]),
            dropout=float(m_cfg["dropout"]),
            pooling=str(m_cfg["pooling"]),
            discretization=str(m_cfg["discretization"]),
            spiking_mode=str(m_cfg["spiking_mode"]),
            output_mode=str(m_cfg["output_mode"]),
            recurrence_mode=str(m_cfg["recurrence_mode"]),
            initial_dt_mode=str(m_cfg["initial_dt_mode"]),
            delta_t_mode=str(m_cfg["delta_t_mode"]),
            reference_dt_sec=float(m_cfg["reference_dt_sec"]),
            learnable_vth=bool(m_cfg["learnable_vth"]),
            qat_enabled=bool(m_cfg["qat_enabled"]),
            qat_weight_bits=int(m_cfg["qat_weight_bits"]),
            qat_state_bits=int(m_cfg["qat_state_bits"]),
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        cal_stats = calibrate_fixed_point_scales(model, cal_batches)

        fp_logits_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        with torch.no_grad():
            for tb in test_loader:
                safe_l = tb.token_lengths.clamp(min=1, max=max(1, int(tb.tokens.shape[1])))
                fp_logits_list.append(model(tb.tokens.float(), lengths=safe_l, timestamps_us=tb.token_timestamps_us).numpy())
                y_list.append(tb.targets.numpy())

        fp_logits = np.concatenate(fp_logits_list, axis=0)
        y_true = np.concatenate(y_list, axis=0)
        fp_acc = float((fp_logits.argmax(axis=-1) == y_true).mean())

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
            t0 = time.perf_counter()
            fx_l, sat_tot, max_a = [], 0, 0.0
            for tb in test_loader:
                safe_l = tb.token_lengths.clamp(min=1, max=max(1, int(tb.tokens.shape[1])))
                res = fx.forward_numpy(
                    tb.tokens.numpy().astype(np.float32),
                    safe_l.numpy(),
                    tb.token_timestamps_us.numpy(),
                )
                fx_l.append(res["logits"])
                sat_tot += int(res["saturation_events"])
                max_a = max(max_a, float(res["max_a_bar_abs"]))
            fx_dur = time.perf_counter() - t0
            fx_logits = np.concatenate(fx_l, axis=0)
            fx_acc = float((fx_logits.argmax(axis=-1) == y_true).mean())
            platforms[pname] = {
                "fp32_accuracy": fp_acc,
                "fixed_point_accuracy": fx_acc,
                "abs_diff_pp": round((fx_acc - fp_acc) * 100.0, 4),
                "relative_retention_pct": round((fx_acc / max(fp_acc, 1e-12)) * 100.0, 4),
                "saturation_events": sat_tot,
                "max_a_bar_abs": max_a,
                "contraction_satisfied": bool(max_a <= 1.0 + 1e-6),
                "duration_sec": round(fx_dur, 2),
            }

        rec = {
            "dataset": dataset_name,
            "seed": seed,
            "num_test_samples": int(y_true.size),
            "fp32_accuracy": fp_acc,
            "platforms": platforms,
        }
        out_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        fxp_results.append(rec)
        sp2 = platforms["spinnaker2_int16"]
        l2 = platforms["loihi2_24bit"]
        print(
            f"[FXP {dataset_name} s={seed}] FP32={fp_acc:.4f} | SP2={sp2['fixed_point_accuracy']:.4f} ({sp2['relative_retention_pct']:.2f}%) | L2={l2['fixed_point_accuracy']:.4f} ({l2['relative_retention_pct']:.2f}%)",
            flush=True,
        )
    return fxp_results


def run_nmnist(args: argparse.Namespace) -> None:
    modality_dir = WAVE4_ROOT / "n-mnist"
    modality_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("data/processed/phase3_token_caches")
    cache_dir.mkdir(parents=True, exist_ok=True)

    dm = build_nmnist_raw_datamodule(
        data_root="data",
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        first_saccade_only=True,
        stabilize=False,
        representation_mode="raw_events",
        use_disk_cache=True,
    )

    manifest_p = modality_dir / "dataset_manifest.json"
    if not manifest_p.is_file():
        integrity = _inspect_raw_dataset_integrity(dm, max_channel=2312, dataset_name="nmnist")
        meta = dm.metadata
        manifest = {
            "dataset": "N-MNIST",
            "version": meta.version,
            "source": meta.source,
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "extraction_location": "data/raw/NMNIST",
            "csr_cache_location": "data/processed/nmnist_raw_events_csr",
            "checksums_sha256": meta.checksums_sha256,
            "checksums_md5": meta.checksums_md5,
            "splits": {
                "train": meta.train_size,
                "val": meta.val_size,
                "test": meta.test_size,
            },
            "integrity": integrity,
        }
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[N-MNIST] Wrote {manifest_p}", flush=True)

    cal_p = modality_dir / "tokenizer_calibration.json"
    if not cal_p.is_file():
        val_loader = DataLoader(dm.val_dataset, batch_size=32, shuffle=False, collate_fn=dm.collate_fn)
        cal = calibrate_sigma_delta_threshold(
            val_dataloader=val_loader,
            target_tokens=32.0,
            input_channels=2312,
            token_dim=2312,
            norm_type="l1",
            tau_r_us=None,
            step_us=500.0,
            reset_mode="soft_reset",
            max_tokens=128,
            max_iters=18,
            low_thresh=1.0,
            high_thresh=200.0,
            device="cpu",
        )
        cal_p.write_text(json.dumps(cal, indent=2), encoding="utf-8")
        print(f"[N-MNIST] Calibrated SigmaDelta K=32: theta={cal['calibrated_threshold']}", flush=True)
    else:
        cal = json.loads(cal_p.read_text(encoding="utf-8"))

    theta = float(cal["calibrated_threshold"])
    tok_cfg = {
        "name": "sigma_delta",
        "input_channels": 2312,
        "token_dim": 2312,
        "threshold": theta,
        "norm_type": "l1",
        "step_us": 500.0,
        "reset_mode": "soft_reset",
        "binary_output": False,
        "graded_bits": 8,
        "max_tokens": 128,
    }
    tok_cache_p = cache_dir / "nmnist_sigma_delta_k32_graded8b.pt"
    if tok_cache_p.is_file():
        cached = torch.load(tok_cache_p, map_location="cpu", weights_only=False)
        train_pay, val_pay, test_pay = cached["train"], cached["val"], cached["test"]
    else:
        tok = SigmaDeltaTokenizer(
            input_channels=2312,
            token_dim=2312,
            threshold=theta,
            norm_type="l1",
            step_us=500.0,
            reset_mode="soft_reset",
            binary_output=False,
            max_tokens=128,
            mode="event_driven",
        )
        quant = GradedQuantizer(bits=8, symmetric=True)
        tr_l = DataLoader(dm.train_dataset, batch_size=32, shuffle=False, collate_fn=dm.collate_fn)
        va_l = DataLoader(dm.val_dataset, batch_size=32, shuffle=False, collate_fn=dm.collate_fn)
        te_l = DataLoader(dm.test_dataset, batch_size=32, shuffle=False, collate_fn=dm.collate_fn)
        print("[N-MNIST] Tokenizing train/val/test...", flush=True)
        train_pay, _ = _tokenize_split_to_payload(tr_l, tok, max_tokens=128, quantizer=quant)
        val_pay, _ = _tokenize_split_to_payload(va_l, tok, max_tokens=128, quantizer=quant)
        test_pay, _ = _tokenize_split_to_payload(te_l, tok, max_tokens=128, quantizer=quant)
        torch.save({"train": train_pay, "val": val_pay, "test": test_pay}, tok_cache_p)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(args.seeds)
    evals = _train_arch01_on_tokens(
        modality_dir=modality_dir,
        dataset_name="nmnist",
        input_dim=2312,
        num_classes=10,
        train_payload=train_pay,
        val_payload=val_pay,
        test_payload=test_pay,
        seeds=seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        tokenizer_cfg=tok_cfg,
        dataset_manifest_sha256=_sha256_file(manifest_p),
        command_str=" ".join(sys.argv),
    )
    fxps = _run_fxp_eval_for_modality(
        modality_dir=modality_dir,
        dataset_name="nmnist",
        val_payload=val_pay,
        test_payload=test_pay,
        seeds=seeds,
    )
    summary = {
        "dataset": "nmnist",
        "fp32_accuracy": _aggregate_seeds([r["test_accuracy"] for r in evals]),
        "spinnaker2_int16_accuracy": _aggregate_seeds([r["platforms"]["spinnaker2_int16"]["fixed_point_accuracy"] for r in fxps]),
        "loihi2_24bit_accuracy": _aggregate_seeds([r["platforms"]["loihi2_24bit"]["fixed_point_accuracy"] for r in fxps]),
        "spinnaker2_retention_pct": _aggregate_seeds([r["platforms"]["spinnaker2_int16"]["relative_retention_pct"] for r in fxps]),
        "loihi2_retention_pct": _aggregate_seeds([r["platforms"]["loihi2_24bit"]["relative_retention_pct"] for r in fxps]),
        "runs": evals,
        "fixed_point_runs": fxps,
    }
    (modality_dir / "three_seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_dvsgesture(args: argparse.Namespace) -> None:
    modality_dir = WAVE4_ROOT / "dvs128-gesture"
    modality_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("data/processed/phase3_token_caches")
    cache_dir.mkdir(parents=True, exist_ok=True)

    dm = build_dvs_gesture_raw_datamodule(
        data_root="data",
        batch_size=16,
        eval_batch_size=32,
        val_fraction=0.1,
        seed=42,
        spatial_factor=0.25,
        representation_mode="raw_events",
        use_disk_cache=True,
    )

    manifest_p = modality_dir / "dataset_manifest.json"
    if not manifest_p.is_file():
        integrity = _inspect_raw_dataset_integrity(dm, max_channel=2048, dataset_name="dvs_gesture")
        meta = dm.metadata
        manifest = {
            "dataset": "DVS128 Gesture",
            "version": meta.version,
            "source": meta.source,
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "extraction_location": "data/raw/DVSGesture",
            "csr_cache_location": "data/processed/dvs_gesture_raw_events_csr",
            "checksums_sha256": meta.checksums_sha256,
            "checksums_md5": meta.checksums_md5,
            "splits": {
                "train": meta.train_size,
                "val": meta.val_size,
                "test": meta.test_size,
            },
            "integrity": integrity,
        }
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[DVS128] Wrote {manifest_p}", flush=True)

    tok_cfg = {
        "name": "dvs_spatial_patch",
        "width": 32,
        "height": 32,
        "patch_size": 4,
        "token_dim": 64,
        "threshold": 24.0,
        "step_us": 5000.0,
        "max_tokens": 128,
        "binary_output": False,
        "graded_bits": 8,
    }
    tok_cache_p = cache_dir / "dvsgesture_spatial_patch_k128_graded8b.pt"
    if tok_cache_p.is_file():
        cached = torch.load(tok_cache_p, map_location="cpu", weights_only=False)
        train_pay, val_pay, test_pay = cached["train"], cached["val"], cached["test"]
    else:
        tok = SpatialPatchEventTokenizer(
            width=32,
            height=32,
            patch_size=4,
            token_dim=64,
            threshold=24.0,
            step_us=5000.0,
            max_tokens=128,
            binary_output=False,
        )
        quant = GradedQuantizer(bits=8, symmetric=True)
        tr_l = DataLoader(dm.train_dataset, batch_size=16, shuffle=False, collate_fn=dm.collate_fn)
        va_l = DataLoader(dm.val_dataset, batch_size=16, shuffle=False, collate_fn=dm.collate_fn)
        te_l = DataLoader(dm.test_dataset, batch_size=16, shuffle=False, collate_fn=dm.collate_fn)
        print("[DVS128] Tokenizing train/val/test with SpatialPatchEventTokenizer...", flush=True)
        train_pay, tr_lens = _tokenize_split_to_payload(tr_l, tok, max_tokens=128, quantizer=quant)
        val_pay, va_lens = _tokenize_split_to_payload(va_l, tok, max_tokens=128, quantizer=quant)
        test_pay, te_lens = _tokenize_split_to_payload(te_l, tok, max_tokens=128, quantizer=quant)
        tok_stats = {
            "tokenizer": tok_cfg,
            "train_len_stats": {"min": int(tr_lens.min()), "mean": float(tr_lens.mean()), "max": int(tr_lens.max()), "empty": int((tr_lens == 0).sum())},
            "val_len_stats": {"min": int(va_lens.min()), "mean": float(va_lens.mean()), "max": int(va_lens.max()), "empty": int((va_lens == 0).sum())},
            "test_len_stats": {"min": int(te_lens.min()), "mean": float(te_lens.mean()), "max": int(te_lens.max()), "empty": int((te_lens == 0).sum())},
        }
        (modality_dir / "tokenizer_stats.json").write_text(json.dumps(tok_stats, indent=2), encoding="utf-8")
        torch.save({"train": train_pay, "val": val_pay, "test": test_pay}, tok_cache_p)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(args.seeds)
    evals = _train_arch01_on_tokens(
        modality_dir=modality_dir,
        dataset_name="dvs128_gesture",
        input_dim=64,
        num_classes=11,
        train_payload=train_pay,
        val_payload=val_pay,
        test_payload=test_pay,
        seeds=seeds,
        epochs=args.dvs_epochs,
        batch_size=16,
        lr=args.lr,
        device=device,
        tokenizer_cfg=tok_cfg,
        dataset_manifest_sha256=_sha256_file(manifest_p),
        command_str=" ".join(sys.argv),
    )
    fxps = _run_fxp_eval_for_modality(
        modality_dir=modality_dir,
        dataset_name="dvs128_gesture",
        val_payload=val_pay,
        test_payload=test_pay,
        seeds=seeds,
    )
    summary = {
        "dataset": "dvs128_gesture",
        "fp32_accuracy": _aggregate_seeds([r["test_accuracy"] for r in evals]),
        "spinnaker2_int16_accuracy": _aggregate_seeds([r["platforms"]["spinnaker2_int16"]["fixed_point_accuracy"] for r in fxps]),
        "loihi2_24bit_accuracy": _aggregate_seeds([r["platforms"]["loihi2_24bit"]["fixed_point_accuracy"] for r in fxps]),
        "spinnaker2_retention_pct": _aggregate_seeds([r["platforms"]["spinnaker2_int16"]["relative_retention_pct"] for r in fxps]),
        "loihi2_retention_pct": _aggregate_seeds([r["platforms"]["loihi2_24bit"]["relative_retention_pct"] for r in fxps]),
        "runs": evals,
        "fixed_point_runs": fxps,
    }
    (modality_dir / "three_seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_ssc(args: argparse.Namespace) -> None:
    modality_dir = WAVE4_ROOT / "ssc"
    modality_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("data/processed/phase3_token_caches")
    cache_dir.mkdir(parents=True, exist_ok=True)

    dm = build_ssc_raw_datamodule(
        data_root="data",
        batch_size=16,
        eval_batch_size=32,
        representation_mode="raw_events",
        use_disk_cache=True,
    )

    manifest_p = modality_dir / "dataset_manifest.json"
    if not manifest_p.is_file():
        integrity = _inspect_raw_dataset_integrity(dm, max_channel=700, dataset_name="ssc")
        meta = dm.metadata
        manifest = {
            "dataset": "SSC",
            "version": meta.version,
            "source": meta.source,
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "extraction_location": "data/raw/SSC",
            "csr_cache_location": "data/processed/ssc_raw_events_csr",
            "checksums_sha256": meta.checksums_sha256,
            "checksums_md5": meta.checksums_md5,
            "splits": {
                "train": meta.train_size,
                "val": meta.val_size,
                "test": meta.test_size,
            },
            "integrity": integrity,
        }
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[SSC] Wrote {manifest_p}", flush=True)

    cal_p = modality_dir / "tokenizer_calibration.json"
    if not cal_p.is_file():
        val_loader = DataLoader(dm.val_dataset, batch_size=32, shuffle=False, collate_fn=dm.collate_fn)
        cal = calibrate_sigma_delta_threshold(
            val_dataloader=val_loader,
            target_tokens=64.0,
            input_channels=700,
            token_dim=700,
            norm_type="l1",
            tau_r_us=None,
            step_us=500.0,
            reset_mode="soft_reset",
            max_tokens=256,
            max_iters=16,
            low_thresh=1.0,
            high_thresh=250.0,
            device="cpu",
        )
        cal_p.write_text(json.dumps(cal, indent=2), encoding="utf-8")
        print(f"[SSC] Calibrated SigmaDelta K=64: theta={cal['calibrated_threshold']}", flush=True)
    else:
        cal = json.loads(cal_p.read_text(encoding="utf-8"))

    theta = float(cal["calibrated_threshold"])
    tok_cfg = {
        "name": "sigma_delta",
        "input_channels": 700,
        "token_dim": 700,
        "threshold": theta,
        "norm_type": "l1",
        "step_us": 500.0,
        "reset_mode": "soft_reset",
        "binary_output": False,
        "graded_bits": 8,
        "max_tokens": 256,
    }
    tok_cache_p = cache_dir / "ssc_sigma_delta_k64_graded8b.pt"
    if tok_cache_p.is_file():
        cached = torch.load(tok_cache_p, map_location="cpu", weights_only=False)
        train_pay, val_pay, test_pay = cached["train"], cached["val"], cached["test"]
    else:
        tok = SigmaDeltaTokenizer(
            input_channels=700,
            token_dim=700,
            threshold=theta,
            norm_type="l1",
            step_us=500.0,
            reset_mode="soft_reset",
            binary_output=False,
            max_tokens=256,
            mode="event_driven",
        )
        quant = GradedQuantizer(bits=8, symmetric=True)
        tr_l = DataLoader(dm.train_dataset, batch_size=32, shuffle=False, collate_fn=dm.collate_fn)
        va_l = DataLoader(dm.val_dataset, batch_size=32, shuffle=False, collate_fn=dm.collate_fn)
        te_l = DataLoader(dm.test_dataset, batch_size=32, shuffle=False, collate_fn=dm.collate_fn)
        print("[SSC] Tokenizing train/val/test...", flush=True)
        train_pay, _ = _tokenize_split_to_payload(tr_l, tok, max_tokens=256, quantizer=quant)
        val_pay, _ = _tokenize_split_to_payload(va_l, tok, max_tokens=256, quantizer=quant)
        test_pay, _ = _tokenize_split_to_payload(te_l, tok, max_tokens=256, quantizer=quant)
        torch.save({"train": train_pay, "val": val_pay, "test": test_pay}, tok_cache_p)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(args.seeds)
    evals = _train_arch01_on_tokens(
        modality_dir=modality_dir,
        dataset_name="ssc",
        input_dim=700,
        num_classes=35,
        train_payload=train_pay,
        val_payload=val_pay,
        test_payload=test_pay,
        seeds=seeds,
        epochs=args.ssc_epochs,
        batch_size=32,
        lr=args.lr,
        device=device,
        tokenizer_cfg=tok_cfg,
        dataset_manifest_sha256=_sha256_file(manifest_p),
        command_str=" ".join(sys.argv),
    )
    del train_pay
    fxps = _run_fxp_eval_for_modality(
        modality_dir=modality_dir,
        dataset_name="ssc",
        val_payload=val_pay,
        test_payload=test_pay,
        seeds=seeds,
    )
    summary = {
        "dataset": "ssc",
        "fp32_accuracy": _aggregate_seeds([r["test_accuracy"] for r in evals]),
        "spinnaker2_int16_accuracy": _aggregate_seeds([r["platforms"]["spinnaker2_int16"]["fixed_point_accuracy"] for r in fxps]),
        "loihi2_24bit_accuracy": _aggregate_seeds([r["platforms"]["loihi2_24bit"]["fixed_point_accuracy"] for r in fxps]),
        "spinnaker2_retention_pct": _aggregate_seeds([r["platforms"]["spinnaker2_int16"]["relative_retention_pct"] for r in fxps]),
        "loihi2_retention_pct": _aggregate_seeds([r["platforms"]["loihi2_24bit"]["relative_retention_pct"] for r in fxps]),
        "runs": evals,
        "fixed_point_runs": fxps,
    }
    (modality_dir / "three_seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def build_execution_queue_and_synthesize() -> None:
    jobs: list[dict[str, Any]] = []
    for mod_key, mod_dir, tok_name, stage_name in (
        ("nmnist", WAVE4_ROOT / "n-mnist", "SigmaDeltaTokenizer(2312->2312, K=32, graded8b)", "nmnist"),
        ("dvs128_gesture", WAVE4_ROOT / "dvs128-gesture", "SpatialPatchEventTokenizer(4x4x2->64, K=128, graded8b)", "dvsgesture"),
        ("ssc", WAVE4_ROOT / "ssc", "SigmaDeltaTokenizer(700->700, K=64, graded8b)", "ssc"),
    ):
        manifest_p = mod_dir / "dataset_manifest.json"
        jobs.append(
            {
                "experiment_id": f"wave4_{mod_key}_data_integrity",
                "dataset": mod_key,
                "architecture": "N/A",
                "tokenizer": tok_name,
                "seed": None,
                "config_path": "N/A",
                "output_directory": str(mod_dir).replace("\\", "/"),
                "execution_command": f".\\.venv\\Scripts\\python.exe scripts\\phase4_1\\run_wave4_cross_modal.py --stage {stage_name}",
                "dependencies": [],
                "expected_artifacts": [str(manifest_p).replace("\\", "/")],
                "status": "COMPLETED" if manifest_p.is_file() else "PENDING",
            }
        )
        for seed in SEEDS:
            seed_dir = mod_dir / "runs" / f"seed_{seed}"
            eval_p = seed_dir / "fp32_eval.json"
            fxp_p = seed_dir / "fixed_point_report.json"
            jobs.append(
                {
                    "experiment_id": f"wave4_{mod_key}_train_s{seed}",
                    "dataset": mod_key,
                    "architecture": "VariableDtSpikingSSM (ARCH-01: Dirac + graded_8bit + QAT)",
                    "tokenizer": tok_name,
                    "seed": seed,
                    "config_path": str(seed_dir / "config.json").replace("\\", "/"),
                    "output_directory": str(seed_dir).replace("\\", "/"),
                    "execution_command": f".\\.venv\\Scripts\\python.exe scripts\\phase4_1\\run_wave4_cross_modal.py --stage {stage_name} --seeds {seed}",
                    "dependencies": [f"wave4_{mod_key}_data_integrity"],
                    "expected_artifacts": [str(eval_p).replace("\\", "/"), str(seed_dir / "checkpoints" / "best_model.pt").replace("\\", "/")],
                    "status": "COMPLETED" if eval_p.is_file() else "PENDING",
                }
            )
            jobs.append(
                {
                    "experiment_id": f"wave4_{mod_key}_fxp_s{seed}",
                    "dataset": mod_key,
                    "architecture": "FixedPointVariableDtSpikingSSM (SP2 INT16 & L2 24-bit)",
                    "tokenizer": tok_name,
                    "seed": seed,
                    "config_path": str(seed_dir / "config.json").replace("\\", "/"),
                    "output_directory": str(seed_dir).replace("\\", "/"),
                    "execution_command": f".\\.venv\\Scripts\\python.exe scripts\\phase4_1\\run_wave4_cross_modal.py --stage {stage_name} --seeds {seed}",
                    "dependencies": [f"wave4_{mod_key}_train_s{seed}"],
                    "expected_artifacts": [str(fxp_p).replace("\\", "/")],
                    "status": "COMPLETED" if fxp_p.is_file() else "PENDING",
                }
            )

    queue = {
        "phase": "phase-4.1-wave-4",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "total_jobs": len(jobs),
        "jobs": jobs,
    }
    QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")

    # Cross-modal comparison CSV
    rows: list[dict[str, Any]] = []
    for mod_key, mod_dir, tok_label in (
        ("N-MNIST", WAVE4_ROOT / "n-mnist", "SigmaDeltaTokenizer (2312 ch, K=32)"),
        ("DVS128 Gesture", WAVE4_ROOT / "dvs128-gesture", "SpatialPatchEventTokenizer (4x4x2->64)"),
        ("SSC", WAVE4_ROOT / "ssc", "SigmaDeltaTokenizer (700 ch, K=64)"),
    ):
        sum_p = mod_dir / "three_seed_summary.json"
        if not sum_p.is_file():
            rows.append(
                {
                    "modality": mod_key,
                    "status": "NOT RUN",
                    "tokenizer": tok_label,
                    "architecture": "ARCH-01 (VariableDtSpikingSSM Dirac + graded_8bit + QAT)",
                    "param_count": "N/A",
                    "mean_test_tokens": "N/A",
                    "fp32_acc_mean": "N/A",
                    "fp32_acc_std": "N/A",
                    "sp2_fxp_acc_mean": "N/A",
                    "sp2_retention_pct": "N/A",
                    "l2_fxp_acc_mean": "N/A",
                    "l2_retention_pct": "N/A",
                    "peak_vram_mb": "N/A",
                    "mean_train_sec": "N/A",
                }
            )
            continue

        s = json.loads(sum_p.read_text(encoding="utf-8"))
        runs = s.get("runs", [])
        n_valid = s["fp32_accuracy"]["n_valid"]
        rows.append(
            {
                "modality": mod_key,
                "status": "COMPLETED" if n_valid == 3 else f"PARTIAL ({n_valid}/3)",
                "tokenizer": tok_label,
                "architecture": "ARCH-01 (VariableDtSpikingSSM Dirac + graded_8bit + QAT)",
                "param_count": runs[0]["parameter_count"] if runs else "N/A",
                "mean_test_tokens": round(statistics.mean([r["test_token_length_mean"] for r in runs]), 2) if runs else "N/A",
                "fp32_acc_mean": round(s["fp32_accuracy"]["mean"] * 100.0, 2) if s["fp32_accuracy"]["mean"] is not None else "N/A",
                "fp32_acc_std": round(s["fp32_accuracy"]["std"] * 100.0, 2) if s["fp32_accuracy"]["std"] is not None else "N/A",
                "sp2_fxp_acc_mean": round(s["spinnaker2_int16_accuracy"]["mean"] * 100.0, 2) if s["spinnaker2_int16_accuracy"]["mean"] is not None else "N/A",
                "sp2_retention_pct": round(s["spinnaker2_retention_pct"]["mean"], 2) if s["spinnaker2_retention_pct"]["mean"] is not None else "N/A",
                "l2_fxp_acc_mean": round(s["loihi2_24bit_accuracy"]["mean"] * 100.0, 2) if s["loihi2_24bit_accuracy"]["mean"] is not None else "N/A",
                "l2_retention_pct": round(s["loihi2_retention_pct"]["mean"], 2) if s["loihi2_retention_pct"]["mean"] is not None else "N/A",
                "peak_vram_mb": round(max([r["peak_vram_mb"] for r in runs]), 2) if runs else "N/A",
                "mean_train_sec": round(statistics.mean([r["duration_sec"] for r in runs]), 2) if runs else "N/A",
            }
        )
    pd.DataFrame(rows).to_csv(WAVE4_ROOT / "cross_modal_comparison.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 4 Cross-Modal Validation Runner")
    parser.add_argument("--stage", choices=("nmnist", "dvsgesture", "ssc", "synthesize", "all"), default="nmnist")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dvs-epochs", type=int, default=20)
    parser.add_argument("--ssc-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    WAVE4_ROOT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("nmnist", "all"):
        run_nmnist(args)
    if args.stage in ("dvsgesture", "all"):
        run_dvsgesture(args)
    if args.stage in ("ssc", "all"):
        run_ssc(args)
    if args.stage in ("synthesize", "all"):
        build_execution_queue_and_synthesize()


if __name__ == "__main__":
    main()
