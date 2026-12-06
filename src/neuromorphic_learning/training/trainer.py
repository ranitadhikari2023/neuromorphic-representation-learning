"""Reproducible training and validation loop with interruption safety."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn

from neuromorphic_learning import __version__ as PACKAGE_VERSION
from neuromorphic_learning.data.base import RawEventBatch, SequenceDataModule
from neuromorphic_learning.data.datasets.phase3.token_cache import FrozenTokenBatch
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics
from neuromorphic_learning.models.base import (
    BaseSequenceModel,
    RawEventSequenceModel,
    TimestampedSequenceModel,
)
from neuromorphic_learning.tracking.mlflow_logger import MLflowTracker
from neuromorphic_learning.utils.config import save_resolved_config
from neuromorphic_learning.utils.reproducibility import (
    export_pip_freeze,
    generate_run_id,
    get_git_metadata,
    get_hardware_metadata,
    get_package_versions,
    set_seed,
)


def _select_device(requested: str | None) -> torch.device:
    if requested is None or requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def _build_optimizer(model: nn.Module, train_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


@torch.no_grad()
def evaluate_split(
    model: BaseSequenceModel,
    dataloader: Any,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> dict[str, Any]:
    """Run deterministic validation/test evaluation over a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for batch in dataloader:
        if isinstance(batch, RawEventBatch):
            batch_dev = batch.to(device)
            y = batch_dev.targets
            out = cast(RawEventSequenceModel, model).forward_with_stats(batch_dev)
        elif isinstance(batch, FrozenTokenBatch):
            b_dev = batch.to(device)
            y = b_dev.targets
            safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
            if getattr(model, "supports_timestamps", False):
                out = cast(TimestampedSequenceModel, model).forward_with_stats(
                    b_dev.tokens,
                    lengths=safe_l,
                    timestamps_us=b_dev.token_timestamps_us,
                    durations_us=b_dev.sample_durations_us,
                )
            else:
                out = model.forward_with_stats(b_dev.tokens, lengths=safe_l)
        else:
            x, y, lengths = batch
            x = x.to(device)
            y = y.to(device)
            lengths = lengths.to(device)
            out = model.forward_with_stats(x, lengths=lengths)
        loss = criterion(out.logits, y)
        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        total_samples += bs
        y_true.extend(y.cpu().tolist())
        y_pred.extend(out.logits.argmax(dim=-1).cpu().tolist())

    metrics = compute_classification_metrics(
        y_true, y_pred, num_classes=num_classes, include_confusion_matrix=True
    )
    metrics["loss"] = float(total_loss / max(1, total_samples))
    return metrics


def train_baseline_experiment(
    cfg: dict[str, Any],
    datamodule: SequenceDataModule,
    model: BaseSequenceModel,
    run_dir: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    enable_mlflow: bool = True,
) -> dict[str, Any]:
    """Execute a reproducible training run with checkpointing, safety status, and MLflow."""
    repro_cfg = cfg.get("reproducibility", {})
    seed = int(repro_cfg.get("seed", 42))
    set_seed(
        seed=seed,
        deterministic_cudnn=bool(repro_cfg.get("deterministic_cudnn", True)),
        warn_only=bool(repro_cfg.get("warn_only_deterministic_ops", True)),
    )

    proj_cfg = cfg.get("project", {})
    phase_name = str(proj_cfg.get("phase", "phase-1"))
    stream_name = str(proj_cfg.get("stream", "base"))
    tok_cfg = cfg.get("tokenizer", {})
    tok_name = tok_cfg.get("name") if isinstance(tok_cfg, dict) else None
    if not tok_name:
        tok_name = getattr(model, "tokenizer_name", None)
    ds_name = datamodule.metadata.name
    arch_name = str(cfg.get("model", {}).get("architecture", model.model_family))
    lr_rule_cfg = cfg.get("learning_rule", {})
    lr_rule_name = lr_rule_cfg.get("name") if isinstance(lr_rule_cfg, dict) else None
    run_id = generate_run_id(
        phase=phase_name,
        stream=stream_name,
        dataset=ds_name,
        backbone=arch_name,
        seed=seed,
        tokenizer=str(tok_name) if tok_name else None,
        learning_rule=str(lr_rule_name) if lr_rule_name else None,
    )

    paths_cfg = cfg.get("paths", {})
    exp_root = Path(paths_cfg.get("experiments_dir", "D:/neuromorphic-representation-learning/experiments"))
    out_dir = Path(run_dir) if run_dir is not None else (exp_root / phase_name / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg_path = save_resolved_config(cfg, out_dir / "config.resolved.yaml")
    req_lock_path = export_pip_freeze(out_dir / "requirements-lock.txt")

    train_cfg = cfg.get("training", {})
    device = _select_device(train_cfg.get("device", "auto"))
    epochs = int(train_cfg.get("epochs", 10))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))

    model.to(device)
    optimizer = _build_optimizer(model, train_cfg)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 1
    best_val_acc = -1.0
    history: list[dict[str, Any]] = []
    best_ckpt_path = ckpt_dir / "best_model.pt"
    last_ckpt_path = ckpt_dir / "last_model.pt"

    if resume_checkpoint is not None and Path(resume_checkpoint).is_file():
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        history = list(ckpt.get("history", []))

    git_meta = get_git_metadata()
    hw_meta = get_hardware_metadata()
    pkg_vers = get_package_versions()

    tracker: MLflowTracker | None = None
    mlflow_run_id: str | None = None
    if enable_mlflow:
        track_cfg = cfg.get("tracking", {})
        tracker = MLflowTracker(
            tracking_uri=str(
                track_cfg.get("tracking_uri", "file:///D:/neuromorphic-representation-learning/mlruns")
            ),
            experiment_name=str(track_cfg.get("experiment_name", "neuromorphic-representation-learning")),
        )
        mlflow_run_id = tracker.start_run(
            run_name=run_id,
            tags={
                "phase": phase_name,
                "stream": stream_name,
                "dataset": ds_name,
                "model": arch_name,
                "tokenizer": str(tok_name) if tok_name else "none",
                "model_family": model.model_family,
                "baseline_role": getattr(model, "baseline_role", "baseline"),
                "seed": seed,
                "git_commit": git_meta.get("git_commit") or "unknown",
            },
        )
        tracker.log_params(
            {
                "phase": phase_name,
                "stream": stream_name,
                "dataset_name": ds_name,
                "dataset": cfg.get("dataset", {"name": ds_name}),
                "dataset_split_policy": cfg.get("dataset", {}).get("split_policy", "official_val_stratified"),
                "tokenizer": cfg.get("tokenizer", {}),
                "tokenizer_checkpoint": cfg.get("tokenizer", {}).get("checkpoint_path", "none"),
                "sequence_model_architecture": arch_name,
                "delta_t_mode": cfg.get("model", {}).get("delta_t_mode", "n/a"),
                "discretization_method": cfg.get("model", {}).get("discretization", "n/a"),
                "learning_rule": lr_rule_name or "sg_bptt",
                "quantization_mode": cfg.get("quantization", {}).get("mode", "fp32"),
                "model_version": PACKAGE_VERSION,
                "model_family": model.model_family,
                "baseline_role": getattr(model, "baseline_role", "baseline"),
                "model": cfg.get("model", {}),
                "training": train_cfg,
                "seed": seed,
                "parameter_count": model.count_parameters(),
                "trainable_parameter_count": model.count_parameters(trainable_only=True),
                "device": str(device),
                "hardware": {
                    "os": hw_meta.get("os"),
                    "python_version": hw_meta.get("python_version"),
                    "gpu_name": hw_meta.get("gpu_name"),
                    "torch_cuda_version": hw_meta.get("torch_cuda_version"),
                },
                "package_versions": pkg_vers,
                "git_commit": git_meta.get("git_commit") or "unknown",
                "git_dirty": git_meta.get("git_dirty"),
                "checkpoint_path": str(best_ckpt_path),
                "resolved_config_path": str(resolved_cfg_path),
            }
        )

    status_path = out_dir / "run_status.json"
    start_ts = datetime.now(timezone.utc)
    t_start = time.perf_counter()

    def _write_status(state: str, epoch_done: int) -> None:
        status_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "state": state,
                    "last_completed_epoch": epoch_done,
                    "best_val_accuracy": best_val_acc,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    _write_status("RUNNING", start_epoch - 1)
    peak_train_gpu_alloc = 0
    peak_train_gpu_reserved = 0
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    test_loader = datamodule.test_dataloader()

    try:
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            epoch_loss = 0.0
            epoch_ce_loss = 0.0
            epoch_correct = 0
            epoch_total = 0
            epoch_tokens_sum = 0.0

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                if isinstance(batch, RawEventBatch):
                    batch_dev = batch.to(device)
                    y = batch_dev.targets
                    out = cast(RawEventSequenceModel, model).forward_with_stats(batch_dev)
                elif isinstance(batch, FrozenTokenBatch):
                    b_dev = batch.to(device)
                    y = b_dev.targets
                    safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
                    if getattr(model, "supports_timestamps", False):
                        out = cast(TimestampedSequenceModel, model).forward_with_stats(
                            b_dev.tokens,
                            lengths=safe_l,
                            timestamps_us=b_dev.token_timestamps_us,
                            durations_us=b_dev.sample_durations_us,
                        )
                    else:
                        out = model.forward_with_stats(b_dev.tokens, lengths=safe_l)
                else:
                    x, y, lengths = batch
                    x = x.to(device)
                    y = y.to(device)
                    lengths = lengths.to(device)
                    out = model.forward_with_stats(x, lengths=lengths)

                ce_loss = criterion(out.logits, y)
                aux_loss = out.aux_stats.get("aux_loss") if out.aux_stats else None
                loss = ce_loss + aux_loss if isinstance(aux_loss, torch.Tensor) else ce_loss
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

                bs = int(y.shape[0])
                epoch_loss += float(loss.item()) * bs
                epoch_ce_loss += float(ce_loss.item()) * bs
                epoch_correct += int((out.logits.argmax(dim=-1) == y).sum().item())
                epoch_total += bs
                tok_out = out.aux_stats.get("tokenization_output") if out.aux_stats else None
                if tok_out is not None:
                    epoch_tokens_sum += float(tok_out.token_lengths.sum().item())

            train_loss = epoch_loss / max(1, epoch_total)
            train_ce_loss = epoch_ce_loss / max(1, epoch_total)
            train_acc = epoch_correct / max(1, epoch_total)
            val_metrics = evaluate_split(
                model, val_loader, criterion, device, num_classes=datamodule.metadata.num_classes
            )
            val_acc = float(val_metrics["accuracy"])

            epoch_record = {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_ce_loss": float(train_ce_loss),
                "train_accuracy": float(train_acc),
                "val_loss": float(val_metrics["loss"]),
                "val_accuracy": val_acc,
                "val_f1_macro": float(val_metrics["f1_macro"]),
            }
            if epoch_tokens_sum > 0.0:
                epoch_record["train_mean_tokens_per_sample"] = float(epoch_tokens_sum / max(1, epoch_total))
            history.append(epoch_record)

            if tracker is not None:
                step_metrics = {
                    "train_loss": train_loss,
                    "train_ce_loss": train_ce_loss,
                    "train_accuracy": train_acc,
                    "val_loss": float(val_metrics["loss"]),
                    "val_accuracy": val_acc,
                    "val_f1_macro": float(val_metrics["f1_macro"]),
                }
                if epoch_tokens_sum > 0.0:
                    step_metrics["train_mean_tokens_per_sample"] = float(epoch_tokens_sum / max(1, epoch_total))
                tracker.log_metrics(step_metrics, step=epoch)

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_acc": best_val_acc,
                        "config": cfg,
                        "seed": seed,
                    },
                    best_ckpt_path,
                )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_acc": best_val_acc,
                    "history": history,
                    "config": cfg,
                    "seed": seed,
                },
                last_ckpt_path,
            )
            _write_status("RUNNING", epoch)

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            peak_train_gpu_alloc = int(torch.cuda.max_memory_allocated(device))
            peak_train_gpu_reserved = int(torch.cuda.max_memory_reserved(device))

        # Load best validation checkpoint for test evaluation
        if best_ckpt_path.is_file():
            best_state = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(best_state["model_state_dict"])

        test_metrics = evaluate_split(
            model, test_loader, criterion, device, num_classes=datamodule.metadata.num_classes
        )
        duration_sec = float(time.perf_counter() - t_start)
        end_ts = datetime.now(timezone.utc)

        summary: dict[str, Any] = {
            "run_id": run_id,
            "mlflow_run_id": mlflow_run_id,
            "phase": phase_name,
            "stream": stream_name,
            "dataset": ds_name,
            "tokenizer": str(tok_name) if tok_name else None,
            "model_architecture": arch_name,
            "model_family": model.model_family,
            "seed": seed,
            "device": str(device),
            "parameter_count": model.count_parameters(),
            "checkpoint_selection": "best_validation_accuracy",
            "best_val_accuracy": best_val_acc,
            "test_metrics": test_metrics,
            "training_peak_gpu_allocated_bytes": peak_train_gpu_alloc,
            "training_peak_gpu_reserved_bytes": peak_train_gpu_reserved,
            "start_timestamp_utc": start_ts.isoformat(),
            "end_timestamp_utc": end_ts.isoformat(),
            "duration_sec": duration_sec,
            "checkpoint_path": str(best_ckpt_path),
            "resolved_config_path": str(resolved_cfg_path),
            "requirements_lock_path": str(req_lock_path),
            "git": git_meta,
            "hardware": hw_meta,
            "package_versions": pkg_vers,
            "history": history,
        }

        summary_path = out_dir / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _write_status("COMPLETED", epochs)

        if tracker is not None:
            tracker.log_metrics(
                {
                    "best_val_accuracy": best_val_acc,
                    "test_accuracy": float(test_metrics["accuracy"]),
                    "test_f1_macro": float(test_metrics["f1_macro"]),
                    "test_loss": float(test_metrics["loss"]),
                    "duration_sec": duration_sec,
                    "training_peak_gpu_allocated_mb": peak_train_gpu_alloc / (1024.0 * 1024.0),
                }
            )
            tracker.log_artifact(resolved_cfg_path)
            tracker.log_artifact(req_lock_path)
            tracker.log_artifact(summary_path)
            tracker.log_artifact(best_ckpt_path)
            tracker.end_run(status="FINISHED")

        return summary
    except Exception:
        _write_status("INTERRUPTED_OR_FAILED", len(history))
        if tracker is not None:
            tracker.end_run(status="FAILED")
        raise
