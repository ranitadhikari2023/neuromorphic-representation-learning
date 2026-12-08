"""WP3.2 Speed Invariance: audit, protocol queue, training (S0-S3 x T0/T1), and 5-speed evaluation."""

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
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase3.temporal_metrics import (  # noqa: E402
    adapt_sigma_delta_tokenizer,
    sample_log_uniform_alphas,
    scale_raw_event_batch_speed,
    warp_raw_event_batch_per_sample,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM  # noqa: E402
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer  # noqa: E402
from neuromorphic_learning.utils.reproducibility import set_seed  # noqa: E402

WP3_2_ROOT = Path("results/phase-4.1/wp3-2-speed-invariance")
BASELINE_AUDIT_PATH = WP3_2_ROOT / "baseline_audit.json"
QUEUE_PATH = WP3_2_ROOT / "execution_queue_wp3_2.json"
MANIFEST_PATH = WP3_2_ROOT / "manifest.json"
RESULTS_CSV_PATH = WP3_2_ROOT / "speed_invariance_results.csv"
SUMMARY_JSON_PATH = WP3_2_ROOT / "speed_invariance_summary.json"
REPORT_PATH = WP3_2_ROOT / "reports" / "wp3_2_completion_report.md"

PHASE3_S0_ROOT = Path("results/phase-3/raw/wp3_ablations/discretization/k64_dirac")
CAL_PATH = Path("configs/phase-2/tokenizer/sigma_delta_calibrated.json")

SEEDS = (42, 43, 44)
SPEEDS = (0.50, 0.75, 1.00, 1.50, 2.00)
SETTINGS = ("S0", "S1", "S2", "S3")
POLICIES = ("T0", "T1")

# Training branches: S0 is reused from Phase 3; S2 is shared across T0/T1; S1 and S3 have T0 & T1 branches.
TRAINING_BRANCHES: list[dict[str, Any]] = [
    {
        "branch_id": "S0",
        "setting": "S0",
        "tokenizer_policy": "T0_T1_shared",
        "augment": False,
        "delta_t_mode": "true_delta_t",
        "reused_phase3": True,
    },
    {
        "branch_id": "S1_T0",
        "setting": "S1",
        "tokenizer_policy": "T0",
        "augment": True,
        "delta_t_mode": "true_delta_t",
        "reused_phase3": False,
    },
    {
        "branch_id": "S1_T1",
        "setting": "S1",
        "tokenizer_policy": "T1",
        "augment": True,
        "delta_t_mode": "true_delta_t",
        "reused_phase3": False,
    },
    {
        "branch_id": "S2",
        "setting": "S2",
        "tokenizer_policy": "T0_T1_shared",
        "augment": False,
        "delta_t_mode": "per_sample_median",
        "reused_phase3": False,
    },
    {
        "branch_id": "S3_T0",
        "setting": "S3",
        "tokenizer_policy": "T0",
        "augment": True,
        "delta_t_mode": "per_sample_median",
        "reused_phase3": False,
    },
    {
        "branch_id": "S3_T1",
        "setting": "S3",
        "tokenizer_policy": "T1",
        "augment": True,
        "delta_t_mode": "per_sample_median",
        "reused_phase3": False,
    },
]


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


def _load_k64_threshold() -> float:
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    return float(cal["budgets"]["64"]["calibrated_threshold"])


def _build_sigma_delta_k64(step_us: float = 500.0) -> SigmaDeltaTokenizer:
    return SigmaDeltaTokenizer(
        input_channels=700,
        token_dim=700,
        threshold=_load_k64_threshold(),
        norm_type="l1",
        tau_r_us=None,
        step_us=step_us,
        reset_mode="soft_reset",
        binary_output=True,
        max_tokens=256,
        learnable_proj=False,
        mode="event_driven",
    )


def _build_model(delta_t_mode: str = "true_delta_t") -> VariableDtSpikingSSM:
    return VariableDtSpikingSSM(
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
        delta_t_mode=delta_t_mode,
        speed_scale=1.0,
        reference_dt_sec=0.01,
        learnable_vth=True,
        qat_enabled=False,
    )


def _branch_for_eval(setting: str, policy: str) -> str:
    if setting in ("S0", "S2"):
        return setting
    return f"{setting}_{policy}"


def _ckpt_path_for(branch_id: str, seed: int) -> Path:
    if branch_id == "S0":
        return PHASE3_S0_ROOT / f"seed_{seed}" / "checkpoints" / "best_model.pt"
    return WP3_2_ROOT / "per_seed_results" / branch_id / f"seed_{seed}" / "checkpoints" / "best_model.pt"


def run_baseline_audit() -> dict[str, Any]:
    """Phase A: Verify Phase 3 S0 (k64_dirac) checkpoints and metrics for seeds 42, 43, 44."""
    WP3_2_ROOT.mkdir(parents=True, exist_ok=True)
    seeds_info: list[dict[str, Any]] = []
    all_valid = True
    test_accs: list[float] = []

    for seed in SEEDS:
        run_dir = PHASE3_S0_ROOT / f"seed_{seed}"
        status_p = run_dir / "run_status.json"
        summary_p = run_dir / "training_summary.json"
        ckpt_p = run_dir / "checkpoints" / "best_model.pt"

        ok = status_p.is_file() and summary_p.is_file() and ckpt_p.is_file()
        if ok:
            status = json.loads(status_p.read_text(encoding="utf-8"))
            summary = json.loads(summary_p.read_text(encoding="utf-8"))
            ok = status.get("state") == "COMPLETED" and int(summary.get("seed", -1)) == seed
            val_acc = float(summary.get("best_val_accuracy", 0.0))
            test_acc = float(summary.get("test_metrics", {}).get("accuracy", 0.0))
            test_accs.append(test_acc)
        else:
            val_acc = 0.0
            test_acc = 0.0

        if not ok:
            all_valid = False

        seeds_info.append(
            {
                "seed": seed,
                "valid": ok,
                "run_dir": str(run_dir).replace("\\", "/"),
                "checkpoint_path": str(ckpt_p).replace("\\", "/"),
                "checkpoint_sha256": _sha256_file(ckpt_p),
                "best_val_accuracy": val_acc,
                "test_accuracy": test_acc,
            }
        )

    audit = {
        "work_package": "WP3.2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "target_architecture": "VariableDtSpikingSSM(discretization='dirac', d_model=128, state_dim=64, num_layers=2)",
        "tokenizer": f"SigmaDeltaTokenizer(K=64, threshold={_load_k64_threshold():.4f}, step_us=500.0)",
        "dataset": "SHD (7340 train / 816 val / 2264 test)",
        "all_s0_baselines_valid": all_valid,
        "s0_test_acc_mean": statistics.mean(test_accs) if test_accs else None,
        "s0_test_acc_std_sample": statistics.stdev(test_accs) if len(test_accs) >= 2 else None,
        "seeds": seeds_info,
    }
    BASELINE_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def build_execution_queue() -> dict[str, Any]:
    """Phase C: Build reproducible queue for training branches and 120 evaluation conditions."""
    WP3_2_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ("per_seed_results", "checkpoints", "logs", "plots", "reports", "eval_cache"):
        (WP3_2_ROOT / sub).mkdir(parents=True, exist_ok=True)

    train_jobs: list[dict[str, Any]] = []
    for br in TRAINING_BRANCHES:
        for seed in SEEDS:
            bid = br["branch_id"]
            job_id = f"wp3_2_train_{bid}_s{seed}"
            ckpt_p = _ckpt_path_for(bid, seed)
            if br["reused_phase3"]:
                status = "REUSED_PHASE3_VALID" if ckpt_p.is_file() else "MISSING_PHASE3_BASELINE"
                out_dir = str(PHASE3_S0_ROOT / f"seed_{seed}").replace("\\", "/")
            else:
                out_dir_p = WP3_2_ROOT / "per_seed_results" / bid / f"seed_{seed}"
                out_dir = str(out_dir_p).replace("\\", "/")
                sum_p = out_dir_p / "training_summary.json"
                st_p = out_dir_p / "run_status.json"
                done = ckpt_p.is_file() and sum_p.is_file() and st_p.is_file()
                if done:
                    st = json.loads(st_p.read_text(encoding="utf-8"))
                    done = st.get("state") == "COMPLETED"
                status = "COMPLETED" if done else "PENDING"

            train_jobs.append(
                {
                    "experiment_id": job_id,
                    "branch_id": bid,
                    "setting": br["setting"],
                    "tokenizer_policy": br["tokenizer_policy"],
                    "architecture": "VariableDtSpikingSSM (dirac, d_model=128, state_dim=64, num_layers=2)",
                    "dataset": "shd",
                    "seed": seed,
                    "augment_log_uniform": [0.5, 2.0] if br["augment"] else None,
                    "delta_t_mode": br["delta_t_mode"],
                    "output_dir": out_dir,
                    "checkpoint_destination": str(ckpt_p).replace("\\", "/"),
                    "log_destination": str(WP3_2_ROOT / "logs" / f"{job_id}.log").replace("\\", "/"),
                    "status": status,
                }
            )

    eval_jobs: list[dict[str, Any]] = []
    eval_dir = WP3_2_ROOT / "per_seed_results" / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for setting in SETTINGS:
        for policy in POLICIES:
            bid = _branch_for_eval(setting, policy)
            for speed in SPEEDS:
                for seed in SEEDS:
                    eid = f"wp3_2_eval_{setting}_{policy}_v{speed:.2f}_s{seed}"
                    res_p = eval_dir / f"{eid}.json"
                    status = "COMPLETED" if res_p.is_file() else "PENDING"
                    eval_jobs.append(
                        {
                            "experiment_id": eid,
                            "setting": setting,
                            "tokenizer_policy": policy,
                            "branch_id": bid,
                            "speed": speed,
                            "alpha_eval": 1.0 / speed,
                            "seed": seed,
                            "checkpoint_path": str(_ckpt_path_for(bid, seed)).replace("\\", "/"),
                            "result_path": str(res_p).replace("\\", "/"),
                            "status": status,
                        }
                    )

    queue = {
        "work_package": "WP3.2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "total_train_jobs": len(train_jobs),
        "total_eval_conditions": len(eval_jobs),
        "train_jobs": train_jobs,
        "eval_jobs": eval_jobs,
    }
    QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue


def _build_shd_raw_dm() -> Any:
    return build_shd_datamodule(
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


@torch.no_grad()
def _tokenize_split(
    loader: DataLoader[Any],
    tokenizer: SigmaDeltaTokenizer,
    speed_scale: float = 1.0,
    policy: str = "T0",
) -> tuple[dict[str, Any], float]:
    """Tokenize a raw-event dataloader at a given playback speed and tokenizer policy."""
    alpha = 1.0 / float(speed_scale)
    eff_tok = adapt_sigma_delta_tokenizer(tokenizer, alpha) if policy == "T1" and abs(alpha - 1.0) > 1e-8 else tokenizer
    tokens_list: list[torch.Tensor] = []
    timestamps_list: list[torch.Tensor] = []
    raw_event_counts: list[int] = []
    sample_durations_us: list[float] = []
    targets: list[int] = []
    tot_tokens = 0
    tot_samples = 0

    for batch in loader:
        assert isinstance(batch, RawEventBatch)
        warped = batch if abs(speed_scale - 1.0) < 1e-8 else scale_raw_event_batch_speed(batch, speed_scale)
        tok_out = eff_tok(warped, max_tokens=256)
        bsz = warped.batch_size
        tot_samples += bsz
        tot_tokens += int(tok_out.token_lengths.sum().item())
        for i in range(bsz):
            k_i = int(tok_out.token_lengths[i].item())
            k_slice = max(1, k_i)
            tokens_list.append(tok_out.tokens[i, :k_slice].cpu().clone())
            timestamps_list.append(tok_out.token_timestamps_us[i, :k_slice].cpu().clone())
            raw_event_counts.append(int(warped.event_counts[i].item()))
            sample_durations_us.append(
                float(tok_out.sample_durations_us[i].item())
                if tok_out.sample_durations_us is not None
                else float(warped.durations_us[i].item())
            )
            targets.append(int(warped.targets[i].item()))
    mean_tok = tot_tokens / max(1, tot_samples)
    payload = {
        "tokens_list": tokens_list,
        "timestamps_list": timestamps_list,
        "raw_event_counts": torch.tensor(raw_event_counts, dtype=torch.long),
        "sample_durations_us": torch.tensor(sample_durations_us, dtype=torch.float64),
        "targets": torch.tensor(targets, dtype=torch.long),
        "is_graded": False,
        "token_dim": int(tokenizer.token_dim),
    }
    return payload, mean_tok


@torch.no_grad()
def _eval_model_on_records(
    model: VariableDtSpikingSSM,
    payload: dict[str, Any],
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    ds = FrozenTokenDataset(payload)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=frozen_token_collate)
    model.eval()
    model.to(device)
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        b_dev = batch.to(device)
        safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
        out = model.forward_with_stats(b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us)
        y_pred.extend(out.logits.argmax(dim=-1).cpu().tolist())
        y_true.extend(b_dev.targets.cpu().tolist())
    metrics = compute_classification_metrics(y_true, y_pred, include_confusion_matrix=False)
    return {
        "accuracy": float(metrics["accuracy"]),
        "f1_macro": float(metrics["f1_macro"]),
        "num_samples": int(metrics["num_samples"]),
    }


def _train_one_branch(
    branch: dict[str, Any],
    seed: int,
    raw_dm: Any,
    base_tok: SigmaDeltaTokenizer,
    val_records: dict[str, Any],
    unwarped_train_records: dict[str, Any],
    device: torch.device,
) -> None:
    bid = branch["branch_id"]
    out_dir = WP3_2_ROOT / "per_seed_results" / bid / f"seed_{seed}"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best_model.pt"
    last_ckpt = ckpt_dir / "last_model.pt"
    status_p = out_dir / "run_status.json"
    summary_p = out_dir / "training_summary.json"

    if best_ckpt.is_file() and summary_p.is_file() and status_p.is_file():
        st = json.loads(status_p.read_text(encoding="utf-8"))
        if st.get("state") == "COMPLETED":
            print(f"[SKIP] Train {bid} seed={seed} already COMPLETED", flush=True)
            return

    set_seed(seed, deterministic_cudnn=True, warn_only=True)
    model = _build_model(delta_t_mode=branch["delta_t_mode"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    epochs = 12
    best_val_acc = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_total = 0

        aug_gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1000 + epoch)
        dl_gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + epoch)

        if branch["augment"] and branch["tokenizer_policy"] == "T0":
            # Policy T0 augmentation: warp raw events, then tokenize with fixed step_us=500.0
            train_loader = DataLoader(
                raw_dm.train_dataset,
                batch_size=32,
                shuffle=True,
                generator=dl_gen,
                collate_fn=sparse_event_collate,
            )
            for raw_batch in train_loader:
                alphas = sample_log_uniform_alphas(raw_batch.batch_size, 0.5, 2.0, generator=aug_gen)
                warped = warp_raw_event_batch_per_sample(raw_batch, alphas)
                tok_out = base_tok(warped, max_tokens=256)
                tokens = tok_out.tokens.to(device)
                lengths = tok_out.token_lengths.clamp(min=1, max=max(1, int(tokens.shape[1]))).to(device)
                ts = tok_out.token_timestamps_us.to(device)
                targets = warped.targets.to(device)

                optimizer.zero_grad(set_to_none=True)
                out = model.forward_with_stats(tokens, lengths=lengths, timestamps_us=ts)
                loss = criterion(out.logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                ep_loss += float(loss.item()) * targets.size(0)
                ep_correct += int((out.logits.argmax(dim=-1) == targets).sum().item())
                ep_total += int(targets.size(0))
        else:
            # S2 (no aug) or S1_T1/S3_T1 (adapted step_us' = alpha*step_us preserves unwarped tokens, scales timestamps)
            train_ds = FrozenTokenDataset(unwarped_train_records)
            train_loader = DataLoader(
                train_ds,
                batch_size=32,
                shuffle=True,
                generator=dl_gen,
                collate_fn=frozen_token_collate,
            )
            for tok_batch in train_loader:
                b_dev = tok_batch.to(device)
                ts = b_dev.token_timestamps_us
                if branch["augment"]:
                    alphas = sample_log_uniform_alphas(b_dev.tokens.shape[0], 0.5, 2.0, generator=aug_gen).to(device)
                    ts = ts * alphas.unsqueeze(1)
                safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))

                optimizer.zero_grad(set_to_none=True)
                out = model.forward_with_stats(b_dev.tokens, lengths=safe_l, timestamps_us=ts)
                loss = criterion(out.logits, b_dev.targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                ep_loss += float(loss.item()) * b_dev.targets.size(0)
                ep_correct += int((out.logits.argmax(dim=-1) == b_dev.targets).sum().item())
                ep_total += int(b_dev.targets.size(0))

        val_res = _eval_model_on_records(model, val_records, device=device, batch_size=64)
        val_acc = val_res["accuracy"]
        tr_acc = ep_correct / max(1, ep_total)
        tr_loss = ep_loss / max(1, ep_total)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_acc": val_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "seed": seed,
                    "branch_id": bid,
                    "delta_t_mode": branch["delta_t_mode"],
                    "best_val_accuracy": best_val_acc,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt,
            )

    torch.save({"epoch": epochs, "seed": seed, "model_state_dict": model.state_dict()}, last_ckpt)
    dur = time.perf_counter() - t0
    peak_gpu = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    summary = {
        "work_package": "WP3.2",
        "branch_id": bid,
        "setting": branch["setting"],
        "tokenizer_policy": branch["tokenizer_policy"],
        "augment": branch["augment"],
        "delta_t_mode": branch["delta_t_mode"],
        "seed": seed,
        "device": str(device),
        "parameter_count": model.count_parameters(),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "duration_sec": round(dur, 2),
        "peak_gpu_bytes": peak_gpu,
        "checkpoint_path": str(best_ckpt).replace("\\", "/"),
        "history": history,
    }
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    status_p.write_text(json.dumps({"state": "COMPLETED", "seed": seed, "branch_id": bid}, indent=2), encoding="utf-8")
    print(f"[DONE] Train {bid} seed={seed} ({dur:.1f}s) | best_val={best_val_acc:.4f} (ep={best_epoch})", flush=True)


def execute_all() -> None:
    """Phases D & E: Train all new branches and evaluate all 120 conditions."""
    run_baseline_audit()
    queue = build_execution_queue()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dm = _build_shd_raw_dm()
    base_tok = _build_sigma_delta_k64(step_us=500.0)

    print("[PREP] Tokenizing unwarped train and val splits for cached training...", flush=True)
    unwarped_train_loader = DataLoader(raw_dm.train_dataset, batch_size=64, shuffle=False, collate_fn=sparse_event_collate)
    unwarped_train_records, _ = _tokenize_split(unwarped_train_loader, base_tok, speed_scale=1.0, policy="T0")
    val_loader = raw_dm.val_dataloader()
    val_records, _ = _tokenize_split(val_loader, base_tok, speed_scale=1.0, policy="T0")

    for br in TRAINING_BRANCHES:
        if br["reused_phase3"]:
            continue
        for seed in SEEDS:
            _train_one_branch(
                branch=br,
                seed=seed,
                raw_dm=raw_dm,
                base_tok=base_tok,
                val_records=val_records,
                unwarped_train_records=unwarped_train_records,
                device=device,
            )

    # Pre-tokenize test set for each (policy, speed)
    test_loader = raw_dm.test_dataloader()
    test_cache: dict[tuple[str, float], tuple[dict[str, Any], float]] = {}
    for policy in POLICIES:
        for speed in SPEEDS:
            if policy == "T1" and abs(speed - 1.0) < 1e-8:
                # At 1.00x, T1 is identical to T0
                test_cache[(policy, speed)] = test_cache[("T0", 1.00)]
            else:
                print(f"[PREP] Tokenizing SHD test set for policy={policy}, speed={speed:.2f}x...", flush=True)
                test_cache[(policy, speed)] = _tokenize_split(test_loader, base_tok, speed_scale=speed, policy=policy)

    # Evaluate all 120 conditions
    for job in queue["eval_jobs"]:
        res_p = Path(job["result_path"])
        if res_p.is_file():
            continue
        setting = job["setting"]
        policy = job["tokenizer_policy"]
        speed = float(job["speed"])
        seed = int(job["seed"])
        bid = job["branch_id"]
        ckpt_p = Path(job["checkpoint_path"])

        dt_mode = "per_sample_median" if setting in ("S2", "S3") else "true_delta_t"
        model = _build_model(delta_t_mode=dt_mode)
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)

        records, mean_tokens = test_cache[(policy, speed)]
        metrics = _eval_model_on_records(model, records, device=device, batch_size=64)
        payload = {
            "experiment_id": job["experiment_id"],
            "setting": setting,
            "tokenizer_policy": policy,
            "branch_id": bid,
            "speed": speed,
            "seed": seed,
            "mean_tokens": mean_tokens,
            "checkpoint_path": str(ckpt_p).replace("\\", "/"),
            **metrics,
        }
        res_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[EVAL] {job['experiment_id']}: acc={metrics['accuracy']:.4f} (tokens={mean_tok_str(mean_tokens)})",
            flush=True,
        )

    build_execution_queue()


def mean_tok_str(val: float) -> str:
    return f"{val:.2f}"


def aggregate_and_plot() -> dict[str, Any]:
    """Phases E & G: Aggregate 120 evaluations into CSV, JSON, manifest, and plots."""
    audit = run_baseline_audit()
    queue = build_execution_queue()
    eval_dir = WP3_2_ROOT / "per_seed_results" / "evaluations"

    raw_evals: dict[tuple[str, str, float, int], dict[str, Any]] = {}
    for s in SETTINGS:
        for p in POLICIES:
            for v in SPEEDS:
                for seed in SEEDS:
                    eid = f"wp3_2_eval_{s}_{p}_v{v:.2f}_s{seed}"
                    ep = eval_dir / f"{eid}.json"
                    if ep.is_file():
                        raw_evals[(s, p, v, seed)] = json.loads(ep.read_text(encoding="utf-8"))

    # Compute 1.00x baseline per (setting, policy)
    base_1x: dict[tuple[str, str], float] = {}
    rows: list[dict[str, Any]] = []
    for s in SETTINGS:
        for p in POLICIES:
            accs_1x = [raw_evals[(s, p, 1.00, sd)]["accuracy"] for sd in SEEDS if (s, p, 1.00, sd) in raw_evals]
            base_1x[(s, p)] = statistics.mean(accs_1x) if accs_1x else 0.0

            for v in SPEEDS:
                seed_vals = [raw_evals[(s, p, v, sd)]["accuracy"] for sd in SEEDS if (s, p, v, sd) in raw_evals]
                tok_vals = [raw_evals[(s, p, v, sd)]["mean_tokens"] for sd in SEEDS if (s, p, v, sd) in raw_evals]
                mean_acc = statistics.mean(seed_vals) if seed_vals else None
                std_acc = statistics.stdev(seed_vals) if len(seed_vals) >= 2 else None
                delta_pp = ((mean_acc - base_1x[(s, p)]) * 100.0) if mean_acc is not None else None

                rows.append(
                    {
                        "setting": s,
                        "tokenizer_policy": p,
                        "speed": v,
                        "seed_42": raw_evals.get((s, p, v, 42), {}).get("accuracy"),
                        "seed_43": raw_evals.get((s, p, v, 43), {}).get("accuracy"),
                        "seed_44": raw_evals.get((s, p, v, 44), {}).get("accuracy"),
                        "mean_acc": mean_acc,
                        "std_acc_sample": std_acc,
                        "valid_n": len(seed_vals),
                        "delta_pp_vs_1x": delta_pp,
                        "mean_tokens": statistics.mean(tok_vals) if tok_vals else None,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV_PATH, index=False)

    # Plots
    plot_dir = WP3_2_ROOT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels_map = {
        "S0": "S0: Baseline",
        "S1": "S1: Time-Warp Aug",
        "S2": "S2: Median Δt Norm",
        "S3": "S3: Combined",
    }

    # 1. Accuracy vs Speed (T0 vs T1 side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, pol in zip(axes, POLICIES, strict=True):
        for s in SETTINGS:
            sub = df[(df["setting"] == s) & (df["tokenizer_policy"] == pol)].sort_values("speed")
            ax.errorbar(
                sub["speed"],
                sub["mean_acc"] * 100.0,
                yerr=sub["std_acc_sample"].fillna(0.0) * 100.0,
                marker="o",
                capsize=3,
                label=labels_map[s],
            )
        ax.set_title(f"SHD Test Accuracy vs. Speed (Policy {pol})")
        ax.set_xlabel("Playback Speed (×)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_xticks(list(SPEEDS))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "accuracy_vs_speed.png", dpi=180)
    plt.close(fig)

    # 2. Accuracy Degradation vs Speed
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, pol in zip(axes, POLICIES, strict=True):
        for s in SETTINGS:
            sub = df[(df["setting"] == s) & (df["tokenizer_policy"] == pol)].sort_values("speed")
            ax.plot(sub["speed"], sub["delta_pp_vs_1x"], marker="s", label=labels_map[s])
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(f"Accuracy Change vs. 1.00× Baseline (Policy {pol})")
        ax.set_xlabel("Playback Speed (×)")
        ax.set_ylabel("Δ Accuracy vs. 1.00× (pp)")
        ax.set_xticks(list(SPEEDS))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "accuracy_degradation_vs_speed.png", dpi=180)
    plt.close(fig)

    # 3. Tokenizer Policy Comparison (T0 vs T1 for S0 and S3)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for s in ("S0", "S1", "S3"):
        for pol, ls in (("T0", "--"), ("T1", "-")):
            sub = df[(df["setting"] == s) & (df["tokenizer_policy"] == pol)].sort_values("speed")
            ax.plot(sub["speed"], sub["mean_acc"] * 100.0, linestyle=ls, marker="o", label=f"{s} ({pol})")
    ax.set_title("Fixed (T0) vs. Warp-Adapted (T1) Tokenizer Policy")
    ax.set_xlabel("Playback Speed (×)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(list(SPEEDS))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(plot_dir / "tokenizer_policy_comparison.png", dpi=180)
    plt.close(fig)

    all_120_valid = len(raw_evals) == 120
    summary = {
        "work_package": "WP3.2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "std_convention": "sample_std_ddof_1",
        "all_120_conditions_valid": all_120_valid,
        "rows": rows,
    }
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    shd_manifest_p = Path("data/manifests/shd_raw_manifest.json")
    manifest = {
        "work_package": "WP3.2",
        "description": "Speed Invariance (S0-S3 x T0/T1 x 5 speeds x 3 seeds = 120 evaluation conditions)",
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
        "dataset": {
            "name": "shd",
            "split": "7340_train / 816_val (seed=42) / 2264_test (speaker_held_out)",
            "manifest_path": str(shd_manifest_p).replace("\\", "/"),
            "manifest_sha256": _sha256_file(shd_manifest_p),
        },
        "architecture": "VariableDtSpikingSSM (discretization='dirac', d_model=128, state_dim=64, num_layers=2)",
        "tokenizer": f"SigmaDeltaTokenizer (K=64, threshold={_load_k64_threshold():.4f}, step_us=500.0)",
        "augmentation": "alpha ~ LogUniform(0.5, 2.0) applied per sample per epoch to training split only",
        "dt_normalization": "per_sample_median: eff_dt_us / median(positive valid eff_dt_us for sample)",
        "tokenizer_policies": {
            "T0": "Fixed step_us=500.0, threshold=114.1016",
            "T1": "Warp-adapted step_us'=alpha*500.0, dimensionless threshold=114.1016 unchanged",
        },
        "playback_speeds": list(SPEEDS),
        "seeds": list(SEEDS),
        "std_convention": "sample_std_ddof_1",
        "all_s0_baselines_valid": audit["all_s0_baselines_valid"],
        "all_120_conditions_valid": all_120_valid,
        "queue_summary": {
            "total_train_jobs": queue["total_train_jobs"],
            "total_eval_conditions": queue["total_eval_conditions"],
            "completed_eval_conditions": len(raw_evals),
        },
        "artifacts": {
            "protocol": str(WP3_2_ROOT / "experimental_protocol.md").replace("\\", "/"),
            "baseline_audit": str(BASELINE_AUDIT_PATH).replace("\\", "/"),
            "execution_queue": str(QUEUE_PATH).replace("\\", "/"),
            "results_csv": str(RESULTS_CSV_PATH).replace("\\", "/"),
            "summary_json": str(SUMMARY_JSON_PATH).replace("\\", "/"),
            "completion_report": str(REPORT_PATH).replace("\\", "/"),
            "plots": [
                str(plot_dir / "accuracy_vs_speed.png").replace("\\", "/"),
                str(plot_dir / "accuracy_degradation_vs_speed.png").replace("\\", "/"),
                str(plot_dir / "tokenizer_policy_comparison.png").replace("\\", "/"),
            ],
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="WP3.2 Speed Invariance orchestrator.")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--prepare-queue", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    if args.audit_only:
        audit = run_baseline_audit()
        print(f"Baseline audit written to {BASELINE_AUDIT_PATH} (valid={audit['all_s0_baselines_valid']})")
        return 0
    if args.prepare_queue:
        run_baseline_audit()
        q = build_execution_queue()
        print(f"Queue written to {QUEUE_PATH} (train={q['total_train_jobs']}, eval={q['total_eval_conditions']})")
        return 0
    if args.execute:
        execute_all()
        aggregate_and_plot()
        return 0
    if args.aggregate:
        res = aggregate_and_plot()
        print(f"Aggregated WP3.2 results -> {RESULTS_CSV_PATH} (all_120_valid={res['all_120_conditions_valid']})")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
