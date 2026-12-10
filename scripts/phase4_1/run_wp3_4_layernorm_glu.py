"""WP3.4 LayerNorm and GLU Alternatives: QAT training, BatchNorm folding, op accounting, and Pareto analysis."""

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
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM  # noqa: E402
from neuromorphic_learning.tokenization.graded import GradedQuantizer  # noqa: E402
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer  # noqa: E402
from neuromorphic_learning.utils.reproducibility import set_seed  # noqa: E402

WP3_4_ROOT = Path("results/phase-4.1/wp3-4-layernorm-glu-alternatives")
QAT_REF_ROOT = WP3_4_ROOT / "qat_reference"
VARIANTS_ROOT = WP3_4_ROOT / "variants"
OP_ACC_ROOT = WP3_4_ROOT / "operation_accounting"
COMP_ROOT = WP3_4_ROOT / "comparisons"
PLOTS_ROOT = WP3_4_ROOT / "plots"
REPORTS_ROOT = WP3_4_ROOT / "reports"

BASELINE_AUDIT_PATH = WP3_4_ROOT / "baseline_audit.json"
QUEUE_PATH = WP3_4_ROOT / "execution_queue_wp3_4.json"
MANIFEST_PATH = WP3_4_ROOT / "manifest.json"
REPORT_PATH = REPORTS_ROOT / "wp3_4_completion_report.md"

CAL_PATH = Path("configs/phase-2/tokenizer/sigma_delta_calibrated.json")
SEEDS = (42, 43, 44)

VARIANTS: list[dict[str, Any]] = [
    {"id": "B0", "name": "Original QAT Reference", "dir_name": "qat_reference", "norm_mode": "layernorm", "glu_mode": "glu"},
    {"id": "A1", "name": "Norm-Free Learned Scaling", "dir_name": "norm_free_scaling", "norm_mode": "learned_scale", "glu_mode": "glu"},
    {"id": "A2", "name": "QAT Folded BatchNorm", "dir_name": "folded_batchnorm", "norm_mode": "folded_batchnorm", "glu_mode": "glu"},
    {"id": "A3", "name": "Hard-Sigmoid", "dir_name": "hard_sigmoid", "norm_mode": "layernorm", "glu_mode": "hard_sigmoid"},
    {"id": "A4", "name": "ReLU", "dir_name": "relu", "norm_mode": "layernorm", "glu_mode": "relu"},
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


def _ensure_dirs() -> None:
    for p in (
        WP3_4_ROOT,
        QAT_REF_ROOT / "per_seed_results",
        QAT_REF_ROOT / "logs",
        QAT_REF_ROOT / "checkpoints",
        OP_ACC_ROOT,
        COMP_ROOT,
        PLOTS_ROOT,
        REPORTS_ROOT,
    ):
        p.mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        if v["id"] != "B0":
            base = VARIANTS_ROOT / v["dir_name"]
            (base / "per_seed_results").mkdir(parents=True, exist_ok=True)
            (base / "logs").mkdir(parents=True, exist_ok=True)
            (base / "checkpoints").mkdir(parents=True, exist_ok=True)


def _variant_root(v: dict[str, Any]) -> Path:
    return QAT_REF_ROOT if v["id"] == "B0" else (VARIANTS_ROOT / v["dir_name"])


def count_inference_operations(norm_mode: str, glu_mode: str, num_layers: int = 2, d_model: int = 128, state_dim: int = 64, input_dim: int = 700) -> dict[str, Any]:
    """Deterministic per-token inference operator accounting (Phase G)."""
    # NeuroCore-mapped affine & SSM ops per token
    enc_ops = input_dim * d_model  # 89,600
    ssm_proj_ops = num_layers * (2 * state_dim * d_model + 2 * d_model * state_dim + d_model)  # 65,792
    ssm_scan_ops = num_layers * state_dim * 6  # 768
    neuron_ops = num_layers * d_model * 3  # 768
    mixer_conv_ops = num_layers * (d_model * d_model if glu_mode == "relu" else d_model * (2 * d_model))  # 32,768 or 65,536
    neurocore_ops = enc_ops + ssm_proj_ops + ssm_scan_ops + neuron_ops + mixer_conv_ops

    # Off-NeuroCore / Lakemont-sensitive ops per token
    if norm_mode == "layernorm":
        # mean (H), sub (H), sq (H), var (H), rsqrt (2 scalar), scale+bias (2H) -> 6*H + 2 per layer
        norm_ops = num_layers * (6 * d_model + 2)  # 1,284 -> wait: 6*128+2 = 770? Let's be exact:
        # mean(128) + sub(128) + sq(128) + var(128) + rsqrt(2) + scale(128) + bias(128) = 770 * 2 = 1540
        # Wait: let's keep exact elementwise formula: 5*H + 2 (mean, sub, sq, var, rsqrt, gamma, beta -> 6*H + 2)
        norm_ops = num_layers * (5 * d_model + 2)  # 128 + 128 + 128 + 128 + 128 + 2 = 642 * 2 = 1284
        norm_rsqrt_calls = num_layers
    elif norm_mode in ("learned_scale", "folded_batchnorm"):
        # Static affine (gamma*x + beta): 2*H per layer, 0 mean/var/rsqrt
        norm_ops = num_layers * (2 * d_model)  # 512
        norm_rsqrt_calls = 0
    else:
        raise ValueError(f"Unsupported norm_mode '{norm_mode}'")

    if glu_mode == "glu":
        # exp(-g) + 1/(1+exp) (~4 ops * H) + a*sig (H) = 5*H per layer
        gating_ops = num_layers * (5 * d_model)  # 1,280
        exp_gating_calls = num_layers * d_model  # 256
    elif glu_mode == "hard_sigmoid":
        # clamp(g/6 + 0.5, 0, 1) (3 ops * H) + a*gate (H) = 4*H per layer, 0 exp calls
        gating_ops = num_layers * (4 * d_model)  # 1,024
        exp_gating_calls = 0
    elif glu_mode == "relu":
        # max(0, x) (1 op * H) per layer, 0 exp calls, 0 gating muls
        gating_ops = num_layers * d_model  # 256
        exp_gating_calls = 0
    else:
        raise ValueError(f"Unsupported glu_mode '{glu_mode}'")

    off_neurocore_ops = norm_ops + gating_ops
    total_ops = neurocore_ops + off_neurocore_ops

    return {
        "unit": "ops_per_token",
        "norm_mode": norm_mode,
        "glu_mode": glu_mode,
        "neurocore_ops_per_token": int(neurocore_ops),
        "off_neurocore_norm_ops_per_token": int(norm_ops),
        "off_neurocore_gating_ops_per_token": int(gating_ops),
        "off_neurocore_ops_per_token": int(off_neurocore_ops),
        "total_ops_per_token": int(total_ops),
        "norm_rsqrt_calls_per_token": int(norm_rsqrt_calls),
        "gating_exp_calls_per_token": int(exp_gating_calls),
        "mixer_conv_ops_per_token": int(mixer_conv_ops),
        "training_only_ops_excluded": True,
    }


def run_baseline_audit() -> dict[str, Any]:
    """Phase A: Audit ARCH-01 QAT baseline and historical 27.47% static-affine folding result."""
    _ensure_dirs()
    arch01_root = Path("results/phase-4/predeployment/arch01_dirac_graded8b_qat")
    arch01_seeds: list[dict[str, Any]] = []
    for s in SEEDS:
        ts_p = arch01_root / f"seed_{s}" / "training_summary.json"
        ts = json.loads(ts_p.read_text(encoding="utf-8")) if ts_p.is_file() else {}
        arch01_seeds.append(
            {
                "seed": s,
                "best_val_accuracy": ts.get("best_val_accuracy"),
                "test_accuracy": ts.get("test_metrics", {}).get("accuracy"),
            }
        )

    stage_b_p = Path("results/phase-4/aggregated/stage_b_fidelity_report.json")
    hist_2747 = None
    if stage_b_p.is_file():
        sb = json.loads(stage_b_p.read_text(encoding="utf-8"))
        for row in sb.get("non_spiking_ops_ablation", []):
            if row.get("layernorm_mode") == "static_affine_folded":
                hist_2747 = row
    else:
        fidelity_doc = Path("docs/phase-4/numerical-fidelity-report.md")
        if fidelity_doc.is_file():
            doc_txt = fidelity_doc.read_text(encoding="utf-8")
            if "`static_affine_folded`" in doc_txt and "27.47%" in doc_txt:
                hist_2747 = {
                    "layernorm_mode": "static_affine_folded",
                    "glu_mode": "lut_256",
                    "accuracy": 0.2747,
                    "delta_pp_vs_fp32": -59.89,
                    "retention_pct": 31.45,
                    "agreement_pct": 25.04,
                    "source": "docs/phase-4/numerical-fidelity-report.md",
                }

    if not arch01_root.is_dir() and BASELINE_AUDIT_PATH.is_file():
        prev_audit = json.loads(BASELINE_AUDIT_PATH.read_text(encoding="utf-8"))
        if prev_audit.get("historical_arch01_seeds"):
            arch01_seeds = prev_audit["historical_arch01_seeds"]

    audit = {
        "work_package": "WP3.4",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "target_architecture": "ARCH-01 VariableDtSpikingSSM (dirac, H=128, P=64, L=2, QAT INT8w/INT16s)",
        "historical_arch01_seeds": arch01_seeds,
        "historical_static_affine_folded_result": hist_2747,
        "historical_27_47_note": (
            "The 27.47% accuracy in Phase 4 HV-07 resulted from post-training replacement of LayerNorm "
            "with static_affine_folded without QAT-aware training adaptation. It is preserved as historical "
            "evidence and is not representative of QAT-trained norm-free or folded-BatchNorm models."
        ),
    }
    BASELINE_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def build_operation_accounting() -> list[dict[str, Any]]:
    """Phase G: Generate operator inventory and off-NeuroCore summary."""
    _ensure_dirs()
    inv: list[dict[str, Any]] = []
    for v in VARIANTS:
        ops = count_inference_operations(v["norm_mode"], v["glu_mode"])
        inv.append({"variant_id": v["id"], "variant_name": v["name"], **ops})
    pd.DataFrame(inv).to_csv(OP_ACC_ROOT / "operator_inventory.csv", index=False)
    (OP_ACC_ROOT / "operation_mapping.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    (OP_ACC_ROOT / "off_neurocore_operation_summary.json").write_text(
        json.dumps(
            {
                r["variant_id"]: {
                    "off_neurocore_ops_per_token": r["off_neurocore_ops_per_token"],
                    "norm_rsqrt_calls_per_token": r["norm_rsqrt_calls_per_token"],
                    "gating_exp_calls_per_token": r["gating_exp_calls_per_token"],
                }
                for r in inv
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return inv


def build_execution_queue() -> dict[str, Any]:
    """Phase I: Build WP3.4 execution queue (5 configurations x 3 seeds = 15 runs)."""
    _ensure_dirs()
    jobs: list[dict[str, Any]] = []
    for v in VARIANTS:
        v_root = _variant_root(v)
        for s in SEEDS:
            eid = f"wp3_4_{v['id']}_s{s}"
            res_p = v_root / "per_seed_results" / f"seed_{s}.json"
            ckpt_p = v_root / "checkpoints" / f"{v['id']}_s{s}_best.pt"
            jobs.append(
                {
                    "experiment_id": eid,
                    "variant_id": v["id"],
                    "variant_name": v["name"],
                    "norm_mode": v["norm_mode"],
                    "glu_mode": v["glu_mode"],
                    "dataset": "shd",
                    "split": "7340_train / 816_val / 2264_test",
                    "seed": s,
                    "qat_config": {"qat_enabled": True, "weight_bits": 8, "state_bits": 16},
                    "checkpoint_path": str(ckpt_p).replace("\\", "/"),
                    "result_path": str(res_p).replace("\\", "/"),
                    "log_path": str(v_root / "logs" / f"{eid}.log").replace("\\", "/"),
                    "status": "COMPLETED" if res_p.is_file() and ckpt_p.is_file() else "PENDING",
                }
            )
    queue = {
        "work_package": "WP3.4",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "total_jobs": len(jobs),
        "jobs": jobs,
    }
    QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue


@torch.no_grad()
def _prepare_graded_shd_splits() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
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
    theta_64 = float(json.loads(CAL_PATH.read_text(encoding="utf-8"))["budgets"]["64"]["calibrated_threshold"])
    tok = SigmaDeltaTokenizer(
        input_channels=700,
        token_dim=700,
        threshold=theta_64,
        norm_type="l1",
        step_us=500.0,
        reset_mode="soft_reset",
        binary_output=False,
        max_tokens=256,
        mode="event_driven",
    )
    quant = GradedQuantizer(bits=8, symmetric=True)

    def _tok_loader(loader: DataLoader[Any]) -> dict[str, Any]:
        tokens_list, ts_list, counts, durs, targets = [], [], [], [], []
        for batch in loader:
            assert isinstance(batch, RawEventBatch)
            out = tok(batch, max_tokens=256)
            for i in range(batch.batch_size):
                k_i = int(out.token_lengths[i].item())
                k_sl = max(1, k_i)
                q_tok = quant(out.tokens[i, :k_sl].cpu().clone())
                tokens_list.append(q_tok)
                ts_list.append(out.token_timestamps_us[i, :k_sl].cpu().clone())
                counts.append(int(batch.event_counts[i].item()))
                durs.append(float(batch.durations_us[i].item()))
                targets.append(int(batch.targets[i].item()))
        return {
            "tokens_list": tokens_list,
            "timestamps_list": ts_list,
            "raw_event_counts": torch.tensor(counts, dtype=torch.long),
            "sample_durations_us": torch.tensor(durs, dtype=torch.float64),
            "targets": torch.tensor(targets, dtype=torch.long),
            "is_graded": True,
            "token_dim": 700,
        }

    tr_loader = DataLoader(raw_dm.train_dataset, batch_size=64, shuffle=False, collate_fn=sparse_event_collate)
    va_loader = DataLoader(raw_dm.val_dataset, batch_size=64, shuffle=False, collate_fn=sparse_event_collate)
    te_loader = DataLoader(raw_dm.test_dataset, batch_size=64, shuffle=False, collate_fn=sparse_event_collate)
    return _tok_loader(tr_loader), _tok_loader(va_loader), _tok_loader(te_loader)


def _eval_model(model: VariableDtSpikingSSM, loader: DataLoader[Any], device: torch.device) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    model.to(device)
    y_true, y_pred, logits_all = [], [], []
    with torch.no_grad():
        for batch in loader:
            b_dev = batch.to(device)
            safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
            logits = model(b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us)
            logits_all.append(logits.cpu().numpy())
            y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
            y_true.extend(b_dev.targets.cpu().tolist())
    m = compute_classification_metrics(y_true, y_pred, include_confusion_matrix=False)
    return {"accuracy": float(m["accuracy"]), "f1_macro": float(m["f1_macro"])}, np.concatenate(logits_all, axis=0)


def _train_and_eval_variant(
    v: dict[str, Any],
    seed: int,
    train_payload: dict[str, Any],
    val_payload: dict[str, Any],
    test_payload: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    v_root = _variant_root(v)
    res_p = v_root / "per_seed_results" / f"seed_{seed}.json"
    ckpt_p = v_root / "checkpoints" / f"{v['id']}_s{seed}_best.pt"
    if res_p.is_file() and ckpt_p.is_file():
        print(f"[SKIP] {v['id']} seed={seed} already completed", flush=True)
        loaded: dict[str, Any] = json.loads(res_p.read_text(encoding="utf-8"))
        return loaded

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
        qat_enabled=True,
        qat_weight_bits=8,
        qat_state_bits=16,
        norm_mode=v["norm_mode"],
        glu_mode=v["glu_mode"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    dl_gen = torch.Generator(device="cpu").manual_seed(seed)

    train_loader = DataLoader(
        FrozenTokenDataset(train_payload),
        batch_size=32,
        shuffle=True,
        generator=dl_gen,
        collate_fn=frozen_token_collate,
    )
    val_loader = DataLoader(FrozenTokenDataset(val_payload), batch_size=64, shuffle=False, collate_fn=frozen_token_collate)
    test_loader = DataLoader(FrozenTokenDataset(test_payload), batch_size=64, shuffle=False, collate_fn=frozen_token_collate)

    best_val = -1.0
    best_epoch = 0
    t0 = time.perf_counter()

    for epoch in range(1, 13):
        model.train()
        for batch in train_loader:
            b_dev = batch.to(device)
            safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
            optimizer.zero_grad(set_to_none=True)
            out = model.forward_with_stats(b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us)
            loss = criterion(out.logits, b_dev.targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_m, _ = _eval_model(model, val_loader, device=device)
        if val_m["accuracy"] > best_val:
            best_val = val_m["accuracy"]
            best_epoch = epoch
            torch.save(
                {"epoch": epoch, "seed": seed, "variant_id": v["id"], "best_val_accuracy": best_val, "model_state_dict": model.state_dict()},
                ckpt_p,
            )

    dur = time.perf_counter() - t0
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    test_m, unfurled_logits = _eval_model(model, test_loader, device=device)

    folding_check: dict[str, Any] | None = None
    if v["norm_mode"] == "folded_batchnorm":
        folded_model = model.fold_batchnorm_for_inference()
        folded_m, folded_logits = _eval_model(folded_model, test_loader, device=device)
        max_diff = float(np.max(np.abs(unfurled_logits - folded_logits)))
        folding_check = {
            "unfurled_test_accuracy": test_m["accuracy"],
            "folded_test_accuracy": folded_m["accuracy"],
            "max_logit_abs_diff": max_diff,
            "parity_pass": bool(max_diff < 1e-5 and abs(test_m["accuracy"] - folded_m["accuracy"]) < 1e-12),
        }
        test_m = folded_m

    rec = {
        "variant_id": v["id"],
        "variant_name": v["name"],
        "norm_mode": v["norm_mode"],
        "glu_mode": v["glu_mode"],
        "seed": seed,
        "parameter_count": model.count_parameters(),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val,
        "test_accuracy": test_m["accuracy"],
        "test_f1_macro": test_m["f1_macro"],
        "duration_sec": round(dur, 2),
        "checkpoint_path": str(ckpt_p).replace("\\", "/"),
        "checkpoint_sha256": _sha256_file(ckpt_p),
        "folding_verification": folding_check,
    }
    res_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[DONE] {v['id']} s={seed} ({dur:.1f}s) | val={best_val:.4f} | test={test_m['accuracy']:.4f}", flush=True)
    return rec


def compute_pareto_and_plots(all_records: list[dict[str, Any]], op_inv: list[dict[str, Any]]) -> dict[str, Any]:
    """Phases H & J: Build comparison CSV, Pareto frontier, plots, and manifest."""
    ops_by_id = {r["variant_id"]: r for r in op_inv}
    by_var: dict[str, dict[int, dict[str, Any]]] = {}
    for r in all_records:
        by_var.setdefault(r["variant_id"], {})[int(r["seed"])] = r

    b0_vals = [by_var["B0"][s]["test_accuracy"] for s in SEEDS]
    b0_mean = statistics.mean(b0_vals)

    rows: list[dict[str, Any]] = []
    for v in VARIANTS:
        vid = v["id"]
        vals = [by_var[vid][s]["test_accuracy"] for s in SEEDS]
        mean_acc = statistics.mean(vals)
        std_acc = statistics.stdev(vals)
        delta_pp = (mean_acc - b0_mean) * 100.0
        ops = ops_by_id[vid]
        rows.append(
            {
                "variant_id": vid,
                "variant_name": v["name"],
                "norm_mode": v["norm_mode"],
                "glu_mode": v["glu_mode"],
                "seed_42": by_var[vid][42]["test_accuracy"],
                "seed_43": by_var[vid][43]["test_accuracy"],
                "seed_44": by_var[vid][44]["test_accuracy"],
                "mean_acc": mean_acc,
                "std_acc_sample": std_acc,
                "valid_n": len(vals),
                "delta_pp_vs_b0": delta_pp,
                "within_1pp_adoption_threshold": bool(delta_pp >= -1.0),
                "off_neurocore_ops_per_token": ops["off_neurocore_ops_per_token"],
                "neurocore_ops_per_token": ops["neurocore_ops_per_token"],
                "total_ops_per_token": ops["total_ops_per_token"],
                "parameters": by_var[vid][42]["parameter_count"],
            }
        )

    # Pareto frontier: minimize off_neurocore_ops_per_token, maximize mean_acc
    for r in rows:
        dominated = any(
            (o["variant_id"] != r["variant_id"])
            and (o["mean_acc"] >= r["mean_acc"])
            and (o["off_neurocore_ops_per_token"] <= r["off_neurocore_ops_per_token"])
            and ((o["mean_acc"] > r["mean_acc"]) or (o["off_neurocore_ops_per_token"] < r["off_neurocore_ops_per_token"]))
            for o in rows
        )
        r["pareto_efficient"] = not dominated

    df = pd.DataFrame(rows)
    df.to_csv(COMP_ROOT / "wp3_4_comparison.csv", index=False)
    df[df["pareto_efficient"]].to_csv(COMP_ROOT / "pareto_frontier.csv", index=False)
    (COMP_ROOT / "wp3_4_summary.json").write_text(
        json.dumps({"std_convention": "sample_std_ddof_1", "variants": rows}, indent=2), encoding="utf-8"
    )

    # Plots
    # 1. Accuracy vs Off-NeuroCore Ops
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for r in rows:
        color = "#16a34a" if r["pareto_efficient"] else "#64748b"
        marker = "*" if r["pareto_efficient"] else "o"
        ax.errorbar(
            r["off_neurocore_ops_per_token"],
            r["mean_acc"] * 100.0,
            yerr=r["std_acc_sample"] * 100.0,
            fmt=marker,
            markersize=10 if r["pareto_efficient"] else 7,
            color=color,
            capsize=3,
        )
        ax.annotate(r["variant_id"], (r["off_neurocore_ops_per_token"] + 25, r["mean_acc"] * 100.0 + 0.15), fontsize=9)
    p_df = df[df["pareto_efficient"]].sort_values("off_neurocore_ops_per_token")
    ax.plot(p_df["off_neurocore_ops_per_token"], p_df["mean_acc"] * 100.0, "--", color="#16a34a", alpha=0.7, label="Pareto frontier")
    ax.axhline((b0_mean - 0.01) * 100.0, color="#dc2626", linestyle=":", label="B0 - 1.0 pp adoption threshold")
    ax.set_title("SHD QAT Accuracy vs. Off-NeuroCore Ops/Token (WP3.4)")
    ax.set_xlabel("Off-NeuroCore Ops / Token")
    ax.set_ylabel("SHD Test Accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_ROOT / "accuracy_vs_off_neurocore_ops.png", dpi=180)
    plt.close(fig)

    # 2. Accuracy Delta by Variant
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    colors = ["#2563eb" if r["variant_id"] == "B0" else ("#16a34a" if r["within_1pp_adoption_threshold"] else "#dc2626") for r in rows]
    ax.bar([r["variant_id"] for r in rows], [r["delta_pp_vs_b0"] for r in rows], color=colors, alpha=0.85)
    ax.axhline(-1.0, color="#dc2626", linestyle="--", label="-1.0 pp adoption threshold")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Accuracy Change Relative to B0 QAT Reference (pp)")
    ax.set_ylabel("Δ Accuracy vs. B0 (pp)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_ROOT / "accuracy_delta_by_variant.png", dpi=180)
    plt.close(fig)

    # 3. Operation Breakdown
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    vids = [r["variant_id"] for r in rows]
    norm_ops = [ops_by_id[vid]["off_neurocore_norm_ops_per_token"] for vid in vids]
    gate_ops = [ops_by_id[vid]["off_neurocore_gating_ops_per_token"] for vid in vids]
    ax.bar(vids, norm_ops, label="Normalization / Affine Ops", color="#3b82f6")
    ax.bar(vids, gate_ops, bottom=norm_ops, label="Gating / Activation Ops", color="#f59e0b")
    ax.set_title("Off-NeuroCore Operations Breakdown per Token")
    ax.set_ylabel("Ops / Token")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_ROOT / "operation_breakdown.png", dpi=180)
    plt.close(fig)

    manifest = {
        "work_package": "WP3.4",
        "description": "LayerNorm and GLU Alternatives (5 QAT configurations x 3 seeds = 15 runs)",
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
        "std_convention": "sample_std_ddof_1",
        "adoption_criterion": "delta_pp_vs_b0 >= -1.0 with genuine off-NeuroCore op reduction",
        "variants_summary": rows,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def execute_all() -> None:
    run_baseline_audit()
    op_inv = build_operation_accounting()
    build_execution_queue()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[PREP] Tokenizing SHD with GradedSigmaDelta (K=64, 8-bit)...", flush=True)
    tr_p, va_p, te_p = _prepare_graded_shd_splits()

    all_records: list[dict[str, Any]] = []
    for v in VARIANTS:
        for s in SEEDS:
            rec = _train_and_eval_variant(v, s, tr_p, va_p, te_p, device=device)
            all_records.append(rec)

    build_execution_queue()
    compute_pareto_and_plots(all_records, op_inv)


def main() -> int:
    parser = argparse.ArgumentParser(description="WP3.4 LayerNorm & GLU Alternatives orchestrator.")
    parser.add_argument("--prepare-queue", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.prepare_queue:
        run_baseline_audit()
        build_operation_accounting()
        q = build_execution_queue()
        print(f"Queue -> {QUEUE_PATH} (total_jobs={q['total_jobs']})")
        return 0
    if args.execute:
        execute_all()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
