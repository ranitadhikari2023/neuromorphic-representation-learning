"""WP2.3 Matched-Architecture Gate G3 Controls Runner (Controls A, B1, B2)."""

from __future__ import annotations

import argparse
import csv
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

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from neuromorphic_learning.data.datasets.phase3.token_cache import (  # noqa: E402
    FrozenTokenDataset,
    make_subset_loader,
)
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.training.eprop import EPropSpikingSequenceModel  # noqa: E402
from neuromorphic_learning.training.predictive_coding import (  # noqa: E402
    BinarySpikingPCN,
    TemporalSpikingPCN,
)
from neuromorphic_learning.utils.reproducibility import set_seed  # noqa: E402


def _load_cached_loaders(
    cache_path: Path,
    *,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    seed: int = 42,
) -> tuple[Any, Any, Any]:
    blob = torch.load(cache_path, map_location="cpu", weights_only=False)
    tr_ds = FrozenTokenDataset(blob["train"])
    va_ds = FrozenTokenDataset(blob["val"])
    te_ds = FrozenTokenDataset(blob["test"])
    return (
        make_subset_loader(tr_ds, batch_size=batch_size, shuffle=True, seed=seed),
        make_subset_loader(va_ds, batch_size=eval_batch_size, shuffle=False, seed=seed),
        make_subset_loader(te_ds, batch_size=eval_batch_size, shuffle=False, seed=seed),
    )


@torch.no_grad()
def _eval_loader_bptt(model: Any, loader: Any, device: torch.device) -> float:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        b_dev = batch.to(device)
        safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
        out = model.forward_bptt(b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us)
        y_pred.extend(out.logits.argmax(dim=-1).cpu().tolist())
        y_true.extend(b_dev.targets.cpu().tolist())
    return float(compute_classification_metrics(y_true, y_pred, include_confusion_matrix=False)["accuracy"])


def _train_sg_bptt_run(
    *,
    control_name: str,
    model: Any,
    cache_path: Path,
    seed: int,
    epochs: int,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    summary_p = out_dir / "summary.json"
    if summary_p.is_file():
        loaded: dict[str, Any] = json.loads(summary_p.read_text(encoding="utf-8"))
        return loaded

    out_dir.mkdir(parents=True, exist_ok=True)
    tr_loader, va_loader, te_loader = _load_cached_loaders(cache_path, batch_size=32, eval_batch_size=64, seed=42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for batch in tr_loader:
            b_dev = batch.to(device)
            safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
            optimizer.zero_grad(set_to_none=True)
            out = model.forward_bptt(b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us)
            loss = criterion(out.logits, b_dev.targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = int(b_dev.targets.shape[0])
            total_loss += float(loss.item()) * bs
            correct += int((out.logits.argmax(dim=-1) == b_dev.targets).sum().item())
            total += bs

        train_loss = total_loss / max(1, total)
        train_acc = correct / max(1, total)
        val_acc = _eval_loader_bptt(model, va_loader, device)
        history.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
            }
        )
        if val_acc >= best_val:
            best_val = val_acc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / "best_model.pt")
    test_acc = _eval_loader_bptt(model, te_loader, device)
    dur_sec = time.perf_counter() - t0

    summary = {
        "control": control_name,
        "seed": seed,
        "cache_path": str(cache_path),
        "params": int(model.count_parameters()),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val,
        "test_accuracy": test_acc,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "peak_train_gpu_bytes": peak_mem,
        "duration_sec": dur_sec,
        "history": history,
    }
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _aggregate_runs(
    architecture: str,
    learning_rule: str,
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    accs = [float(r["test_accuracy"]) for r in runs]
    mean_acc = statistics.mean(accs)
    std_acc = statistics.stdev(accs) if len(accs) > 1 else 0.0
    return {
        "architecture": architecture,
        "learning_rule": learning_rule,
        "params": int(runs[0]["params"]),
        "per_seed": {str(r["seed"]): r for r in runs},
        "seed_42_test_acc": accs[0],
        "seed_43_test_acc": accs[1],
        "seed_44_test_acc": accs[2],
        "mean_test_accuracy": mean_acc,
        "std_test_accuracy": std_acc,
        "mean_duration_sec": statistics.mean(float(r["duration_sec"]) for r in runs),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run WP2.3 Gate G3 matched-architecture controls.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wp_dir = _REPO_ROOT / "results" / "phase-4.1" / "WP2.3"
    wp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = _REPO_ROOT / "data" / "processed" / "phase3_token_caches"

    # Load existing Reference e-prop ALIF K=64 runs
    eprop_runs: list[dict[str, Any]] = []
    for s in args.seeds:
        p = _REPO_ROOT / f"results/phase-3/raw/wp4_learning/eprop/alif_k64_symmetric/seed_{s}/summary.json"
        eprop_runs.append(json.loads(p.read_text(encoding="utf-8")))
    ref_agg = _aggregate_runs("ALIF RNN (1-layer, K=64)", "e-prop (symmetric)", eprop_runs)

    # Control A: Matched ALIF RNN with SG-BPTT
    ctrl_a_runs: list[dict[str, Any]] = []
    for s in args.seeds:
        set_seed(s)
        model_a = EPropSpikingSequenceModel(
            input_dim=128,
            d_model=128,
            num_classes=20,
            feedback_mode="symmetric",
            use_recurrent=True,
        ).to(device)
        assert model_a.count_parameters() == 35476
        res = _train_sg_bptt_run(
            control_name="control_a_alif_sg_bptt",
            model=model_a,
            cache_path=cache_dir / f"shd_alif_k64_s{s}.pt",
            seed=s,
            epochs=args.epochs,
            out_dir=wp_dir / "runs" / "control_a_alif_sg_bptt" / f"seed_{s}",
            device=device,
        )
        ctrl_a_runs.append(res)
        print(f"[Control A ALIF SG-BPTT s={s}] val={res['best_val_accuracy']:.4f} test={res['test_accuracy']:.4f} dur={res['duration_sec']:.1f}s", flush=True)
    ctrl_a_agg = _aggregate_runs("ALIF RNN (1-layer, K=64)", "SG-BPTT", ctrl_a_runs)

    # Control B1: Original TemporalSpikingPCN (ReLU) with SG-BPTT
    ctrl_b1_runs: list[dict[str, Any]] = []
    for s in args.seeds:
        set_seed(s)
        model_b1 = TemporalSpikingPCN(
            input_dim=700,
            d_model=128,
            num_classes=20,
            k_settle=10,
        ).to(device)
        assert model_b1.count_parameters() == 92180
        res = _train_sg_bptt_run(
            control_name="control_b1_pcn_sg_bptt",
            model=model_b1,
            cache_path=cache_dir / "shd_sigma_delta_k16_s42.pt",
            seed=s,
            epochs=args.epochs,
            out_dir=wp_dir / "runs" / "control_b1_pcn_sg_bptt" / f"seed_{s}",
            device=device,
        )
        ctrl_b1_runs.append(res)
        print(f"[Control B1 PCN SG-BPTT s={s}] val={res['best_val_accuracy']:.4f} test={res['test_accuracy']:.4f} dur={res['duration_sec']:.1f}s", flush=True)
    ctrl_b1_agg = _aggregate_runs("TemporalSpikingPCN (ReLU, SD K=16)", "SG-BPTT", ctrl_b1_runs)

    # Control B2: BinarySpikingPCN (surrogate) with SG-BPTT
    ctrl_b2_runs: list[dict[str, Any]] = []
    for s in args.seeds:
        set_seed(s)
        model_b2 = BinarySpikingPCN(
            input_dim=700,
            d_model=128,
            num_classes=20,
            k_settle=10,
            vth=0.5,
        ).to(device)
        assert model_b2.count_parameters() == 92180
        res = _train_sg_bptt_run(
            control_name="control_b2_binary_pcn_sg_bptt",
            model=model_b2,
            cache_path=cache_dir / "shd_sigma_delta_k16_s42.pt",
            seed=s,
            epochs=args.epochs,
            out_dir=wp_dir / "runs" / "control_b2_binary_pcn_sg_bptt" / f"seed_{s}",
            device=device,
        )
        ctrl_b2_runs.append(res)
        print(f"[Control B2 BinaryPCN SG-BPTT s={s}] val={res['best_val_accuracy']:.4f} test={res['test_accuracy']:.4f} dur={res['duration_sec']:.1f}s", flush=True)
    ctrl_b2_agg = _aggregate_runs("BinarySpikingPCN (vth=0.5, SD K=16)", "SG-BPTT", ctrl_b2_runs)

    # Save per-control JSONs
    (wp_dir / "control_a_alif_sg_bptt_results.json").write_text(json.dumps(ctrl_a_agg, indent=2), encoding="utf-8")
    (wp_dir / "control_b_pcn_sg_bptt_results.json").write_text(json.dumps(ctrl_b1_agg, indent=2), encoding="utf-8")
    (wp_dir / "control_b_binary_spiking_pcn_results.json").write_text(json.dumps(ctrl_b2_agg, indent=2), encoding="utf-8")

    # Save CSV comparison table
    rows = [ref_agg, ctrl_a_agg, ctrl_b1_agg, ctrl_b2_agg]
    csv_p = wp_dir / "wp2.3_matched_architecture_comparison.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["architecture", "learning_rule", "params", "seed_42", "seed_43", "seed_44", "mean_accuracy", "std_accuracy"])
        for r in rows:
            w.writerow([
                r["architecture"],
                r["learning_rule"],
                r["params"],
                f"{r['seed_42_test_acc']:.6f}",
                f"{r['seed_43_test_acc']:.6f}",
                f"{r['seed_44_test_acc']:.6f}",
                f"{r['mean_test_accuracy']:.6f}",
                f"{r['std_test_accuracy']:.6f}",
            ])

    # Pre-registered Gate G3 decision rule
    delta_pp = abs(ref_agg["mean_test_accuracy"] - ctrl_a_agg["mean_test_accuracy"]) * 100.0
    case = "Case 1 (delta_pp <= 2.0 pp: architecture confound explains gap)" if delta_pp <= 2.0 else "Case 2 (delta_pp > 2.0 pp: learning-rule gap persists)"

    manifest = {
        "work_package": "WP2.3",
        "phase": "phase-4.1",
        "wave": "wave-2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seeds": list(args.seeds),
        "epochs": args.epochs,
        "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
        "batch_size": 32,
        "delta_pp_alif_eprop_vs_sg_bptt": delta_pp,
        "gate_g3_decision": case,
        "artifacts": {
            p.name: {"path": str(p.relative_to(_REPO_ROOT)).replace("\\", "/"), "sha256": _sha256_file(p)}
            for p in (
                wp_dir / "control_a_alif_sg_bptt_results.json",
                wp_dir / "control_b_pcn_sg_bptt_results.json",
                wp_dir / "control_b_binary_spiking_pcn_results.json",
                csv_p,
            )
        },
    }
    (wp_dir / "wp2.3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[WP2.3] delta_pp={delta_pp:.2f} pp | {case}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
