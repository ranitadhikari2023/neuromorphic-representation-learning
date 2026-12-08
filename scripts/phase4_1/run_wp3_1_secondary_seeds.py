"""WP3.1 Phase 2 Secondary Seeds: baseline audit, reproducible queue, execution, and 3-seed aggregation."""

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

import pandas as pd
import torch
import yaml

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

WP3_1_ROOT = Path("results/phase-4.1/wp3-1-phase2-secondary-seeds")
BASELINE_AUDIT_PATH = WP3_1_ROOT / "baseline_audit.json"
QUEUE_PATH = WP3_1_ROOT / "execution_queue_wp3_1.json"
MANIFEST_PATH = WP3_1_ROOT / "manifest.json"
AGG_CSV_PATH = WP3_1_ROOT / "aggregated_comparison_wp3_1.csv"
THREE_SEED_JSON_PATH = WP3_1_ROOT / "three_seed_summary_wp3_1.json"
REPORT_PATH = WP3_1_ROOT / "reports" / "wp3_1_completion_report.md"

SECONDARY_SEEDS = (43, 44)
ALL_SEEDS = (42, 43, 44)

# Authoritative mapping of the 7 Phase 2 cells that lacked secondary seeds.
# Note: Phase 2 also contains a separate 1-seed graded_alif_16bit_ssm (K=64, seed=42)
# override; the primary shd_graded_ssm.yaml configuration is 8-bit (payload_bits=8),
# which is also the configuration noted in results/phase-3/manifests/execution_queue.json.
WP3_1_CELLS: list[dict[str, Any]] = [
    {
        "cell_id": "alif_k16",
        "variant_group": "alif_ssm",
        "encoder": "alif",
        "k_value": 16,
        "config_path": "configs/phase-2/experiments/shd_alif_ssm.yaml",
        "seed42_dir": "experiments/phase-2/alif_ssm/budget_16/seed_42",
        "extra_args": ["--epochs", "12", "--target-tokens", "16", "--lambda-tok", "0.5"],
    },
    {
        "cell_id": "alif_k32",
        "variant_group": "alif_ssm",
        "encoder": "alif",
        "k_value": 32,
        "config_path": "configs/phase-2/experiments/shd_alif_ssm.yaml",
        "seed42_dir": "experiments/phase-2/alif_ssm/budget_32/seed_42",
        "extra_args": ["--epochs", "12", "--target-tokens", "32", "--lambda-tok", "0.5"],
    },
    {
        "cell_id": "alif_k100",
        "variant_group": "alif_ssm",
        "encoder": "alif",
        "k_value": 100,
        "config_path": "configs/phase-2/experiments/shd_alif_ssm.yaml",
        "seed42_dir": "experiments/phase-2/alif_ssm/budget_100/seed_42",
        "extra_args": ["--epochs", "12", "--target-tokens", "100", "--lambda-tok", "0.5"],
    },
    {
        "cell_id": "alif_k128",
        "variant_group": "alif_ssm",
        "encoder": "alif",
        "k_value": 128,
        "config_path": "configs/phase-2/experiments/shd_alif_ssm.yaml",
        "seed42_dir": "experiments/phase-2/alif_ssm/budget_128/seed_42",
        "extra_args": ["--epochs", "12", "--target-tokens", "128", "--lambda-tok", "0.5"],
    },
    {
        "cell_id": "graded_alif_8bit_k64",
        "variant_group": "graded_alif_8bit_ssm",
        "encoder": "graded_spike",
        "k_value": 64,
        "config_path": "configs/phase-2/experiments/shd_graded_ssm.yaml",
        "seed42_dir": "experiments/phase-2/graded_alif_8bit_ssm/budget_64/seed_42",
        "extra_args": ["--epochs", "12", "--payload-bits", "8"],
    },
    {
        "cell_id": "brf_k32",
        "variant_group": "brf_ssm",
        "encoder": "brf",
        "k_value": 32,
        "config_path": "configs/phase-2/experiments/shd_brf_ssm.yaml",
        "seed42_dir": "experiments/phase-2/brf_ssm/budget_32/seed_42",
        "extra_args": ["--epochs", "12", "--target-tokens", "32", "--lambda-tok", "0.4"],
    },
    {
        "cell_id": "brf_k100",
        "variant_group": "brf_ssm",
        "encoder": "brf",
        "k_value": 100,
        "config_path": "configs/phase-2/experiments/shd_brf_ssm.yaml",
        "seed42_dir": "experiments/phase-2/brf_ssm/budget_100/seed_42",
        "extra_args": ["--epochs", "12", "--target-tokens", "100", "--lambda-tok", "0.4"],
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
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def _extract_run_metrics(run_dir: Path, expected_seed: int | None = None) -> dict[str, Any]:
    """Validate and extract metrics from a completed Phase 2 training/benchmark run directory."""
    status_p = run_dir / "run_status.json"
    summary_p = run_dir / "training_summary.json"
    bench_p = run_dir / "benchmark_report.json"
    cfg_p = run_dir / "config.resolved.yaml"

    errors: list[str] = []
    for req in (status_p, summary_p, bench_p, cfg_p):
        if not req.is_file():
            errors.append(f"Missing required file: {req}")
    if errors:
        return {"valid": False, "errors": errors}

    status = json.loads(status_p.read_text(encoding="utf-8"))
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    bench = json.loads(bench_p.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}

    if status.get("state") != "COMPLETED":
        errors.append(f"run_status.state={status.get('state')} != COMPLETED")

    actual_seed = summary.get("seed")
    cfg_seed = cfg.get("reproducibility", {}).get("seed")
    if expected_seed is not None:
        if actual_seed != expected_seed or cfg_seed != expected_seed:
            errors.append(f"Seed mismatch: expected={expected_seed}, summary={actual_seed}, cfg={cfg_seed}")

    ckpt_path = Path(summary.get("checkpoint_path", ""))
    if not ckpt_path.is_file():
        # Also check relative to run_dir in case checkpoint_path was recorded differently
        alt_ckpt = run_dir / "checkpoints" / "best_model.pt"
        if alt_ckpt.is_file():
            ckpt_path = alt_ckpt
        else:
            errors.append(f"Missing best checkpoint: {ckpt_path}")

    task_perf = bench.get("task_performance", {})
    if "accuracy" not in task_perf or "f1_macro" not in task_perf:
        errors.append("benchmark_report.json missing task_performance accuracy/f1_macro")

    tok_stats = bench.get("token_statistics", {})
    synops = bench.get("synaptic_operations", {})
    cb = synops.get("cost_breakdown", {})
    energy = bench.get("energy_estimated", {})
    emb = bench.get("embedding_quality", {})
    t_emb = bench.get("tokenizer_embedding_quality", {})
    quant = bench.get("quantization_sensitivity", {})

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "run_id": summary.get("run_id"),
        "seed": int(actual_seed) if actual_seed is not None else None,
        "dataset": summary.get("dataset"),
        "backbone": summary.get("model_architecture"),
        "tokenizer": bench.get("tokenizer") or summary.get("tokenizer"),
        "parameter_count": int(summary.get("parameter_count", 0)),
        "epochs": int(cfg.get("training", {}).get("epochs", 0)),
        "best_val_accuracy": float(summary.get("best_val_accuracy", 0.0)),
        "test_accuracy": float(task_perf.get("accuracy", 0.0)),
        "test_f1_macro": float(task_perf.get("f1_macro", 0.0)),
        "mean_tokens": float(tok_stats.get("mean_tokens_per_sample", 0.0)),
        "token_sparsity": float(tok_stats.get("token_sparsity", 0.0)),
        "est_energy_uj": float(energy.get("estimated_total_energy_uj", 0.0)),
        "frontend_ac_ops": float(cb.get("frontend", {}).get("ac_ops_per_sample", 0.0)),
        "frontend_mac_ops": float(cb.get("frontend", {}).get("mac_ops_per_sample", 0.0)),
        "total_ops": float(synops.get("total_effective_ops_per_sample", 0.0)),
        "bb_probe_test_acc": float(emb.get("frozen_linear_probe", {}).get("accuracy", 0.0)),
        "bb_fisher_ratio": float(emb.get("separability", {}).get("fisher_discriminant_ratio", 0.0)),
        "tok_probe_test_acc": float(t_emb.get("frozen_linear_probe", {}).get("accuracy", 0.0)),
        "quant_int8_acc": float(quant.get("int8_simulated", {}).get("accuracy", 0.0)),
        "duration_sec": float(summary.get("duration_sec", 0.0)),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": _sha256_file(ckpt_path),
    }


def run_baseline_audit() -> dict[str, Any]:
    """Phase A: Validate all seven seed-42 Phase 2 baselines and document Graded ALIF discrepancy."""
    WP3_1_ROOT.mkdir(parents=True, exist_ok=True)
    cells_audit: list[dict[str, Any]] = []
    all_valid = True

    for cell in WP3_1_CELLS:
        s42_dir = Path(cell["seed42_dir"])
        metrics = _extract_run_metrics(s42_dir, expected_seed=42)
        if not metrics["valid"]:
            all_valid = False
        cells_audit.append(
            {
                "cell_id": cell["cell_id"],
                "variant_group": cell["variant_group"],
                "encoder": cell["encoder"],
                "k_value": cell["k_value"],
                "config_path": cell["config_path"],
                "seed42_dir": str(s42_dir),
                "extra_args": cell["extra_args"],
                "seed42_validation": metrics,
            }
        )

    # Also record the separate 16-bit Graded ALIF 1-seed variant for transparency
    graded_16_dir = Path("experiments/phase-2/graded_alif_16bit_ssm/budget_64/seed_42")
    graded_16_metrics = _extract_run_metrics(graded_16_dir, expected_seed=42) if graded_16_dir.is_dir() else None

    audit = {
        "work_package": "WP3.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "all_seven_seed42_valid": all_valid,
        "graded_alif_configuration_note": (
            "Phase 2 configs/phase-2/experiments/shd_graded_ssm.yaml defines Graded ALIF with "
            "payload_bits=8 (graded_alif_8bit_ssm, K=64, lambda_tok=0.1), matching the missing "
            "secondary-seed entry noted in results/phase-3/manifests/execution_queue.json. "
            "A separate --payload-bits 16 override (graded_alif_16bit_ssm, K=64, seed=42) also "
            "exists in Phase 2 and is preserved as an out-of-scope single-seed variant."
        ),
        "cells": cells_audit,
        "other_single_seed_graded_alif_variant": {
            "variant_group": "graded_alif_16bit_ssm",
            "seed42_dir": str(graded_16_dir),
            "seed42_validation": graded_16_metrics,
        },
    }
    BASELINE_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def build_execution_queue() -> dict[str, Any]:
    """Phase B: Create reproducible execution queue for the 14 secondary-seed runs."""
    WP3_1_ROOT.mkdir(parents=True, exist_ok=True)
    (WP3_1_ROOT / "per_seed_results").mkdir(parents=True, exist_ok=True)
    (WP3_1_ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)
    (WP3_1_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    (WP3_1_ROOT / "reports").mkdir(parents=True, exist_ok=True)

    existing_status: dict[str, dict[str, Any]] = {}
    if QUEUE_PATH.is_file():
        prev = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
        for job in prev.get("jobs", []):
            existing_status[job["experiment_id"]] = job

    jobs: list[dict[str, Any]] = []
    for cell in WP3_1_CELLS:
        for seed in SECONDARY_SEEDS:
            exp_id = f"wp3_1_{cell['cell_id']}_s{seed}"
            out_dir = WP3_1_ROOT / "per_seed_results" / cell["cell_id"] / f"seed_{seed}"
            ckpt_dest = out_dir / "checkpoints" / "best_model.pt"
            log_dest = WP3_1_ROOT / "logs" / f"{exp_id}.log"

            cmd = [
                sys.executable,
                "scripts/train_tokenizer.py",
                "--dataset-config",
                "configs/phase-2/dataset/shd_raw.yaml",
                "--tokenizer-config",
                cell["config_path"],
                "--model-config",
                "configs/phase-1/spiking_ssm/spiking_ssm.yaml",
                "--benchmark-config",
                "configs/phase-2/benchmark_protocol.yaml",
                "--seed",
                str(seed),
                *cell["extra_args"],
                "--run-benchmark",
                "--output-dir",
                str(out_dir).replace("\\", "/"),
            ]

            prev_job = existing_status.get(exp_id, {})
            metrics = _extract_run_metrics(out_dir, expected_seed=seed)
            status = "COMPLETED" if metrics["valid"] else prev_job.get("status", "PENDING")

            jobs.append(
                {
                    "experiment_id": exp_id,
                    "cell_id": cell["cell_id"],
                    "variant_group": cell["variant_group"],
                    "encoder": cell["encoder"],
                    "k_value": cell["k_value"],
                    "seed": seed,
                    "config_file": cell["config_path"],
                    "training_entry_point": "scripts/train_tokenizer.py",
                    "dataset": "shd",
                    "split": "7340_train / 816_val (seed=42) / 2264_test (speaker_held_out)",
                    "output_dir": str(out_dir).replace("\\", "/"),
                    "checkpoint_destination": str(ckpt_dest).replace("\\", "/"),
                    "log_destination": str(log_dest).replace("\\", "/"),
                    "command": cmd,
                    "status": status,
                    "started_at_utc": prev_job.get("started_at_utc"),
                    "finished_at_utc": prev_job.get("finished_at_utc"),
                    "runtime_sec": prev_job.get("runtime_sec"),
                    "error": None if status == "COMPLETED" else prev_job.get("error"),
                }
            )

    queue = {
        "work_package": "WP3.1",
        "description": "Phase 2 Secondary Seeds (7 cells x 2 secondary seeds [43, 44] = 14 runs)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "total_jobs": len(jobs),
        "jobs": jobs,
    }
    QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue


def execute_queue() -> dict[str, Any]:
    """Phase C: Sequentially execute pending/failed jobs in execution_queue_wp3_1.json."""
    queue = build_execution_queue()
    for job in queue["jobs"]:
        out_dir = Path(job["output_dir"])
        seed = int(job["seed"])
        if _extract_run_metrics(out_dir, expected_seed=seed)["valid"]:
            job["status"] = "COMPLETED"
            print(f"[SKIP] {job['experiment_id']} already validated COMPLETED", flush=True)
            continue

        log_path = Path(job["log_destination"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        job["status"] = "RUNNING"
        job["started_at_utc"] = datetime.now(timezone.utc).isoformat()
        job["error"] = None
        QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")

        print(f"[RUN]  {job['experiment_id']} -> {out_dir}", flush=True)
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(
                job["command"],
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        elapsed = time.perf_counter() - t0
        job["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        job["runtime_sec"] = round(elapsed, 2)

        validation = _extract_run_metrics(out_dir, expected_seed=seed)
        if proc.returncode == 0 and validation["valid"]:
            job["status"] = "COMPLETED"
            print(
                f"[DONE] {job['experiment_id']} ({elapsed:.1f}s) | "
                f"val={validation['best_val_accuracy']:.4f} | test={validation['test_accuracy']:.4f}",
                flush=True,
            )
        else:
            job["status"] = "FAILED"
            job["error"] = f"rc={proc.returncode}; errors={validation['errors']}"
            QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")
            raise RuntimeError(f"Job {job['experiment_id']} failed: {job['error']}")

        QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue


def aggregate_three_seeds() -> dict[str, Any]:
    """Phases D, E, F: Validate all 21 runs (7 cells x 3 seeds) and generate 3-seed comparison + manifest."""
    audit = run_baseline_audit()
    queue = build_execution_queue()

    rows_agg: list[dict[str, Any]] = []
    cells_summary: list[dict[str, Any]] = []
    all_valid = True

    for cell in WP3_1_CELLS:
        per_seed: dict[int, dict[str, Any]] = {}
        per_seed[42] = _extract_run_metrics(Path(cell["seed42_dir"]), expected_seed=42)
        for s in SECONDARY_SEEDS:
            out_dir = WP3_1_ROOT / "per_seed_results" / cell["cell_id"] / f"seed_{s}"
            per_seed[s] = _extract_run_metrics(out_dir, expected_seed=s)

        valid_seeds = [s for s in ALL_SEEDS if per_seed[s]["valid"]]
        if len(valid_seeds) != 3:
            all_valid = False

        test_accs = [per_seed[s]["test_accuracy"] for s in valid_seeds]
        val_accs = [per_seed[s]["best_val_accuracy"] for s in valid_seeds]
        f1s = [per_seed[s]["test_f1_macro"] for s in valid_seeds]
        tokens = [per_seed[s]["mean_tokens"] for s in valid_seeds]
        energies = [per_seed[s]["est_energy_uj"] for s in valid_seeds]
        bb_probes = [per_seed[s]["bb_probe_test_acc"] for s in valid_seeds]
        tok_probes = [per_seed[s]["tok_probe_test_acc"] for s in valid_seeds]
        fishers = [per_seed[s]["bb_fisher_ratio"] for s in valid_seeds]

        def _mean(xs: list[float]) -> float | None:
            return statistics.mean(xs) if xs else None

        def _std(xs: list[float]) -> float | None:
            # Sample standard deviation (ddof=1), matching pandas / scripts/compare_tokenizers.py
            return statistics.stdev(xs) if len(xs) >= 2 else None

        row = {
            "cell_id": cell["cell_id"],
            "variant_group": cell["variant_group"],
            "encoder": cell["encoder"],
            "k_value": cell["k_value"],
            "valid_n": len(valid_seeds),
            "seed_42_test_acc": per_seed[42].get("test_accuracy") if per_seed[42]["valid"] else None,
            "seed_43_test_acc": per_seed[43].get("test_accuracy") if per_seed[43]["valid"] else None,
            "seed_44_test_acc": per_seed[44].get("test_accuracy") if per_seed[44]["valid"] else None,
            "test_acc_mean": _mean(test_accs),
            "test_acc_std_sample": _std(test_accs),
            "seed_42_val_acc": per_seed[42].get("best_val_accuracy") if per_seed[42]["valid"] else None,
            "seed_43_val_acc": per_seed[43].get("best_val_accuracy") if per_seed[43]["valid"] else None,
            "seed_44_val_acc": per_seed[44].get("best_val_accuracy") if per_seed[44]["valid"] else None,
            "val_acc_mean": _mean(val_accs),
            "val_acc_std_sample": _std(val_accs),
            "test_f1_macro_mean": _mean(f1s),
            "mean_tokens_mean": _mean(tokens),
            "mean_tokens_std_sample": _std(tokens),
            "est_energy_uj_mean": _mean(energies),
            "est_energy_uj_std_sample": _std(energies),
            "bb_probe_test_acc_mean": _mean(bb_probes),
            "tok_probe_test_acc_mean": _mean(tok_probes),
            "bb_fisher_ratio_mean": _mean(fishers),
        }
        rows_agg.append(row)
        cells_summary.append(
            {
                **row,
                "per_seed": {str(s): per_seed[s] for s in ALL_SEEDS},
            }
        )

    df_agg = pd.DataFrame(rows_agg)
    df_agg.to_csv(AGG_CSV_PATH, index=False)

    summary_payload = {
        "work_package": "WP3.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "std_convention": "sample_std_ddof_1 (matches pandas .std() in scripts/compare_tokenizers.py)",
        "all_cells_three_seeds_valid": all_valid,
        "cells": cells_summary,
    }
    THREE_SEED_JSON_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    shd_manifest_p = Path("data/manifests/shd_raw_manifest.json")
    manifest = {
        "work_package": "WP3.1",
        "description": "Phase 2 Secondary Seeds (7 cells x 2 secondary seeds = 14 new runs, 3-seed aggregation)",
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
            "split": "7340_train / 816_val (stratified seed=42) / 2264_test (speaker_held_out)",
            "manifest_path": str(shd_manifest_p).replace("\\", "/"),
            "manifest_sha256": _sha256_file(shd_manifest_p),
        },
        "aggregation_method": "mean and sample standard deviation (ddof=1) across seeds [42, 43, 44]",
        "known_limitations": [
            "Three seeds (n=3) quantify inter-seed variance but do not establish formal hypothesis-test significance.",
            "ALIF and BRF secondary seeds ran with torch.use_deterministic_algorithms(..., warn_only=True) on RTX 3050 Ti CUDA.",
            "Graded ALIF secondary seeds cover the primary 8-bit configuration (shd_graded_ssm.yaml); the separate 16-bit override remains single-seed (seed=42).",
        ],
        "artifacts": {
            "baseline_audit": str(BASELINE_AUDIT_PATH).replace("\\", "/"),
            "execution_queue": str(QUEUE_PATH).replace("\\", "/"),
            "aggregated_comparison_csv": str(AGG_CSV_PATH).replace("\\", "/"),
            "three_seed_summary_json": str(THREE_SEED_JSON_PATH).replace("\\", "/"),
            "completion_report": str(REPORT_PATH).replace("\\", "/"),
        },
        "queue_summary": {
            "total_jobs": queue["total_jobs"],
            "completed_jobs": sum(1 for j in queue["jobs"] if j["status"] == "COMPLETED"),
        },
        "all_seven_seed42_valid": audit["all_seven_seed42_valid"],
        "all_cells_three_seeds_valid": all_valid,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="WP3.1 Phase 2 Secondary Seeds orchestrator.")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--prepare-queue", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    if args.audit_only:
        audit = run_baseline_audit()
        print(f"Baseline audit written to {BASELINE_AUDIT_PATH} (all_valid={audit['all_seven_seed42_valid']})")
        return 0
    if args.prepare_queue:
        run_baseline_audit()
        q = build_execution_queue()
        print(f"Execution queue written to {QUEUE_PATH} (total_jobs={q['total_jobs']})")
        return 0
    if args.execute:
        run_baseline_audit()
        execute_queue()
        aggregate_three_seeds()
        return 0
    if args.aggregate:
        res = aggregate_three_seeds()
        print(f"Aggregated 3-seed summary written to {AGG_CSV_PATH} (all_valid={res['all_cells_three_seeds_valid']})")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
