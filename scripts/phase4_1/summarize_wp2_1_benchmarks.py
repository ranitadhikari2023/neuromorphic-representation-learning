"""Summarize WP2.1 baseline vs optimized HV-08 latency benchmarks and build WP2.1 manifest."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=_REPO_ROOT, text=True).strip())
    return {"git_commit": commit, "git_dirty": dirty}


def main() -> int:
    wp_dir = _REPO_ROOT / "results" / "phase-4.1" / "WP2.1"
    base_path = wp_dir / "baseline" / "hv08_latency_report.json"
    opt_path = wp_dir / "hv08" / "hv08_latency_report.json"
    diff_path = wp_dir / "differential_validation_report.json"

    base = json.loads(base_path.read_text(encoding="utf-8"))
    opt = json.loads(opt_path.read_text(encoding="utf-8"))
    diff = json.loads(diff_path.read_text(encoding="utf-8"))

    cpu1t_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []

    for rb, ro in zip(base["results"], opt["results"], strict=True):
        b1_b, b1_o = rb["b1"], ro["b1"]
        t_tok_b = float(b1_b["T_tok"]["median_ms"])
        t_tok_o = float(b1_o["T_tok"]["median_ms"])
        t_mod_b = float(b1_b["T_model"]["median_ms"])
        t_mod_o = float(b1_o["T_model"]["median_ms"])
        t_e2e_b = float(b1_b["T_e2e"]["median_ms"])
        t_e2e_o = float(b1_o["T_e2e"]["median_ms"])

        t_tok_b_mean = float(b1_b["T_tok"]["mean_ms"])
        t_tok_o_mean = float(b1_o["T_tok"]["mean_ms"])
        t_mod_o_mean = float(b1_o["T_model"]["mean_ms"])
        t_e2e_b_mean = float(b1_b["T_e2e"]["mean_ms"])
        t_e2e_o_mean = float(b1_o["T_e2e"]["mean_ms"])

        row = {
            "workload": ro["workload"],
            "budget_k": ro["budget_k"],
            "device": ro["device"],
            "cpu_threads": ro["cpu_threads"],
            "b1": {
                "T_tok_ref_median_ms": t_tok_b,
                "T_tok_opt_median_ms": t_tok_o,
                "T_tok_ref_mean_ms": t_tok_b_mean,
                "T_tok_opt_mean_ms": t_tok_o_mean,
                "T_tok_opt_p95_ms": float(b1_o["T_tok"]["p95_ms"]),
                "T_tok_speedup_median": t_tok_b / max(t_tok_o, 1e-9),
                "T_tok_speedup_mean": t_tok_b_mean / max(t_tok_o_mean, 1e-9),
                "T_tok_reduction_pct_median": 100.0 * (1.0 - t_tok_o / max(t_tok_b, 1e-9)),
                "T_model_ref_median_ms": t_mod_b,
                "T_model_opt_median_ms": t_mod_o,
                "T_model_opt_mean_ms": t_mod_o_mean,
                "T_e2e_ref_median_ms": t_e2e_b,
                "T_e2e_opt_median_ms": t_e2e_o,
                "T_e2e_ref_mean_ms": t_e2e_b_mean,
                "T_e2e_opt_mean_ms": t_e2e_o_mean,
                "T_e2e_speedup_median": t_e2e_b / max(t_e2e_o, 1e-9),
                "tok_share_ref_pct_median": 100.0 * t_tok_b / max(t_e2e_b, 1e-9),
                "tok_share_opt_pct_median": 100.0 * t_tok_o / max(t_e2e_o, 1e-9),
                "t_tok_le_t_model_median": t_tok_o <= t_mod_o,
                "t_tok_le_t_model_mean": t_tok_o_mean <= t_mod_o_mean,
            },
            "b64": {
                "T_tok_ref_median_ms": float(rb["b64"]["T_tok"]["median_ms"]),
                "T_tok_opt_median_ms": float(ro["b64"]["T_tok"]["median_ms"]),
                "T_tok_speedup_median": float(rb["b64"]["T_tok"]["median_ms"])
                / max(float(ro["b64"]["T_tok"]["median_ms"]), 1e-9),
                "T_model_opt_median_ms": float(ro["b64"]["T_model"]["median_ms"]),
                "T_e2e_ref_median_ms": float(rb["b64"]["T_e2e"]["median_ms"]),
                "T_e2e_opt_median_ms": float(ro["b64"]["T_e2e"]["median_ms"]),
            },
        }
        all_rows.append(row)
        if ro["device"] == "cpu" and ro["cpu_threads"] == 1:
            cpu1t_rows.append(row)
            b1 = row["b1"]
            print(
                f"[CPU-1T B=1] {ro['workload']:33s} | "
                f"T_tok: {b1['T_tok_ref_median_ms']:6.3f} -> {b1['T_tok_opt_median_ms']:6.3f} ms "
                f"({b1['T_tok_speedup_median']:5.1f}x, -{b1['T_tok_reduction_pct_median']:4.1f}%) | "
                f"T_model: {b1['T_model_opt_median_ms']:6.3f} ms | "
                f"PASS(T_tok<=T_model): {b1['t_tok_le_t_model_median']} | "
                f"share: {b1['tok_share_ref_pct_median']:4.1f}% -> {b1['tok_share_opt_pct_median']:4.1f}%",
                flush=True,
            )

    all_cpu1t_pass = all(r["b1"]["t_tok_le_t_model_median"] for r in cpu1t_rows)
    summary = {
        "work_package": "WP2.1",
        "stage": "Stage D & E - Benchmark Comparison",
        "acceptance_criterion_A5_all_cpu1t_b1_pass": all_cpu1t_pass,
        "cpu1t_b1_summary": cpu1t_rows,
        "all_configs_summary": all_rows,
    }
    summary_path = wp_dir / "wp2.1_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build WP2.1 reproducibility manifest
    artifacts = {
        "baseline/hv08_latency_report.json": base_path,
        "hv08/hv08_latency_report.json": opt_path,
        "differential_validation_report.json": diff_path,
        "wp2.1_benchmark_summary.json": summary_path,
    }
    manifest = {
        "work_package": "WP2.1",
        "phase": "phase-4.1",
        "wave": "wave-2",
        "title": "Remove the Host Tokenization Bottleneck",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "hardware": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count_logical": platform.os.cpu_count() if hasattr(platform, "os") else None,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "packages": {
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "dataset": {
            "name": "SHD",
            "split": "test",
            "num_test_samples": 2264,
            "representation_mode": "raw_events",
            "manifest_path": "data/manifests/shd_raw_manifest.json",
            "manifest_sha256": _sha256_file(_REPO_ROOT / "data" / "manifests" / "shd_raw_manifest.json"),
        },
        "tokenizer_config": {
            "default_mode": "event_driven",
            "reference_oracle_mode": "reference",
            "step_us": 500.0,
            "max_tokens": 256,
        },
        "benchmark_protocol": {
            "script": "scripts/phase4/run_latency_benchmarks.py",
            "batch_sizes": [1, 64],
            "cpu_threads_tested": [1, 16],
            "warmup_iters_b1": 10,
            "timed_iters_b1": 100,
            "warmup_iters_b64": 5,
            "timed_iters_b64": 20,
            "primary_statistic": "median_ms",
        },
        "acceptance": {
            "differential_all_2264_bit_identical": bool(diff["all_bit_identical"]),
            "cpu1t_b1_t_tok_le_t_model": all_cpu1t_pass,
        },
        "artifacts": {
            rel: {
                "path": str(p.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "sha256": _sha256_file(p),
            }
            for rel, p in artifacts.items()
        },
    }
    manifest_path = wp_dir / "wp2.1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {summary_path} and {manifest_path} (A5 pass={all_cpu1t_pass})", flush=True)
    return 0 if all_cpu1t_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
