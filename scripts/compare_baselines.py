"""Aggregate multi-seed Phase 1 experiment and benchmark JSONs into comparison tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Phase 1 experiment results.")
    parser.add_argument(
        "--experiments-dir",
        default="experiments/phase-1",
        help="Root directory containing run subdirectories.",
    )
    parser.add_argument(
        "--out-dir",
        default="results/phase-1",
        help="Directory to write comparison CSV and Markdown tables.",
    )
    args = parser.parse_args()

    exp_root = Path(args.experiments_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for summary_path in sorted(exp_root.rglob("training_summary.json")):
        run_dir = summary_path.parent
        train_data = json.loads(summary_path.read_text(encoding="utf-8"))
        bench_path = run_dir / "benchmark_report.json"
        bench_data = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else {}

        spike_stats = bench_data.get("spike_statistics", {})
        synops = bench_data.get("synaptic_operations", {})
        latency = bench_data.get("latency_and_throughput", {})
        mem = bench_data.get("memory_footprint", {})
        energy = bench_data.get("energy_estimated", {})

        rows.append(
            {
                "run_id": train_data["run_id"],
                "dataset": train_data["dataset"],
                "model": train_data["model_architecture"],
                "seed": train_data["seed"],
                "params": train_data["parameter_count"],
                "val_acc": train_data["best_val_accuracy"],
                "test_acc": train_data["test_metrics"]["accuracy"],
                "test_f1_macro": train_data["test_metrics"]["f1_macro"],
                "train_dur_s": train_data["duration_sec"],
                "train_gpu_mb": train_data.get("training_peak_gpu_allocated_bytes", 0) / (1024**2),
                "infer_gpu_mb": mem.get("inference_peak_gpu_allocated_bytes", 0) / (1024**2),
                "single_lat_ms": latency.get("single_sample", {}).get("model_inference", {}).get("mean_ms"),
                "batch_sps": latency.get("batched", {}).get("samples_per_sec"),
                "spike_sparsity": spike_stats.get("spike_sparsity") if spike_stats.get("available") else None,
                "effective_ac": synops.get("effective_ac_ops_per_sample"),
                "dense_mac": synops.get("dense_mac_ops_per_sample"),
                "est_energy_uj": energy.get("estimated_total_energy_uj"),
            }
        )

    if not rows:
        print("No training_summary.json files found.")
        return 1

    df = pd.DataFrame(rows)
    per_run_csv = out_root / "per_run_results.csv"
    df.to_csv(per_run_csv, index=False)

    agg = (
        df.groupby(["dataset", "model"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            params=("params", "first"),
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            test_f1_mean=("test_f1_macro", "mean"),
            single_lat_ms_mean=("single_lat_ms", "mean"),
            batch_sps_mean=("batch_sps", "mean"),
            spike_sparsity_mean=("spike_sparsity", "mean"),
            effective_ac_mean=("effective_ac", "mean"),
            dense_mac_mean=("dense_mac", "mean"),
            est_energy_uj_mean=("est_energy_uj", "mean"),
        )
        .fillna(0.0)
    )
    agg_csv = out_root / "aggregated_comparison.csv"
    agg.to_csv(agg_csv, index=False)

    md_path = out_root / "aggregated_comparison.md"
    headers = list(agg.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in agg.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(df)} runs to {per_run_csv} and aggregated summary to {agg_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
