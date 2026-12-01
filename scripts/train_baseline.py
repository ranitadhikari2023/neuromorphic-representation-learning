"""Train a Phase 1 baseline model across one or multiple random seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.training.trainer import train_baseline_experiment
from neuromorphic_learning.utils.config import deep_merge, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Phase 1 baseline sequence model.")
    parser.add_argument("--dataset-config", required=True, help="Dataset YAML config path.")
    parser.add_argument("--model-config", required=True, help="Model YAML config path.")
    parser.add_argument(
        "--benchmark-config",
        default="configs/phase-1/benchmark/default.yaml",
        help="Benchmark YAML config path.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Run a single seed override.")
    parser.add_argument("--multi-seed", action="store_true", help="Run all seeds listed in benchmark config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train batch size.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional train subset.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional val subset.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional test subset.")
    parser.add_argument("--device", default=None, help="Device override (auto, cuda, cpu).")
    parser.add_argument("--input-encoding", default=None, help="Override SNN input encoding.")
    parser.add_argument("--num-substeps", type=int, default=None, help="Override SNN substeps.")
    parser.add_argument("--neuron-type", default=None, help="Override SpikingSSM neuron_type.")
    parser.add_argument("--run-benchmark", action="store_true", help="Run full benchmark after training.")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    parser.add_argument("--output-dir", default=None, help="Optional explicit run directory.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume.")
    args = parser.parse_args()

    base_ds = load_config(args.dataset_config)
    base_model = load_config(args.model_config)
    base_bench = load_config(args.benchmark_config) if Path(args.benchmark_config).exists() else {}
    merged = deep_merge(deep_merge(base_ds, base_model), base_bench)

    if args.epochs is not None:
        merged.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        merged.setdefault("dataset", {})["batch_size"] = args.batch_size
    if args.max_train_samples is not None:
        merged.setdefault("dataset", {})["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        merged.setdefault("dataset", {})["max_val_samples"] = args.max_val_samples
    if args.max_test_samples is not None:
        merged.setdefault("dataset", {})["max_test_samples"] = args.max_test_samples
    if args.device is not None:
        merged.setdefault("training", {})["device"] = args.device
    if args.input_encoding is not None:
        merged.setdefault("model", {})["input_encoding"] = args.input_encoding
    if args.num_substeps is not None:
        merged.setdefault("model", {})["num_substeps"] = args.num_substeps
    if args.neuron_type is not None:
        merged.setdefault("model", {})["neuron_type"] = args.neuron_type

    if args.seed is not None:
        seeds = [args.seed]
    elif args.multi_seed:
        seeds = [int(s) for s in merged.get("seeds", [42, 43, 44])]
    else:
        seeds = [int(merged.get("reproducibility", {}).get("seed", 42))]

    all_summaries: list[dict[str, Any]] = []
    for s in seeds:
        run_cfg = deep_merge(merged, {"reproducibility": {"seed": s}})
        dm = build_datamodule(run_cfg)
        input_dim = int(dm.metadata.input_shape[-1])
        model = build_model(run_cfg, input_dim=input_dim, num_classes=dm.metadata.num_classes)

        run_dir = None
        if args.output_dir is not None:
            run_dir = Path(args.output_dir) / f"seed_{s}" if len(seeds) > 1 else Path(args.output_dir)

        summary = train_baseline_experiment(
            cfg=run_cfg,
            datamodule=dm,
            model=model,
            run_dir=run_dir,
            resume_checkpoint=args.resume,
            enable_mlflow=not args.no_mlflow,
        )
        print(
            f"[seed={s}] {summary['dataset']} | {summary['model_architecture']} | "
            f"val_acc={summary['best_val_accuracy']:.4f} | "
            f"test_acc={summary['test_metrics']['accuracy']:.4f} | "
            f"params={summary['parameter_count']} | dur={summary['duration_sec']:.1f}s"
        )

        if args.run_benchmark:
            bench_out = Path(summary["checkpoint_path"]).parent.parent / "benchmark_report.json"
            bench_report = evaluate_full_benchmark(
                model=model,
                datamodule=dm,
                cfg=run_cfg,
                device=summary["device"],
                checkpoint_path=summary["checkpoint_path"],
                resolved_config_path=summary["resolved_config_path"],
                output_json_path=bench_out,
                mlflow_run_id=summary.get("mlflow_run_id"),
                enable_mlflow=not args.no_mlflow,
            )
            summary["benchmark_report_path"] = str(bench_out)
            summary["benchmark_summary"] = {
                "accuracy": bench_report["task_performance"]["accuracy"],
                "single_latency_ms": bench_report["latency_and_throughput"]["single_sample"]["model_inference"]["mean_ms"],
                "effective_ac_ops": bench_report["synaptic_operations"]["effective_ac_ops_per_sample"],
                "dense_mac_ops": bench_report["synaptic_operations"]["dense_mac_ops_per_sample"],
                "estimated_energy_uj": bench_report["energy_estimated"]["estimated_total_energy_uj"],
            }
            print(json.dumps(summary["benchmark_summary"], indent=2))

        all_summaries.append(summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
