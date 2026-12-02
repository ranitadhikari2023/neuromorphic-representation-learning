"""Train a Phase 2 event tokenizer coupled to the fixed SpikingSSMBaseline backbone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import SpikingSSMBaseline
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier
from neuromorphic_learning.tokenization.registry import build_tokenizer
from neuromorphic_learning.training.trainer import train_baseline_experiment
from neuromorphic_learning.utils.config import deep_merge, load_config


def build_tokenized_model_from_cfg(
    cfg: dict[str, Any],
    num_channels: int,
    num_classes: int,
) -> TokenizedSequenceClassifier:
    """Construct ``TokenizedSequenceClassifier`` from resolved Phase 2 config."""
    tokenizer = build_tokenizer(cfg, num_channels=num_channels)
    backbone = build_model(cfg, input_dim=tokenizer.token_dim, num_classes=num_classes)
    if not isinstance(backbone, SpikingSSMBaseline):
        raise TypeError(
            f"Phase 2 primary protocol requires SpikingSSMBaseline downstream, got {type(backbone).__name__}"
        )
    tok_cfg = cfg.get("tokenizer", {})
    return TokenizedSequenceClassifier(
        tokenizer=tokenizer,
        backbone=backbone,
        adapter_mode=str(tok_cfg.get("adapter_mode", "linear")),
        max_tokens=tok_cfg.get("max_tokens"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Phase 2 event tokenizer + fixed SpikingSSM.")
    parser.add_argument(
        "--dataset-config",
        default="configs/phase-2/dataset/shd_raw.yaml",
        help="Dataset YAML config path.",
    )
    parser.add_argument("--tokenizer-config", required=True, help="Tokenizer or experiment YAML config path.")
    parser.add_argument(
        "--model-config",
        default="configs/phase-1/spiking_ssm/spiking_ssm.yaml",
        help="Downstream backbone YAML config path.",
    )
    parser.add_argument(
        "--benchmark-config",
        default="configs/phase-2/benchmark_protocol.yaml",
        help="Phase 2 benchmark protocol YAML config path.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Run a single seed override.")
    parser.add_argument("--multi-seed", action="store_true", help="Run all seeds in protocol config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--device", default=None, help="Device override (auto, cuda, cpu).")
    parser.add_argument("--target-tokens", type=float, default=None, help="Override target token budget.")
    parser.add_argument("--threshold", type=float, default=None, help="Override tokenizer threshold.")
    parser.add_argument("--lambda-tok", type=float, default=None, help="Override token budget loss weight.")
    parser.add_argument("--adapter-mode", default=None, help="Override adapter_mode (linear or identity).")
    parser.add_argument("--payload-bits", type=int, default=None, help="Override graded payload bits (8 or 16).")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional train subset.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional val subset.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional test subset.")
    parser.add_argument("--run-benchmark", action="store_true", help="Run full benchmark after training.")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    parser.add_argument("--output-dir", default=None, help="Optional explicit output directory.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume.")
    args = parser.parse_args()

    base_ds = load_config(args.dataset_config)
    base_model = load_config(args.model_config)
    base_tok = load_config(args.tokenizer_config)
    base_bench = load_config(args.benchmark_config) if Path(args.benchmark_config).exists() else {}
    merged = deep_merge(deep_merge(deep_merge(base_ds, base_model), base_tok), base_bench)

    # Ensure training overrides from tokenizer config take precedence over protocol template defaults
    if "training" in base_tok:
        merged["training"] = deep_merge(merged.get("training", {}), base_tok["training"])

    if args.epochs is not None:
        merged.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        merged.setdefault("dataset", {})["batch_size"] = args.batch_size
    if args.device is not None:
        merged.setdefault("training", {})["device"] = args.device
    if args.target_tokens is not None:
        merged.setdefault("tokenizer", {})["target_tokens"] = args.target_tokens
    if args.threshold is not None:
        merged.setdefault("tokenizer", {})["threshold"] = args.threshold
    if args.lambda_tok is not None:
        merged.setdefault("tokenizer", {})["lambda_tok"] = args.lambda_tok
    if args.adapter_mode is not None:
        merged.setdefault("tokenizer", {})["adapter_mode"] = args.adapter_mode
    if args.payload_bits is not None:
        merged.setdefault("tokenizer", {})["payload_bits"] = args.payload_bits
    if args.max_train_samples is not None:
        merged.setdefault("dataset", {})["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        merged.setdefault("dataset", {})["max_val_samples"] = args.max_val_samples
    if args.max_test_samples is not None:
        merged.setdefault("dataset", {})["max_test_samples"] = args.max_test_samples

    if args.seed is not None:
        seeds = [args.seed]
    elif args.multi_seed:
        seeds = [int(s) for s in merged.get("seeds", [42, 43, 44])]
    else:
        seeds = [int(merged.get("reproducibility", {}).get("seed", 42))]

    for s in seeds:
        run_cfg = deep_merge(merged, {"reproducibility": {"seed": s}})
        dm = build_datamodule(run_cfg)
        num_channels = int(dm.metadata.input_shape[-1])
        model = build_tokenized_model_from_cfg(run_cfg, num_channels=num_channels, num_classes=dm.metadata.num_classes)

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
            f"[seed={s}] {summary['dataset']} | {summary.get('tokenizer')}-{summary['model_architecture']} | "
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
            tok_stats = bench_report.get("token_statistics", {})
            print(
                json.dumps(
                    {
                        "accuracy": bench_report["task_performance"]["accuracy"],
                        "mean_tokens_per_sample": tok_stats.get("mean_tokens_per_sample"),
                        "frontend_ac_ops": bench_report["synaptic_operations"]["cost_breakdown"]["frontend"]["ac_ops_per_sample"],
                        "frontend_mac_ops": bench_report["synaptic_operations"]["cost_breakdown"]["frontend"]["mac_ops_per_sample"],
                        "estimated_energy_uj": bench_report["energy_estimated"]["estimated_total_energy_uj"],
                    },
                    indent=2,
                )
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
