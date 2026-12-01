"""Run the full standardized benchmark suite (including NeuroBench) on a checkpoint."""

from __future__ import annotations

import argparse
import json

import torch

from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.utils.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Phase 1 benchmark suite.")
    parser.add_argument("--config", required=True, help="Path to resolved experiment YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint .pt path.")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu.")
    parser.add_argument("--out", default=None, help="Output benchmark JSON path.")
    parser.add_argument("--mlflow", action="store_true", help="Log benchmark results to MLflow.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dm = build_datamodule(cfg)
    input_dim = int(dm.metadata.input_shape[-1])
    model = build_model(cfg, input_dim=input_dim, num_classes=dm.metadata.num_classes)

    dev = (
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    report = evaluate_full_benchmark(
        model=model,
        datamodule=dm,
        cfg=cfg,
        device=dev,
        checkpoint_path=args.checkpoint,
        resolved_config_path=args.config,
        output_json_path=args.out,
        enable_mlflow=args.mlflow,
    )
    print(json.dumps(
        {
            "dataset": report["dataset"],
            "model": report["model_architecture"],
            "accuracy": report["task_performance"]["accuracy"],
            "f1_macro": report["task_performance"]["f1_macro"],
            "single_latency_ms": report["latency_and_throughput"]["single_sample"]["model_inference"]["mean_ms"],
            "batched_samples_per_sec": report["latency_and_throughput"]["batched"]["samples_per_sec"],
            "spike_sparsity": report["spike_statistics"].get("spike_sparsity"),
            "effective_ac_ops": report["synaptic_operations"].get("effective_ac_ops_per_sample"),
            "dense_mac_ops": report["synaptic_operations"].get("dense_mac_ops_per_sample"),
            "estimated_energy_uj": report["energy_estimated"]["estimated_total_energy_uj"],
            "neurobench_compatible": report["neurobench"]["neurobench_compatible"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
