"""Standalone Phase 2 tokenizer evaluation and benchmark script."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.utils.config import load_config
from scripts.train_tokenizer import build_tokenized_model_from_cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Phase 2 tokenized model checkpoint.")
    parser.add_argument("--config", required=True, help="Path to resolved experiment YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint .pt path.")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu.")
    parser.add_argument("--out", default=None, help="Output benchmark JSON path.")
    parser.add_argument("--mlflow", action="store_true", help="Log benchmark results to MLflow.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dm = build_datamodule(cfg)
    num_channels = int(dm.metadata.input_shape[-1])
    model = build_tokenized_model_from_cfg(cfg, num_channels=num_channels, num_classes=dm.metadata.num_classes)

    dev = (
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    out_path = args.out or (
        Path(args.checkpoint).parent.parent / "benchmark_report.json" if args.checkpoint else None
    )
    report = evaluate_full_benchmark(
        model=model,
        datamodule=dm,
        cfg=cfg,
        device=dev,
        checkpoint_path=args.checkpoint,
        resolved_config_path=args.config,
        output_json_path=out_path,
        enable_mlflow=args.mlflow,
    )
    print(
        json.dumps(
            {
                "dataset": report["dataset"],
                "tokenizer": report.get("tokenizer"),
                "accuracy": report["task_performance"]["accuracy"],
                "mean_tokens_per_sample": report["token_statistics"].get("mean_tokens_per_sample"),
                "effective_ac_ops": report["synaptic_operations"].get("effective_ac_ops_per_sample"),
                "dense_mac_ops": report["synaptic_operations"].get("dense_mac_ops_per_sample"),
                "estimated_energy_uj": report["energy_estimated"]["estimated_total_energy_uj"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
