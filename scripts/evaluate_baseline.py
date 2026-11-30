"""Evaluate a trained Phase 1 checkpoint on validation/test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.training.trainer import evaluate_split
from neuromorphic_learning.utils.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a saved baseline checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt or last_model.pt.")
    parser.add_argument("--config", required=True, help="Path to config.resolved.yaml.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dm = build_datamodule(cfg)
    input_dim = int(dm.metadata.input_shape[-1])
    model = build_model(cfg, input_dim=input_dim, num_classes=dm.metadata.num_classes)

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
    ckpt = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)

    loader = dm.test_dataloader() if args.split == "test" else dm.val_dataloader()
    metrics = evaluate_split(model, loader, nn.CrossEntropyLoss(), dev, dm.metadata.num_classes)
    print(json.dumps(metrics, indent=2))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
