"""Validation-only token-budget calibration for Sigma-Delta tokenizer (WP3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neuromorphic_learning.data.datasets.registry import build_datamodule
from neuromorphic_learning.tokenization.sigma_delta import calibrate_sigma_delta_threshold
from neuromorphic_learning.utils.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate Sigma-Delta thresholds on SHD val split.")
    parser.add_argument(
        "--dataset-config",
        default="configs/phase-2/dataset/shd_raw.yaml",
        help="Raw SHD dataset YAML config.",
    )
    parser.add_argument(
        "--budgets",
        nargs="+",
        type=float,
        default=[16, 32, 64, 100, 128],
        help="Target mean token budgets per sample.",
    )
    parser.add_argument("--norm-type", default="l1")
    parser.add_argument("--reset-mode", default="soft_reset")
    parser.add_argument("--step-us", type=float, default=500.0)
    parser.add_argument("--tau-r-us", type=float, default=None)
    parser.add_argument("--token-dim", type=int, default=700)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--out",
        default="configs/phase-2/tokenizer/sigma_delta_calibrated.json",
        help="Output JSON path for calibrated thresholds.",
    )
    args = parser.parse_args()

    cfg = load_config(args.dataset_config)
    dm = build_datamodule(cfg)
    val_loader = dm.val_dataloader()

    results: dict[str, Any] = {
        "dataset": dm.metadata.name,
        "val_size": dm.metadata.val_size,
        "norm_type": args.norm_type,
        "step_us": args.step_us,
        "tau_r_us": args.tau_r_us,
        "token_dim": args.token_dim,
        "budgets": {},
    }

    for target in args.budgets:
        cal = calibrate_sigma_delta_threshold(
            val_dataloader=val_loader,
            target_tokens=float(target),
            input_channels=int(dm.metadata.input_shape[-1]),
            token_dim=args.token_dim,
            norm_type=args.norm_type,
            tau_r_us=args.tau_r_us,
            step_us=args.step_us,
            reset_mode=args.reset_mode,
            device=args.device,
        )
        key = str(int(target))
        results["budgets"][key] = cal
        print(
            f"[target={key:>3}] theta={cal['calibrated_threshold']:.2f} | "
            f"val_mean={cal['actual_mean_tokens']:.2f} (err={cal['relative_error']*100:.2f}%) | "
            f"median={cal['median_tokens']:.1f}, std={cal['std_tokens']:.2f}, p95={cal['p95_tokens']:.1f}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved calibrated thresholds to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
