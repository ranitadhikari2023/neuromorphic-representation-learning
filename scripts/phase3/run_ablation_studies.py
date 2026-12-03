"""WP3 State Dynamics, Temporal Robustness, Discretization, and QAT Ablation Runner (Phase 3)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from scripts.phase3.run_sequence_benchmarks import run_single_experiment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 WP3 dynamics and quantization ablations.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["wp1_dt0", "discretization", "capacity", "qat", "all"],
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )

    stages = ["wp1_dt0", "discretization", "capacity", "qat"] if args.stage == "all" else [args.stage]

    for st in stages:
        if st == "wp1_dt0":
            # WP1 ablation: initial_dt_mode ("onset" vs "reference") at K=16 and K=64
            for budget in (16, 64):
                for init_mode in ("onset", "reference"):
                    for s in args.seeds:
                        out_dir = Path(f"results/phase-3/raw/wp3_ablations/dt0_ablation/k{budget}_{init_mode}/seed_{s}")
                        run_single_experiment(
                            "sigma_delta",
                            budget,
                            "variable_dt_spiking_ssm",
                            seed=s,
                            epochs=args.epochs,
                            out_dir=out_dir,
                            model_overrides={"initial_dt_mode": init_mode},
                            raw_dm=raw_dm,
                            enable_mlflow=not args.no_mlflow,
                            run_robustness=False,
                        )

        elif st == "discretization":
            # Discretization ablation on SigmaDelta K=64 across all 4 methods
            for method in ("zoh", "dirac", "bilinear", "euler"):
                for s in args.seeds:
                    out_dir = Path(f"results/phase-3/raw/wp3_ablations/discretization/k64_{method}/seed_{s}")
                    run_single_experiment(
                        "sigma_delta",
                        64,
                        "variable_dt_spiking_ssm",
                        seed=s,
                        epochs=args.epochs,
                        out_dir=out_dir,
                        model_overrides={"discretization": method},
                        raw_dm=raw_dm,
                        enable_mlflow=not args.no_mlflow,
                        run_robustness=(method in ("zoh", "dirac")),
                    )

        elif st == "capacity":
            # Single-axis sweeps around locked reference (H=128, P=64, L=2) on SigmaDelta K=64
            axes: list[tuple[str, dict[str, Any]]] = [
                ("P32", {"state_dim": 32}),
                ("P128", {"state_dim": 128}),
                ("H64", {"d_model": 64}),
                ("H256", {"d_model": 256}),
                ("L1", {"num_layers": 1}),
                ("L4", {"num_layers": 4}),
            ]
            for tag, ov in axes:
                for s in args.seeds:
                    out_dir = Path(f"results/phase-3/raw/wp3_ablations/capacity/{tag}/seed_{s}")
                    run_single_experiment(
                        "sigma_delta",
                        64,
                        "variable_dt_spiking_ssm",
                        seed=s,
                        epochs=args.epochs,
                        out_dir=out_dir,
                        model_overrides=ov,
                        raw_dm=raw_dm,
                        enable_mlflow=not args.no_mlflow,
                        run_robustness=False,
                    )

        elif st == "qat":
            # STE QAT (INT8 weights/payloads + INT16 SSM states/decays) on K=64 and K=100
            for budget in (64, 100):
                for s in args.seeds:
                    out_dir = Path(f"results/phase-3/raw/wp3_ablations/qat/k{budget}_int8w_int16s/seed_{s}")
                    run_single_experiment(
                        "sigma_delta",
                        budget,
                        "variable_dt_spiking_ssm",
                        seed=s,
                        epochs=args.epochs,
                        out_dir=out_dir,
                        model_overrides={"qat_enabled": True, "qat_weight_bits": 8, "qat_state_bits": 16},
                        raw_dm=raw_dm,
                        enable_mlflow=not args.no_mlflow,
                        run_robustness=False,
                    )

    print(json.dumps({"completed_stage": args.stage, "duration_sec": time.perf_counter() - t_all}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
