"""Sequential, resumable GPU sweep runner for Phase 2 experiments (WP3-WP6)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def _is_completed(run_dir: Path) -> bool:
    status_p = run_dir / "run_status.json"
    bench_p = run_dir / "benchmark_report.json"
    summary_p = run_dir / "training_summary.json"
    if not (status_p.is_file() and bench_p.is_file() and summary_p.is_file()):
        return False
    status = json.loads(status_p.read_text(encoding="utf-8"))
    return status.get("state") == "COMPLETED"


def _run_one(cmd: list[str], run_dir: Path) -> None:
    if _is_completed(run_dir):
        print(f"[SKIP] Already completed: {run_dir}", flush=True)
        return
    print(f"[RUN]  {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 tokenizer sweeps sequentially.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "wp3_core",
            "wp3_rest",
            "wp3_16_32_100_seeds",
            "wp4_part1",
            "wp4_part2",
            "wp4_core",
            "wp5_core",
            "wp6_core",
        ],
        help="Which sweep stage to execute.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    py = sys.executable
    cal_path = Path("configs/phase-2/tokenizer/sigma_delta_calibrated.json")
    cal_data: dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8"))["budgets"]

    if args.stage == "wp3_core":
        # Complete 3-seed at budget 64 + full 5-budget curve at seed 42
        jobs = [
            (64, 42),
            (64, 43),
            (64, 44),
            (16, 42),
            (32, 42),
            (100, 42),
            (128, 42),
        ]
        for budget, seed in jobs:
            theta = float(cal_data[str(budget)]["calibrated_threshold"])
            out_dir = Path(f"experiments/phase-2/sigma_delta_ssm/budget_{budget}/seed_{seed}")
            cmd = [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                "configs/phase-2/experiments/shd_sigma_delta_ssm.yaml",
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                str(budget),
                "--threshold",
                f"{theta:.4f}",
                "--run-benchmark",
                "--output-dir",
                str(out_dir),
            ]
            _run_one(cmd, out_dir)

    elif args.stage == "wp3_16_32_100_seeds":
        jobs = [(b, s) for b in (16, 32, 100) for s in (43, 44)]
        for budget, seed in jobs:
            theta = float(cal_data[str(budget)]["calibrated_threshold"])
            out_dir = Path(f"experiments/phase-2/sigma_delta_ssm/budget_{budget}/seed_{seed}")
            cmd = [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                "configs/phase-2/experiments/shd_sigma_delta_ssm.yaml",
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                str(budget),
                "--threshold",
                f"{theta:.4f}",
                "--run-benchmark",
                "--output-dir",
                str(out_dir),
            ]
            _run_one(cmd, out_dir)

    elif args.stage == "wp3_rest":
        jobs = [
            (b, s)
            for b in (16, 32, 100, 128)
            for s in (43, 44)
        ]
        for budget, seed in jobs:
            theta = float(cal_data[str(budget)]["calibrated_threshold"])
            out_dir = Path(f"experiments/phase-2/sigma_delta_ssm/budget_{budget}/seed_{seed}")
            cmd = [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                "configs/phase-2/experiments/shd_sigma_delta_ssm.yaml",
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                str(budget),
                "--threshold",
                f"{theta:.4f}",
                "--run-benchmark",
                "--output-dir",
                str(out_dir),
            ]
            _run_one(cmd, out_dir)

    elif args.stage == "wp4_part1":
        # 3 seeds at budget 64 + LIF ablation (beta_a=0) + identity adapter ablation at budget 64
        for seed in (42, 43, 44):
            out_dir = Path(f"experiments/phase-2/alif_ssm/budget_64/seed_{seed}")
            _run_one(
                [
                    py,
                    "scripts/train_tokenizer.py",
                    "--tokenizer-config",
                    "configs/phase-2/experiments/shd_alif_ssm.yaml",
                    "--seed",
                    str(seed),
                    "--epochs",
                    str(args.epochs),
                    "--target-tokens",
                    "64",
                    "--lambda-tok",
                    "0.4",
                    "--run-benchmark",
                    "--output-dir",
                    str(out_dir),
                ],
                out_dir,
            )

        # LIF ablation (beta_a = 0, fixed threshold) at budget 64 (seed 42)
        bench_proto_abs = str(Path("configs/phase-2/benchmark_protocol.yaml").resolve()).replace("\\", "/")
        lif_dir = Path("experiments/phase-2/lif_ablation_ssm/budget_64/seed_42")
        lif_cfg_path = lif_dir.parent / "lif_override.yaml"
        lif_cfg_path.parent.mkdir(parents=True, exist_ok=True)
        lif_cfg_path.write_text(
            Path("configs/phase-2/experiments/shd_alif_ssm.yaml")
            .read_text(encoding="utf-8")
            .replace("base_config: ../benchmark_protocol.yaml", f"base_config: {bench_proto_abs}")
            .replace("name: alif", "name: lif")
            .replace("beta_a: 1.8", "beta_a: 0.0")
            .replace("learnable_beta: true", "learnable_beta: false"),
            encoding="utf-8",
        )
        _run_one(
            [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                str(lif_cfg_path),
                "--seed",
                "42",
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                "64",
                "--lambda-tok",
                "0.4",
                "--run-benchmark",
                "--output-dir",
                str(lif_dir),
            ],
            lif_dir,
        )

    elif args.stage == "wp4_part2":
        for budget in (16, 32, 100, 128):
            out_dir = Path(f"experiments/phase-2/alif_ssm/budget_{budget}/seed_42")
            _run_one(
                [
                    py,
                    "scripts/train_tokenizer.py",
                    "--tokenizer-config",
                    "configs/phase-2/experiments/shd_alif_ssm.yaml",
                    "--seed",
                    "42",
                    "--epochs",
                    str(args.epochs),
                    "--target-tokens",
                    str(budget),
                    "--lambda-tok",
                    "0.5",
                    "--run-benchmark",
                    "--output-dir",
                    str(out_dir),
                ],
                out_dir,
            )

        # Adapter ablation: identity vs linear at budget 64 (seed 42)
        id_dir = Path("experiments/phase-2/alif_identity_adapter_ssm/budget_64/seed_42")
        _run_one(
            [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                "configs/phase-2/experiments/shd_alif_ssm.yaml",
                "--seed",
                "42",
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                "64",
                "--lambda-tok",
                "0.4",
                "--adapter-mode",
                "identity",
                "--run-benchmark",
                "--output-dir",
                str(id_dir),
            ],
            id_dir,
        )

    elif args.stage == "wp4_core":
        # 3 seeds at budget 64 + budgets 16, 32, 100, 128 at seed 42 + LIF ablation at budget 64
        for budget, seed in [(64, 42), (64, 43), (64, 44), (16, 42), (32, 42), (100, 42), (128, 42)]:
            out_dir = Path(f"experiments/phase-2/alif_ssm/budget_{budget}/seed_{seed}")
            cmd = [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                "configs/phase-2/experiments/shd_alif_ssm.yaml",
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                str(budget),
                "--run-benchmark",
                "--output-dir",
                str(out_dir),
            ]
            _run_one(cmd, out_dir)

        # LIF ablation (beta_a = 0) across 3 seeds at budget 64
        for seed in (42, 43, 44):
            out_dir = Path(f"experiments/phase-2/lif_ablation_ssm/budget_64/seed_{seed}")
            cmd = [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                "configs/phase-2/experiments/shd_alif_ssm.yaml",
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                "64",
                "--run-benchmark",
                "--output-dir",
                str(out_dir),
            ]
            # Use inline LIF override config if needed via temporary file
            lif_cfg_path = out_dir.parent / "lif_override.yaml"
            lif_cfg_path.parent.mkdir(parents=True, exist_ok=True)
            lif_cfg_path.write_text(
                Path("configs/phase-2/experiments/shd_alif_ssm.yaml")
                .read_text(encoding="utf-8")
                .replace("name: alif", "name: lif")
                .replace("beta_a: 1.8", "beta_a: 0.0")
                .replace("learnable_beta: true", "learnable_beta: false"),
                encoding="utf-8",
            )
            cmd[cmd.index("configs/phase-2/experiments/shd_alif_ssm.yaml")] = str(lif_cfg_path)
            _run_one(cmd, out_dir)

    elif args.stage == "wp5_core":
        # BRF 3 seeds at budget 64 + budgets 16, 32, 100, 128 at seed 42 + RF hard-reset & frozen-omega ablations
        for budget, seed in [(64, 42), (64, 43), (64, 44), (32, 42), (100, 42)]:
            out_dir = Path(f"experiments/phase-2/brf_ssm/budget_{budget}/seed_{seed}")
            cmd = [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                "configs/phase-2/experiments/shd_brf_ssm.yaml",
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                str(budget),
                "--lambda-tok",
                "0.4",
                "--run-benchmark",
                "--output-dir",
                str(out_dir),
            ]
            _run_one(cmd, out_dir)

        # Ablation 1: vanilla hard-reset RF (seed 42)
        bench_proto_abs = str(Path("configs/phase-2/benchmark_protocol.yaml").resolve()).replace("\\", "/")
        rf_dir = Path("experiments/phase-2/rf_hard_reset_ablation_ssm/budget_64/seed_42")
        rf_cfg = rf_dir.parent / "rf_override.yaml"
        rf_cfg.parent.mkdir(parents=True, exist_ok=True)
        rf_cfg.write_text(
            Path("configs/phase-2/experiments/shd_brf_ssm.yaml")
            .read_text(encoding="utf-8")
            .replace("base_config: ../benchmark_protocol.yaml", f"base_config: {bench_proto_abs}")
            .replace("name: brf", "name: rf")
            .replace("refractory_mode: balanced", "refractory_mode: hard_reset"),
            encoding="utf-8",
        )
        _run_one(
            [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                str(rf_cfg),
                "--seed",
                "42",
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                "64",
                "--lambda-tok",
                "0.4",
                "--run-benchmark",
                "--output-dir",
                str(rf_dir),
            ],
            rf_dir,
        )

        # Ablation 2: frozen-omega BRF (seed 42)
        f_dir = Path("experiments/phase-2/brf_frozen_omega_ablation_ssm/budget_64/seed_42")
        f_cfg = f_dir.parent / "frozen_omega_override.yaml"
        f_cfg.parent.mkdir(parents=True, exist_ok=True)
        f_cfg.write_text(
            Path("configs/phase-2/experiments/shd_brf_ssm.yaml")
            .read_text(encoding="utf-8")
            .replace("base_config: ../benchmark_protocol.yaml", f"base_config: {bench_proto_abs}")
            .replace("learnable_omega: true", "learnable_omega: false"),
            encoding="utf-8",
        )
        _run_one(
            [
                py,
                "scripts/train_tokenizer.py",
                "--tokenizer-config",
                str(f_cfg),
                "--seed",
                "42",
                "--epochs",
                str(args.epochs),
                "--target-tokens",
                "64",
                "--lambda-tok",
                "0.4",
                "--run-benchmark",
                "--output-dir",
                str(f_dir),
            ],
            f_dir,
        )

    elif args.stage == "wp6_core":
        # Graded Sigma-Delta (8-bit and 16-bit, 3 seeds at budget 64) + Graded ALIF (8-bit and 16-bit, seed 42)
        bench_proto_abs = str(Path("configs/phase-2/benchmark_protocol.yaml").resolve()).replace("\\", "/")
        theta_64 = float(cal_data["64"]["calibrated_threshold"])
        for bits in (8, 16):
            for seed in (42, 43, 44):
                out_dir = Path(f"experiments/phase-2/graded_sigma_delta_{bits}bit_ssm/budget_64/seed_{seed}")
                g_cfg = out_dir.parent / f"graded_sd_{bits}bit.yaml"
                g_cfg.parent.mkdir(parents=True, exist_ok=True)
                g_cfg.write_text(
                    "\n".join(
                        [
                            f"base_config: {bench_proto_abs}",
                            "project:",
                            "  phase: phase-2",
                            "  stream: stream-1-tokenization",
                            "dataset:",
                            "  name: shd",
                            "  representation_mode: raw_events",
                            "  batch_size: 32",
                            "  eval_batch_size: 64",
                            "  val_fraction: 0.1",
                            "  use_disk_cache: true",
                            "  num_workers: 0",
                            "tokenizer:",
                            "  name: graded_spike",
                            f"  payload_bits: {bits}",
                            "  symmetric: true",
                            "  qat_enabled: true",
                            "  adapter_mode: linear",
                            "  base_tokenizer:",
                            "    name: sigma_delta",
                            "    token_dim: 700",
                            f"    threshold: {theta_64:.4f}",
                            "    norm_type: l1",
                            "    step_us: 500.0",
                            "    reset_mode: soft_reset",
                            "    binary_output: false",
                            "    max_tokens: 256",
                            "    target_tokens: 64",
                            "model:",
                            "  architecture: spiking_ssm",
                            "  d_model: 128",
                            "  d_state: 64",
                            "  num_layers: 2",
                            "  neuron_type: sdn",
                            "  dropout: 0.1",
                            "  bidirectional: false",
                            "  pooling: mean",
                            "training:",
                            "  optimizer: adamw",
                            "  learning_rate: 0.001",
                            "  weight_decay: 0.0001",
                            f"  epochs: {args.epochs}",
                            "  grad_clip_norm: 1.0",
                            "  device: auto",
                            "",
                        ]
                    ),
                    encoding="utf-8",
                )
                _run_one(
                    [
                        py,
                        "scripts/train_tokenizer.py",
                        "--tokenizer-config",
                        str(g_cfg),
                        "--seed",
                        str(seed),
                        "--run-benchmark",
                        "--output-dir",
                        str(out_dir),
                    ],
                    out_dir,
                )

        # Graded ALIF 8-bit and 16-bit at budget 64 (seed 42)
        for bits in (8, 16):
            out_dir = Path(f"experiments/phase-2/graded_alif_{bits}bit_ssm/budget_64/seed_42")
            _run_one(
                [
                    py,
                    "scripts/train_tokenizer.py",
                    "--tokenizer-config",
                    "configs/phase-2/experiments/shd_graded_ssm.yaml",
                    "--seed",
                    "42",
                    "--epochs",
                    str(args.epochs),
                    "--payload-bits",
                    str(bits),
                    "--run-benchmark",
                    "--output-dir",
                    str(out_dir),
                ],
                out_dir,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
