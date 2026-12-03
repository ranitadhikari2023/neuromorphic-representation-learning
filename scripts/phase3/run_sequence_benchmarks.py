"""WP2 Variable-Delta-t Sequence Modelling Benchmark Runner (Phase 3)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import torch

from neuromorphic_learning.data.base import SequenceDataModule
from neuromorphic_learning.data.datasets.phase3.token_cache import (
    FrozenTokenDataset,
    build_frozen_token_datamodule,
    frozen_token_collate,
)
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.evaluation.phase3.quantization_metrics import (
    evaluate_phase3_quantization,
)
from neuromorphic_learning.evaluation.phase3.temporal_metrics import (
    evaluate_variable_dt_temporal_robustness,
)
from neuromorphic_learning.evaluation.phase3.variable_dt_metrics import (
    compare_parallel_vs_sequential_reset,
    estimate_hardware_sram_footprint,
    summarize_delta_t_distribution,
)
from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier
from neuromorphic_learning.tokenization.base import BaseEventTokenizer
from neuromorphic_learning.tokenization.graded import GradedQuantizer, GradedSpikeTokenizer
from neuromorphic_learning.tokenization.registry import build_tokenizer
from neuromorphic_learning.training.trainer import train_baseline_experiment
from neuromorphic_learning.utils.config import deep_merge, load_config

CAL_PATH = Path("configs/phase-2/tokenizer/sigma_delta_calibrated.json")


def _is_completed(run_dir: Path, require_robustness: bool = False) -> bool:
    status_p = run_dir / "run_status.json"
    bench_p = run_dir / "benchmark_report.json"
    summary_p = run_dir / "training_summary.json"
    quant_p = run_dir / "phase3_quantization.json"
    if not (status_p.is_file() and bench_p.is_file() and summary_p.is_file() and quant_p.is_file()):
        return False
    if require_robustness and not (run_dir / "phase3_temporal_robustness.json").is_file():
        return False
    status = json.loads(status_p.read_text(encoding="utf-8"))
    return status.get("state") == "COMPLETED"


def _load_frozen_tokenizer(
    tok_name: str,
    budget: int,
    seed: int,
    graded_bits: int | None = None,
) -> tuple[BaseEventTokenizer, str]:
    cal_budgets = json.loads(CAL_PATH.read_text(encoding="utf-8"))["budgets"]

    if tok_name == "sigma_delta":
        theta = float(cal_budgets[str(budget)]["calibrated_threshold"])
        cfg = {
            "tokenizer": {
                "name": "sigma_delta",
                "token_dim": 700,
                "threshold": theta,
                "norm_type": "l1",
                "step_us": 500.0,
                "reset_mode": "soft_reset",
                "binary_output": graded_bits is None,
                "max_tokens": 256,
                "learnable_proj": False,
            }
        }
        base_tok = build_tokenizer(cfg, num_channels=700)
        if graded_bits is not None:
            tok: BaseEventTokenizer = GradedSpikeTokenizer(
                base_tokenizer=base_tok,
                payload_bits=graded_bits,
                symmetric=True,
                qat_enabled=True,
            )
            return tok, f"sigma_delta_cal_k{budget}_graded{graded_bits}b"
        return base_tok, f"sigma_delta_cal_k{budget}"

    if tok_name == "alif":
        ckpt_path = Path(f"experiments/phase-2/alif_ssm/budget_{budget}/seed_{seed}/checkpoints/best_model.pt")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Phase 2 ALIF checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        tok_cfg = ckpt["config"]
        tok = build_tokenizer(tok_cfg, num_channels=700)
        sd = ckpt["model_state_dict"]
        tok_sd = {k[len("tokenizer."):]: v for k, v in sd.items() if k.startswith("tokenizer.")}
        tok.load_state_dict(tok_sd, strict=True)
        for p in tok.parameters():
            p.requires_grad_(False)
        tok.eval()
        return tok, str(ckpt_path).replace("\\", "/")

    raise ValueError(f"Unsupported tokenizer '{tok_name}'.")


class _GradedFrozenWrapper(torch.utils.data.Dataset[tuple[dict[str, Any], int]]):
    """Apply GradedQuantizer per-sample/on-the-fly over cached continuous residuals."""

    def __init__(self, base_ds: FrozenTokenDataset, bits: int = 8) -> None:
        self.base_ds = base_ds
        self.quant = GradedQuantizer(bits=bits, symmetric=True)
        self.targets = base_ds.targets
        self.token_dim = base_ds.token_dim

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> tuple[dict[str, Any], int]:
        sample, lbl = self.base_ds[idx]
        s_copy = dict(sample)
        s_copy["tokens"] = self.quant(sample["tokens"])
        s_copy["is_graded"] = True
        return s_copy, lbl


def _wrap_graded_dm(dm: SequenceDataModule, bits: int) -> SequenceDataModule:
    return SequenceDataModule(
        train_dataset=_GradedFrozenWrapper(dm.train_dataset, bits=bits),  # type: ignore[arg-type]
        val_dataset=_GradedFrozenWrapper(dm.val_dataset, bits=bits),  # type: ignore[arg-type]
        test_dataset=_GradedFrozenWrapper(dm.test_dataset, bits=bits),  # type: ignore[arg-type]
        metadata=dm.metadata,
        batch_size=dm.batch_size,
        eval_batch_size=dm.eval_batch_size,
        num_workers=0,
        pin_memory=dm.pin_memory,
        seed=dm.seed,
        collate_fn=frozen_token_collate,
    )


def run_single_experiment(
    tok_name: str,
    budget: int,
    arch: str,
    seed: int,
    epochs: int,
    out_dir: Path,
    *,
    model_overrides: dict[str, Any] | None = None,
    graded_bits: int | None = None,
    raw_dm: SequenceDataModule | None = None,
    cached_dm: SequenceDataModule | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    enable_mlflow: bool = True,
    run_robustness: bool = True,
    exploratory: bool = False,
) -> dict[str, Any]:
    if _is_completed(out_dir, require_robustness=run_robustness):
        print(f"[SKIP] Completed: {out_dir}", flush=True)
        return json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))

    proto_cfg = load_config("configs/phase-3/benchmark_protocol.yaml")
    data_cfg = load_config("configs/phase-3/data/shd.yaml")
    tok_yaml = load_config(
        "configs/phase-3/tokenizer/graded_sigma_delta.yaml"
        if graded_bits is not None
        else f"configs/phase-3/tokenizer/{tok_name}.yaml"
    )

    m_cfg: dict[str, Any] = {
        "architecture": arch,
        "d_model": 128,
        "state_dim": 64,
        "d_state": 64,
        "num_layers": 2,
        "dropout": 0.1,
        "pooling": "mean",
        "discretization": "zoh",
        "spiking_mode": "parallel_no_reset",
        "output_mode": "binary",
        "recurrence_mode": "parallel",
        "initial_dt_mode": "onset",
        "delta_t_mode": "true_delta_t",
    }
    if model_overrides:
        m_cfg.update(model_overrides)

    cfg = deep_merge(proto_cfg, deep_merge(data_cfg, tok_yaml))
    cfg["project"] = {
        "name": "neuromorphic-representation-learning",
        "phase": "phase-3",
        "stream": "stream-2-sequence-modelling",
    }
    cfg["reproducibility"]["seed"] = seed
    cfg["model"] = m_cfg
    cfg["learning_rule"] = {"name": "sg_bptt"}
    cfg["quantization"] = {"mode": "qat_int8_int16" if m_cfg.get("qat_enabled") else "fp32"}
    cfg["training"] = {
        "optimizer": "adamw",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip_norm": 1.0,
        "epochs": epochs,
        "device": "auto",
    }
    cfg["benchmark"] = {
        "warmup_iters": 5,
        "timed_iters": 15,
        "quantization_max_batches": 10 if max_test_samples is None else 2,
        "neurobench_max_batches": 5,
        "evaluate_embeddings": False,
    }
    if exploratory:
        cfg["exploratory"] = True

    if raw_dm is None:
        raw_dm = build_shd_datamodule(
            data_root=Path("data"),
            batch_size=32,
            eval_batch_size=64,
            val_fraction=0.1,
            seed=42,
            use_disk_cache=True,
            representation_mode="raw_events",
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples,
            max_test_samples=max_test_samples,
        )

    tokenizer, tok_ckpt_ref = _load_frozen_tokenizer(tok_name, budget, seed, graded_bits=graded_bits)
    cfg["tokenizer"]["checkpoint_path"] = tok_ckpt_ref
    cfg["tokenizer"]["target_tokens"] = budget

    if cached_dm is None:
        cache_tag = f"shd_{tok_name}_k{budget}_s{seed if tok_name == 'alif' else 42}"
        if graded_bits is not None:
            cache_tag += "_cont"
        if max_train_samples is not None:
            cache_tag += f"_sub{max_train_samples}"
        cached_dm = build_frozen_token_datamodule(
            raw_dm=raw_dm,
            tokenizer=tokenizer if graded_bits is None else tokenizer.base_tokenizer,  # type: ignore[attr-defined]
            cache_dir=Path("data/processed/phase3_token_caches"),
            cache_tag=cache_tag,
            device="cuda" if torch.cuda.is_available() else "cpu",
            max_tokens=256,
            seed=42,
        )
        if graded_bits is not None:
            cached_dm = _wrap_graded_dm(cached_dm, bits=graded_bits)

    backbone = build_model(cfg, input_dim=tokenizer.token_dim, num_classes=raw_dm.metadata.num_classes)
    backbone.tokenizer_name = tokenizer.encoder_type  # type: ignore[attr-defined]

    print(
        f"[RUN] tok={tok_name}(K={budget},grd={graded_bits}) arch={arch} seed={seed} "
        f"params={backbone.count_parameters()} out={out_dir}",
        flush=True,
    )
    summary = train_baseline_experiment(
        cfg=cfg,
        datamodule=cached_dm,
        model=backbone,
        run_dir=out_dir,
        enable_mlflow=enable_mlflow,
    )

    # Full end-to-end evaluation on RawEventBatch via TokenizedSequenceClassifier
    pipe = TokenizedSequenceClassifier(tokenizer=tokenizer, backbone=backbone, max_tokens=256)
    bench_report = evaluate_full_benchmark(
        model=pipe,
        datamodule=raw_dm,
        cfg=cfg,
        device=summary["device"],
        checkpoint_path=summary["checkpoint_path"],
        resolved_config_path=summary["resolved_config_path"],
        output_json_path=out_dir / "benchmark_report.json",
        mlflow_run_id=summary.get("mlflow_run_id"),
        enable_mlflow=enable_mlflow,
    )

    # Phase 3 quantization, SRAM, and temporal robustness extensions
    dev = torch.device(summary["device"])
    p3_quant = evaluate_phase3_quantization(
        pipe, raw_dm.test_dataloader(), device=dev, max_batches=10 if max_test_samples is None else 2
    )
    (out_dir / "phase3_quantization.json").write_text(json.dumps(p3_quant, indent=2), encoding="utf-8")

    sram = estimate_hardware_sram_footprint(pipe, weight_bits=8, state_bits=16)
    (out_dir / "phase3_sram.json").write_text(json.dumps(sram, indent=2), encoding="utf-8")

    if run_robustness:
        rob = evaluate_variable_dt_temporal_robustness(
            pipe,
            raw_dm.test_dataloader(),
            device=dev,
            jitter_sigmas_us=(500.0, 2000.0, 10000.0),
            speed_scales=(0.5, 1.0, 2.0),
            seed=seed,
            max_batches=10 if max_test_samples is None else 2,
        )
        (out_dir / "phase3_temporal_robustness.json").write_text(json.dumps(rob, indent=2), encoding="utf-8")

    # Mode C check on one test batch if VariableDtSpikingSSM
    if arch == "variable_dt_spiking_ssm":
        first_raw = next(iter(raw_dm.test_dataloader())).to(dev)
        tok_out = tokenizer(first_raw, max_tokens=256)
        mode_c = compare_parallel_vs_sequential_reset(
            backbone,
            tok_out.tokens,
            tok_out.token_lengths.clamp(min=1),
            tok_out.token_timestamps_us,
        )
        dt_dist = summarize_delta_t_distribution([tok_out])
        (out_dir / "phase3_mode_c_reset.json").write_text(
            json.dumps({"mode_c": mode_c, "delta_t_batch_dist": dt_dist}, indent=2),
            encoding="utf-8",
        )

    print(
        f"[DONE] {out_dir.name} | val_acc={summary['best_val_accuracy']:.4f} "
        f"| test_acc={bench_report['task_performance']['accuracy']:.4f} "
        f"| dur={summary['duration_sec']:.1f}s",
        flush=True,
    )
    return bench_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 WP2 variable-dt sequence benchmarks.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["smoke", "wp2_k16", "wp2_k64", "wp2_k100", "wp2_budgets_32_128", "wp2_alif_k64", "wp2_graded", "wp2_seq_reset"],
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.stage == "smoke":
        raw_dm = build_shd_datamodule(
            data_root=Path("data"),
            batch_size=32,
            eval_batch_size=32,
            val_fraction=0.1,
            seed=42,
            use_disk_cache=True,
            representation_mode="raw_events",
            max_train_samples=128,
            max_val_samples=64,
            max_test_samples=64,
        )
        for arch in ("time_conditioned_s5", "variable_dt_spiking_ssm", "spiking_ssm_log_dt"):
            run_single_experiment(
                "sigma_delta",
                16,
                arch,
                seed=42,
                epochs=2,
                out_dir=Path(f"results/phase-3/raw/smoke/{arch}_s42"),
                raw_dm=raw_dm,
                max_train_samples=128,
                max_val_samples=64,
                max_test_samples=64,
                enable_mlflow=not args.no_mlflow,
                exploratory=True,
            )
        print(f"Smoke completed in {time.perf_counter() - t_all:.1f}s")
        return 0

    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )

    if args.stage in ("wp2_k16", "wp2_k64", "wp2_k100"):
        budget = int(args.stage.split("_k")[1])
        arches = [
            ("s5", {}),
            ("s5_log_dt", {}),
            ("spiking_ssm_log_dt", {}),
            ("time_conditioned_s5", {}),
            ("variable_dt_spiking_ssm", {}),
        ]
        for arch, ov in arches:
            for s in args.seeds:
                out_dir = Path(f"results/phase-3/raw/wp2_shd/sigma_delta_k{budget}/{arch}/seed_{s}")
                run_single_experiment(
                    "sigma_delta",
                    budget,
                    arch,
                    seed=s,
                    epochs=args.epochs,
                    out_dir=out_dir,
                    model_overrides=ov,
                    raw_dm=raw_dm,
                    enable_mlflow=not args.no_mlflow,
                )

    elif args.stage == "wp2_budgets_32_128":
        for budget in (32, 128):
            for arch in ("time_conditioned_s5", "variable_dt_spiking_ssm"):
                for s in args.seeds:
                    out_dir = Path(f"results/phase-3/raw/wp2_shd/sigma_delta_k{budget}/{arch}/seed_{s}")
                    run_single_experiment(
                        "sigma_delta",
                        budget,
                        arch,
                        seed=s,
                        epochs=args.epochs,
                        out_dir=out_dir,
                        raw_dm=raw_dm,
                        enable_mlflow=not args.no_mlflow,
                    )

    elif args.stage == "wp2_alif_k64":
        for arch in ("s5", "spiking_ssm_log_dt", "time_conditioned_s5", "variable_dt_spiking_ssm"):
            for s in args.seeds:
                out_dir = Path(f"results/phase-3/raw/wp2_shd/alif_k64/{arch}/seed_{s}")
                run_single_experiment(
                    "alif",
                    64,
                    arch,
                    seed=s,
                    epochs=args.epochs,
                    out_dir=out_dir,
                    raw_dm=raw_dm,
                    enable_mlflow=not args.no_mlflow,
                )

    elif args.stage == "wp2_graded":
        for out_mode in ("binary", "graded_8bit"):
            for s in args.seeds:
                out_dir = Path(f"results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_{out_mode}/seed_{s}")
                run_single_experiment(
                    "sigma_delta",
                    64,
                    "variable_dt_spiking_ssm",
                    seed=s,
                    epochs=args.epochs,
                    out_dir=out_dir,
                    model_overrides={"output_mode": out_mode},
                    graded_bits=8,
                    raw_dm=raw_dm,
                    enable_mlflow=not args.no_mlflow,
                )

    elif args.stage == "wp2_seq_reset":
        for budget in (16, 64, 100):
            for s in args.seeds:
                out_dir = Path(f"results/phase-3/raw/wp2_shd/sigma_delta_k{budget}/variable_dt_spiking_ssm_seq_reset/seed_{s}")
                run_single_experiment(
                    "sigma_delta",
                    budget,
                    "variable_dt_spiking_ssm",
                    seed=s,
                    epochs=args.epochs,
                    out_dir=out_dir,
                    model_overrides={"spiking_mode": "sequential_reset"},
                    raw_dm=raw_dm,
                    enable_mlflow=not args.no_mlflow,
                )

    print(f"Stage {args.stage} completed in {time.perf_counter() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
