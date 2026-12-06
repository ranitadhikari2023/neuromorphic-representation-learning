"""WP1.1: Calibrate static GradedQuantizer scales on SHD validation split and evaluate ARCH-01 on CPU & CUDA."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neuromorphic_learning.data.base import RawEventBatch  # noqa: E402
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    DEFAULT_CALIBRATED_THRESHOLDS_PATH,
    calibrate_and_save_checkpoint,
    load_and_verify_checkpoint,
    sha256_file,
)
from neuromorphic_learning.models.base import TimestampedSequenceModel  # noqa: E402
from neuromorphic_learning.tokenization.graded import iter_graded_quantizers  # noqa: E402
from neuromorphic_learning.utils.config import load_config  # noqa: E402
from neuromorphic_learning.utils.reproducibility import (  # noqa: E402
    get_git_metadata,
    get_hardware_metadata,
    get_package_versions,
    set_seed,
)


@torch.no_grad()
def _evaluate_on_device(
    *,
    model: torch.nn.Module,
    tokenizer: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader[Any],
    device_name: str,
    max_tokens: int = 256,
    strict_fp32_cuda: bool = True,
) -> dict[str, Any]:
    dev = torch.device(device_name)
    model.eval().to(dev)
    tokenizer.eval().to(dev)

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if dev.type == "cuda" and strict_fp32_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    logits_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    t0 = time.perf_counter()
    try:
        for batch in test_loader:
            assert isinstance(batch, RawEventBatch)
            b_dev = batch.to(dev)
            tok_out = tokenizer(b_dev, max_tokens=max_tokens)
            safe_l = tok_out.token_lengths.clamp(min=1, max=max(1, int(tok_out.tokens.shape[1])))
            out = cast(TimestampedSequenceModel, model).forward_with_stats(
                tok_out.tokens,
                lengths=safe_l,
                timestamps_us=tok_out.token_timestamps_us,
                durations_us=tok_out.sample_durations_us,
            )
            logits_list.append(out.logits.detach().cpu().numpy())
            targets_list.append(batch.targets.detach().cpu().numpy())
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    finally:
        if dev.type == "cuda" and strict_fp32_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    elapsed_sec = float(time.perf_counter() - t0)
    logits = np.concatenate(logits_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    preds = np.argmax(logits, axis=-1)
    correct = int(np.sum(preds == targets))
    total = int(targets.size)
    metrics = compute_classification_metrics(targets.tolist(), preds.tolist(), num_classes=20)
    return {
        "device": device_name,
        "strict_fp32_no_tf32": bool(dev.type == "cuda" and strict_fp32_cuda),
        "correct": correct,
        "total_samples": total,
        "accuracy": float(correct / total),
        "f1_macro": float(metrics["f1_macro"]),
        "eval_duration_sec": elapsed_sec,
        "logits": logits,
        "predictions": preds,
        "targets": targets,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WP1.1 Static GradedQuantizer Calibration & FP32-static Eval")
    parser.add_argument("--config", default="configs/phase-4/checkpoint_preparation.yaml")
    parser.add_argument("--out-dir", default="results/phase-4.1/WP1.1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    set_seed(42, deterministic_cudnn=True, warn_only=True)

    prep_cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    ckpt_out_root = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out_root.mkdir(parents=True, exist_ok=True)

    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=int(prep_cfg["training"]["batch_size"]),
        eval_batch_size=int(prep_cfg["training"]["eval_batch_size"]),
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )
    val_loader = torch.utils.data.DataLoader(
        raw_dm.val_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )
    val_loader_bs32 = torch.utils.data.DataLoader(
        raw_dm.val_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        raw_dm.test_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )

    n_train = len(raw_dm.train_dataset)
    n_val = len(raw_dm.val_dataset)
    n_test = len(raw_dm.test_dataset)
    if n_val != 816 or n_test != 2264:
        raise RuntimeError(f"Unexpected SHD split sizes: train={n_train}, val={n_val}, test={n_test}")

    expected_overrides = {
        "discretization": "dirac",
        "output_mode": "graded_8bit",
        "qat_enabled": True,
        "d_model": 128,
        "state_dim": 64,
        "num_layers": 2,
    }

    cuda_available = torch.cuda.is_available()
    seed_eval_rows: list[dict[str, Any]] = []
    calibration_records: list[dict[str, Any]] = []
    checkpoint_manifest_rows: list[dict[str, Any]] = []

    for seed in [int(s) for s in args.seeds]:
        src_ckpt = (
            Path(prep_cfg["output_root"])
            / "arch01_dirac_graded8b_qat"
            / f"seed_{seed}"
            / "checkpoints"
            / "best_model.pt"
        )
        cal_ckpt = ckpt_out_root / f"seed_{seed}" / "best_model_calibrated.pt"
        cal_ckpt_repeat = ckpt_out_root / f"seed_{seed}" / "best_model_calibrated_repeat_check.pt"
        cal_ckpt_bs32 = ckpt_out_root / f"seed_{seed}" / "best_model_calibrated_bs32_check.pt"

        print(f"[WP1.1] Calibrating seed={seed} on validation split (N={n_val})...", flush=True)
        cal_info = calibrate_and_save_checkpoint(
            source_checkpoint_path=src_ckpt,
            output_checkpoint_path=cal_ckpt,
            val_dataloader=val_loader,
            expected_model_overrides=expected_overrides,
            expected_budget=64,
            expected_graded_bits=8,
            calibrated_path=prep_cfg["calibrated_thresholds_json"],
            calibration_device="cpu",
            max_tokens=256,
            calibration_split_name="shd_val_stratified_s42_816",
        )

        # Reproducibility and batch-size independence checks on validation split
        cal_repeat = calibrate_and_save_checkpoint(
            source_checkpoint_path=src_ckpt,
            output_checkpoint_path=cal_ckpt_repeat,
            val_dataloader=val_loader,
            expected_model_overrides=expected_overrides,
            expected_budget=64,
            expected_graded_bits=8,
            calibrated_path=prep_cfg["calibrated_thresholds_json"],
            calibration_device="cpu",
            max_tokens=256,
            calibration_split_name="shd_val_stratified_s42_816",
        )
        cal_bs32 = calibrate_and_save_checkpoint(
            source_checkpoint_path=src_ckpt,
            output_checkpoint_path=cal_ckpt_bs32,
            val_dataloader=val_loader_bs32,
            expected_model_overrides=expected_overrides,
            expected_budget=64,
            expected_graded_bits=8,
            calibrated_path=prep_cfg["calibrated_thresholds_json"],
            calibration_device="cpu",
            max_tokens=256,
            calibration_split_name="shd_val_stratified_s42_816",
        )

        q_main = cal_info["calibration"]["quantizers"]
        q_rep = cal_repeat["calibration"]["quantizers"]
        q_b32 = cal_bs32["calibration"]["quantizers"]
        exact_repeat_match = all(
            q_main[k]["static_amax"] == q_rep[k]["static_amax"] for k in q_main
        )
        bs32_max_rel_diff = max(
            abs(float(q_main[k]["static_amax"]) - float(q_b32[k]["static_amax"]))
            / max(float(q_main[k]["static_amax"]), 1e-12)
            for k in q_main
        )
        # Remove temporary check checkpoints after verifying reproducibility
        cal_ckpt_repeat.unlink(missing_ok=True)
        cal_ckpt_bs32.unlink(missing_ok=True)

        # Restore strictly from the persisted calibrated checkpoint
        model, tokenizer, ver = load_and_verify_checkpoint(
            cal_ckpt,
            expected_model_overrides=expected_overrides,
            expected_budget=64,
            expected_graded_bits=8,
            calibrated_path=prep_cfg["calibrated_thresholds_json"],
            require_static_calibration=True,
            allow_legacy_uncalibrated=False,
        )

        cpu_res = _evaluate_on_device(
            model=model,
            tokenizer=tokenizer,
            test_loader=test_loader,
            device_name="cpu",
            max_tokens=256,
        )

        if cuda_available:
            cuda_res = _evaluate_on_device(
                model=model,
                tokenizer=tokenizer,
                test_loader=test_loader,
                device_name="cuda",
                max_tokens=256,
                strict_fp32_cuda=True,
            )
            cuda_correct = int(cuda_res["correct"])
            cuda_acc = float(cuda_res["accuracy"])
            cuda_f1 = float(cuda_res["f1_macro"])
            count_diff = abs(int(cpu_res["correct"]) - cuda_correct)
            pred_mismatches = int(np.sum(cpu_res["predictions"] != cuda_res["predictions"]))
            logit_diff = np.abs(cpu_res["logits"] - cuda_res["logits"])
            max_logit_diff = float(np.max(logit_diff))
            mean_logit_diff = float(np.mean(logit_diff))
            cuda_dur = float(cuda_res["eval_duration_sec"])
        else:
            cuda_correct = -1
            cuda_acc = float("nan")
            cuda_f1 = float("nan")
            count_diff = -1
            pred_mismatches = -1
            max_logit_diff = float("nan")
            mean_logit_diff = float("nan")
            cuda_dur = float("nan")

        # Verify buffers remain unchanged after evaluation on both devices
        post_eval_scales = {
            name: float(q.static_amax.item()) for name, q in iter_graded_quantizers((tokenizer, model))
        }

        seed_eval_rows.append(
            {
                "seed": seed,
                "total_samples": int(cpu_res["total_samples"]),
                "cpu_correct": int(cpu_res["correct"]),
                "cuda_correct": cuda_correct,
                "cpu_accuracy": float(cpu_res["accuracy"]),
                "cuda_accuracy": cuda_acc,
                "cpu_f1_macro": float(cpu_res["f1_macro"]),
                "cuda_f1_macro": cuda_f1,
                "count_difference": count_diff,
                "sample_level_prediction_mismatches": pred_mismatches,
                "max_abs_logit_diff": max_logit_diff,
                "mean_abs_logit_diff": mean_logit_diff,
                "cpu_eval_duration_sec": float(cpu_res["eval_duration_sec"]),
                "cuda_eval_duration_sec": cuda_dur,
                "strict_fp32_no_tf32": True,
                "epoch": ver["epoch"],
                "best_val_acc": ver["best_val_acc"],
            }
        )
        calibration_records.append(
            {
                "seed": seed,
                "calibration_split": "shd_val_stratified_s42_816",
                "num_val_samples": n_val,
                "num_test_samples_excluded": n_test,
                "weights_identical_to_source": cal_info["weights_identical_to_source"],
                "exact_repeat_reproducible": exact_repeat_match,
                "batch_size_64_vs_32_max_rel_diff": float(bs32_max_rel_diff),
                "quantizers": q_main,
                "post_eval_static_amax": post_eval_scales,
            }
        )
        checkpoint_manifest_rows.append(
            {
                "seed": seed,
                "source_checkpoint_path": str(src_ckpt),
                "source_checkpoint_sha256": cal_info["source_checkpoint_sha256"],
                "calibrated_checkpoint_path": str(cal_ckpt),
                "calibrated_checkpoint_sha256": cal_info["output_checkpoint_sha256"],
                "restored_state_dict_key_count": ver["state_dict_key_count"],
                "restored_has_tokenizer_state_dict": ver["has_tokenizer_state_dict"],
                "restored_static_calibrated": ver["graded_quantizer_static_calibrated"],
            }
        )
        print(
            f"[WP1.1] seed={seed} | CPU={cpu_res['correct']}/{cpu_res['total_samples']} ({cpu_res['accuracy']:.6f}) | "
            f"CUDA={cuda_correct}/{cpu_res['total_samples']} ({cuda_acc:.6f}) | diff={count_diff} | "
            f"pred_mismatches={pred_mismatches}",
            flush=True,
        )

    # Load historical references (read-only) for side-by-side comparison
    stage_a_manifest = json.loads(
        Path("results/phase-4/predeployment/stage_a_manifest.json").read_text(encoding="utf-8")
    )
    hv04_report = json.loads(
        Path("results/phase-4/aggregated/hv04_hv05_full_deployment_report.json").read_text(encoding="utf-8")
    )

    cpu_accs = [r["cpu_accuracy"] for r in seed_eval_rows]
    cuda_accs = [r["cuda_accuracy"] for r in seed_eval_rows] if cuda_available else []

    eval_payload = {
        "work_package": "WP1.1",
        "phase": "phase-4.1",
        "wave": "wave-1",
        "reference_label": "FP32-static",
        "architecture_id": "ARCH-01",
        "dataset": "shd_raw_events",
        "num_test_samples": n_test,
        "cuda_executed": cuda_available,
        "fp32_static_summary": {
            "seeds": [r["seed"] for r in seed_eval_rows],
            "cpu_acc_mean": float(np.mean(cpu_accs)),
            "cpu_acc_std": float(np.std(cpu_accs, ddof=1)) if len(cpu_accs) > 1 else 0.0,
            "cuda_acc_mean": float(np.mean(cuda_accs)) if cuda_accs else None,
            "cuda_acc_std": float(np.std(cuda_accs, ddof=1)) if len(cuda_accs) > 1 else None,
            "max_count_difference": max(r["count_difference"] for r in seed_eval_rows),
            "total_sample_prediction_mismatches": sum(
                r["sample_level_prediction_mismatches"] for r in seed_eval_rows
            ),
            "exact_count_agreement_all_seeds": all(r["count_difference"] == 0 for r in seed_eval_rows),
        },
        "per_seed_results": seed_eval_rows,
        "historical_and_fixed_point_comparison": {
            "historical_fp32_dynamic_stage_a_cuda": {
                "mean_accuracy": float(stage_a_manifest["arch01_combined_summary"]["mean_accuracy"]),
                "std_accuracy": float(stage_a_manifest["arch01_combined_summary"]["std_accuracy"]),
                "reported_pct": "87.40% ± 1.81%",
                "per_seed_accuracies": stage_a_manifest["arch01_combined_summary"]["accuracies"],
                "note": "Historical dynamic per-batch GradedQuantizer amax on CUDA (seed 44: 2,020/2,264).",
            },
            "historical_fp32_dynamic_hv04_cpu": {
                "mean_accuracy": float(hv04_report["architecture_summaries"]["ARCH-01"]["fp32_acc_mean"]),
                "std_accuracy": float(hv04_report["architecture_summaries"]["ARCH-01"]["fp32_acc_std"]),
                "reported_pct": "87.38% ± 1.79%",
                "note": "Historical dynamic per-batch GradedQuantizer amax on CPU (seed 44: 2,019/2,264).",
            },
            "phase4_fixed_point_spinnaker2_int16": {
                "mean_accuracy": float(
                    hv04_report["architecture_summaries"]["ARCH-01"]["spinnaker2_int16_acc_mean"]
                ),
                "std_accuracy": float(
                    hv04_report["architecture_summaries"]["ARCH-01"]["spinnaker2_int16_acc_std"]
                ),
                "reported_pct": "87.47% ± 1.79%",
            },
            "phase4_fixed_point_loihi2_24bit": {
                "mean_accuracy": float(
                    hv04_report["architecture_summaries"]["ARCH-01"]["loihi2_24bit_acc_mean"]
                ),
                "std_accuracy": float(
                    hv04_report["architecture_summaries"]["ARCH-01"]["loihi2_24bit_acc_std"]
                ),
                "reported_pct": "87.49% ± 1.81%",
            },
        },
    }

    cal_payload = {
        "work_package": "WP1.1",
        "phase": "phase-4.1",
        "calibration_policy": {
            "method": "stage_by_stage_validation_amax",
            "split": "validation_only",
            "val_fraction": 0.1,
            "split_seed": 42,
            "num_val_samples": n_val,
            "num_train_samples": n_train,
            "num_test_samples": n_test,
            "test_samples_used_in_calibration": 0,
            "validation_batch_size": 64,
            "max_tokens": 256,
            "tokenizer_calibrated_threshold_json": str(DEFAULT_CALIBRATED_THRESHOLDS_PATH),
            "k64_threshold": 114.1015625,
            "no_gradient_updates": True,
            "training_mode_dynamic_amax_preserved": True,
        },
        "per_seed_calibration": calibration_records,
    }

    eval_json_p = out_dir / "wp1.1_evaluation_report.json"
    cal_json_p = out_dir / "wp1.1_calibration_report.json"
    manifest_p = out_dir / "wp1.1_manifest.json"

    eval_json_p.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    cal_json_p.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

    manifest_payload = {
        "work_package": "WP1.1",
        "phase": "phase-4.1",
        "wave": "wave-1",
        "title": "Static GradedQuantizer Scales in FP32 Evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": get_git_metadata(_REPO_ROOT),
        "hardware": get_hardware_metadata(),
        "packages": get_package_versions(),
        "experiment_config": {
            "config_path": str(args.config),
            "config_sha256": sha256_file(args.config),
            "architecture_id": "ARCH-01",
            "model_config": expected_overrides,
            "tokenizer": {
                "name": "graded_spike",
                "base": "sigma_delta",
                "budget": 64,
                "threshold": 114.1015625,
                "payload_bits": 8,
                "symmetric": True,
            },
            "seeds": [int(s) for s in args.seeds],
            "strict_fp32_cuda_no_tf32": True,
        },
        "dataset_splits": {
            "dataset": "SHD",
            "representation_mode": "raw_events",
            "split_policy": "official_speaker_heldout_test_val_stratified_s42",
            "train_samples": n_train,
            "validation_samples": n_val,
            "test_samples": n_test,
        },
        "checkpoints": checkpoint_manifest_rows,
        "calibration_summary_ref": str(cal_json_p),
        "evaluation_summary_ref": str(eval_json_p),
        "output_artifacts": {
            "evaluation_report_json": str(eval_json_p),
            "calibration_report_json": str(cal_json_p),
            "manifest_json": str(manifest_p),
        },
    }
    manifest_p.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    print(f"[WP1.1] Saved reports and manifest under {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
