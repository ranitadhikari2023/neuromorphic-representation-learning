"""WP4.6 / HV-11 Controlled CPU, GPU, and Bit-Accurate Fixed-Point Software Baselines."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402

from neuromorphic_learning.data.base import RawEventBatch  # noqa: E402
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    load_and_verify_checkpoint,
)
from neuromorphic_learning.evaluation.phase4.decay_approximations import (  # noqa: E402
    DecayApproximationConfig,
)
from neuromorphic_learning.evaluation.phase4.fixed_point import (  # noqa: E402
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
)
from neuromorphic_learning.evaluation.phase4.latency_benchmark import (  # noqa: E402
    measure_decomposed_latency,
)
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM  # noqa: E402


@torch.no_grad()
def _eval_full_test_torch(
    *,
    tokenizer: torch.nn.Module,
    backbone: torch.nn.Module,
    raw_dm: Any,
    device: torch.device,
    use_amp_fp16: bool = False,
) -> dict[str, Any]:
    tokenizer.eval().to(device)
    backbone.eval().to(device)
    loader = torch.utils.data.DataLoader(
        raw_dm.test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=raw_dm.collate_fn,
    )
    y_true: list[int] = []
    y_pred: list[int] = []
    t0 = time.perf_counter()
    for batch in loader:
        assert isinstance(batch, RawEventBatch)
        b_dev = batch.to(device)
        tok_out = tokenizer(b_dev, max_tokens=256)
        safe_l = tok_out.token_lengths.clamp(min=1, max=max(1, int(tok_out.tokens.shape[1])))
        if use_amp_fp16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = backbone(
                    tok_out.tokens,
                    lengths=safe_l,
                    timestamps_us=tok_out.token_timestamps_us,
                    durations_us=tok_out.sample_durations_us,
                )
        else:
            logits = backbone(
                tok_out.tokens,
                lengths=safe_l,
                timestamps_us=tok_out.token_timestamps_us,
                durations_us=tok_out.sample_durations_us,
            )
        y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
        y_true.extend(batch.targets.tolist())
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    m = compute_classification_metrics(y_true, y_pred, num_classes=20, include_confusion_matrix=False)
    return {
        "accuracy": float(m["accuracy"]),
        "f1_macro": float(m["f1_macro"]),
        "sustained_2264_wall_sec": float(wall_s),
        "sustained_samples_per_sec": float(len(y_true) / max(wall_s, 1e-9)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HV-11 controlled CPU/GPU/Fixed-Point baselines.")
    parser.add_argument("--out-dir", default="results/phase-4/baselines")
    parser.add_argument("--b1-timed-iters", type=int, default=100)
    parser.add_argument("--b1-warmup-iters", type=int, default=10)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )

    candidates = [
        (
            "ARCH-01",
            Path("results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/checkpoints/best_model.pt"),
            64,
            8,
        ),
        (
            "ARCH-01-ZOH",
            Path("results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit/seed_42/checkpoints/best_model.pt"),
            64,
            8,
        ),
        (
            "ARCH-02",
            Path("results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_42/checkpoints/best_model.pt"),
            64,
            None,
        ),
        (
            "ARCH-04",
            Path("results/phase-3/raw/wp2_shd/sigma_delta_k64/time_conditioned_s5/seed_42/checkpoints/best_model.pt"),
            64,
            None,
        ),
    ]

    # Pre-fetch B=1, B=32, B=64 batches from test split for identical controlled timing inputs
    loader_b32 = torch.utils.data.DataLoader(
        raw_dm.test_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )
    loader_b64 = torch.utils.data.DataLoader(
        raw_dm.test_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )
    batch_b32 = next(iter(loader_b32))
    batch_b64 = next(iter(loader_b64))

    # Train/val calibration batches for Baseline C fixed-point software
    cal_loader = torch.utils.data.DataLoader(
        raw_dm.val_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )

    baseline_rows: list[dict[str, Any]] = []
    raw_timing_csv_rows: list[dict[str, Any]] = []

    for arch_id, ckpt_path, budget, graded_bits in candidates:
        backbone, tokenizer, ver = load_and_verify_checkpoint(
            ckpt_path, expected_budget=budget, expected_graded_bits=graded_bits
        )

        # Baseline A: CPU (1-thread and multi-thread)
        for cpu_threads, label in ((1, "CPU-1T"), (None, "CPU-MT")):
            eff_threads = cpu_threads or torch.get_num_threads()
            prev_t = torch.get_num_threads()
            torch.set_num_threads(int(eff_threads))
            try:
                acc_res = _eval_full_test_torch(
                    tokenizer=tokenizer, backbone=backbone, raw_dm=raw_dm, device=torch.device("cpu")
                )
            finally:
                torch.set_num_threads(prev_t)

            lat_b1 = measure_decomposed_latency(
                tokenizer=tokenizer,
                backbone=backbone,
                sample_batch=batch_b32,
                device="cpu",
                batch_size_target=1,
                warmup_iters=args.b1_warmup_iters,
                timed_iters=args.b1_timed_iters,
                num_cpu_threads=eff_threads,
            )
            lat_b32 = measure_decomposed_latency(
                tokenizer=tokenizer,
                backbone=backbone,
                sample_batch=batch_b32,
                device="cpu",
                batch_size_target=32,
                warmup_iters=5,
                timed_iters=15,
                num_cpu_threads=eff_threads,
            )
            for idx_it, (tm, te) in enumerate(
                zip(lat_b1["raw_vectors_ms"]["t_model_ms"], lat_b1["raw_vectors_ms"]["t_e2e_ms"], strict=False)
            ):
                raw_timing_csv_rows.append(
                    {
                        "architecture_id": arch_id,
                        "baseline": label,
                        "batch_size": 1,
                        "iter": idx_it,
                        "t_model_ms": tm,
                        "t_e2e_ms": te,
                    }
                )
            lat_b1_clean = {k: v for k, v in lat_b1.items() if k != "raw_vectors_ms"}
            lat_b32_clean = {k: v for k, v in lat_b32.items() if k != "raw_vectors_ms"}
            baseline_rows.append(
                {
                    "architecture_id": arch_id,
                    "baseline": label,
                    "precision": "FP32",
                    "checkpoint_sha256": ver["checkpoint_sha256"],
                    "full_test_eval": acc_res,
                    "latency_b1": lat_b1_clean,
                    "latency_b32": lat_b32_clean,
                }
            )
            print(
                f"[HV-11] {arch_id} | {label} | acc={acc_res['accuracy']:.4f} | "
                f"B1_model_med={lat_b1_clean['T_model']['median_ms']:.2f}ms | q_RTF={lat_b1_clean['q_RTF_model_median']:.4f}",
                flush=True,
            )

        # Baseline B: GPU (RTX 3050 Ti FP32 and AMP FP16)
        if torch.cuda.is_available():
            for amp in (False, True):
                label = "GPU-AMP-FP16" if amp else "GPU-FP32"
                acc_res = _eval_full_test_torch(
                    tokenizer=tokenizer,
                    backbone=backbone,
                    raw_dm=raw_dm,
                    device=torch.device("cuda"),
                    use_amp_fp16=amp,
                )
                lat_b1 = measure_decomposed_latency(
                    tokenizer=tokenizer,
                    backbone=backbone,
                    sample_batch=batch_b32,
                    device="cuda",
                    batch_size_target=1,
                    warmup_iters=args.b1_warmup_iters,
                    timed_iters=args.b1_timed_iters,
                    use_amp_fp16=amp,
                )
                lat_b32 = measure_decomposed_latency(
                    tokenizer=tokenizer,
                    backbone=backbone,
                    sample_batch=batch_b32,
                    device="cuda",
                    batch_size_target=32,
                    warmup_iters=5,
                    timed_iters=25,
                    use_amp_fp16=amp,
                )
                lat_b64 = measure_decomposed_latency(
                    tokenizer=tokenizer,
                    backbone=backbone,
                    sample_batch=batch_b64,
                    device="cuda",
                    batch_size_target=64,
                    warmup_iters=5,
                    timed_iters=25,
                    use_amp_fp16=amp,
                )
                for idx_it, (tm, te) in enumerate(
                    zip(lat_b1["raw_vectors_ms"]["t_model_ms"], lat_b1["raw_vectors_ms"]["t_e2e_ms"], strict=False)
                ):
                    raw_timing_csv_rows.append(
                        {
                            "architecture_id": arch_id,
                            "baseline": label,
                            "batch_size": 1,
                            "iter": idx_it,
                            "t_model_ms": tm,
                            "t_e2e_ms": te,
                        }
                    )
                baseline_rows.append(
                    {
                        "architecture_id": arch_id,
                        "baseline": label,
                        "precision": "AMP_FP16_with_FP32_exp" if amp else "FP32",
                        "checkpoint_sha256": ver["checkpoint_sha256"],
                        "full_test_eval": acc_res,
                        "latency_b1": {k: v for k, v in lat_b1.items() if k != "raw_vectors_ms"},
                        "latency_b32": {k: v for k, v in lat_b32.items() if k != "raw_vectors_ms"},
                        "latency_b64": {k: v for k, v in lat_b64.items() if k != "raw_vectors_ms"},
                    }
                )
                print(
                    f"[HV-11] {arch_id} | {label} | acc={acc_res['accuracy']:.4f} | "
                    f"B1_model_med={lat_b1['T_model']['median_ms']:.2f}ms | B64_sps={lat_b64['throughput_model_samples_per_sec']:.1f}",
                    flush=True,
                )

        # Baseline C: Bit-accurate fixed-point software (for VariableDtSpikingSSM candidates)
        if isinstance(backbone, VariableDtSpikingSSM):
            cal_batches = []
            tokenizer.eval().cpu()
            backbone.eval().cpu()
            for cb in cal_loader:
                tok_c = tokenizer(cb, max_tokens=256)
                cal_batches.append(
                    (
                        tok_c.tokens,
                        tok_c.token_lengths.clamp(min=1, max=max(1, int(tok_c.tokens.shape[1]))),
                        tok_c.token_timestamps_us,
                    )
                )
            cal_stats = calibrate_fixed_point_scales(backbone, cal_batches)
            fx_model = FixedPointVariableDtSpikingSSM(
                fp32_model=backbone,
                contract=PlatformPrecisionContract.spinnaker2_int16(),
                decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16),
                calibration=cal_stats,
            )
            test_loader = torch.utils.data.DataLoader(
                raw_dm.test_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
            )
            y_true_c: list[int] = []
            y_pred_c: list[int] = []
            sat_total = 0
            t0 = time.perf_counter()
            for tb in test_loader:
                tok_t = tokenizer(tb, max_tokens=256)
                safe_l = tok_t.token_lengths.clamp(min=1, max=max(1, int(tok_t.tokens.shape[1])))
                out_fx = fx_model.forward_numpy(
                    tok_t.tokens.numpy(),
                    safe_l.numpy(),
                    tok_t.token_timestamps_us.numpy(),
                )
                y_pred_c.extend(out_fx["predictions"].tolist())
                y_true_c.extend(tb.targets.tolist())
                sat_total += int(out_fx["saturation_events"])
            wall_c = time.perf_counter() - t0
            m_c = compute_classification_metrics(y_true_c, y_pred_c, num_classes=20, include_confusion_matrix=False)
            baseline_rows.append(
                {
                    "architecture_id": arch_id,
                    "baseline": "FixedPoint-SW-INT8w-INT16s",
                    "precision": "INT8w_INT16s_Q015_log1p_LUT256",
                    "checkpoint_sha256": ver["checkpoint_sha256"],
                    "full_test_eval": {
                        "accuracy": float(m_c["accuracy"]),
                        "f1_macro": float(m_c["f1_macro"]),
                        "sustained_2264_wall_sec": float(wall_c),
                        "sustained_samples_per_sec": float(len(y_true_c) / max(wall_c, 1e-9)),
                        "saturation_events": sat_total,
                    },
                }
            )
            print(
                f"[HV-11] {arch_id} | FixedPoint-SW | acc={m_c['accuracy']:.4f} | sat={sat_total}",
                flush=True,
            )

    csv_path = out_dir / "hv11_b1_raw_timings.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["architecture_id", "baseline", "batch_size", "iter", "t_model_ms", "t_e2e_ms"])
        writer.writeheader()
        writer.writerows(raw_timing_csv_rows)

    report = {
        "experiment_id": "HV-11",
        "title": "Controlled CPU, GPU, and Bit-Accurate Fixed-Point Software Reference Baselines",
        "raw_timing_csv": str(csv_path),
        "baselines": baseline_rows,
        "provenance": build_phase4_provenance(
            experiment_id="HV-11",
            batch_size=1,
            warmup_count=args.b1_warmup_iters,
            repetition_count=args.b1_timed_iters,
            precision_contract="FP32 / AMP_FP16 / INT8w_INT16s",
            repo_root=_REPO_ROOT,
        ),
    }
    out_json = out_dir / "cpu_gpu_reference_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
