"""WP1.2: Run Stage B and 3-seed Stage D evaluation for ARCH-04 and ARCH-05 (TimeConditionedS5)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuromorphic_learning.evaluation.phase4.checkpoint_validation import sha256_file  # noqa: E402
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402
from neuromorphic_learning.utils.reproducibility import (  # noqa: E402
    get_git_metadata,
    get_hardware_metadata,
    get_package_versions,
    set_seed,
)
from scripts.phase4.map_full_model import run_stage_d_evaluation  # noqa: E402
from scripts.phase4.validate_fixed_point_luts import run_stage_b_evaluation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="WP1.2 ARCH-04 and ARCH-05 Stage B/D Runner")
    parser.add_argument("--out-dir", default="results/phase-4.1/WP1.2")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    set_seed(42, deterministic_cudnn=True, warn_only=True)
    out_dir = Path(args.out_dir)
    per_seed_dir = out_dir / "per_seed"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds]

    print("[WP1.2] Running Stage B (HV-03, HV-06, HV-07) for ARCH-04 and ARCH-05...", flush=True)
    stage_b_report = run_stage_b_evaluation(
        out_dir=out_dir,
        archs=["ARCH-04", "ARCH-05"],
        seed=42,
        report_filename="stage_b_arch04_arch05_report.json",
    )

    print("[WP1.2] Running Stage D (HV-04, HV-05) 3-seed evaluation for ARCH-04 and ARCH-05...", flush=True)
    stage_d_raw = run_stage_d_evaluation(
        out_dir=out_dir,
        archs=["ARCH-04", "ARCH-05"],
        seeds=seeds,
        report_filename="stage_d_arch04_arch05_raw.json",
    )

    # Save individual per-architecture, per-seed JSON records
    for row in stage_d_raw["per_seed_runs"]:
        arch_tag = row["architecture_id"].lower().replace("-", "")
        seed_p = per_seed_dir / f"{arch_tag}_seed_{row['seed']}.json"
        seed_p.write_text(json.dumps(row, indent=2), encoding="utf-8")

    # Load historical Phase 4 HV-04/HV-05 report and WP1.1 FP32-static summary (read-only)
    phase4_hv04_path = Path("results/phase-4/aggregated/hv04_hv05_full_deployment_report.json")
    phase4_hv04 = json.loads(phase4_hv04_path.read_text(encoding="utf-8"))
    wp11_eval_path = Path("results/phase-4.1/WP1.1/wp1.1_evaluation_report.json")
    wp11_eval = json.loads(wp11_eval_path.read_text(encoding="utf-8"))

    unified_summaries: dict[str, Any] = {}
    for arch_id, summary in phase4_hv04["architecture_summaries"].items():
        entry = dict(summary)
        entry["evidence_source"] = "preserved_phase4_report"
        entry["implementation_classification"] = "BIT_ACCURATE_FIXED_POINT_SW"
        entry["evidence_level"] = "4_bit_accurate_software_emulation"
        entry["physical_hardware_executed"] = False
        if arch_id == "ARCH-01":
            entry["wp1_1_fp32_static_reference"] = {
                "mean_accuracy": wp11_eval["fp32_static_summary"]["cpu_acc_mean"],
                "std_accuracy": wp11_eval["fp32_static_summary"]["cpu_acc_std"],
                "cpu_cuda_count_difference": wp11_eval["fp32_static_summary"]["max_count_difference"],
                "reference_report": str(wp11_eval_path).replace("\\", "/"),
            }
        unified_summaries[arch_id] = entry

    for arch_id, summary in stage_d_raw["architecture_summaries"].items():
        entry = dict(summary)
        entry["evidence_source"] = "wp1_2_new_evaluation"
        unified_summaries[arch_id] = entry

    unified_per_seed_runs: list[dict[str, Any]] = []
    for r in phase4_hv04["per_seed_runs"]:
        rc = dict(r)
        rc["evidence_source"] = "preserved_phase4_report"
        rc["implementation_classification"] = "BIT_ACCURATE_FIXED_POINT_SW"
        rc["evidence_level"] = "4_bit_accurate_software_emulation"
        unified_per_seed_runs.append(rc)
    for r in stage_d_raw["per_seed_runs"]:
        rc = dict(r)
        rc["evidence_source"] = "wp1_2_new_evaluation"
        unified_per_seed_runs.append(rc)

    unified_report = {
        "work_package": "WP1.2",
        "phase": "phase-4.1",
        "wave": "wave-1",
        "experiments": ["HV-04", "HV-05"],
        "historical_phase4_report_preserved": str(phase4_hv04_path).replace("\\", "/"),
        "historical_phase4_report_sha256": sha256_file(phase4_hv04_path),
        "evidence_classification_taxonomy": {
            "1_reference_fp32_evaluation": "FP32 PyTorch reference evaluation (ARCH-04)",
            "2_ptq_or_qat_fake_quant": "Fake-quantization simulation without integer state deployment",
            "3_software_deployment_emulation": "Non-spiking software fixed-point emulator with integer weights/states/LUT decays and float GELU activations (ARCH-05)",
            "4_bit_accurate_software_emulation": "Phase 4 bit-accurate fixed-point software emulation (ARCH-01, ARCH-02)",
            "5_physical_hardware_validation": "Physical neuromorphic silicon execution (NOT EXECUTED — blocked across all architectures)",
        },
        "gate_p4_hv3_summary": {
            **phase4_hv04["gate_p4_hv3_summary"],
            "arch04_fp32_mean_accuracy": unified_summaries["ARCH-04"]["fp32_acc_mean"],
            "arch05_sp2_delta_pp": unified_summaries["ARCH-05"]["delta_sp2_vs_fp32_pp"],
            "arch05_l2_delta_pp": unified_summaries["ARCH-05"]["delta_l2_vs_fp32_pp"],
            "arch04_arch05_3_seeds_completed": True,
            "physical_hardware_executed": False,
        },
        "stage_b_arch04_arch05_summary": stage_b_report["gate_p4_hv2_summary"],
        "architecture_summaries": unified_summaries,
        "per_seed_runs": unified_per_seed_runs,
        "provenance": build_phase4_provenance(
            experiment_id="HV-04,HV-05",
            architecture_id="ARCH-01,ARCH-01-ZOH,ARCH-02,ARCH-02-ZOH-QAT,ARCH-04,ARCH-05",
            training_seed=seeds,
            precision_contract="FP32 (ARCH-04) & INT8w/(INT16s SpiNNaker2 & 24-bit Loihi 2) NON_SPIKING_EMULATOR (ARCH-05)",
            repo_root=_REPO_ROOT,
        ),
    }

    unified_p = out_dir / "hv04_hv05_full_deployment_report.json"
    unified_p.write_text(json.dumps(unified_report, indent=2), encoding="utf-8")

    # Build WP1.2 experiment manifest
    ckpt_records = []
    for seed in seeds:
        ckpt_p = Path(f"results/phase-3/raw/wp2_shd/sigma_delta_k64/time_conditioned_s5/seed_{seed}/checkpoints/best_model.pt")
        ckpt_records.append(
            {
                "seed": seed,
                "checkpoint_path": str(ckpt_p).replace("\\", "/"),
                "checkpoint_sha256": sha256_file(ckpt_p),
            }
        )

    manifest = {
        "work_package": "WP1.2",
        "phase": "phase-4.1",
        "wave": "wave-1",
        "title": "ARCH-04 and ARCH-05 Deployment Evaluation for TimeConditionedS5",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": get_git_metadata(_REPO_ROOT),
        "hardware": get_hardware_metadata(),
        "packages": get_package_versions(),
        "architectures": {
            "ARCH-04": {
                "backbone": "TimeConditionedS5",
                "discretization": "zoh",
                "d_model": 128,
                "state_dim": 64,
                "num_layers": 2,
                "parameter_count": 225300,
                "tokenizer": "sigma_delta (K=64, binary, threshold=114.1015625)",
                "quantization_mode": "fp32",
                "implementation_classification": "REFERENCE_FP32",
                "evidence_level": "1_reference_fp32_evaluation",
            },
            "ARCH-05": {
                "backbone": "TimeConditionedS5",
                "discretization": "zoh",
                "d_model": 128,
                "state_dim": 64,
                "num_layers": 2,
                "parameter_count": 225300,
                "tokenizer": "sigma_delta (K=64, binary, threshold=114.1015625)",
                "quantization_mode": "ptq_int8w_int16s_and_24bit_non_spiking_emulator",
                "numerical_representation": {
                    "integer_weights": "INT8 symmetric (encoder, B, C, D, mix, classifier)",
                    "integer_recurrent_states": "INT16 (SpiNNaker2) / 24-bit (Loihi 2 software contract)",
                    "quantized_coefficients": "log1p_lut@256 (16-bit Q0.15), ZOH b_scale (16-bit), GLU sigmoid (lut_256 / pwl_16seg)",
                    "floating_point_activations": "continuous float64 GELU activations + residual stream (no spiking reset or binary restriction)",
                    "layernorm": "fixed_point_int32 (SpiNNaker2) / fp32_offload (Loihi 2)",
                },
                "implementation_classification": "NON_SPIKING_EMULATOR",
                "evidence_level": "3_software_deployment_emulation",
            },
        },
        "seeds": seeds,
        "dataset_splits": {
            "dataset": "SHD",
            "representation_mode": "raw_events",
            "split_policy": "official_speaker_heldout_test_val_stratified_s42",
            "train_samples": 7340,
            "validation_samples": 816,
            "test_samples": 2264,
            "calibration_split": "validation_only (N=816, zero test samples)",
        },
        "checkpoints": ckpt_records,
        "execution": {
            "orchestrator_script": "scripts/phase4_1/run_wp1_2_arch04_arch05.py",
            "stage_b_script": "scripts/phase4/validate_fixed_point_luts.py",
            "stage_d_script": "scripts/phase4/map_full_model.py",
            "command": ".\\.venv\\Scripts\\python.exe scripts/phase4_1/run_wp1_2_arch04_arch05.py",
        },
        "output_artifacts": {
            "unified_deployment_report_json": "results/phase-4.1/WP1.2/hv04_hv05_full_deployment_report.json",
            "stage_b_report_json": "results/phase-4.1/WP1.2/stage_b_arch04_arch05_report.json",
            "stage_d_raw_json": "results/phase-4.1/WP1.2/stage_d_arch04_arch05_raw.json",
            "evaluation_report_md": "results/phase-4.1/WP1.2/wp1.2_deployment_report.md",
            "implementation_summary_md": "results/phase-4.1/WP1.2/wp1.2_implementation_summary.md",
            "test_evidence_json": "results/phase-4.1/WP1.2/wp1.2_test_evidence.json",
            "manifest_json": "results/phase-4.1/WP1.2/wp1.2_manifest.json",
            "per_seed_dir": "results/phase-4.1/WP1.2/per_seed/",
            "phase4_1_doc_md": "docs/phase-4.1/wp1-2-arch04-arch05-deployment.md",
        },
    }
    manifest_p = out_dir / "wp1.2_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[WP1.2] Saved unified report {unified_p} and manifest {manifest_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
