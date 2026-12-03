"""WP4.8 Results Aggregator and Phase 4 Validation Gate Evaluator (P4-HV0..P4-HV6)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuromorphic_learning.evaluation.phase4.provenance import (  # noqa: E402
    build_phase4_provenance,
    evaluate_phase4_gates,
)


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Phase 4 evidence and evaluate P4-HV0..P4-HV6 gates.")
    parser.add_argument("--out-dir", default="results/phase-4/aggregated")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_audit = _load_json_if_exists(Path("env_audit.json"))
    pre_manifest = _load_json_if_exists(Path("results/phase-4/predeployment/stage_a_manifest.json"))
    hv11 = _load_json_if_exists(Path("results/phase-4/baselines/cpu_gpu_reference_report.json"))
    stage_b = _load_json_if_exists(out_dir / "stage_b_fidelity_report.json")
    probe = _load_json_if_exists(Path("results/phase-4/probes/hv02_early_probe_report.json"))
    full_map = _load_json_if_exists(out_dir / "hv04_hv05_full_deployment_report.json")
    latency = _load_json_if_exists(out_dir / "hv08_latency_report.json")
    energy = _load_json_if_exists(out_dir / "hv09_energy_report.json")
    stress = _load_json_if_exists(out_dir / "hv10_hv12_stress_report.json")

    probe_max_drop = None
    if probe.get("probe_results"):
        drops = []
        for pr in probe["probe_results"]:
            for pe in pr.get("platform_fixed_point_evals", {}).values():
                drops.append(abs(float(pe["fidelity"]["delta_accuracy_pp"])))
        probe_max_drop = max(drops) if drops else None

    lat_b1_ok = bool(latency.get("results")) and all(
        r["b1"]["T_model"]["count"] >= 100 for r in latency.get("results", [])
    )
    gpu_k64_row = next(
        (r for r in latency.get("results", []) if "ARCH-01" in r["workload"] and r["device"] == "cuda"),
        None,
    )
    cpu1_k64_row = next(
        (r for r in latency.get("results", []) if "ARCH-01" in r["workload"] and r["device"] == "cpu" and r["cpu_threads"] == 1),
        None,
    )

    eng_ok = bool(energy.get("results")) and all(
        r.get("tier_3_host_gpu_telemetry", {}).get("repetitions", 0) >= 5
        for r in energy.get("results", [])
    )

    k128_ok = bool(
        stress.get("hv10_shd_k128_stress", {}).get("results", {}).get("spinnaker2_int16", {}).get("contraction_satisfied", False)
    )
    k512_ok = bool(stress.get("hv10_synthetic_k512_stress"))

    evidence_summary = {
        "env_audit": {
            "loihi2_physical_available": env_audit.get("hardware_access", {}).get("loihi2_physical_available", False),
            "spinnaker2_physical_available": env_audit.get("hardware_access", {}).get("spinnaker2_physical_available", False),
        },
        "predeployment": {
            "all_combined_checkpoints_verified": pre_manifest.get("arch01_combined_summary", {}).get(
                "all_combined_checkpoints_verified", False
            )
        },
        "stage_b": {
            "min_retention_pct": stage_b.get("gate_p4_hv2_summary", {}).get("min_retention_pct_passing_contracts"),
            "max_a_bar_abs": stage_b.get("gate_p4_hv2_summary", {}).get("max_a_bar_abs"),
            "primary_delta_acc_pp": stage_b.get("gate_p4_hv2_summary", {}).get("primary_spinnaker2_delta_acc_pp"),
        },
        "early_probe": {
            "executed": bool(probe),
            "max_accuracy_drop_pp": probe_max_drop,
            "repeated_runs": probe.get("repeated_runs_per_variant"),
            "nir_export_verified": all(
                r.get("nir_audit", {}).get("available", False) for r in probe.get("probe_results", [])
            ) if probe else False,
            "sdk_status": "BLOCKED_SDK_ABSENT",
        },
        "full_mapping": {
            "full_2264_executed": full_map.get("gate_p4_hv3_summary", {}).get("full_2264_executed", False),
            "primary_delta_acc_pp": full_map.get("gate_p4_hv3_summary", {}).get("primary_arch01_sp2_delta_pp"),
        },
        "latency": {
            "b1_100_runs_completed": lat_b1_ok,
            "gpu_b1_q_rtf_model": gpu_k64_row["b1"]["q_RTF_model_median"] if gpu_k64_row else None,
            "cpu_1t_b1_q_rtf_model": cpu1_k64_row["b1"]["q_RTF_model_median"] if cpu1_k64_row else None,
        },
        "energy": {"host_gpu_5_reps_completed": eng_ok},
        "stress": {"k128_stable": k128_ok, "k512_completed": k512_ok},
        "hv12": stress.get("hv12_cross_modal_status", {"status": "BLOCKED_MISSING_ARCHIVE"}),
        "synthesis_docs_present": (
            Path("docs/phase-4/phase-4-hardware-validation-report.md").is_file()
            and Path("docs/phase-4/algorithm-hardware-codesign-guidelines.md").is_file()
        ),
        "artifacts_p4_hv0": ["env_audit.json", "results/phase-4/predeployment/stage_a_manifest.json"],
        "artifacts_p4_hv1": ["results/phase-4/probes/hv02_early_probe_report.json", "results/phase-4/loihi2/simulation/loihi2_probe_diagnostics.json", "results/phase-4/spinnaker2/simulation/spinnaker2_probe_diagnostics.json"],
        "artifacts_p4_hv2": ["results/phase-4/aggregated/stage_b_fidelity_report.json"],
        "artifacts_p4_hv3": ["results/phase-4/aggregated/hv04_hv05_full_deployment_report.json"],
        "artifacts_p4_hv4": ["results/phase-4/baselines/cpu_gpu_reference_report.json", "results/phase-4/aggregated/hv08_latency_report.json", "results/phase-4/aggregated/hv09_energy_report.json"],
        "artifacts_p4_hv5": ["results/phase-4/aggregated/hv10_hv12_stress_report.json"],
        "artifacts_p4_hv6": ["docs/phase-4/phase-4-hardware-validation-report.md", "docs/phase-4/algorithm-hardware-codesign-guidelines.md"],
    }

    gates = evaluate_phase4_gates(evidence_summary)
    master = {
        "phase": "phase-4",
        "gate_statuses": gates,
        "experiments_present": {
            "HV-01": bool(env_audit),
            "HV-02": bool(probe),
            "HV-03_HV-06_HV-07": bool(stage_b),
            "HV-04_HV-05": bool(full_map),
            "HV-08": bool(latency),
            "HV-09": bool(energy),
            "HV-10_HV-12": bool(stress),
            "HV-11": bool(hv11),
        },
        "provenance": build_phase4_provenance(
            experiment_id="HV-01..HV-12",
            repo_root=_REPO_ROOT,
        ),
    }

    out_p = out_dir / "phase4_master_summary.json"
    out_p.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(json.dumps({g: v["overall_status"] for g, v in gates.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
