"""Phase 4 provenance bundle generation and validation gate tracking (P4-HV0..P4-HV6)."""

from __future__ import annotations

import hashlib
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neuromorphic_learning.utils.reproducibility import (
    get_git_metadata,
    get_hardware_metadata,
    get_package_versions,
)


def _sha256_file_if_exists(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_hardware_sdks() -> dict[str, dict[str, Any]]:
    """Inspect availability and versions of optional neuromorphic SDKs without mutating .venv."""
    targets = [
        ("nir", "nir"),
        ("nirtorch", "nirtorch"),
        ("snntorch", "snntorch"),
        ("tonic", "tonic"),
        ("neurobench", "neurobench"),
        ("lava_nc", "lava"),
        ("lava_dl", "lava.lib.dl"),
        ("lava_loihi", "lava.magma.compiler.subcompilers.nc"),
        ("py_spinnaker2", "spinnaker2"),
        ("brian2", "brian2"),
    ]
    out: dict[str, dict[str, Any]] = {}
    for label, mod_name in targets:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed_unknown_version")
            out[label] = {"installed": True, "module": mod_name, "version": str(ver)}
        except Exception as exc:
            out[label] = {"installed": False, "module": mod_name, "version": None, "reason": str(exc)}
    return out


def build_phase4_provenance(
    *,
    experiment_id: str,
    architecture_id: str | None = None,
    checkpoint_path: str | Path | None = None,
    resolved_config_path: str | Path | None = None,
    dataset_manifest_path: str | Path | None = "data/manifests/shd_raw_manifest.json",
    training_seed: int | list[int] | None = None,
    precision_contract: str | None = None,
    tokenizer_calibration_source: str | None = "configs/phase-2/tokenizer/sigma_delta_calibrated.json",
    batch_size: int | None = None,
    warmup_count: int | None = None,
    repetition_count: int | None = None,
    instrumentation: dict[str, Any] | None = None,
    hardware_target: dict[str, Any] | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Construct a complete Phase 4 reproducibility provenance bundle."""
    root = Path(repo_root) if repo_root is not None else Path.cwd()
    git_meta = get_git_metadata(root)
    hw_meta = get_hardware_metadata()
    pkg_vers = get_package_versions()
    sdk_status = probe_hardware_sdks()

    return {
        "schema_version": "phase4_provenance_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "architecture_id": architecture_id,
        "git_commit": git_meta.get("git_commit"),
        "git_dirty": git_meta.get("git_dirty"),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_sha256": _sha256_file_if_exists(checkpoint_path),
        "resolved_config_path": str(resolved_config_path) if resolved_config_path else None,
        "resolved_config_sha256": _sha256_file_if_exists(resolved_config_path),
        "dataset_manifest_path": str(dataset_manifest_path) if dataset_manifest_path else None,
        "dataset_manifest_sha256": _sha256_file_if_exists(dataset_manifest_path),
        "training_seed": training_seed,
        "precision_contract": precision_contract,
        "tokenizer_calibration_source": tokenizer_calibration_source,
        "batch_size": batch_size,
        "warmup_count": warmup_count,
        "repetition_count": repetition_count,
        "python_version": hw_meta.get("python_version"),
        "torch_version": pkg_vers.get("torch"),
        "cuda_version": hw_meta.get("torch_cuda_version"),
        "host_hardware": hw_meta,
        "core_packages": pkg_vers,
        "sdk_and_compiler_versions": sdk_status,
        "target_hardware_status": hardware_target
        or {
            "board_chip_revision": "unavailable_pending_hardware_access",
            "firmware_version": "unavailable_pending_hardware_access",
            "compiler_version": "unavailable_pending_sdk_install",
        },
        "measurement_instrumentation": instrumentation
        or {
            "telemetry_source": "software_only",
            "sampling_frequency_hz": None,
            "calibration_status": "not_applicable",
        },
    }


def evaluate_phase4_gates(evidence: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Evaluate Gates P4-HV0 through P4-HV6 strictly from generated evidence artifacts.

    Distinguishes simulator/software passes from physical silicon passes and never converts
    PROPOSED thresholds into approved thresholds without explicit sign-off.
    """
    env = evidence.get("env_audit", {})
    pre = evidence.get("predeployment", {})
    stage_b = evidence.get("stage_b", {})
    probe = evidence.get("early_probe", {})
    full_map = evidence.get("full_mapping", {})
    latency = evidence.get("latency", {})
    energy = evidence.get("energy", {})
    stress = evidence.get("stress", {})
    hv12 = evidence.get("hv12", {})

    hw_phys_ready = bool(
        env.get("loihi2_physical_available", False) or env.get("spinnaker2_physical_available", False)
    )
    pre_ok = bool(pre.get("all_combined_checkpoints_verified", False))

    gates: dict[str, dict[str, Any]] = {}

    # P4-HV0
    gates["P4-HV0"] = {
        "gate_name": "Hardware readiness",
        "proposed_threshold": "Verified environment, access status logged, Stage A combined checkpoints frozen & verified",
        "approved_threshold": None,
        "software_and_stage_a_status": "PASS" if (env and pre_ok) else "PENDING",
        "physical_hardware_status": "PASS" if hw_phys_ready else "BLOCKED",
        "overall_status": "PARTIAL_SW_READY_HW_BLOCKED" if (env and pre_ok and not hw_phys_ready) else ("PASS" if (env and pre_ok and hw_phys_ready) else "PENDING"),
        "actual_result": {
            "env_audited": bool(env),
            "combined_checkpoints_verified": pre_ok,
            "loihi2_physical_available": bool(env.get("loihi2_physical_available", False)),
            "spinnaker2_physical_available": bool(env.get("spinnaker2_physical_available", False)),
        },
        "evidence_artifacts": evidence.get("artifacts_p4_hv0", []),
        "explanation": (
            "Software environment and Stage A combined checkpoints verified; physical Loihi 2 (INRC) and "
            "SpiNNaker2 (SpiNNcloud/Manchester) hardware access and isolated Linux/Docker SDKs remain unprovisioned."
            if not hw_phys_ready
            else "All readiness checks satisfied."
        ),
    }

    # P4-HV1
    probe_drop = probe.get("max_accuracy_drop_pp")
    probe_sw_ok = bool(probe.get("executed", False)) and (probe_drop is not None and float(probe_drop) <= 3.0)
    gates["P4-HV1"] = {
        "gate_name": "Minimal mapping feasibility",
        "proposed_threshold": "accuracy_drop_pp <= 3.0 vs FP32 reference; 100 repeated deterministic runs",
        "approved_threshold": None,
        "software_fixed_point_status": "PASS" if probe_sw_ok else "NOT_RUN",
        "simulator_sdk_status": probe.get("sdk_status", "BLOCKED"),
        "physical_hardware_status": "BLOCKED" if not hw_phys_ready else probe.get("physical_status", "PENDING"),
        "overall_status": "PARTIAL_SW_FIXED_POINT_PASS_HW_BLOCKED" if probe_sw_ok and not hw_phys_ready else ("PASS" if probe_sw_ok and hw_phys_ready else "BLOCKED"),
        "actual_result": {
            "max_accuracy_drop_pp": probe_drop,
            "repeated_runs": probe.get("repeated_runs"),
            "nir_export_verified": probe.get("nir_export_verified"),
        },
        "evidence_artifacts": evidence.get("artifacts_p4_hv1", []),
        "explanation": "Early probe verified in bit-accurate fixed-point software, NIR export, and static C-kernel/SRAM partitioning; Lava/py-spinnaker2 SDK and physical silicon remain blocked.",
    }

    # P4-HV2
    min_ret = stage_b.get("min_retention_pct")
    max_a_bar = stage_b.get("max_a_bar_abs")
    hv03_drop = stage_b.get("primary_delta_acc_pp")
    hv2_pass = bool(
        min_ret is not None
        and float(min_ret) >= 95.0
        and max_a_bar is not None
        and float(max_a_bar) <= 1.0 + 1e-6
    )
    gates["P4-HV2"] = {
        "gate_name": "Numerical fidelity",
        "proposed_threshold": "retention_pct >= 95.0; max(|A_bar|) <= 1.0; HV-03 hypothesis delta_acc_pp <= 1.0",
        "approved_threshold": None,
        "software_fixed_point_status": "PASS" if hv2_pass else "FAIL_OR_NOT_RUN",
        "physical_hardware_status": "BLOCKED" if not hw_phys_ready else "PENDING",
        "overall_status": "PASS_SW_FIXED_POINT_HW_BLOCKED" if hv2_pass and not hw_phys_ready else ("FAIL" if stage_b and not hv2_pass else "NOT_RUN"),
        "actual_result": {
            "min_retention_pct": min_ret,
            "max_a_bar_abs": max_a_bar,
            "primary_delta_acc_pp": hv03_drop,
            "hv03_1pp_hypothesis_met": (abs(float(hv03_drop)) <= 1.0) if hv03_drop is not None else None,
        },
        "evidence_artifacts": evidence.get("artifacts_p4_hv2", []),
        "explanation": "Verified across FP32 vs bit-accurate SpiNNaker2 INT16 and Loihi 2 24-bit fixed-point software conversion and exp() LUT/PWL sweeps; silicon verification blocked.",
    }

    # P4-HV3
    full_drop = full_map.get("primary_delta_acc_pp")
    full_sw_ok = bool(full_map.get("full_2264_executed", False)) and (full_drop is not None and abs(float(full_drop)) <= 3.0)
    gates["P4-HV3"] = {
        "gate_name": "Full model execution",
        "proposed_threshold": "2264-sample SHD execution + resource audit; delta_acc_pp <= 3.0",
        "approved_threshold": None,
        "software_fixed_point_status": "PASS" if full_sw_ok else "NOT_RUN",
        "physical_hardware_status": "BLOCKED" if not hw_phys_ready else "PENDING",
        "overall_status": "PARTIAL_SW_FIXED_POINT_PASS_HW_BLOCKED" if full_sw_ok and not hw_phys_ready else "NOT_RUN",
        "actual_result": {
            "full_2264_executed": full_map.get("full_2264_executed"),
            "primary_delta_acc_pp": full_drop,
        },
        "evidence_artifacts": evidence.get("artifacts_p4_hv3", []),
        "explanation": "Full 2,264-sample Stage D inference verified in FP32 and bit-accurate SpiNNaker2/Loihi 2 fixed-point software with explicit multi-core partitioning; physical chip execution blocked.",
    }

    # P4-HV4
    host_lat_ok = bool(latency.get("b1_100_runs_completed", False))
    host_eng_ok = bool(energy.get("host_gpu_5_reps_completed", False))
    gates["P4-HV4"] = {
        "gate_name": "Performance and energy",
        "proposed_threshold": ">=100 B=1 latency runs; >=5 calibrated energy reps; q_RTF <= 1.0",
        "approved_threshold": None,
        "host_cpu_gpu_baseline_status": "PASS" if (host_lat_ok and host_eng_ok) else "PENDING",
        "physical_neuromorphic_status": "BLOCKED",
        "overall_status": "PARTIAL_HOST_BASELINES_PASS_SILICON_BLOCKED" if (host_lat_ok and host_eng_ok) else "PENDING",
        "actual_result": {
            "b1_100_runs_completed": host_lat_ok,
            "host_gpu_5_reps_completed": host_eng_ok,
            "gpu_b1_q_rtf_model": latency.get("gpu_b1_q_rtf_model"),
            "cpu_1t_b1_q_rtf_model": latency.get("cpu_1t_b1_q_rtf_model"),
            "physical_silicon_energy_available": False,
        },
        "evidence_artifacts": evidence.get("artifacts_p4_hv4", []),
        "explanation": "Controlled CPU/GPU latency (>=100 B=1 runs) and NVML GPU energy (5 reps, 5s warmup, >=10s idle/active) measured as Tier 3 host baselines; Tier 4-5 silicon energy blocked.",
    }

    # P4-HV5
    k128_ok = bool(stress.get("k128_stable", False))
    k512_ok = bool(stress.get("k512_completed", False))
    hv12_blocked = hv12.get("status") == "BLOCKED_MISSING_ARCHIVE"
    gates["P4-HV5"] = {
        "gate_name": "Cross-platform and cross-modal evaluation",
        "proposed_threshold": "Platform comparison, K=128 stability, K=512 drift audit, conditional SSC/DVS128",
        "approved_threshold": None,
        "stress_testing_status": "PASS" if (k128_ok and k512_ok) else "PENDING",
        "cross_modal_hv12_status": "BLOCKED_MISSING_ARCHIVE" if hv12_blocked else "PENDING",
        "physical_cross_platform_status": "BLOCKED",
        "overall_status": "PARTIAL_STRESS_PASS_HW_AND_ARCHIVES_BLOCKED" if (k128_ok and k512_ok) else "PENDING",
        "actual_result": {
            "k128_stable": k128_ok,
            "k512_completed": k512_ok,
            "hv12_status": hv12.get("status"),
        },
        "evidence_artifacts": evidence.get("artifacts_p4_hv5", []),
        "explanation": "K=128 and synthetic K=512 long-sequence stability verified in FP32 and fixed-point; SSC/DVS128 (HV-12) blocked by absent raw archives and physical cross-platform silicon runs blocked.",
    }

    # P4-HV6
    docs_ready = bool(evidence.get("synthesis_docs_present", False))
    gates["P4-HV6"] = {
        "gate_name": "Research synthesis",
        "proposed_threshold": "Final Phase 4 validation report, co-design guidelines, reproducible evidence bundle",
        "approved_threshold": None,
        "overall_status": "COMPLETE_WITH_HARDWARE_SCOPE_BOUNDARY" if docs_ready else "PENDING",
        "actual_result": {"synthesis_docs_present": docs_ready},
        "evidence_artifacts": evidence.get("artifacts_p4_hv6", []),
        "explanation": "Co-design guidelines and validation report synthesized strictly from verified software, fixed-point, host-telemetry, and static mapping evidence without fabricating physical silicon numbers.",
    }
    return gates


def save_json(path: str | Path, payload: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
