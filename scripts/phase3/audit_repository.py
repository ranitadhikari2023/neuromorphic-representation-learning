"""WP0 Repository, Phase 2 Checkpoint, and Environment Audit Script for Phase 3."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from neuromorphic_learning.utils.reproducibility import (
    get_git_metadata,
    get_hardware_metadata,
    get_package_versions,
)


def audit_phase2_checkpoints(repo_root: Path) -> dict[str, Any]:
    """Inventory Phase 1 and Phase 2 checkpoints and verify completeness."""
    exp_dir = repo_root / "experiments"
    p1_ckpts = sorted(str(p.relative_to(repo_root)).replace("\\", "/") for p in (exp_dir / "phase-1").rglob("best_model.pt")) if (exp_dir / "phase-1").exists() else []
    p2_ckpts = sorted(str(p.relative_to(repo_root)).replace("\\", "/") for p in (exp_dir / "phase-2").rglob("best_model.pt")) if (exp_dir / "phase-2").exists() else []

    status_audit_path = repo_root / "results/phase-2/experiment_status_audit.json"
    p2_status_entries: list[dict[str, Any]] = []
    if status_audit_path.is_file():
        p2_status_entries = json.loads(status_audit_path.read_text(encoding="utf-8"))

    required_phase2_anchors = {
        "sigma_delta_k16_s42": "experiments/phase-2/sigma_delta_ssm/budget_16/seed_42/checkpoints/best_model.pt",
        "sigma_delta_k16_s43": "experiments/phase-2/sigma_delta_ssm/budget_16/seed_43/checkpoints/best_model.pt",
        "sigma_delta_k16_s44": "experiments/phase-2/sigma_delta_ssm/budget_16/seed_44/checkpoints/best_model.pt",
        "sigma_delta_k64_s42": "experiments/phase-2/sigma_delta_ssm/budget_64/seed_42/checkpoints/best_model.pt",
        "sigma_delta_k100_s42": "experiments/phase-2/sigma_delta_ssm/budget_100/seed_42/checkpoints/best_model.pt",
        "sigma_delta_k100_s43": "experiments/phase-2/sigma_delta_ssm/budget_100/seed_43/checkpoints/best_model.pt",
        "sigma_delta_k100_s44": "experiments/phase-2/sigma_delta_ssm/budget_100/seed_44/checkpoints/best_model.pt",
        "alif_k64_s42": "experiments/phase-2/alif_ssm/budget_64/seed_42/checkpoints/best_model.pt",
        "alif_k64_s43": "experiments/phase-2/alif_ssm/budget_64/seed_43/checkpoints/best_model.pt",
        "alif_k64_s44": "experiments/phase-2/alif_ssm/budget_64/seed_44/checkpoints/best_model.pt",
        "alif_k100_s42": "experiments/phase-2/alif_ssm/budget_100/seed_42/checkpoints/best_model.pt",
        "graded_sd_8bit_k64_s42": "experiments/phase-2/graded_sigma_delta_8bit_ssm/budget_64/seed_42/checkpoints/best_model.pt",
        "graded_alif_8bit_k64_s42": "experiments/phase-2/graded_alif_8bit_ssm/budget_64/seed_42/checkpoints/best_model.pt",
    }
    anchor_status = {
        k: (repo_root / rel).is_file() for k, rel in required_phase2_anchors.items()
    }

    deferred_phase2 = {
        "alif_k100_s43": (repo_root / "experiments/phase-2/alif_ssm/budget_100/seed_43/checkpoints/best_model.pt").is_file(),
        "alif_k100_s44": (repo_root / "experiments/phase-2/alif_ssm/budget_100/seed_44/checkpoints/best_model.pt").is_file(),
        "graded_alif_8bit_k64_s43": (repo_root / "experiments/phase-2/graded_alif_8bit_ssm/budget_64/seed_43/checkpoints/best_model.pt").is_file(),
        "graded_alif_8bit_k64_s44": (repo_root / "experiments/phase-2/graded_alif_8bit_ssm/budget_64/seed_44/checkpoints/best_model.pt").is_file(),
    }

    return {
        "phase1_checkpoint_count": len(p1_ckpts),
        "phase2_checkpoint_count": len(p2_ckpts),
        "phase2_status_audit_count": len(p2_status_entries),
        "required_phase2_anchors": anchor_status,
        "all_required_anchors_present": all(anchor_status.values()),
        "deferred_phase2_cells_present": deferred_phase2,
        "phase2_checkpoints": p2_ckpts,
    }


def audit_datasets(repo_root: Path) -> dict[str, Any]:
    """Verify SHD raw CSR cache, manifest, and SSC/DVS128 archive availability."""
    shd_manifest = repo_root / "data/manifests/shd_raw_manifest.json"
    shd_csr_train = repo_root / "data/processed/shd_raw_events_csr/shd_train_raw.pt"
    shd_csr_test = repo_root / "data/processed/shd_raw_events_csr/shd_test_raw.pt"
    ssc_dir = repo_root / "data/raw/SSC"
    dvs_dir = repo_root / "data/raw/DVSGesture"
    return {
        "shd_raw_manifest_exists": shd_manifest.is_file(),
        "shd_csr_train_exists": shd_csr_train.is_file(),
        "shd_csr_train_bytes": shd_csr_train.stat().st_size if shd_csr_train.is_file() else 0,
        "shd_csr_test_exists": shd_csr_test.is_file(),
        "shd_csr_test_bytes": shd_csr_test.stat().st_size if shd_csr_test.is_file() else 0,
        "ssc_raw_archive_present": ssc_dir.exists() and any(ssc_dir.iterdir()),
        "dvs_gesture_raw_archive_present": dvs_dir.exists() and any(dvs_dir.iterdir()),
    }


def audit_mlflow(repo_root: Path) -> dict[str, Any]:
    """Check local MLflow file store health."""
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow

    uri = f"file:///{str(repo_root / 'mlruns').replace(chr(92), '/')}"
    mlflow.set_tracking_uri(uri)
    exps = mlflow.search_experiments()
    runs = mlflow.search_runs(experiment_ids=[e.experiment_id for e in exps])
    phase_counts = (
        {str(k): int(v) for k, v in runs["tags.phase"].value_counts(dropna=False).to_dict().items()}
        if "tags.phase" in runs.columns
        else {}
    )
    return {
        "tracking_uri": uri,
        "experiments": [{"name": e.name, "id": e.experiment_id} for e in exps],
        "total_runs": int(len(runs)),
        "runs_by_phase_tag": phase_counts,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(repo_root),
        "python_executable": sys.executable,
        "git": get_git_metadata(repo_root),
        "hardware": get_hardware_metadata(),
        "packages": get_package_versions(),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "checkpoints": audit_phase2_checkpoints(repo_root),
        "datasets": audit_datasets(repo_root),
        "mlflow": audit_mlflow(repo_root),
    }

    # Check optional hardware SDKs without failing
    opt_pkgs: dict[str, str] = {}
    for mod in ("brian2", "spinnaker2", "lava"):
        try:
            __import__(mod)
            opt_pkgs[mod] = "installed"
        except ImportError:
            opt_pkgs[mod] = "not_installed"
    report["hardware_sdks"] = opt_pkgs

    # Check ruff binary availability
    ruff_exe = Path(sys.executable).parent / "ruff.exe"
    if ruff_exe.is_file():
        proc = subprocess.run([str(ruff_exe), "--version"], capture_output=True, text=True, check=False)
        report["ruff_version"] = proc.stdout.strip()
    else:
        report["ruff_version"] = "not_found"

    out_path = repo_root / "results/phase-3/manifests/wp0_audit_snapshot.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
