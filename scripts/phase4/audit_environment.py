"""WP4.0 / HV-01 Hardware, SDK, and Execution Environment Audit Script."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402

from neuromorphic_learning.evaluation.phase4.energy_benchmark import (  # noqa: E402
    query_nvidia_smi_power_watts,
)
from neuromorphic_learning.evaluation.phase4.provenance import (  # noqa: E402
    build_phase4_provenance,
    probe_hardware_sdks,
)


def _check_cmd(cmd: list[str]) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        return {
            "command": " ".join(cmd),
            "returncode": int(proc.returncode),
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {
            "command": " ".join(cmd),
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 HV-01 environment & hardware readiness audit.")
    parser.add_argument("--out-dir", default="results/phase-4/aggregated")
    args = parser.parse_args()

    sdk_status = probe_hardware_sdks()
    docker_ver = _check_cmd(["docker", "--version"])
    docker_info = _check_cmd(["docker", "info"])
    wsl_status = _check_cmd(["wsl", "--status"])
    wsl_list = _check_cmd(["wsl", "-l", "-v"])
    power_w, temp_c = query_nvidia_smi_power_watts()

    cpu_model = platform.processor() or platform.machine()
    try:
        reg_proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-ItemProperty -Path 'HKLM:\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0').ProcessorNameString",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if reg_proc.returncode == 0 and reg_proc.stdout.strip():
            cpu_model = reg_proc.stdout.strip()
    except Exception:
        pass

    env_audit: dict[str, Any] = {
        "experiment_id": "HV-01",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "platform": platform.platform(),
        },
        "cpu": {
            "model": cpu_model,
            "logical_processors": os.cpu_count(),
        },
        "gpu": {
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_bytes": int(torch.cuda.get_device_properties(0).total_memory)
            if torch.cuda.is_available()
            else 0,
            "idle_power_w": power_w,
            "temperature_c": temp_c,
        },
        "neuromorphic_sdks": sdk_status,
        "host_virtualization_checks": {
            "docker_version": docker_ver,
            "docker_info": docker_info,
            "wsl_status": wsl_status,
            "wsl_list": wsl_list,
        },
        "hardware_access": {
            "loihi2_simulation_ready": bool(sdk_status["lava_nc"]["installed"]),
            "loihi2_physical_available": False,
            "loihi2_access_pathway": "Intel Neuromorphic Research Community (INRC) — NOT REQUESTED / PENDING PI APPROVAL",
            "spinnaker2_simulation_ready": bool(
                sdk_status["py_spinnaker2"]["installed"] or sdk_status["brian2"]["installed"]
            ),
            "spinnaker2_physical_available": False,
            "spinnaker2_access_pathway": "University of Manchester / SpiNNcloud — NOT REQUESTED / PENDING PI COORDINATION",
        },
        "cross_modal_archives": {
            "shd_ready": Path("data/processed/shd_raw_events_csr/shd_test_raw.pt").is_file(),
            "ssc_ready": Path("data/raw/SSC/ssc_test.h5").is_file(),
            "dvs128_ready": Path("data/raw/DVSGesture").exists()
            and any(Path("data/raw/DVSGesture").iterdir()),
        },
        "provenance": build_phase4_provenance(
            experiment_id="HV-01",
            repo_root=_REPO_ROOT,
        ),
    }

    # Write root-level & results-level environment artifacts requested by WP4.0
    Path("env_audit.json").write_text(json.dumps(env_audit, indent=2), encoding="utf-8")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hv01_env_audit.json").write_text(json.dumps(env_audit, indent=2), encoding="utf-8")

    freeze_out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    Path("requirements-lock.txt").write_text(freeze_out, encoding="utf-8")

    req_hw = "\n".join(
        [
            "# Isolated Neuromorphic Hardware & Simulation Toolchain Specification (Phase 4)",
            "# IMPORTANT: Do NOT install into primary Windows .venv; use an isolated Linux/WSL2 venv or Docker container.",
            "#",
            "# --- Open-Source Simulation & Interoperability (Verified in primary .venv) ---",
            "nir==1.0.8",
            "nirtorch==2.6",
            "snntorch==1.0.0",
            "neurobench==2.4.0",
            "#",
            "# --- Intel Loihi 2 Open-Source Simulators (Install in isolated Linux/WSL2 venv) ---",
            "# lava-nc>=0.10.0",
            "# lava-dl>=0.5.0",
            "# Note: lava-loihi requires private Intel INRC membership and Linux x86_64/cloud access.",
            "#",
            "# --- SpiNNaker2 Toolchain & Simulator Fallback (Use official Linux Docker image) ---",
            "# Docker image: spinnaker2/py-spinnaker2 (includes arm-none-eabi-gcc and py-spinnaker2)",
            "# py-spinnaker2>=0.6.0",
            "# brian2>=2.6.0",
            "",
        ]
    )
    Path("requirements-hw.txt").write_text(req_hw, encoding="utf-8")
    print(json.dumps(env_audit["hardware_access"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
