"""Loihi 2 platform probe: Lava SDK inspection, NeuroCore partition audit, and blocker report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    load_and_verify_checkpoint,
)
from neuromorphic_learning.evaluation.phase4.memory_estimator import (  # noqa: E402
    estimate_detailed_hardware_memory,
)
from neuromorphic_learning.evaluation.phase4.partitioning import partition_for_loihi2  # noqa: E402
from neuromorphic_learning.evaluation.phase4.platform_adapter import (  # noqa: E402
    HardwarePlatformAdapter,
    check_nir_spiking_subgraph,
)
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Loihi 2 SDK, partition, and NIR readiness probe.")
    parser.add_argument(
        "--checkpoint",
        default="results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/checkpoints/best_model.pt",
    )
    parser.add_argument("--out-dir", default="results/phase-4/loihi2/simulation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phys_dir = Path("results/phase-4/loihi2/physical")
    phys_dir.mkdir(parents=True, exist_ok=True)

    adapter = HardwarePlatformAdapter("loihi2")
    sdk = adapter.check_sdk_status()

    model, _, ver = load_and_verify_checkpoint(args.checkpoint, expected_budget=64, expected_graded_bits=8)
    mem = estimate_detailed_hardware_memory(model, weight_bits=8, state_bits=24, decay_lut_entries=256)
    part = partition_for_loihi2(model, decay_lut_entries=256)
    nir_audit = check_nir_spiking_subgraph(model, input_dim=700)

    sim_report = {
        "platform": "loihi2",
        "tier": "tier_2_3_static_and_sdk_probe",
        "sdk_status": sdk,
        "checkpoint_verification": ver,
        "memory_breakdown": mem,
        "neurocore_partition": part,
        "nir_bridge_audit": nir_audit,
        "compiler_status": "BLOCKED_SDK_ABSENT" if not sdk["hardware_sdk_available"] else "READY",
        "provenance": build_phase4_provenance(
            experiment_id="HV-02",
            architecture_id="ARCH-01",
            checkpoint_path=args.checkpoint,
            precision_contract="INT8w/24-bit compartment",
            repo_root=_REPO_ROOT,
        ),
    }
    (out_dir / "loihi2_probe_diagnostics.json").write_text(json.dumps(sim_report, indent=2), encoding="utf-8")

    phys_blocker = {
        "platform": "loihi2",
        "tier": "tier_4_5_physical_silicon",
        "status": "BLOCKED_REQUIRES_HARDWARE_ACCESS",
        "reason": "Intel INRC membership and lava-loihi SDK are not provisioned.",
    }
    (phys_dir / "physical_access_status.json").write_text(json.dumps(phys_blocker, indent=2), encoding="utf-8")
    print(json.dumps({"loihi2_sim_sdk": sdk["simulator_sdk_available"], "neurocores_est": part["total_neurocores_allocated"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
