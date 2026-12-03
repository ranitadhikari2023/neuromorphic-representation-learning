"""SpiNNaker2 platform probe: py-spinnaker2/Brian2 check, ARM M4F C kernel, and core partition audit."""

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
from neuromorphic_learning.evaluation.phase4.partitioning import partition_for_spinnaker2  # noqa: E402
from neuromorphic_learning.evaluation.phase4.platform_adapter import (  # noqa: E402
    HardwarePlatformAdapter,
    check_nir_spiking_subgraph,
)
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="SpiNNaker2 SDK, C-kernel, and ARM M4F partition probe.")
    parser.add_argument(
        "--checkpoint",
        default="results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/checkpoints/best_model.pt",
    )
    parser.add_argument("--out-dir", default="results/phase-4/spinnaker2/simulation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phys_dir = Path("results/phase-4/spinnaker2/physical")
    phys_dir.mkdir(parents=True, exist_ok=True)

    adapter = HardwarePlatformAdapter("spinnaker2")
    sdk = adapter.check_sdk_status()

    model, _, ver = load_and_verify_checkpoint(args.checkpoint, expected_budget=64, expected_graded_bits=8)
    mem = estimate_detailed_hardware_memory(model, weight_bits=8, state_bits=16, decay_lut_entries=256)
    part_hw_exp = partition_for_spinnaker2(model, use_hw_exp_unit=True)
    part_lut = partition_for_spinnaker2(model, use_hw_exp_unit=False, decay_lut_entries=256)
    nir_audit = check_nir_spiking_subgraph(model, input_dim=700)
    c_kernel = adapter.write_spinnaker2_kernel_artifact(out_dir / "var_dt_ssm_spinnaker2_kernel.c")

    sim_report = {
        "platform": "spinnaker2",
        "tier": "tier_2_3_static_and_sdk_probe",
        "sdk_status": sdk,
        "checkpoint_verification": ver,
        "memory_breakdown": mem,
        "partition_with_hw_exp_unit": part_hw_exp,
        "partition_with_256_lut": part_lut,
        "nir_bridge_audit": nir_audit,
        "generated_arm_c_kernel": str(c_kernel),
        "compiler_status": "BLOCKED_CONTAINER_NOT_PROVISIONED" if not sdk["hardware_sdk_available"] else "READY",
        "provenance": build_phase4_provenance(
            experiment_id="HV-02",
            architecture_id="ARCH-01",
            checkpoint_path=args.checkpoint,
            precision_contract="INT8w/INT16s",
            repo_root=_REPO_ROOT,
        ),
    }
    (out_dir / "spinnaker2_probe_diagnostics.json").write_text(json.dumps(sim_report, indent=2), encoding="utf-8")

    phys_blocker = {
        "platform": "spinnaker2",
        "tier": "tier_4_5_physical_silicon",
        "status": "BLOCKED_REQUIRES_HARDWARE_ACCESS",
        "reason": "Physical SpiNNaker2 board / SpiNNcloud allocation and spinnaker2_network_config.yml are not provisioned.",
    }
    (phys_dir / "physical_access_status.json").write_text(json.dumps(phys_blocker, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "spinnaker2_sim_sdk": sdk["simulator_sdk_available"],
                "cores_with_exp_unit": part_hw_exp["total_cores_allocated"],
                "lpddr4_spill": part_hw_exp["requires_lpddr4_spill"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
