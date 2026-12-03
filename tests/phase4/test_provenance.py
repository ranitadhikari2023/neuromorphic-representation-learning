"""Unit tests for Phase 4 provenance bundles and gate evaluation."""

from __future__ import annotations

import unittest

from neuromorphic_learning.evaluation.phase4.provenance import (
    build_phase4_provenance,
    evaluate_phase4_gates,
)


class TestProvenance(unittest.TestCase):
    """Contract tests for provenance metadata and epistemic gate separation."""

    def test_provenance_contains_required_fields(self) -> None:
        prov = build_phase4_provenance(
            experiment_id="HV-01",
            architecture_id="ARCH-01",
            training_seed=42,
            precision_contract="INT8w/INT16s",
            batch_size=1,
            warmup_count=10,
            repetition_count=100,
        )
        for key in (
            "git_commit",
            "git_dirty",
            "python_version",
            "torch_version",
            "sdk_and_compiler_versions",
            "precision_contract",
            "tokenizer_calibration_source",
        ):
            self.assertIn(key, prov)

    def test_gate_evaluator_separates_software_and_physical_status(self) -> None:
        gates = evaluate_phase4_gates(
            {
                "env_audit": {"loihi2_physical_available": False, "spinnaker2_physical_available": False},
                "predeployment": {"all_combined_checkpoints_verified": True},
                "stage_b": {"min_retention_pct": 99.1, "max_a_bar_abs": 1.0, "primary_delta_acc_pp": -0.4},
                "early_probe": {"executed": True, "max_accuracy_drop_pp": 0.5, "repeated_runs": 100},
                "full_mapping": {"full_2264_executed": True, "primary_delta_acc_pp": -0.4},
                "latency": {"b1_100_runs_completed": True},
                "energy": {"host_gpu_5_reps_completed": True},
                "stress": {"k128_stable": True, "k512_completed": True},
                "hv12": {"status": "BLOCKED_MISSING_ARCHIVE"},
                "synthesis_docs_present": True,
            }
        )
        self.assertEqual(gates["P4-HV0"]["physical_hardware_status"], "BLOCKED")
        self.assertEqual(gates["P4-HV2"]["software_fixed_point_status"], "PASS")
        self.assertEqual(gates["P4-HV4"]["physical_neuromorphic_status"], "BLOCKED")
        self.assertIsNone(gates["P4-HV3"]["approved_threshold"])


if __name__ == "__main__":
    unittest.main()
