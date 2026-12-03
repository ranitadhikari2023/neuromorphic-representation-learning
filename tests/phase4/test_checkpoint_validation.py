"""Unit tests for Phase 4 Stage A checkpoint validation and calibrated threshold loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (
    load_and_verify_checkpoint,
    load_calibrated_sigma_delta,
    sha256_file,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM


class TestCheckpointValidation(unittest.TestCase):
    """Contract tests for checkpoint SHA-256 verification and calibrated threshold loading."""

    def test_load_calibrated_sigma_delta_k64(self) -> None:
        tok, theta, entry = load_calibrated_sigma_delta(budget=64, graded_bits=8)
        self.assertAlmostEqual(theta, 114.1015625, places=6)
        self.assertTrue(tok.is_graded)
        self.assertAlmostEqual(float(entry["calibrated_threshold"]), 114.1015625, places=6)

    def test_load_and_verify_checkpoint_contract(self) -> None:
        torch.manual_seed(42)
        model = VariableDtSpikingSSM(
            input_dim=700,
            d_model=16,
            num_classes=20,
            state_dim=8,
            num_layers=1,
            discretization="dirac",
            output_mode="graded_8bit",
            qat_enabled=True,
        )
        cfg = {
            "reproducibility": {"seed": 42},
            "tokenizer": {"name": "graded_spike", "payload_bits": 8, "target_tokens": 64, "threshold": 71.240234375},
            "model": {
                "architecture": "variable_dt_spiking_ssm",
                "d_model": 16,
                "state_dim": 8,
                "num_layers": 1,
                "discretization": "dirac",
                "output_mode": "graded_8bit",
                "qat_enabled": True,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "best_model.pt"
            torch.save(
                {
                    "epoch": 12,
                    "model_state_dict": model.state_dict(),
                    "best_val_acc": 0.9,
                    "config": cfg,
                    "seed": 42,
                },
                ckpt_path,
            )
            digest = sha256_file(ckpt_path)
            self.assertEqual(len(digest), 64)

            loaded_m, loaded_tok, info = load_and_verify_checkpoint(
                ckpt_path,
                expected_model_overrides={"discretization": "dirac", "output_mode": "graded_8bit", "qat_enabled": True},
                expected_budget=64,
                expected_graded_bits=8,
            )
            self.assertTrue(info["all_tensors_finite"])
            self.assertTrue(info["frozen_eval_mode"])
            self.assertTrue(info["all_requires_grad_false"])
            self.assertTrue(info["threshold_override_applied"])
            self.assertAlmostEqual(info["calibrated_threshold"], 114.1015625, places=6)
            self.assertFalse(loaded_m.training)
            self.assertTrue(loaded_tok.is_graded)

    def test_rejects_non_finite_checkpoint(self) -> None:
        model = VariableDtSpikingSSM(input_dim=16, d_model=8, num_classes=4, state_dim=4, num_layers=1)
        sd = model.state_dict()
        sd["encoder.weight"][0, 0] = float("nan")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "bad.pt"
            torch.save(
                {
                    "epoch": 1,
                    "model_state_dict": sd,
                    "config": {"model": {"architecture": "variable_dt_spiking_ssm", "d_model": 8, "state_dim": 4, "num_layers": 1}},
                },
                ckpt_path,
            )
            with self.assertRaises(ValueError):
                load_and_verify_checkpoint(ckpt_path, input_dim=16, num_classes=4)


if __name__ == "__main__":
    unittest.main()
