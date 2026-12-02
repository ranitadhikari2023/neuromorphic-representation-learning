"""Tests for WP0 repository and protocol audit fixes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from neuromorphic_learning.data.base import DatasetMetadata, SequenceDataModule
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.evaluation.embeddings import evaluate_frozen_linear_probe
from neuromorphic_learning.evaluation.sparsity import SpikeStatsAccumulator, mask_spike_records
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops
from neuromorphic_learning.models.ann import GRUBaseline
from neuromorphic_learning.models.spiking_ssm import SpikingSSMBaseline
from neuromorphic_learning.training.trainer import train_baseline_experiment
from neuromorphic_learning.utils.reproducibility import generate_run_id, set_seed


class _TinySeqDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, n_samples: int = 12, seq_len: int = 10, feat_dim: int = 6, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n_samples, seq_len, feat_dim, generator=g)
        self.y = [i % 3 for i in range(n_samples)]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.x[idx], int(self.y[idx])


class TestPhase2WP0Audit(unittest.TestCase):
    """Validate WP0 linear-probe split, phase routing, run naming, and padded SynOps fixes."""

    def setUp(self) -> None:
        set_seed(42)

    def test_generate_run_id_backward_compatible_and_tokenizer_format(self) -> None:
        p1_id = generate_run_id("p1", "base", "shd", "spiking_ssm", 42, timestamp="20261202-010000")
        self.assertEqual(p1_id, "p1_base_shd_spiking_ssm_s42_20261202-010000")

        p2_id = generate_run_id(
            "phase-2",
            "stream-1-tokenization",
            "shd",
            "spiking_ssm",
            42,
            timestamp="20261202-010000",
            tokenizer="sigma_delta",
        )
        self.assertEqual(
            p2_id,
            "phase-2_stream-1-tokenization_shd_sigma_delta-spiking_ssm_s42_20261202-010000",
        )

    def test_linear_probe_trains_on_train_and_reports_val_and_test(self) -> None:
        rng = np.random.default_rng(42)
        centers = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
        y_tr = np.repeat(np.arange(3), 20)
        z_tr = centers[y_tr] + rng.normal(0.0, 0.2, size=(60, 3))
        y_va = np.repeat(np.arange(3), 6)
        z_va = centers[y_va] + rng.normal(0.0, 0.2, size=(18, 3))
        y_te = np.repeat(np.arange(3), 8)
        z_te = centers[y_te] + rng.normal(0.0, 0.2, size=(24, 3))

        probe = evaluate_frozen_linear_probe(
            train_embeddings=z_tr,
            train_labels=y_tr,
            eval_embeddings=z_te,
            eval_labels=y_te,
            val_embeddings=z_va,
            val_labels=y_va,
            c_grid=[0.1, 1.0, 10.0],
            standardize=True,
            seed=42,
        )
        self.assertTrue(probe["available"])
        self.assertTrue(probe["standardized"])
        self.assertTrue(probe["tuned_on_validation"])
        self.assertEqual(probe["train_samples"], 60)
        self.assertEqual(probe["eval_samples"], 24)
        self.assertIn("validation", probe)
        self.assertEqual(probe["validation"]["val_samples"], 18)
        self.assertGreaterEqual(probe["accuracy"], 0.95)
        self.assertGreaterEqual(probe["validation"]["accuracy"], 0.95)

    def test_phase_aware_run_dir_and_benchmark_probe_split(self) -> None:
        meta = DatasetMetadata(
            name="tiny",
            modality="synthetic",
            source="test",
            license_name="MIT",
            version="1.0",
            num_classes=3,
            input_shape=(10, 6),
            sensor_resolution=None,
            representation="synthetic",
            timestamp_handling="discrete",
            polarity_handling="none",
            temporal_preprocessing="none",
            sequence_length_summary="T=10",
            train_size=18,
            val_size=6,
            test_size=9,
        )
        dm = SequenceDataModule(
            train_dataset=_TinySeqDataset(18, seed=1),
            val_dataset=_TinySeqDataset(6, seed=2),
            test_dataset=_TinySeqDataset(9, seed=3),
            metadata=meta,
            batch_size=6,
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp_root = Path(tmp) / "experiments"
            cfg = {
                "project": {"phase": "phase-2", "stream": "stream-1-tokenization"},
                "reproducibility": {"seed": 42, "deterministic_cudnn": True, "warn_only_deterministic_ops": True},
                "paths": {"experiments_dir": str(exp_root)},
                "model": {"architecture": "gru"},
                "tokenizer": {"name": "fixed_frame"},
                "training": {"optimizer": "adamw", "epochs": 1, "device": "cpu"},
                "benchmark": {"warmup_iters": 1, "timed_iters": 1, "evaluate_embeddings": True},
            }
            model = GRUBaseline(input_dim=6, hidden_dim=12, num_classes=3, num_layers=1)
            summary = train_baseline_experiment(cfg=cfg, datamodule=dm, model=model, enable_mlflow=False)
            ckpt_path = Path(summary["checkpoint_path"])
            self.assertIn("phase-2", ckpt_path.parts)
            self.assertIn("fixed_frame-gru", summary["run_id"])

            bench = evaluate_full_benchmark(
                model=model,
                datamodule=dm,
                cfg=cfg,
                device="cpu",
                enable_mlflow=False,
            )
            probe = bench["embedding_quality"]["frozen_linear_probe"]
            self.assertTrue(probe["available"])
            self.assertEqual(probe["train_samples"], 18)
            self.assertEqual(probe["eval_samples"], 9)
            self.assertEqual(probe["validation"]["val_samples"], 6)

    def test_padding_mask_and_binary_vs_graded_synops(self) -> None:
        lengths = torch.tensor([2, 4], dtype=torch.long)
        spk = torch.ones(2, 6, 8)
        masked = mask_spike_records({"ssm_layer_0": spk}, lengths=lengths)
        self.assertEqual(float(masked["ssm_layer_0"][0, 2:].sum().item()), 0.0)
        self.assertEqual(float(masked["ssm_layer_0"][1, 4:].sum().item()), 0.0)
        self.assertEqual(float(masked["ssm_layer_0"][0, :2].sum().item()), 16.0)

        acc = SpikeStatsAccumulator()
        acc.update({"ssm_layer_0": spk}, batch_size=2, lengths=lengths)
        stats = acc.compute(exclude_input=True)
        # Valid steps = (2 + 4) * 8 = 48 neuron-steps, all active -> 24 spikes/sample
        self.assertEqual(stats["total_neuron_steps"], 48)
        self.assertAlmostEqual(stats["mean_spikes_per_sample"], 24.0)
        self.assertAlmostEqual(stats["average_firing_rate"], 1.0)

        ssm = SpikingSSMBaseline(input_dim=16, d_model=8, num_classes=3, d_state=4, num_layers=1)
        # Binary spike inputs into Linear(16, 8): 5 active input spikes/sample -> 5 * 8 = 40 ACs
        syn_bin = estimate_theoretical_synops(
            ssm,
            {"ssm_layer_0": torch.zeros(2, 10, 8)},
            batch_size=2,
            seq_len=3.0,
            input_is_binary=True,
            input_is_graded=False,
            active_input_ops_per_sample=5.0,
        )
        self.assertAlmostEqual(syn_bin["cost_breakdown"]["frontend"]["ac_ops_per_sample"], 40.0)
        self.assertAlmostEqual(syn_bin["cost_breakdown"]["frontend"]["mac_ops_per_sample"], 0.0)

        # Graded inputs into Linear(16, 8): 5 active graded tokens/sample -> 5 * 8 = 40 MACs
        syn_grd = estimate_theoretical_synops(
            ssm,
            {"ssm_layer_0": torch.zeros(2, 10, 8)},
            batch_size=2,
            seq_len=3.0,
            input_is_binary=False,
            input_is_graded=True,
            active_input_ops_per_sample=5.0,
        )
        self.assertAlmostEqual(syn_grd["cost_breakdown"]["frontend"]["ac_ops_per_sample"], 0.0)
        self.assertAlmostEqual(syn_grd["cost_breakdown"]["frontend"]["mac_ops_per_sample"], 40.0)


if __name__ == "__main__":
    unittest.main()
