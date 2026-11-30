"""End-to-end integration tests: data -> training -> checkpoint -> benchmark -> MLflow."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import Dataset

from neuromorphic_learning.data.base import DatasetMetadata, SequenceDataModule
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.models.ann import GRUBaseline
from neuromorphic_learning.models.snn import RateCodedSNN
from neuromorphic_learning.training.trainer import train_baseline_experiment


class _SyntheticSequenceDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, n_samples: int = 24, seq_len: int = 16, feat_dim: int = 8, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n_samples, seq_len, feat_dim, generator=g)
        self.y = torch.randint(0, 3, (n_samples,), generator=g).tolist()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.x[idx], int(self.y[idx])


class TestPhase1Integration(unittest.TestCase):
    """Verify full training, checkpoint reload, evaluation, and MLflow logging."""

    def _make_datamodule(self) -> SequenceDataModule:
        meta = DatasetMetadata(
            name="synthetic_seq",
            modality="synthetic",
            source="unit-test",
            license_name="MIT",
            version="1.0",
            num_classes=3,
            input_shape=(16, 8),
            sensor_resolution=None,
            representation="synthetic",
            timestamp_handling="discrete",
            polarity_handling="none",
            temporal_preprocessing="none",
            sequence_length_summary="T=16",
            train_size=24,
            val_size=12,
            test_size=12,
        )
        return SequenceDataModule(
            train_dataset=_SyntheticSequenceDataset(24, seed=1),
            val_dataset=_SyntheticSequenceDataset(12, seed=2),
            test_dataset=_SyntheticSequenceDataset(12, seed=3),
            metadata=meta,
            batch_size=8,
            seed=42,
        )

    def test_end_to_end_train_checkpoint_benchmark_and_mlflow(self) -> None:
        dm = self._make_datamodule()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mlruns_uri = tmp_path.joinpath("mlruns").as_uri()
            cfg = {
                "project": {"phase": "p1", "stream": "test"},
                "reproducibility": {"seed": 42, "deterministic_cudnn": True, "warn_only_deterministic_ops": True},
                "paths": {"experiments_dir": str(tmp_path / "exp")},
                "model": {"architecture": "snn_rate"},
                "training": {"optimizer": "adamw", "learning_rate": 1e-3, "epochs": 2, "device": "cpu"},
                "tracking": {"tracking_uri": mlruns_uri, "experiment_name": "test-phase1"},
                "benchmark": {"warmup_iters": 1, "timed_iters": 2, "neurobench_max_batches": 2, "quantization_max_batches": 2},
            }
            model = RateCodedSNN(
                input_dim=8,
                hidden_dims=[16],
                num_classes=3,
                input_encoding="rate_bernoulli",
                readout_mode="membrane",
            )
            summary = train_baseline_experiment(
                cfg=cfg,
                datamodule=dm,
                model=model,
                run_dir=tmp_path / "run_snn",
                enable_mlflow=True,
            )
            self.assertTrue(Path(summary["checkpoint_path"]).is_file())
            self.assertIsNotNone(summary["mlflow_run_id"])
            self.assertTrue((tmp_path / "run_snn" / "config.resolved.yaml").is_file())
            self.assertTrue((tmp_path / "run_snn" / "requirements-lock.txt").is_file())

            # Reload checkpoint into fresh model and run full benchmark
            reloaded = RateCodedSNN(
                input_dim=8,
                hidden_dims=[16],
                num_classes=3,
                input_encoding="rate_bernoulli",
                readout_mode="membrane",
            )
            ckpt = torch.load(summary["checkpoint_path"], map_location="cpu", weights_only=False)
            reloaded.load_state_dict(ckpt["model_state_dict"])

            bench_out = tmp_path / "run_snn" / "benchmark_report.json"
            report = evaluate_full_benchmark(
                model=reloaded,
                datamodule=dm,
                cfg=cfg,
                device="cpu",
                checkpoint_path=summary["checkpoint_path"],
                output_json_path=bench_out,
                mlflow_run_id=summary["mlflow_run_id"],
                enable_mlflow=True,
            )
            self.assertTrue(bench_out.is_file())
            parsed = json.loads(bench_out.read_text(encoding="utf-8"))
            self.assertIn("task_performance", parsed)
            self.assertTrue(report["spike_statistics"]["available"])
            self.assertTrue(report["neurobench"]["neurobench_compatible"])

            # Also verify GRU smoke training
            gru = GRUBaseline(input_dim=8, hidden_dim=16, num_classes=3, num_layers=1)
            cfg_gru = {**cfg, "model": {"architecture": "gru"}}
            gru_summary = train_baseline_experiment(
                cfg=cfg_gru,
                datamodule=dm,
                model=gru,
                run_dir=tmp_path / "run_gru",
                enable_mlflow=False,
            )
            self.assertTrue(Path(gru_summary["checkpoint_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
