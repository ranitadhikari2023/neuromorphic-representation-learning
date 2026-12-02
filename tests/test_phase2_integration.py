"""End-to-end Phase 2 integration tests: tokenizers -> training -> benchmark -> compare_tokenizers."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from neuromorphic_learning.data.base import (
    DatasetMetadata,
    SequenceDataModule,
    sparse_event_collate,
)
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.models.spiking_ssm import SpikingSSMBaseline
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier
from neuromorphic_learning.tokenization.registry import build_tokenizer
from neuromorphic_learning.training.trainer import train_baseline_experiment
from neuromorphic_learning.utils.reproducibility import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


class _SynRawDataset(Dataset[tuple[dict[str, object], int]]):
    def __init__(self, n_samples: int = 12, num_channels: int = 16, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.items: list[tuple[dict[str, object], int]] = []
        for i in range(n_samples):
            cls = i % 3
            n_ev = 45
            t = np.sort(rng.integers(0, 30000, size=n_ev, dtype=np.int64))
            base = (cls * 5) % num_channels
            x = np.clip(base + rng.integers(0, 4, size=n_ev, dtype=np.int64), 0, num_channels - 1)
            p = np.ones(n_ev, dtype=np.int8)
            self.items.append(({"t_us": t, "x": x, "p": p, "duration_us": 30000.0}, cls))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[dict[str, object], int]:
        return self.items[idx]


class TestPhase2Integration(unittest.TestCase):
    """Verify full Phase 2 train/benchmark/aggregation workflow and Phase 1 preservation."""

    def setUp(self) -> None:
        set_seed(42)

    def _make_dm(self) -> SequenceDataModule:
        meta = DatasetMetadata(
            name="syn_raw",
            modality="synthetic_events",
            source="unit-test",
            license_name="MIT",
            version="1.0",
            num_classes=3,
            input_shape=(16,),
            sensor_resolution=(16, 1, 1),
            representation="raw_events",
            timestamp_handling="us",
            polarity_handling="p=1",
            temporal_preprocessing="none",
            sequence_length_summary="variable",
            train_size=12,
            val_size=6,
            test_size=6,
        )
        return SequenceDataModule(
            train_dataset=_SynRawDataset(12, seed=1),  # type: ignore[arg-type]
            val_dataset=_SynRawDataset(6, seed=2),  # type: ignore[arg-type]
            test_dataset=_SynRawDataset(6, seed=3),  # type: ignore[arg-type]
            metadata=meta,
            batch_size=4,
            collate_fn=lambda b: sparse_event_collate(b, num_channels=16),
        )

    def test_all_tokenizer_families_train_benchmark_and_compare(self) -> None:
        dm = self._make_dm()
        tok_specs = [
            ("sigma_delta", {"name": "sigma_delta", "token_dim": 16, "threshold": 8.0, "step_us": 500.0, "target_tokens": 6.0}),
            ("alif", {"name": "alif", "token_dim": 16, "dt_us": 1000.0, "max_steps": 35, "target_tokens": 6.0}),
            ("brf", {"name": "brf", "token_dim": 16, "dt_us": 1000.0, "max_steps": 35, "target_tokens": 6.0}),
            (
                "graded_spike",
                {
                    "name": "graded_spike",
                    "payload_bits": 8,
                    "base_tokenizer": {"name": "alif", "token_dim": 16, "dt_us": 1000.0, "max_steps": 35, "target_tokens": 6.0},
                },
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exp_root = tmp_path / "experiments" / "phase-2"
            out_root = tmp_path / "results" / "phase-2"
            mlruns_uri = tmp_path.joinpath("mlruns").as_uri()

            for tok_tag, tok_cfg in tok_specs:
                for seed in (42, 43):
                    cfg = {
                        "project": {"phase": "phase-2", "stream": "stream-1-tokenization"},
                        "reproducibility": {"seed": seed, "deterministic_cudnn": True, "warn_only_deterministic_ops": True},
                        "paths": {"experiments_dir": str(tmp_path / "experiments")},
                        "tokenizer": tok_cfg,
                        "model": {"architecture": "spiking_ssm", "d_model": 16, "d_state": 8, "num_layers": 1},
                        "training": {"optimizer": "adamw", "learning_rate": 1e-3, "epochs": 1, "device": "cpu"},
                        "tracking": {"tracking_uri": mlruns_uri, "experiment_name": "test-wp7"},
                        "benchmark": {
                            "warmup_iters": 1,
                            "timed_iters": 1,
                            "quantization_max_batches": 1,
                            "evaluate_embeddings": True,
                            "temporal_sensitivity_max_batches": 1,
                        },
                    }
                    tok = build_tokenizer(cfg, num_channels=16)
                    ssm = SpikingSSMBaseline(input_dim=16, d_model=16, num_classes=3, d_state=8, num_layers=1)
                    pipe = TokenizedSequenceClassifier(tokenizer=tok, backbone=ssm)
                    run_dir = exp_root / tok_tag / "budget_6" / f"seed_{seed}"
                    summary = train_baseline_experiment(
                        cfg=cfg,
                        datamodule=dm,
                        model=pipe,
                        run_dir=run_dir,
                        enable_mlflow=(seed == 42 and tok_tag == "sigma_delta"),
                    )
                    report = evaluate_full_benchmark(
                        model=pipe,
                        datamodule=dm,
                        cfg=cfg,
                        device="cpu",
                        checkpoint_path=summary["checkpoint_path"],
                        resolved_config_path=summary["resolved_config_path"],
                        output_json_path=run_dir / "benchmark_report.json",
                        enable_mlflow=False,
                    )
                    self.assertTrue(report["token_statistics"]["available"])
                    self.assertTrue(report["quantization_sensitivity"]["int8_simulated"]["quantized_1d_parameters"])

            # Run compare_tokenizers.py over the synthetic phase-2 experiments
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/compare_tokenizers.py"),
                    "--experiments-dir",
                    str(exp_root),
                    "--out-dir",
                    str(out_root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            agg_csv = out_root / "aggregated_comparison.csv"
            self.assertTrue(agg_csv.is_file())
            df_agg = pd.read_csv(agg_csv)
            self.assertEqual(len(df_agg), 4)
            self.assertTrue((out_root / "token_budget_curves.json").is_file())
            self.assertTrue((out_root / "figures/pareto_accuracy_vs_energy.png").is_file())
            curves = json.loads((out_root / "token_budget_curves.json").read_text(encoding="utf-8"))
            self.assertIn("sigma_delta", curves)

    def test_phase1_reference_artifacts_preserved(self) -> None:
        p1_csv = REPO_ROOT / "results/phase-1/shd_multi_seed/aggregated_comparison.csv"
        if p1_csv.is_file():
            df = pd.read_csv(p1_csv)
            ssm = df[df["model"] == "spiking_ssm"]
            self.assertEqual(len(ssm), 1)
            self.assertAlmostEqual(float(ssm.iloc[0]["test_acc_mean"]), 0.806831566548881, places=5)


if __name__ == "__main__":
    unittest.main()
