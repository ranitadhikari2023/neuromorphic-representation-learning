"""Tests for Phase 1 audit fixes, metric separation, and Phase 2 readiness interfaces."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import Dataset

from neuromorphic_learning.data.base import DatasetMetadata, SequenceDataModule
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.evaluation.embeddings import (
    evaluate_embedding_quality,
    evaluate_temporal_sensitivity,
    summarize_token_budget_curve,
)
from neuromorphic_learning.evaluation.energy import estimate_split_operation_energy
from neuromorphic_learning.evaluation.latency import measure_inference_latency
from neuromorphic_learning.evaluation.quantization import evaluate_quantization_sensitivity
from neuromorphic_learning.evaluation.sparsity import SpikeStatsAccumulator
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops
from neuromorphic_learning.evaluation.tokens import (
    TokenizationOutput,
    TokenStatsAccumulator,
    compute_token_generation_metrics,
)
from neuromorphic_learning.models.ann import GRUBaseline, S5Baseline, TransformerBaseline
from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.models.snn import RateCodedSNN
from neuromorphic_learning.models.spiking_ssm import SpikingSSMBaseline
from neuromorphic_learning.utils.config import load_config, save_resolved_config
from neuromorphic_learning.utils.reproducibility import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


class _SyntheticDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, n_samples: int = 10, seq_len: int = 12, feat_dim: int = 8, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n_samples, seq_len, feat_dim, generator=g)
        self.y = [i % 3 for i in range(n_samples)]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.x[idx], int(self.y[idx])


class TestPhase1Phase2Readiness(unittest.TestCase):
    """Verify baseline hierarchy, metric separation, config round-trip, and Phase 2 contracts."""

    def setUp(self) -> None:
        set_seed(42)

    def test_baseline_hierarchy_configs_and_embeddings(self) -> None:
        expected_roles = {
            "configs/phase-1/spiking_ssm/spiking_ssm.yaml": (SpikingSSMBaseline, "primary_spiking_downstream"),
            "configs/phase-1/ann/s5.yaml": (S5Baseline, "ann_reference"),
            "configs/phase-1/snn/rate_snn.yaml": (RateCodedSNN, "sparse_operation_reference"),
            "configs/phase-1/ann/transformer.yaml": (TransformerBaseline, "conventional_sequence_reference"),
            "configs/phase-1/ann/gru.yaml": (GRUBaseline, "conventional_sequence_reference"),
        }
        x = torch.randn(3, 16, 12)
        lengths = torch.tensor([16, 12, 10], dtype=torch.long)

        for rel_cfg, (cls_type, role) in expected_roles.items():
            cfg = load_config(REPO_ROOT / rel_cfg)
            model = build_model(cfg, input_dim=12, num_classes=4)
            self.assertIsInstance(model, cls_type)
            self.assertEqual(model.baseline_role, role)
            out = model.forward_with_stats(x, lengths=lengths)
            self.assertEqual(tuple(out.logits.shape), (3, 4))
            emb = model.extract_embeddings(x, lengths=lengths)
            self.assertEqual(emb.ndim, 2)
            self.assertEqual(emb.shape[0], 3)
            self.assertGreater(emb.shape[1], 0)

    def test_resolved_config_roundtrip_and_historical_loading(self) -> None:
        cfg = load_config(REPO_ROOT / "configs/phase-1/dataset/shd.yaml")
        self.assertIn("base_config", cfg)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            resolved_path = save_resolved_config(cfg, tmp_path / "config.resolved.yaml")
            reloaded = load_config(resolved_path)
            self.assertNotIn("base_config", reloaded)
            self.assertEqual(reloaded["dataset"]["name"], "shd")

            broken_cfg = tmp_path / "broken.yaml"
            broken_cfg.write_text("base_config: ./does_not_exist.yaml\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                load_config(broken_cfg)

        hist_cfg = REPO_ROOT / "experiments/phase-1/shd_multi_seed/spiking_ssm/seed_42/config.resolved.yaml"
        hist_ckpt = REPO_ROOT / "experiments/phase-1/shd_multi_seed/spiking_ssm/seed_42/checkpoints/best_model.pt"
        if hist_cfg.is_file() and hist_ckpt.is_file():
            loaded_hist = load_config(hist_cfg)
            model = build_model(loaded_hist, input_dim=700, num_classes=20)
            ckpt = torch.load(hist_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            self.assertEqual(model.count_parameters(), 192710)

    def test_frontend_backbone_synops_and_energy_separation(self) -> None:
        ssm = SpikingSSMBaseline(input_dim=700, d_model=128, num_classes=20, d_state=64, num_layers=2)
        spk_rec = {
            "ssm_layer_0": (torch.rand(2, 100, 128) > 0.8).float(),
            "ssm_layer_1": (torch.rand(2, 100, 128) > 0.75).float(),
        }
        syn = estimate_theoretical_synops(ssm, spk_rec, batch_size=2, seq_len=100)
        self.assertAlmostEqual(syn["dense_mac_ops_per_sample"], 12264960.0)
        self.assertAlmostEqual(syn["effective_mac_ops_per_sample"], 12264960.0)
        cb = syn["cost_breakdown"]
        self.assertAlmostEqual(cb["frontend"]["mac_ops_per_sample"], 8960000.0)
        self.assertAlmostEqual(cb["backbone"]["mac_ops_per_sample"], 3302400.0)
        self.assertAlmostEqual(cb["head"]["mac_ops_per_sample"], 2560.0)
        self.assertAlmostEqual(cb["frontend_mac_fraction"], 8960000.0 / 12264960.0, places=5)

        energy = estimate_split_operation_energy(syn)
        self.assertTrue(energy["is_estimated"])
        self.assertFalse(energy["is_measured"])
        self.assertIn("component_breakdown", energy)
        self.assertGreater(energy["component_breakdown"]["frontend_energy_fraction"], 0.7)

        s5 = S5Baseline(input_dim=700, d_model=128, num_classes=20, state_dim=64, num_layers=2)
        syn_s5 = estimate_theoretical_synops(s5, {}, batch_size=2, seq_len=100)
        self.assertAlmostEqual(syn_s5["dense_mac_ops_per_sample"], 15516160.0)
        self.assertGreater(syn_s5["supplemental_untracked_mac_ops_per_sample"], 0.0)

        snn = RateCodedSNN(input_dim=16, hidden_dims=[24, 12], num_classes=4, input_encoding="direct_spikes")
        out = snn.forward_with_stats(torch.ones(2, 10, 16))
        syn_snn = estimate_theoretical_synops(snn, out.spike_records, batch_size=2, seq_len=10)
        self.assertEqual(syn_snn["dense_mac_ops_per_sample"], 0.0)
        self.assertGreater(syn_snn["cost_breakdown"]["frontend"]["ac_ops_per_sample"], 0.0)

    def test_spike_stats_standardized_fields(self) -> None:
        acc = SpikeStatsAccumulator()
        in_spk = torch.ones(2, 5, 4)
        hid = torch.zeros(2, 5, 4)
        hid[:, :, :3] = 1.0  # 3/4 neurons active, 1/4 silent -> 25% sparsity
        acc.update({"input_spikes": in_spk, "hidden_0": hid}, batch_size=2)
        stats = acc.compute(exclude_input=True)
        self.assertEqual(stats["component_scope"], "downstream_spiking_layers_excluding_input")
        self.assertAlmostEqual(stats["mean_spikes_per_sample"], 15.0)
        self.assertEqual(stats["total_neurons"], 4)
        self.assertEqual(stats["active_neurons"], 3)
        self.assertAlmostEqual(stats["fraction_active_neurons"], 0.75)
        self.assertIn("input_spike_statistics", stats)

    def test_embedding_quality_and_temporal_sensitivity(self) -> None:
        rng = np.random.default_rng(42)
        centers = np.array([[4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0]])
        y_tr = np.repeat(np.arange(3), 15)
        z_tr = centers[y_tr] + rng.normal(0.0, 0.15, size=(45, 4))
        y_ev = np.repeat(np.arange(3), 8)
        z_ev = centers[y_ev] + rng.normal(0.0, 0.15, size=(24, 4))

        report = evaluate_embedding_quality(z_ev, y_ev, train_embeddings=z_tr, train_labels=y_tr, seed=42)
        self.assertTrue(report["available"])
        self.assertEqual(report["dimensionality"]["embedding_dim"], 4)
        self.assertGreater(report["dimensionality"]["effective_rank"], 1.5)
        self.assertTrue(report["separability"]["available"])
        self.assertGreater(report["separability"]["fisher_discriminant_ratio"], 10.0)
        self.assertEqual(report["classwise_distribution"]["num_classes"], 3)
        self.assertTrue(report["frozen_linear_probe"]["available"])
        self.assertGreaterEqual(report["frozen_linear_probe"]["accuracy"], 0.95)

        meta = DatasetMetadata(
            name="syn",
            modality="synthetic",
            source="test",
            license_name="MIT",
            version="1.0",
            num_classes=3,
            input_shape=(12, 8),
            sensor_resolution=None,
            representation="synthetic",
            timestamp_handling="discrete",
            polarity_handling="none",
            temporal_preprocessing="none",
            sequence_length_summary="T=12",
            train_size=10,
            val_size=6,
            test_size=6,
        )
        dm = SequenceDataModule(
            train_dataset=_SyntheticDataset(10, seed=1),
            val_dataset=_SyntheticDataset(6, seed=2),
            test_dataset=_SyntheticDataset(6, seed=3),
            metadata=meta,
            batch_size=4,
        )
        ssm = SpikingSSMBaseline(input_dim=8, d_model=16, num_classes=3, d_state=8, num_layers=1)
        temp_sens = evaluate_temporal_sensitivity(ssm, dm.test_dataloader(), device="cpu", max_batches=2)
        self.assertTrue(temp_sens["available"])
        self.assertIn("temporal_shuffle", temp_sens)
        self.assertIn("temporal_jitter", temp_sens)

        curve = summarize_token_budget_curve(
            [
                {"token_budget": 64, "mean_tokens_per_sample": 60.0, "accuracy": 0.82},
                {"token_budget": 16, "mean_tokens_per_sample": 15.0, "accuracy": 0.78},
            ]
        )
        self.assertEqual(curve["num_operating_points"], 2)
        self.assertEqual(curve["operating_points"][0]["token_budget"], 16)

    def test_token_generation_metrics_synthetic(self) -> None:
        acc = TokenStatsAccumulator(encoder_type="sigma_delta")
        out1 = TokenizationOutput(
            tokens=torch.randn(2, 6, 16),
            token_lengths=torch.tensor([4, 1], dtype=torch.long),
            token_timestamps_us=torch.tensor(
                [
                    [100.0, 250.0, 450.0, 700.0, 0.0, 0.0],
                    [500.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
            raw_event_counts=torch.tensor([40, 20], dtype=torch.long),
            sample_durations_us=torch.tensor([1000.0, 1000.0]),
            max_possible_tokens=10,
            encoder_type="sigma_delta",
            is_graded=True,
            tokenizer_ac_ops_per_sample=120.0,
            tokenizer_mac_ops_per_sample=0.0,
            tokenizer_latency_ms=0.25,
        )
        out2 = TokenizationOutput(
            tokens=torch.zeros(1, 6, 16),
            token_lengths=torch.tensor([0], dtype=torch.long),
            token_timestamps_us=torch.zeros(1, 6),
            raw_event_counts=torch.tensor([10], dtype=torch.long),
            sample_durations_us=torch.tensor([500.0]),
            max_possible_tokens=10,
            encoder_type="sigma_delta",
            is_graded=True,
            tokenizer_ac_ops_per_sample=30.0,
            tokenizer_mac_ops_per_sample=0.0,
            tokenizer_latency_ms=0.10,
        )
        acc.update(out1)
        acc.update(out2)
        metrics = acc.compute()
        self.assertTrue(metrics["available"])
        self.assertEqual(metrics["total_tokens_emitted"], 5)
        self.assertAlmostEqual(metrics["mean_tokens_per_sample"], 5.0 / 3.0)
        self.assertAlmostEqual(metrics["average_tokens_per_sec"], 5.0 / 0.0025)
        self.assertAlmostEqual(metrics["event_to_token_compression_ratio"], 70.0 / 5.0)
        self.assertAlmostEqual(metrics["token_sparsity"], 1.0 - (5.0 / 30.0))
        self.assertTrue(metrics["inter_token_interval_us"]["available"])
        # Intervals from sample 0: [150, 200, 250] -> mean=200, median=200
        self.assertAlmostEqual(metrics["inter_token_interval_us"]["mean_delta_t_us"], 200.0)
        self.assertAlmostEqual(metrics["inter_token_interval_us"]["median_delta_t_us"], 200.0)
        self.assertAlmostEqual(metrics["tokenizer_computational_cost"]["effective_ac_ops_per_sample"], 90.0)

        single = compute_token_generation_metrics(out2)
        self.assertFalse(single["inter_token_interval_us"]["available"])

    def test_latency_quantization_and_weighted_benchmark_mlflow(self) -> None:
        meta = DatasetMetadata(
            name="syn_uneven",
            modality="synthetic",
            source="test",
            license_name="MIT",
            version="1.0",
            num_classes=3,
            input_shape=(12, 8),
            sensor_resolution=None,
            representation="synthetic",
            timestamp_handling="discrete",
            polarity_handling="none",
            temporal_preprocessing="none",
            sequence_length_summary="T=12",
            train_size=10,
            val_size=6,
            test_size=10,
        )
        dm = SequenceDataModule(
            train_dataset=_SyntheticDataset(10, seed=1),
            val_dataset=_SyntheticDataset(6, seed=2),
            test_dataset=_SyntheticDataset(10, seed=3),  # batches of 4, 4, 2 -> uneven last batch!
            metadata=meta,
            batch_size=4,
        )
        ssm = SpikingSSMBaseline(input_dim=8, d_model=16, num_classes=3, d_state=8, num_layers=1)

        lat = measure_inference_latency(
            ssm,
            torch.randn(2, 12, 8),
            device="cpu",
            warmup_iters=1,
            timed_iters=2,
            tokenizer_fn=lambda t: t,
        )
        self.assertTrue(lat["batched"]["tokenizer_measured"])
        self.assertIn("hardware_name", lat)

        quant = evaluate_quantization_sensitivity(ssm, dm.test_dataloader(), device="cpu", max_batches=2)
        self.assertTrue(quant["int16_simulated"]["supported"])
        self.assertTrue(quant["int16_simulated"]["is_simulated"])
        self.assertTrue(quant["fp32"]["is_native"])
        self.assertEqual(quant["int8_dynamic_cpu"]["quantization_tier"], "unsupported")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
            os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
            mlruns_uri = tmp_path.joinpath("mlruns").as_uri()
            cfg = {
                "dataset": {"name": "syn_uneven", "n_time_bins": 12, "normalize": "none"},
                "model": {"architecture": "spiking_ssm", "d_model": 16, "d_state": 8, "num_layers": 1},
                "training": {"optimizer": "adamw", "epochs": 1},
                "reproducibility": {"seed": 42},
                "tracking": {"tracking_uri": mlruns_uri, "experiment_name": "test-readiness"},
                "benchmark": {
                    "warmup_iters": 1,
                    "timed_iters": 2,
                    "neurobench_max_batches": 2,
                    "quantization_max_batches": 2,
                    "evaluate_embeddings": True,
                },
            }
            resolved_cfg_path = save_resolved_config(cfg, tmp_path / "config.resolved.yaml")
            bench_out = tmp_path / "benchmark_report.json"
            report = evaluate_full_benchmark(
                model=ssm,
                datamodule=dm,
                cfg=cfg,
                device="cpu",
                resolved_config_path=resolved_cfg_path,
                output_json_path=bench_out,
                enable_mlflow=True,
            )
            syn = report["synaptic_operations"]
            self.assertEqual(syn["samples_evaluated"], 10)
            # Verify per-layer AC sum equals dataset-weighted effective_ac_ops_per_sample (no last-batch bug!)
            layer_ac_sum = syn["layers"]["ssm_block_0"]["post_spike_output_linear_acs"]
            self.assertAlmostEqual(layer_ac_sum, syn["effective_ac_ops_per_sample"], places=4)
            self.assertAlmostEqual(
                syn["synops_total_per_sample"],
                syn["effective_ac_ops_per_sample"] + syn["effective_mac_ops_per_sample"],
                places=4,
            )
            self.assertTrue(report["embedding_quality"]["available"])
            self.assertTrue(report["temporal_sensitivity"]["available"])
            self.assertEqual(report["evaluation_split"], "test")

            mlflow.set_tracking_uri(mlruns_uri)
            runs = mlflow.search_runs(experiment_names=["test-readiness"])
            self.assertEqual(len(runs), 1)
            row = runs.iloc[0]
            self.assertEqual(row["params.dataset.normalize"], "none")
            self.assertEqual(row["params.baseline_role"], "primary_spiking_downstream")
            self.assertIn("metrics.bench_frontend_mac_ops", runs.columns)
            self.assertIn("metrics.bench_quant_int16_simulated_acc", runs.columns)


if __name__ == "__main__":
    unittest.main()
