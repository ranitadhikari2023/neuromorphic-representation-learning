"""Tests for WP2: Common tokenization contract, FixedFrameControl, and pipeline integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from neuromorphic_learning.data.base import (
    DatasetMetadata,
    SequenceDataModule,
    sparse_event_collate,
)
from neuromorphic_learning.data.datasets.shd import SHDDataset
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.evaluation.embeddings import evaluate_raw_event_temporal_sensitivity
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops
from neuromorphic_learning.evaluation.tokens import TokenizationOutput
from neuromorphic_learning.models.spiking_ssm import SpikingSSMBaseline
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier
from neuromorphic_learning.tokenization.base import BaseEventTokenizer, FixedFrameControlTokenizer
from neuromorphic_learning.tokenization.registry import build_tokenizer
from neuromorphic_learning.training.trainer import train_baseline_experiment
from neuromorphic_learning.utils.config import load_config
from neuromorphic_learning.utils.reproducibility import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


class _SyntheticRawEventDataset(Dataset[tuple[dict[str, object], int]]):
    def __init__(self, n_samples: int = 18, num_channels: int = 16, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.samples: list[dict[str, object]] = []
        self.labels: list[int] = []
        for i in range(n_samples):
            cls = i % 3
            n_ev = int(rng.integers(30, 80)) if i != 0 else 0  # include a zero-event sample!
            t = np.sort(rng.integers(0, 50000, size=n_ev, dtype=np.int64))
            # Class-dependent channel band for learnability
            base_ch = (cls * 4) % num_channels
            x = np.clip(base_ch + rng.integers(0, 4, size=n_ev, dtype=np.int64), 0, num_channels - 1)
            p = np.ones(n_ev, dtype=np.int8)
            self.samples.append({"t_us": t, "x": x, "p": p, "duration_us": 50000.0})
            self.labels.append(cls)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[dict[str, object], int]:
        return self.samples[idx], self.labels[idx]


class _DummySparseBinaryTokenizer(BaseEventTokenizer):
    """Minimal sparse binary event tokenizer for contract testing."""

    def __init__(self, input_channels: int = 16, token_dim: int = 8) -> None:
        super().__init__(
            input_channels=input_channels,
            token_dim=token_dim,
            encoder_type="dummy_sparse_binary",
            is_graded=False,
        )
        self.proj = torch.nn.Linear(input_channels, token_dim, bias=False)

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        mean_ev = float(raw_event_counts.to(torch.float64).mean().item())
        return mean_ev * self.token_dim, 0.0

    def forward(
        self,
        events: torch.Tensor | object,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
        *,
        max_tokens: int | None = None,
    ) -> TokenizationOutput:
        t_us, x, _p, counts, durs = self._unpack_inputs(events, event_counts, durations_us)  # type: ignore[arg-type]
        bs = int(counts.shape[0])
        device = t_us.device
        max_k = 4
        tokens = torch.zeros((bs, max_k, self.token_dim), dtype=torch.float32, device=device)
        ts = torch.zeros((bs, max_k), dtype=torch.float64, device=device)
        lengths = torch.zeros((bs,), dtype=torch.long, device=device)
        offset = 0
        for b in range(bs):
            n_ev = int(counts[b].item())
            if n_ev > 0:
                k = min(max_k, 1 + (b % 3))
                lengths[b] = k
                ts[b, :k] = torch.linspace(100.0, float(durs[b].item()), steps=k, dtype=torch.float64, device=device)
                # Binary spike pattern driven by input channel sum
                ch_vec = torch.zeros(self.input_channels, device=device)
                ch_vec.index_add_(0, x[offset : offset + n_ev], torch.ones(n_ev, device=device))
                act = (self.proj(ch_vec) > 0).to(torch.float32)
                tokens[b, :k] = act.unsqueeze(0).expand(k, -1)
            offset += n_ev

        return self._finalize_output(
            tokens=tokens,
            token_lengths=lengths,
            token_timestamps_us=ts,
            raw_event_counts=counts,
            durations_us=durs,
            max_possible_tokens=max_k,
            max_tokens=max_tokens,
        )


class TestPhase2TokenizationContract(unittest.TestCase):
    """Validate WP2 tokenization output invariants, control parity, and end-to-end integration."""

    def setUp(self) -> None:
        set_seed(42)

    def test_fixed_frame_control_matches_shd_toframe100(self) -> None:
        shd_h5 = REPO_ROOT / "data/raw/SHD/shd_train.h5"
        if not shd_h5.exists():
            self.skipTest("SHD raw HDF5 dataset not present on disk.")

        ds_frames = SHDDataset(root=REPO_ROOT / "data/raw", train=True, cache_dir=None)
        ds_raw = SHDDataset(root=REPO_ROOT / "data/raw", train=True, representation_mode="raw_events", cache_dir=None)
        samples = [ds_raw[i] for i in (0, 5)]
        raw_batch = sparse_event_collate(samples)

        cfg = load_config(REPO_ROOT / "configs/phase-2/tokenizer/fixed_frame_control.yaml")
        ctrl = build_tokenizer(cfg, num_channels=700)
        self.assertIsInstance(ctrl, FixedFrameControlTokenizer)
        tok_out = ctrl(raw_batch)
        self.assertEqual(tuple(tok_out.tokens.shape), (2, 100, 700))
        self.assertEqual(tok_out.token_lengths.tolist(), [100, 100])

        f0, _ = ds_frames[0]
        f1, _ = ds_frames[5]
        self.assertTrue(torch.equal(tok_out.tokens[0], f0))
        self.assertTrue(torch.equal(tok_out.tokens[1], f1))

        ssm = SpikingSSMBaseline(input_dim=700, d_model=128, num_classes=20, d_state=64, num_layers=2)
        pipe = TokenizedSequenceClassifier(tokenizer=ctrl, backbone=ssm)
        out = pipe.forward_with_stats(raw_batch)
        syn = estimate_theoretical_synops(
            pipe,
            spike_records=out.spike_records,
            batch_size=2,
            seq_len=100.0,
            aux_stats=out.aux_stats,
        )
        # Control must preserve exact 8.96M front-end MACs of Phase 1 ToFrame(100)
        self.assertAlmostEqual(syn["cost_breakdown"]["frontend"]["mac_ops_per_sample"], 8960000.0)

    def test_contract_invariants_zero_tokens_truncation_and_sparse_ac_accounting(self) -> None:
        ds = _SyntheticRawEventDataset(n_samples=6, num_channels=16, seed=7)
        batch = sparse_event_collate([ds[i] for i in range(6)], num_channels=16)
        tok = _DummySparseBinaryTokenizer(input_channels=16, token_dim=8)
        out = tok(batch, max_tokens=2)

        self.assertEqual(out.tokens.shape[0], 6)
        self.assertLessEqual(out.tokens.shape[1], 2)
        self.assertEqual(out.token_lengths[0].item(), 0)
        self.assertEqual(out.metadata["zero_token_samples"], 1)
        self.assertGreater(out.metadata["truncated_samples"], 0)
        # Padded positions must be strictly zero
        self.assertEqual(float(out.tokens[0].abs().sum().item()), 0.0)
        assert out.token_timestamps_us is not None
        self.assertEqual(float(out.token_timestamps_us[0].abs().sum().item()), 0.0)

        # Couple to SpikingSSMBaseline and verify sparse AC accounting + masked spikes
        ssm = SpikingSSMBaseline(input_dim=8, d_model=8, num_classes=3, d_state=4, num_layers=1)
        pipe = TokenizedSequenceClassifier(tokenizer=tok, backbone=ssm, adapter_mode="linear")
        m_out = pipe.forward_with_stats(batch)
        self.assertEqual(tuple(m_out.logits.shape), (6, 3))
        syn = estimate_theoretical_synops(
            pipe,
            spike_records=m_out.spike_records,
            batch_size=6,
            seq_len=float(out.token_lengths.float().mean().item()),
            aux_stats=m_out.aux_stats,
        )
        # Binary sparse tokenizer must count Linear(8, 8) as ACs, not dense MACs
        self.assertGreater(syn["cost_breakdown"]["frontend"]["ac_ops_per_sample"], 0.0)
        self.assertEqual(syn["cost_breakdown"]["frontend"]["mac_ops_per_sample"], 0.0)

    def test_end_to_end_raw_event_train_benchmark_and_mlflow(self) -> None:
        train_ds = _SyntheticRawEventDataset(n_samples=18, num_channels=16, seed=1)
        val_ds = _SyntheticRawEventDataset(n_samples=9, num_channels=16, seed=2)
        test_ds = _SyntheticRawEventDataset(n_samples=9, num_channels=16, seed=3)
        meta = DatasetMetadata(
            name="syn_raw",
            modality="synthetic_events",
            source="test",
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
            train_size=18,
            val_size=9,
            test_size=9,
        )
        dm = SequenceDataModule(
            train_dataset=train_ds,  # type: ignore[arg-type]
            val_dataset=val_ds,  # type: ignore[arg-type]
            test_dataset=test_ds,  # type: ignore[arg-type]
            metadata=meta,
            batch_size=6,
            collate_fn=lambda b: sparse_event_collate(b, num_channels=16),
        )
        tok = _DummySparseBinaryTokenizer(input_channels=16, token_dim=16)
        ssm = SpikingSSMBaseline(input_dim=16, d_model=16, num_classes=3, d_state=8, num_layers=1)
        pipe = TokenizedSequenceClassifier(tokenizer=tok, backbone=ssm)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mlruns_uri = tmp_path.joinpath("mlruns").as_uri()
            cfg = {
                "project": {"phase": "phase-2", "stream": "stream-1-tokenization"},
                "reproducibility": {"seed": 42, "deterministic_cudnn": True, "warn_only_deterministic_ops": True},
                "paths": {"experiments_dir": str(tmp_path / "exp")},
                "tokenizer": {"name": "dummy_sparse_binary"},
                "model": {"architecture": "spiking_ssm"},
                "training": {"optimizer": "adamw", "learning_rate": 1e-3, "epochs": 1, "device": "cpu"},
                "tracking": {"tracking_uri": mlruns_uri, "experiment_name": "test-wp2"},
                "benchmark": {"warmup_iters": 1, "timed_iters": 2, "evaluate_embeddings": True},
            }
            summary = train_baseline_experiment(cfg=cfg, datamodule=dm, model=pipe, enable_mlflow=True)
            self.assertIn("phase-2", Path(summary["checkpoint_path"]).parts)

            report = evaluate_full_benchmark(
                model=pipe,
                datamodule=dm,
                cfg=cfg,
                device="cpu",
                checkpoint_path=summary["checkpoint_path"],
                output_json_path=tmp_path / "bench.json",
                enable_mlflow=True,
            )
            self.assertTrue(report["token_statistics"]["available"])
            self.assertTrue(report["embedding_quality"]["available"])
            self.assertTrue(report["tokenizer_embedding_quality"]["available"])
            self.assertEqual(report["temporal_sensitivity"]["perturbation_scope"], "raw_microsecond_events")
            self.assertIn("500", report["temporal_sensitivity"]["jitter_sweep_us"])

            raw_sens = evaluate_raw_event_temporal_sensitivity(pipe, dm.test_dataloader(), device="cpu", max_batches=1)
            self.assertTrue(raw_sens["available"])


if __name__ == "__main__":
    unittest.main()
