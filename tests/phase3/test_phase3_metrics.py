"""Tests for Phase 3 SynOps, memory, quantization, temporal robustness, and MLflow provenance."""

from __future__ import annotations

import unittest

import torch
from torch.utils.data import DataLoader, Dataset

from neuromorphic_learning.data.base import sparse_event_collate
from neuromorphic_learning.evaluation.memory import estimate_state_footprint_bytes
from neuromorphic_learning.evaluation.phase3.quantization_metrics import (
    evaluate_phase3_quantization,
)
from neuromorphic_learning.evaluation.phase3.temporal_metrics import (
    evaluate_variable_dt_temporal_robustness,
)
from neuromorphic_learning.evaluation.phase3.variable_dt_metrics import (
    compare_parallel_vs_sequential_reset,
    estimate_hardware_sram_footprint,
    summarize_delta_t_distribution,
)
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops
from neuromorphic_learning.models.ann.time_conditioned_s5 import TimeConditionedS5
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer
from neuromorphic_learning.utils.reproducibility import generate_run_id


class _RawTinyDS(Dataset[tuple[dict[str, object], int]]):
    def __init__(self, n: int = 8) -> None:
        self.items: list[tuple[dict[str, object], int]] = []
        for i in range(n):
            t = torch.arange(1000, 21000, 1000, dtype=torch.int64)
            x = torch.arange(20, dtype=torch.int64) % 16
            p = torch.ones(20, dtype=torch.int8)
            self.items.append(({"t_us": t, "x": x, "p": p, "duration_us": 25000.0}, i % 3))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[dict[str, object], int]:
        return self.items[idx]


class TestPhase3Metrics(unittest.TestCase):
    """Verify valid-token SynOps, AC/MAC separation, quantization, robustness, and run IDs."""

    def test_synops_ac_mac_separation_and_memory(self) -> None:
        tok = SigmaDeltaTokenizer(input_channels=16, token_dim=16, threshold=4.0, step_us=500.0)
        bb_bin = VariableDtSpikingSSM(
            input_dim=16, d_model=16, num_classes=3, state_dim=8, num_layers=1, output_mode="binary"
        )
        pipe = TokenizedSequenceClassifier(tokenizer=tok, backbone=bb_bin)

        dl = DataLoader(_RawTinyDS(4), batch_size=4, collate_fn=lambda b: sparse_event_collate(b, num_channels=16))
        batch = next(iter(dl))
        out = pipe.forward_with_stats(batch)
        tok_out = out.aux_stats["tokenization_output"]

        syn = estimate_theoretical_synops(
            pipe,
            spike_records=out.spike_records,
            batch_size=4,
            seq_len=float(tok_out.token_lengths.float().mean().item()),
            aux_stats=out.aux_stats,
        )
        self.assertGreater(syn["cost_breakdown"]["frontend"]["ac_ops_per_sample"], 0.0)
        self.assertEqual(syn["cost_breakdown"]["frontend"]["mac_ops_per_sample"], 0.0)
        self.assertGreater(syn["exp_ops_per_sample"], 0.0)

        state_mem = estimate_state_footprint_bytes(pipe, batch_size=1, seq_len=10)
        self.assertGreater(state_mem["state_bytes"], 0)
        sram = estimate_hardware_sram_footprint(pipe, weight_bits=8, state_bits=16)
        self.assertTrue(sram["fits_spinnaker2_19mb_sram"])

        dt_summary = summarize_delta_t_distribution([tok_out])
        self.assertTrue(dt_summary["available"])

        mode_c = compare_parallel_vs_sequential_reset(
            bb_bin,
            tok_out.tokens,
            tok_out.token_lengths.clamp(min=1),
            tok_out.token_timestamps_us,
        )
        self.assertIn("prediction_agreement", mode_c)

    def test_quantization_temporal_robustness_and_run_id(self) -> None:
        tok = SigmaDeltaTokenizer(input_channels=16, token_dim=16, threshold=4.0, step_us=500.0)
        bb = VariableDtSpikingSSM(input_dim=16, d_model=16, num_classes=3, state_dim=8, num_layers=1)
        pipe = TokenizedSequenceClassifier(tokenizer=tok, backbone=bb)
        dl = DataLoader(_RawTinyDS(6), batch_size=3, collate_fn=lambda b: sparse_event_collate(b, num_channels=16))

        q_res = evaluate_phase3_quantization(pipe, dl, device="cpu", max_batches=2)
        self.assertIn("int8_w_int16_state_mixed", q_res)
        self.assertIn("retention_pct", q_res["int8_uniform"])
        self.assertEqual(q_res["int8_uniform"]["fp32_exempt_components"], [])

        rob = evaluate_variable_dt_temporal_robustness(
            pipe, dl, device="cpu", jitter_sigmas_us=(500.0,), speed_scales=(0.5, 1.0, 2.0), max_batches=2
        )
        self.assertTrue(rob["available"])
        self.assertIn("shuffled_delta_t", rob["delta_t_ablation"])

        tc_s5 = TimeConditionedS5(input_dim=16, d_model=16, num_classes=3, state_dim=8, num_layers=1)
        syn_s5 = estimate_theoretical_synops(tc_s5, {}, batch_size=2, seq_len=10)
        self.assertGreater(syn_s5["exp_ops_per_sample"], 0.0)

        rid = generate_run_id(
            "phase-3",
            "stream-2-sequence-modelling",
            "shd",
            "variable_dt_spiking_ssm",
            42,
            timestamp="20261203-030000",
            tokenizer="sigma_delta",
            learning_rule="eprop",
        )
        self.assertEqual(
            rid,
            "phase-3_stream-2-sequence-modelling_shd_sigma_delta-variable_dt_spiking_ssm-eprop_s42_20261203-030000",
        )


if __name__ == "__main__":
    unittest.main()
