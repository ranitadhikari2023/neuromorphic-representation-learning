"""Unit tests for Phase 1 baseline models, standardized metrics, and NeuroBench."""

from __future__ import annotations

import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from neuromorphic_learning.evaluation.accuracy import (
    compute_classification_metrics,
    compute_lm_metrics,
)
from neuromorphic_learning.evaluation.energy import (
    estimate_operation_energy,
    get_measured_neuromorphic_energy_status,
)
from neuromorphic_learning.evaluation.latency import measure_inference_latency
from neuromorphic_learning.evaluation.memory import measure_inference_memory
from neuromorphic_learning.evaluation.neurobench_adapter import run_neurobench_evaluation
from neuromorphic_learning.evaluation.quantization import evaluate_quantization_sensitivity
from neuromorphic_learning.evaluation.sparsity import (
    SpikeStatsAccumulator,
    compute_ann_activation_sparsity,
)
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops
from neuromorphic_learning.models.ann import GRUBaseline, S5Baseline, TransformerBaseline
from neuromorphic_learning.models.snn import RateCodedSNN
from neuromorphic_learning.models.spiking_ssm import SpikingSSMBaseline
from neuromorphic_learning.utils.reproducibility import set_seed


class TestPhase1ModelsAndMetrics(unittest.TestCase):
    """Validate model forward passes, spike generation, metrics, and NeuroBench."""

    def setUp(self) -> None:
        set_seed(42)
        self.x = torch.randn(4, 24, 16)
        self.lengths = torch.tensor([24, 20, 18, 24], dtype=torch.long)
        self.y = torch.tensor([0, 1, 2, 0], dtype=torch.long)
        self.loader = DataLoader(TensorDataset(self.x, self.y, self.lengths), batch_size=2)

    def test_ann_baselines_forward_and_params(self) -> None:
        for model in (
            GRUBaseline(input_dim=16, hidden_dim=32, num_classes=4, num_layers=2),
            TransformerBaseline(input_dim=16, d_model=32, num_classes=4, nhead=4, num_layers=2, dim_feedforward=64),
            S5Baseline(input_dim=16, d_model=32, num_classes=4, state_dim=16, num_layers=2),
        ):
            out = model.forward_with_stats(self.x, lengths=self.lengths)
            self.assertEqual(tuple(out.logits.shape), (4, 4))
            self.assertGreater(model.count_parameters(), 0)
            loss = torch.nn.functional.cross_entropy(out.logits, self.y)
            loss.backward()

    def test_rate_coded_snn_spikes_and_synops(self) -> None:
        snn_model = RateCodedSNN(
            input_dim=16,
            hidden_dims=[24, 16],
            num_classes=4,
            input_encoding="rate_bernoulli",
            num_substeps=2,
            readout_mode="membrane",
        )
        out = snn_model.forward_with_stats(self.x, lengths=self.lengths)
        self.assertEqual(tuple(out.logits.shape), (4, 4))
        self.assertIn("input_spikes", out.spike_records)
        self.assertIn("hidden_0", out.spike_records)
        self.assertEqual(out.spike_records["input_spikes"].shape[1], 48)

        # Verify binary spike values
        h0 = out.spike_records["hidden_0"]
        self.assertTrue(torch.all((h0 == 0.0) | (h0 == 1.0)))

        accum = SpikeStatsAccumulator()
        accum.update(out.spike_records, batch_size=4)
        spk_stats = accum.compute()
        self.assertTrue(spk_stats["available"])
        self.assertGreaterEqual(spk_stats["spike_sparsity"], 0.0)
        self.assertLessEqual(spk_stats["spike_sparsity"], 1.0)

        syn = estimate_theoretical_synops(snn_model, out.spike_records, batch_size=4, seq_len=24)
        self.assertTrue(syn["available"])
        self.assertGreaterEqual(syn["effective_ac_ops_per_sample"], 0.0)
        self.assertFalse(syn["is_physical_hardware_measurement"])

    def test_spiking_ssm_sdn_and_bptt_forward(self) -> None:
        for ntype in ("sdn", "bptt"):
            model = SpikingSSMBaseline(
                input_dim=16, d_model=24, num_classes=4, d_state=16, num_layers=1, neuron_type=ntype
            )
            out = model.forward_with_stats(self.x, lengths=self.lengths)
            self.assertEqual(tuple(out.logits.shape), (4, 4))
            self.assertIn("ssm_layer_0", out.spike_records)
            loss = torch.nn.functional.cross_entropy(out.logits, self.y)
            loss.backward()

    def test_metrics_latency_energy_memory_quantization_and_neurobench(self) -> None:
        cm = compute_classification_metrics([0, 1, 2, 0], [0, 1, 1, 0], num_classes=3)
        self.assertAlmostEqual(cm["accuracy"], 0.75)
        lm = compute_lm_metrics(1.0)
        self.assertGreater(lm["perplexity"], 2.7)

        gru = GRUBaseline(input_dim=16, hidden_dim=24, num_classes=4, num_layers=1)
        lat = measure_inference_latency(gru, self.x, lengths=self.lengths, device="cpu", warmup_iters=1, timed_iters=3)
        self.assertGreater(lat["batched"]["samples_per_sec"], 0.0)
        self.assertIn("preprocessing", lat["single_sample"])

        ann_sp = compute_ann_activation_sparsity(gru, self.loader, device="cpu")
        self.assertIn("available", ann_sp)

        mem = measure_inference_memory(gru, self.x, lengths=self.lengths, device="cpu")
        self.assertGreater(mem["parameter_count"], 0)

        est_e = estimate_operation_energy(1000.0, 500.0)
        self.assertTrue(est_e["is_estimated"])
        self.assertFalse(est_e["is_measured"])
        meas_e = get_measured_neuromorphic_energy_status()
        self.assertEqual(meas_e["status"], "unavailable")

        quant = evaluate_quantization_sensitivity(gru, self.loader, device="cpu", max_batches=2)
        self.assertTrue(quant["fp32"]["supported"])
        self.assertTrue(quant["int8_simulated"]["supported"])
        self.assertTrue(quant["int4_simulated"]["supported"])

        # Validate NeuroBench on synthetic RateCodedSNN and GRUBaseline
        snn_model = RateCodedSNN(
            input_dim=16, hidden_dims=[24], num_classes=4, input_encoding="direct_spikes", num_substeps=1
        )
        bin_x = (torch.rand(4, 12, 16) > 0.7).float()
        bin_loader = DataLoader(TensorDataset(bin_x, self.y, torch.full((4,), 12)), batch_size=2)
        nb_snn = run_neurobench_evaluation(snn_model, bin_loader, device="cpu", max_batches=2)
        self.assertTrue(nb_snn["neurobench_compatible"])
        self.assertIn("SynapticOperations", nb_snn["results"])
        self.assertIn("ActivationSparsity", nb_snn["results"])

        nb_gru = run_neurobench_evaluation(gru, self.loader, device="cpu", max_batches=2)
        self.assertTrue(nb_gru["neurobench_compatible"])
        self.assertIn("Footprint", nb_gru["results"])


if __name__ == "__main__":
    unittest.main()
