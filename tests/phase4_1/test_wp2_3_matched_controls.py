"""WP2.3 Verification Tests for Control A (ALIF SG-BPTT), Control B1 (PCN SG-BPTT), and Control B2 (BinarySpikingPCN)."""

from __future__ import annotations

import torch
import torch.nn as nn

from neuromorphic_learning.training.eprop import EPropSpikingSequenceModel
from neuromorphic_learning.training.predictive_coding import (
    BinarySpikingPCN,
    TemporalSpikingPCN,
)


def _synthetic_batch(input_dim: int, bsz: int = 4, k_len: int = 12) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    x = (torch.rand(bsz, k_len, input_dim) > 0.7).to(torch.float32)
    lengths = torch.tensor([k_len, k_len - 2, k_len - 4, k_len], dtype=torch.long)
    ts = torch.cumsum(torch.full((bsz, k_len), 5000.0, dtype=torch.float64), dim=1)
    y = torch.randint(0, 20, (bsz,), dtype=torch.long)
    return x, lengths, ts, y


def test_control_a_alif_topology_params_and_sg_bptt_gradients() -> None:
    model = EPropSpikingSequenceModel(input_dim=128, d_model=128, num_classes=20, use_recurrent=True)
    assert model.count_parameters() == 35476

    x, lengths, ts, y = _synthetic_batch(128)
    model.eval()
    out_ref = model.forward_with_stats(x, lengths=lengths, timestamps_us=ts)
    out_bptt = model.forward_bptt(x, lengths=lengths, timestamps_us=ts)
    assert torch.allclose(out_bptt.logits, out_ref.logits, atol=1e-6)
    assert torch.equal(out_bptt.spike_records["eprop_spikes"], out_ref.spike_records["eprop_spikes"])

    model.train()
    model.zero_grad(set_to_none=True)
    out = model.forward_bptt(x, lengths=lengths, timestamps_us=ts)
    loss = nn.CrossEntropyLoss()(out.logits, y)
    loss.backward()

    assert model.w_in.weight.grad is not None and model.w_in.weight.grad.abs().sum().item() > 0.0
    assert model.w_rec is not None and model.w_rec.weight.grad is not None and model.w_rec.weight.grad.abs().sum().item() > 0.0
    assert model.classifier.weight.grad is not None and model.classifier.weight.grad.abs().sum().item() > 0.0


def test_control_b1_pcn_topology_params_and_sg_bptt_gradients() -> None:
    model = TemporalSpikingPCN(input_dim=700, d_model=128, num_classes=20, k_settle=10)
    assert model.count_parameters() == 92180

    x, lengths, ts, y = _synthetic_batch(700)
    out_ref = model.forward_with_stats(x, lengths=lengths, timestamps_us=ts)
    out_bptt = model.forward_bptt(x, lengths=lengths, timestamps_us=ts)
    assert torch.allclose(out_bptt.logits, out_ref.logits, atol=1e-6)

    model.zero_grad(set_to_none=True)
    out = model.forward_bptt(x, lengths=lengths, timestamps_us=ts)
    loss = nn.CrossEntropyLoss()(out.logits, y)
    loss.backward()

    assert model.w_gen.grad is not None and model.w_gen.grad.abs().sum().item() > 0.0
    assert model.w_cls.grad is not None and model.w_cls.grad.abs().sum().item() > 0.0
    assert model.b_cls.grad is not None and model.b_cls.grad.abs().sum().item() > 0.0


def test_control_b2_binary_spiking_pcn_binary_forward_and_surrogate_backward() -> None:
    model = BinarySpikingPCN(input_dim=700, d_model=128, num_classes=20, k_settle=10, vth=0.5)
    assert model.count_parameters() == 92180

    x, lengths, ts, y = _synthetic_batch(700)
    # Increase density so mu crosses vth=0.5 cleanly
    x = (torch.rand(4, 12, 700) > 0.3).to(torch.float32)
    out = model.forward_bptt(x, lengths=lengths, timestamps_us=ts)
    latents = out.spike_records["pcn_latents"]
    unique_vals = torch.unique(latents)
    assert all(v in (0.0, 1.0) for v in unique_vals.tolist())
    assert latents.sum().item() > 0.0

    model.zero_grad(set_to_none=True)
    loss = nn.CrossEntropyLoss()(out.logits, y)
    loss.backward()

    assert model.w_gen.grad is not None and model.w_gen.grad.abs().sum().item() > 0.0
    assert model.w_cls.grad is not None and model.w_cls.grad.abs().sum().item() > 0.0
    assert model.b_cls.grad is not None and model.b_cls.grad.abs().sum().item() > 0.0
