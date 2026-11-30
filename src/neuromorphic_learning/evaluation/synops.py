"""Transparent theoretical Synaptic Operations (SynOps / SOPs) estimation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.models.snn.rate_snn import RateCodedSNN
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import SpikingSSMBaseline


def estimate_theoretical_synops(
    model: nn.Module,
    spike_records: dict[str, torch.Tensor],
    batch_size: int,
    seq_len: int,
) -> dict[str, Any]:
    """Estimate theoretical SynOps (ACs) and dense equivalent ops per sample.

    Calculation Method
    ------------------
    - For ``RateCodedSNN``: for each linear projection ``l`` with fan-out ``F_out``
      and presynaptic spike tensor ``S_{l-1}``, effective accumulate operations
      per sample equal ``sum(S_{l-1} != 0) * F_out / B``, while dense operations
      equal ``numel(S_{l-1}) * F_out / B``.
    - For ``SpikingSSMBaseline``: for each ``SS4DBlock`` whose spiking neuron
      emits ``S_l`` feeding a ``Conv1d(D, 2D, k=1)`` output mixer (fan-out ``2D``),
      effective spike-driven ACs per sample are ``sum(S_l != 0) * 2D / B``, while
      non-spiking linear encoder, FFT SSM convolution, and classifier head are
      reported explicitly as dense MACs.

    Distinguishes theoretical operation estimates from physical hardware counts.
    """
    bs = max(1, int(batch_size))
    if isinstance(model, RateCodedSNN):
        effective_acs = 0.0
        dense_ops = 0.0
        layer_breakdown: dict[str, Any] = {}

        # Input -> hidden_0 -> ... -> readout
        in_keys = ["input_spikes"] + [f"hidden_{i}" for i in range(len(model.core.linears))]
        target_layers: list[nn.Linear] = list(model.core.linears) + [model.core.readout_linear]

        for idx, (in_key, linear) in enumerate(zip(in_keys, target_layers, strict=False)):
            spk = spike_records.get(in_key)
            if spk is None:
                continue
            fan_out = int(linear.out_features)
            active_pre = float(torch.count_nonzero(spk).item()) / bs
            total_pre = float(spk.numel()) / bs
            ac = active_pre * fan_out
            dense = total_pre * fan_out
            effective_acs += ac
            dense_ops += dense
            layer_breakdown[f"synapse_{idx}_{in_key}"] = {
                "fan_out": fan_out,
                "active_presynaptic_spikes_per_sample": active_pre,
                "effective_ac_ops": ac,
                "dense_equivalent_ops": dense,
            }

        return {
            "available": True,
            "methodology": "theoretical_presynaptic_spikes_times_fanout",
            "is_physical_hardware_measurement": False,
            "simulation_steps": int(spike_records["input_spikes"].shape[1]) if "input_spikes" in spike_records else seq_len,
            "effective_ac_ops_per_sample": float(effective_acs),
            "dense_mac_ops_per_sample": 0.0,
            "dense_equivalent_ops_per_sample": float(dense_ops),
            "synops_reduction_ratio": float(1.0 - effective_acs / max(1.0, dense_ops)),
            "layers": layer_breakdown,
        }

    if isinstance(model, SpikingSSMBaseline):
        effective_acs = 0.0
        dense_macs = 0.0
        layer_breakdown = {}

        # Encoder Linear: (seq_len * input_dim * d_model) MACs per sample
        enc_macs = float(seq_len * model.encoder.in_features * model.encoder.out_features)
        dense_macs += enc_macs
        layer_breakdown["encoder_linear_macs"] = enc_macs

        for idx, block in enumerate(model.blocks):
            spk = spike_records.get(f"ssm_layer_{idx}")
            # SSM kernel + FFT mixing (continuous complex/float ops before spiking neuron)
            ssm_macs = float(seq_len * block.h * (2 * block.d_state + 1))
            dense_macs += ssm_macs
            if spk is not None:
                fan_out = int(2 * block.h * block.channels)
                active_pre = float(torch.count_nonzero(spk).item()) / bs
                ac = active_pre * fan_out
                effective_acs += ac
                layer_breakdown[f"ssm_block_{idx}"] = {
                    "ssm_continuous_macs": ssm_macs,
                    "post_spike_output_linear_acs": ac,
                    "post_spike_dense_ops": float(spk.numel() / bs) * fan_out,
                }

        clf_macs = float(model.classifier.in_features * model.classifier.out_features)
        dense_macs += clf_macs
        layer_breakdown["classifier_macs"] = clf_macs

        return {
            "available": True,
            "methodology": "hybrid_spiking_ssm_theoretical_ac_plus_continuous_ssm_mac",
            "is_physical_hardware_measurement": False,
            "simulation_steps": int(seq_len),
            "effective_ac_ops_per_sample": float(effective_acs),
            "dense_mac_ops_per_sample": float(dense_macs),
            "total_effective_ops_per_sample": float(effective_acs + dense_macs),
            "layers": layer_breakdown,
        }

    # Conventional ANN fallback: count Linear and GRU MACs analytically
    dense_macs = 0.0
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            # Classifier operates once per sample after pooling; sequence projections operate per step
            steps = 1 if mod is getattr(model, "classifier", None) else seq_len
            dense_macs += float(steps * mod.in_features * mod.out_features)
        elif isinstance(mod, nn.GRU):
            dirs = 2 if mod.bidirectional else 1
            for layer_i in range(mod.num_layers):
                in_sz = mod.input_size if layer_i == 0 else mod.hidden_size * dirs
                # 3 gates: reset, update, new -> 3 * (in_sz * H + H * H) per direction per step
                dense_macs += float(
                    seq_len * dirs * 3 * (in_sz * mod.hidden_size + mod.hidden_size * mod.hidden_size)
                )
    return {
        "available": True,
        "methodology": "analytical_dense_ann_mac_estimate",
        "is_physical_hardware_measurement": False,
        "simulation_steps": int(seq_len),
        "effective_ac_ops_per_sample": 0.0,
        "dense_mac_ops_per_sample": float(dense_macs),
        "layers": {},
    }
