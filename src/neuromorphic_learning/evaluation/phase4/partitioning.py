"""Multi-core hardware partitioning and resource allocation models for SpiNNaker2 and Loihi 2 (WP4.4)."""

from __future__ import annotations

import math
from typing import Any

import torch.nn as nn


def partition_for_spinnaker2(
    model: nn.Module,
    *,
    usable_sram_per_core_bytes: int = 110592,  # ~108 KiB usable out of 124 KiB nominal
    code_bytes_per_core: int = 18432,
    decay_lut_entries: int = 256,
    use_hw_exp_unit: bool = True,
    encoder_out_tile: int = 32,
    ssm_state_tile: int = 32,
) -> dict[str, Any]:
    """Build an explicit ARM Cortex-M4F multi-core partition avoiding LPDDR4 DRAM spill."""
    d_model = int(getattr(model, "d_model", 128))
    state_dim = int(getattr(model, "state_dim", 64))
    num_layers = int(getattr(model, "num_layers", len(getattr(model, "blocks", []))))
    input_dim = int(model.encoder.in_features) if hasattr(model, "encoder") and hasattr(model.encoder, "in_features") else 700
    num_classes = int(model.classifier.out_features) if hasattr(model, "classifier") and hasattr(model.classifier, "out_features") else 20

    cores: list[dict[str, Any]] = []
    core_id = 0

    # 1. Input Encoder stage: tile output channels d_model by encoder_out_tile
    n_enc_tiles = max(1, math.ceil(d_model / encoder_out_tile))
    for t in range(n_enc_tiles):
        h_slice = min(encoder_out_tile, d_model - t * encoder_out_tile)
        w_bytes = input_dim * h_slice + h_slice
        buf_bytes = input_dim + h_slice * 4 + 2048
        total = code_bytes_per_core + w_bytes + buf_bytes
        cores.append(
            {
                "core_id": core_id,
                "stage": f"encoder_tile_{t}",
                "role": "mac_array_sparse_encoder",
                "weight_bytes": w_bytes,
                "state_and_lut_bytes": 0,
                "buffer_and_routing_bytes": buf_bytes,
                "code_bytes": code_bytes_per_core,
                "total_sram_bytes": total,
                "sram_utilization_pct": float(100.0 * total / usable_sram_per_core_bytes),
                "requires_lpddr4_spill": total > usable_sram_per_core_bytes,
            }
        )
        core_id += 1

    # 2. SSM + Mixer Layers: split each layer across SSM state tiles and Channel Mixer
    n_ssm_tiles = max(1, math.ceil(state_dim / ssm_state_tile))
    for layer_idx in range(num_layers):
        for st_tile in range(n_ssm_tiles):
            p_slice = min(ssm_state_tile, state_dim - st_tile * ssm_state_tile)
            # Complex B (2 * p_slice * d_model) + Complex C (2 * d_model * p_slice) + D (d_model/n_ssm_tiles)
            w_bytes = 4 * p_slice * d_model + math.ceil(d_model / n_ssm_tiles)
            state_bytes = 2 * p_slice * 2 + (math.ceil(d_model / n_ssm_tiles) * 2)  # INT16 states + membrane
            # Hardware Exp/Log unit needs only compact Q15 cos/sin LUT (256 * 4 B = 1 KiB) vs full decay LUT
            lut_bytes = 1024 if use_hw_exp_unit else (decay_lut_entries * p_slice * 4)
            buf_bytes = d_model * 4 + p_slice * 8 + 2048
            total = code_bytes_per_core + w_bytes + state_bytes + lut_bytes + buf_bytes
            cores.append(
                {
                    "core_id": core_id,
                    "stage": f"layer_{layer_idx}_ssm_tile_{st_tile}",
                    "role": "arm_m4f_complex_ssm_plus_exp_unit" if use_hw_exp_unit else "arm_m4f_complex_ssm_lut",
                    "weight_bytes": w_bytes,
                    "state_and_lut_bytes": state_bytes + lut_bytes,
                    "buffer_and_routing_bytes": buf_bytes,
                    "code_bytes": code_bytes_per_core,
                    "total_sram_bytes": total,
                    "sram_utilization_pct": float(100.0 * total / usable_sram_per_core_bytes),
                    "requires_lpddr4_spill": total > usable_sram_per_core_bytes,
                }
            )
            core_id += 1

        # LayerNorm + Conv1d(128->256) + GLU core
        ln_bytes = d_model * 4
        conv_bytes = d_model * (2 * d_model) + 2 * d_model
        sig_lut = 512  # 256-entry Q0.15 sigmoid LUT
        buf_bytes = d_model * 12 + 2048
        total = code_bytes_per_core + ln_bytes + conv_bytes + sig_lut + buf_bytes
        cores.append(
            {
                "core_id": core_id,
                "stage": f"layer_{layer_idx}_norm_glu_mixer",
                "role": "arm_m4f_layernorm_conv_glu",
                "weight_bytes": ln_bytes + conv_bytes,
                "state_and_lut_bytes": sig_lut,
                "buffer_and_routing_bytes": buf_bytes,
                "code_bytes": code_bytes_per_core,
                "total_sram_bytes": total,
                "sram_utilization_pct": float(100.0 * total / usable_sram_per_core_bytes),
                "requires_lpddr4_spill": total > usable_sram_per_core_bytes,
            }
        )
        core_id += 1

    # 3. Mean Pool + Classifier Head Core
    clf_bytes = d_model * num_classes + num_classes
    buf_bytes = d_model * 8 + 1024
    total = code_bytes_per_core + clf_bytes + buf_bytes
    cores.append(
        {
            "core_id": core_id,
            "stage": "pooling_and_classifier",
            "role": "arm_m4f_sum_pool_q15_readout",
            "weight_bytes": clf_bytes,
            "state_and_lut_bytes": 0,
            "buffer_and_routing_bytes": buf_bytes,
            "code_bytes": code_bytes_per_core,
            "total_sram_bytes": total,
            "sram_utilization_pct": float(100.0 * total / usable_sram_per_core_bytes),
            "requires_lpddr4_spill": total > usable_sram_per_core_bytes,
        }
    )

    peak_core_bytes = max(c["total_sram_bytes"] for c in cores)
    total_sram = sum(c["total_sram_bytes"] for c in cores)
    any_spill = any(c["requires_lpddr4_spill"] for c in cores)

    return {
        "platform": "spinnaker2",
        "total_cores_allocated": len(cores),
        "chip_total_cores": 153,
        "core_utilization_pct": float(100.0 * len(cores) / 153.0),
        "usable_sram_per_core_bytes": usable_sram_per_core_bytes,
        "peak_core_sram_bytes": peak_core_bytes,
        "peak_core_sram_utilization_pct": float(100.0 * peak_core_bytes / usable_sram_per_core_bytes),
        "total_allocated_sram_bytes": total_sram,
        "total_allocated_sram_kib": float(total_sram / 1024.0),
        "chip_sram_utilization_pct": float(100.0 * total_sram / (19 * 1024 * 1024)),
        "requires_lpddr4_spill": any_spill,
        "fits_single_chip_without_dram": (len(cores) <= 153) and (not any_spill),
        "core_map": cores,
        "is_analytical_partition": True,
    }


def partition_for_loihi2(
    model: nn.Module,
    *,
    usable_synapse_sram_per_neurocore: int = 98304,  # ~96 KiB nominal synapse/state SRAM budget
    max_fan_in_per_neurocore: int = 512,
    decay_lut_entries: int = 256,
    offload_layernorm_glu_to_lakemont: bool = True,
) -> dict[str, Any]:
    """Build an Intel Loihi 2 NeuroCore + Lakemont x86 partition model."""
    d_model = int(getattr(model, "d_model", 128))
    state_dim = int(getattr(model, "state_dim", 64))
    num_layers = int(getattr(model, "num_layers", len(getattr(model, "blocks", []))))
    input_dim = int(model.encoder.in_features) if hasattr(model, "encoder") and hasattr(model.encoder, "in_features") else 700
    num_classes = int(model.classifier.out_features) if hasattr(model, "classifier") and hasattr(model.classifier, "out_features") else 20

    neurocores: list[dict[str, Any]] = []
    nc_id = 0

    # Input encoder: split 700 channels by max_fan_in_per_neurocore (plus partial-sum merge if >1 split)
    n_in_splits = max(1, math.ceil(input_dim / max_fan_in_per_neurocore))
    for s_idx in range(n_in_splits):
        c_slice = min(max_fan_in_per_neurocore, input_dim - s_idx * max_fan_in_per_neurocore)
        syn_bytes = c_slice * d_model
        comp_bytes = d_model * 4  # 24-bit compartment stored in 32-bit aligned word
        neurocores.append(
            {
                "neurocore_id": nc_id,
                "stage": f"encoder_fanin_split_{s_idx}",
                "synapse_bytes": syn_bytes,
                "compartment_and_lut_bytes": comp_bytes,
                "total_sram_bytes": syn_bytes + comp_bytes,
                "sram_utilization_pct": float(100.0 * (syn_bytes + comp_bytes) / usable_synapse_sram_per_neurocore),
            }
        )
        nc_id += 1

    # Complex diagonal SSM layers: B_re/im + 2-state microcode compartments + C_re/im + Conv1d
    for layer_idx in range(num_layers):
        # B projection + complex state compartments (paired Re/Im) + LUT
        b_syn_bytes = 2 * state_dim * d_model
        comp_bytes = 2 * state_dim * 4  # 24-bit compartment words
        lut_bytes = decay_lut_entries * state_dim * 4  # Re + Im Q15 LUT
        neurocores.append(
            {
                "neurocore_id": nc_id,
                "stage": f"layer_{layer_idx}_ssm_state_and_B",
                "synapse_bytes": b_syn_bytes,
                "compartment_and_lut_bytes": comp_bytes + lut_bytes,
                "total_sram_bytes": b_syn_bytes + comp_bytes + lut_bytes,
                "sram_utilization_pct": float(100.0 * (b_syn_bytes + comp_bytes + lut_bytes) / usable_synapse_sram_per_neurocore),
            }
        )
        nc_id += 1

        # C_re/im projection + spiking reset neuron + Conv1d(128->256)
        c_conv_bytes = 2 * d_model * state_dim + d_model * (2 * d_model)
        spk_comp_bytes = d_model * 4
        neurocores.append(
            {
                "neurocore_id": nc_id,
                "stage": f"layer_{layer_idx}_C_reset_and_conv",
                "synapse_bytes": c_conv_bytes,
                "compartment_and_lut_bytes": spk_comp_bytes,
                "total_sram_bytes": c_conv_bytes + spk_comp_bytes,
                "sram_utilization_pct": float(100.0 * (c_conv_bytes + spk_comp_bytes) / usable_synapse_sram_per_neurocore),
            }
        )
        nc_id += 1

    # Classifier readout core
    clf_bytes = d_model * num_classes
    neurocores.append(
        {
            "neurocore_id": nc_id,
            "stage": "classifier_readout",
            "synapse_bytes": clf_bytes,
            "compartment_and_lut_bytes": num_classes * 4,
            "total_sram_bytes": clf_bytes + num_classes * 4,
            "sram_utilization_pct": float(100.0 * (clf_bytes + num_classes * 4) / usable_synapse_sram_per_neurocore),
        }
    )

    lakemont_offloaded_ops = (
        ["LayerNorm(128) mean/var/rsqrt", "GLU sigmoid(g) * a", "Optional global dt sync"]
        if offload_layernorm_glu_to_lakemont
        else ["None (requires custom microcode PWL/affine approximation)"]
    )
    peak_nc_bytes = max(c["total_sram_bytes"] for c in neurocores)
    total_sram = sum(c["total_sram_bytes"] for c in neurocores)

    return {
        "platform": "loihi2",
        "total_neurocores_allocated": len(neurocores),
        "chip_total_neurocores": 128,
        "neurocore_utilization_pct": float(100.0 * len(neurocores) / 128.0),
        "lakemont_cores_available": 6,
        "lakemont_offloaded_ops": lakemont_offloaded_ops,
        "usable_sram_per_neurocore_bytes": usable_synapse_sram_per_neurocore,
        "peak_neurocore_sram_bytes": peak_nc_bytes,
        "peak_neurocore_sram_utilization_pct": float(100.0 * peak_nc_bytes / usable_synapse_sram_per_neurocore),
        "total_allocated_sram_bytes": total_sram,
        "total_allocated_sram_kib": float(total_sram / 1024.0),
        "fits_single_loihi2_chip": (len(neurocores) <= 128) and (peak_nc_bytes <= usable_synapse_sram_per_neurocore),
        "neurocore_map": neurocores,
        "is_analytical_partition": True,
        "note": "Exact NeuroCore microcode instruction-slot and axon-table limits remain UNVERIFIED until lava-loihi compilation.",
    }
