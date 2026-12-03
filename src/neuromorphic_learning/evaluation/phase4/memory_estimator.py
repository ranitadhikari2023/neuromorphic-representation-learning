"""Detailed per-component SRAM, LUT, buffer, and routing memory estimator (WP4.4)."""

from __future__ import annotations

from typing import Any

import torch.nn as nn


def estimate_detailed_hardware_memory(
    model: nn.Module,
    *,
    weight_bits: int = 8,
    state_bits: int = 16,
    decay_bits: int = 16,
    decay_lut_entries: int = 256,
    include_lut: bool = True,
    spiking_mode: str | None = None,
    code_bytes_per_core_est: int = 18432,
    routing_table_bytes_est: int = 4096,
) -> dict[str, Any]:
    """Break down exact analytical weight, state, LUT, activation buffer, and code memory.

    Distinguishes pure weight+state footprint (e.g., ~221.27 KiB from Phase 3) from
    total hardware deployment SRAM including decay LUTs, runtime buffers, and routing.
    """
    d_model = int(getattr(model, "d_model", 128))
    state_dim = int(getattr(model, "state_dim", 64))
    num_layers = int(getattr(model, "num_layers", len(getattr(model, "blocks", []))))
    eff_spiking = spiking_mode or str(getattr(model, "spiking_mode", "parallel_no_reset"))

    w_bytes_per_param = weight_bits / 8.0
    tensor_bytes: dict[str, int] = {}

    for name, param in model.named_parameters():
        if any(k in name for k in ("log_lambda", "lambda_imag", "log_dt", "ln_vth", "log_tau", "norm")):
            # Control/norm/timescale parameters held at >= 16-bit precision
            bits = max(16, state_bits)
            tensor_bytes[name] = int((param.numel() * bits + 7) // 8)
        else:
            tensor_bytes[name] = int(round(param.numel() * w_bytes_per_param))

    weight_only_bytes = int(sum(tensor_bytes.values()))

    # Recurrent SSM complex state (2 * state_dim per layer) + optional membrane state (d_model per layer)
    ssm_state_elems = num_layers * 2 * state_dim
    mem_state_elems = num_layers * d_model if eff_spiking == "sequential_reset" else 0
    state_bytes_per_sample = int(((ssm_state_elems + mem_state_elems) * state_bits + 7) // 8)

    # Decay LUT memory: lut_entries * state_dim * 2 (Re + Im) * (decay_bits / 8) per layer
    decay_bytes_per_entry = 2 * ((decay_bits + 7) // 8)
    decay_lut_bytes = (
        int(num_layers * decay_lut_entries * state_dim * decay_bytes_per_entry)
        if include_lut
        else 0
    )

    # Runtime activation / LayerNorm / Conv1d+GLU / FIFO scratch buffers (per sample)
    # h (d_model * 2B), z (d_model * 2B), y (d_model * 4B), glu_mixed (2 * d_model * 4B), input_tok (700 * 1B)
    input_dim = int(model.encoder.in_features) if hasattr(model, "encoder") and hasattr(model.encoder, "in_features") else 700
    activation_buffer_bytes = int(
        input_dim * 1  # graded 8-bit input token buffer
        + d_model * 2  # residual hidden state h
        + d_model * 2  # LayerNorm output z
        + d_model * 4  # SSM output y (INT32/Q16.15)
        + 2 * d_model * 4  # Conv1d+GLU intermediate
        + 256 * 2  # sigmoid 256-entry Q0.15 LUT
    )

    param_plus_state_bytes = weight_only_bytes + state_bytes_per_sample
    total_deployment_sram_bytes = (
        weight_only_bytes
        + state_bytes_per_sample
        + decay_lut_bytes
        + activation_buffer_bytes
        + routing_table_bytes_est
    )

    spinnaker2_chip_sram = 19 * 1024 * 1024
    spinnaker2_core_usable = 110592  # ~108 KiB usable after RTOS/packet buffers out of 124 KiB nominal

    return {
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "weight_bits": int(weight_bits),
        "state_bits": int(state_bits),
        "decay_bits": int(decay_bits),
        "decay_lut_entries": int(decay_lut_entries) if include_lut else 0,
        "weight_bytes_total": weight_only_bytes,
        "state_bytes_per_sample": state_bytes_per_sample,
        "phase3_param_plus_state_bytes": param_plus_state_bytes,
        "phase3_param_plus_state_kib": float(param_plus_state_bytes / 1024.0),
        "decay_lut_bytes": decay_lut_bytes,
        "activation_and_fifo_buffer_bytes": activation_buffer_bytes,
        "routing_table_bytes_est": int(routing_table_bytes_est),
        "code_bytes_per_core_est": int(code_bytes_per_core_est),
        "total_data_sram_bytes": total_deployment_sram_bytes,
        "total_data_sram_kib": float(total_deployment_sram_bytes / 1024.0),
        "fits_single_spinnaker2_core": (total_deployment_sram_bytes + code_bytes_per_core_est) <= spinnaker2_core_usable,
        "fits_spinnaker2_19mb_chip_sram": total_deployment_sram_bytes <= spinnaker2_chip_sram,
        "spinnaker2_chip_sram_utilization_pct": float(100.0 * total_deployment_sram_bytes / spinnaker2_chip_sram),
        "per_tensor_bytes": tensor_bytes,
        "is_analytical_estimate": True,
    }
