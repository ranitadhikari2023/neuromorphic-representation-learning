"""Transparent theoretical Synaptic Operations (SynOps / SOPs) estimation.

Explicitly separates computational cost into:
1. Front-end encoder / tokenizer operations.
2. Downstream backbone operations.
3. Readout / classifier head operations.
4. Total end-to-end operations.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.models.ann.gru import GRUBaseline
from neuromorphic_learning.models.ann.s5 import S5Baseline
from neuromorphic_learning.models.ann.transformer import TransformerBaseline
from neuromorphic_learning.models.snn.rate_snn import RateCodedSNN
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import SpikingSSMBaseline


def _build_cost_breakdown(
    frontend_ac: float,
    frontend_mac: float,
    backbone_ac: float,
    backbone_mac: float,
    head_ac: float,
    head_mac: float,
    frontend_desc: str,
    backbone_desc: str,
    head_desc: str = "Linear classifier head",
) -> dict[str, Any]:
    """Build standardized front-end, backbone, head, and total cost breakdown."""
    fe_tot = float(frontend_ac + frontend_mac)
    bb_tot = float(backbone_ac + backbone_mac)
    hd_tot = float(head_ac + head_mac)
    ds_ac = float(backbone_ac + head_ac)
    ds_mac = float(backbone_mac + head_mac)
    ds_tot = float(bb_tot + hd_tot)
    tot_ac = float(frontend_ac + ds_ac)
    tot_mac = float(frontend_mac + ds_mac)
    tot_all = float(fe_tot + ds_tot)

    return {
        "frontend": {
            "ac_ops_per_sample": float(frontend_ac),
            "mac_ops_per_sample": float(frontend_mac),
            "total_ops_per_sample": fe_tot,
            "description": frontend_desc,
        },
        "backbone": {
            "ac_ops_per_sample": float(backbone_ac),
            "mac_ops_per_sample": float(backbone_mac),
            "total_ops_per_sample": bb_tot,
            "description": backbone_desc,
        },
        "head": {
            "ac_ops_per_sample": float(head_ac),
            "mac_ops_per_sample": float(head_mac),
            "total_ops_per_sample": hd_tot,
            "description": head_desc,
        },
        "downstream": {
            "ac_ops_per_sample": ds_ac,
            "mac_ops_per_sample": ds_mac,
            "total_ops_per_sample": ds_tot,
        },
        "total": {
            "ac_ops_per_sample": tot_ac,
            "mac_ops_per_sample": tot_mac,
            "total_ops_per_sample": tot_all,
        },
        "frontend_mac_fraction": float(frontend_mac / tot_mac) if tot_mac > 0.0 else 0.0,
        "frontend_op_fraction": float(fe_tot / tot_all) if tot_all > 0.0 else 0.0,
    }


def _count_linear_macs(linear: nn.Linear, steps: int | float) -> float:
    return float(steps * linear.in_features * linear.out_features)


def _count_gru_macs(gru: nn.GRU, seq_len: int | float) -> float:
    dirs = 2 if gru.bidirectional else 1
    total = 0.0
    for layer_i in range(gru.num_layers):
        in_sz = gru.input_size if layer_i == 0 else gru.hidden_size * dirs
        # 3 gates: reset, update, new -> 3 * (in_sz * H + H * H) per direction per step
        total += float(seq_len * dirs * 3 * (in_sz * gru.hidden_size + gru.hidden_size * gru.hidden_size))
    return total


def estimate_theoretical_synops(
    model: nn.Module,
    spike_records: dict[str, torch.Tensor],
    batch_size: int,
    seq_len: int | float,
    frontend_ac_ops: float = 0.0,
    frontend_mac_ops: float = 0.0,
    input_is_binary: bool = False,
    input_is_graded: bool = False,
    active_input_ops_per_sample: float | None = None,
    aux_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate theoretical SynOps (ACs) and dense/effective MACs per sample.

    Calculation Method
    ------------------
    - For ``RateCodedSNN``: for each linear projection ``l`` with fan-out ``F_out``
      and presynaptic spike tensor ``S_{l-1}``, effective accumulate operations
      per sample equal ``sum(S_{l-1} != 0) * F_out / B``, separated into front-end
      input synapse (``input_spikes -> hidden_0``), hidden SNN backbone synapses,
      and readout head synapse.
    - For ``SpikingSSMBaseline``: separates dense front-end ``Linear(input_dim, d_model)``
      MACs, downstream continuous SSM kernel/FFT MACs + post-spike ``Conv1d`` ACs,
      and classifier head MACs.
    - For ``S5Baseline``, ``TransformerBaseline``, and ``GRUBaseline``: separates
      front-end input projection MACs from downstream backbone and classifier MACs,
      while preserving Phase 1 module-level MAC comparability and transparently
      reporting supplemental attention/complex-SSM projection ops.

    Distinguishes theoretical operation estimates from physical hardware counts.
    """
    bs = max(1, int(batch_size))

    from neuromorphic_learning.models.ann.time_conditioned_s5 import TimeConditionedS5
    from neuromorphic_learning.models.spiking_ssm.time_features import LogDtSequenceControl
    from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM
    from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier

    if isinstance(model, TokenizedSequenceClassifier):
        tok_out = aux_stats.get("tokenization_output") if aux_stats else None
        fe_ac = float(tok_out.tokenizer_ac_ops_per_sample) if tok_out is not None else float(frontend_ac_ops)
        fe_mac = float(tok_out.tokenizer_mac_ops_per_sample) if tok_out is not None else float(frontend_mac_ops)
        dense_ctrl = bool(
            (aux_stats and aux_stats.get("dense_frontend_projection"))
            or (tok_out is not None and tok_out.metadata.get("dense_frontend_projection", False))
        )
        is_graded = bool(tok_out.is_graded) if tok_out is not None else input_is_graded
        active_in = (
            aux_stats.get("active_token_inputs_per_sample")
            if aux_stats and "active_token_inputs_per_sample" in aux_stats
            else active_input_ops_per_sample
        )
        return estimate_theoretical_synops(
            model=model.backbone,
            spike_records=spike_records,
            batch_size=bs,
            seq_len=seq_len,
            frontend_ac_ops=fe_ac,
            frontend_mac_ops=fe_mac,
            input_is_binary=False if dense_ctrl else (not is_graded),
            input_is_graded=False if dense_ctrl else is_graded,
            active_input_ops_per_sample=None if dense_ctrl else active_in,
            aux_stats=aux_stats,
        )

    if isinstance(model, LogDtSequenceControl):
        return estimate_theoretical_synops(
            model=model.inner,
            spike_records=spike_records,
            batch_size=bs,
            seq_len=seq_len,
            frontend_ac_ops=frontend_ac_ops,
            frontend_mac_ops=frontend_mac_ops,
            input_is_binary=input_is_binary,
            input_is_graded=input_is_graded,
            active_input_ops_per_sample=active_input_ops_per_sample,
            aux_stats=aux_stats,
        )

    if isinstance(model, RateCodedSNN):
        effective_acs = 0.0
        dense_ops = 0.0
        fe_ac = 0.0
        bb_ac = 0.0
        hd_ac = 0.0
        layer_breakdown: dict[str, Any] = {}

        in_keys = ["input_spikes"] + [f"hidden_{i}" for i in range(len(model.core.linears))]
        target_layers: list[nn.Linear] = list(model.core.linears) + [model.core.readout_linear]
        last_idx = len(target_layers) - 1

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
            if idx == 0:
                fe_ac += ac
            elif idx == last_idx:
                hd_ac += ac
            else:
                bb_ac += ac
            layer_breakdown[f"synapse_{idx}_{in_key}"] = {
                "fan_out": fan_out,
                "active_presynaptic_spikes_per_sample": active_pre,
                "effective_ac_ops": ac,
                "dense_equivalent_ops": dense,
            }

        cost_breakdown = _build_cost_breakdown(
            frontend_ac=fe_ac + float(frontend_ac_ops),
            frontend_mac=float(frontend_mac_ops),
            backbone_ac=bb_ac,
            backbone_mac=0.0,
            head_ac=hd_ac,
            head_mac=0.0,
            frontend_desc=f"Input spike encoding + synapse_0 ({model.input_encoding})",
            backbone_desc="Hidden LIF recurrent/feedforward synapses",
            head_desc="Readout LIF linear projection (ACs)",
        )
        total_ac = float(effective_acs + frontend_ac_ops)
        total_mac = float(frontend_mac_ops)
        return {
            "available": True,
            "methodology": "theoretical_presynaptic_spikes_times_fanout",
            "is_physical_hardware_measurement": False,
            "simulation_steps": int(spike_records["input_spikes"].shape[1]) if "input_spikes" in spike_records else seq_len,
            "effective_ac_ops_per_sample": total_ac,
            "dense_mac_ops_per_sample": total_mac,
            "effective_mac_ops_per_sample": total_mac,
            "synops_total_per_sample": float(total_ac + total_mac),
            "total_effective_ops_per_sample": float(total_ac + total_mac),
            "dense_equivalent_ops_per_sample": float(dense_ops),
            "synops_reduction_ratio": float(1.0 - effective_acs / max(1.0, dense_ops)),
            "cost_breakdown": cost_breakdown,
            "layers": layer_breakdown,
        }

    if isinstance(model, SpikingSSMBaseline):
        effective_acs = 0.0
        layer_breakdown = {}
        steps = float(seq_len)

        if isinstance(model.encoder, nn.Identity):
            enc_acs = 0.0
            enc_macs = float(frontend_mac_ops)
            frontend_desc = "Identity front-end adapter + tokenizer"
        elif isinstance(model.encoder, nn.Linear):
            if input_is_binary and not input_is_graded and active_input_ops_per_sample is not None:
                enc_acs = float(active_input_ops_per_sample) * float(model.encoder.out_features)
                enc_macs = float(frontend_mac_ops)
                frontend_desc = (
                    f"Sparse binary-input Linear({model.encoder.in_features}, {model.encoder.out_features}) "
                    "ACs + tokenizer"
                )
            elif input_is_graded and active_input_ops_per_sample is not None:
                enc_acs = 0.0
                enc_macs = float(active_input_ops_per_sample) * float(model.encoder.out_features) + float(
                    frontend_mac_ops
                )
                frontend_desc = (
                    f"Sparse graded-input Linear({model.encoder.in_features}, {model.encoder.out_features}) "
                    "MACs + tokenizer"
                )
            else:
                enc_acs = 0.0
                enc_macs = _count_linear_macs(model.encoder, steps) + float(frontend_mac_ops)
                frontend_desc = f"Dense Linear({model.encoder.in_features}, {model.encoder.out_features}) front-end"
        else:
            enc_acs = 0.0
            enc_macs = float(frontend_mac_ops)
            frontend_desc = f"{type(model.encoder).__name__} front-end"

        bb_macs = 0.0
        for idx, block in enumerate(model.blocks):
            spk = spike_records.get(f"ssm_layer_{idx}")
            ssm_macs = float(steps * block.h * (2 * block.d_state + 1))
            bb_macs += ssm_macs
            if spk is not None:
                fan_out = int(2 * block.h * block.channels)
                active_pre = float(torch.count_nonzero(spk).item()) / bs
                ac = active_pre * fan_out
                effective_acs += ac
                layer_breakdown[f"ssm_block_{idx}"] = {
                    "ssm_continuous_macs": ssm_macs,
                    "post_spike_output_linear_acs": ac,
                    "post_spike_dense_ops": float(steps * block.channels * block.h * fan_out),
                }

        clf_macs = _count_linear_macs(model.classifier, 1)
        layer_breakdown["encoder_linear_acs"] = enc_acs
        layer_breakdown["encoder_linear_macs"] = enc_macs
        layer_breakdown["classifier_macs"] = clf_macs

        dense_macs = float(enc_macs + bb_macs + clf_macs)
        total_fe_ac = float(frontend_ac_ops) + enc_acs
        total_ac = float(effective_acs + total_fe_ac)
        cost_breakdown = _build_cost_breakdown(
            frontend_ac=total_fe_ac,
            frontend_mac=enc_macs,
            backbone_ac=effective_acs,
            backbone_mac=bb_macs,
            head_ac=0.0,
            head_mac=clf_macs,
            frontend_desc=frontend_desc,
            backbone_desc="SS4D continuous SSM/FFT MACs + post-spike Conv1d ACs",
        )
        return {
            "available": True,
            "methodology": "hybrid_spiking_ssm_theoretical_ac_plus_continuous_ssm_mac",
            "is_physical_hardware_measurement": False,
            "simulation_steps": float(seq_len) if isinstance(seq_len, float) else int(seq_len),
            "effective_ac_ops_per_sample": total_ac,
            "dense_mac_ops_per_sample": dense_macs,
            "effective_mac_ops_per_sample": dense_macs,
            "synops_total_per_sample": float(total_ac + dense_macs),
            "total_effective_ops_per_sample": float(total_ac + dense_macs),
            "cost_breakdown": cost_breakdown,
            "layers": layer_breakdown,
        }

    if isinstance(model, VariableDtSpikingSSM):
        effective_acs = 0.0
        layer_breakdown = {}
        steps = float(seq_len)

        if isinstance(model.encoder, nn.Identity):
            enc_acs = 0.0
            enc_macs = float(frontend_mac_ops)
            frontend_desc = "Identity front-end adapter + tokenizer"
        elif isinstance(model.encoder, nn.Linear):
            if input_is_binary and not input_is_graded and active_input_ops_per_sample is not None:
                enc_acs = float(active_input_ops_per_sample) * float(model.encoder.out_features)
                enc_macs = float(frontend_mac_ops)
                frontend_desc = (
                    f"Sparse binary-input Linear({model.encoder.in_features}, {model.encoder.out_features}) "
                    "ACs + tokenizer"
                )
            elif input_is_graded and active_input_ops_per_sample is not None:
                enc_acs = 0.0
                enc_macs = float(active_input_ops_per_sample) * float(model.encoder.out_features) + float(
                    frontend_mac_ops
                )
                frontend_desc = (
                    f"Sparse graded-input Linear({model.encoder.in_features}, {model.encoder.out_features}) "
                    "MACs + tokenizer"
                )
            else:
                enc_acs = 0.0
                enc_macs = _count_linear_macs(model.encoder, steps) + float(frontend_mac_ops)
                frontend_desc = f"Dense Linear({model.encoder.in_features}, {model.encoder.out_features}) front-end"
        else:
            enc_acs = 0.0
            enc_macs = float(frontend_mac_ops)
            frontend_desc = f"{type(model.encoder).__name__} front-end"

        bb_macs = 0.0
        exp_ops = float(aux_stats.get("exp_ops_per_sample", steps * model.num_layers * model.state_dim)) if aux_stats else float(steps * model.num_layers * model.state_dim)
        out_is_graded = model.output_mode != "binary"
        for idx, block in enumerate(model.blocks):
            spk = spike_records.get(f"ssm_layer_{idx}")
            # Diagonal complex MIMO SSM: B (2*P*H) + state update (6*P) + C (2*P*H) + D (H)
            ssm_macs = float(steps * (4 * block.h * block.d_state + 6 * block.d_state + block.h))
            bb_macs += ssm_macs
            if spk is not None:
                fan_out = int(2 * block.h)
                active_pre = float(torch.count_nonzero(spk).item()) / bs
                post_ops = active_pre * fan_out
                if out_is_graded:
                    bb_macs += post_ops
                else:
                    effective_acs += post_ops
                layer_breakdown[f"var_dt_ssm_block_{idx}"] = {
                    "ssm_continuous_macs": ssm_macs,
                    "post_spike_output_linear_ops": post_ops,
                    "post_spike_op_type": "graded_mac" if out_is_graded else "binary_ac",
                    "post_spike_dense_ops": float(steps * block.h * fan_out),
                }

        clf_macs = _count_linear_macs(model.classifier, 1)
        layer_breakdown["encoder_linear_acs"] = enc_acs
        layer_breakdown["encoder_linear_macs"] = enc_macs
        layer_breakdown["classifier_macs"] = clf_macs
        layer_breakdown["exp_ops_per_sample"] = exp_ops

        dense_macs = float(enc_macs + bb_macs + clf_macs)
        total_fe_ac = float(frontend_ac_ops) + enc_acs
        total_ac = float(effective_acs + total_fe_ac)
        cost_breakdown = _build_cost_breakdown(
            frontend_ac=total_fe_ac,
            frontend_mac=enc_macs,
            backbone_ac=effective_acs,
            backbone_mac=bb_macs,
            head_ac=0.0,
            head_mac=clf_macs,
            frontend_desc=frontend_desc,
            backbone_desc=(
                f"Variable-dt diagonal SSM ({model.discretization}, {model.spiking_mode}, {model.output_mode}) "
                f"+ post-spike Conv1d {'MACs' if out_is_graded else 'ACs'}"
            ),
        )
        return {
            "available": True,
            "methodology": "variable_dt_spiking_ssm_valid_token_ac_plus_mac",
            "is_physical_hardware_measurement": False,
            "simulation_steps": float(seq_len) if isinstance(seq_len, float) else int(seq_len),
            "effective_ac_ops_per_sample": total_ac,
            "dense_mac_ops_per_sample": dense_macs,
            "effective_mac_ops_per_sample": dense_macs,
            "exp_ops_per_sample": exp_ops,
            "synops_total_per_sample": float(total_ac + dense_macs),
            "total_effective_ops_per_sample": float(total_ac + dense_macs),
            "cost_breakdown": cost_breakdown,
            "layers": layer_breakdown,
        }

    if isinstance(model, (S5Baseline, TimeConditionedS5)):
        is_tc = isinstance(model, TimeConditionedS5)
        enc_macs = _count_linear_macs(model.encoder, seq_len) + float(frontend_mac_ops)
        bb_macs = sum(_count_linear_macs(block.mix, seq_len) for block in model.blocks)
        clf_macs = _count_linear_macs(model.classifier, 1)
        supplemental_s5_macs = sum(
            float(seq_len * (4 * block.ssm.d_model * block.ssm.state_dim + 6 * block.ssm.state_dim + block.ssm.d_model))
            for block in model.blocks
        )
        exp_ops = (
            float(sum(seq_len * block.ssm.state_dim for block in model.blocks))
            if is_tc
            else 0.0
        )
        dense_macs = float(enc_macs + bb_macs + clf_macs)
        cost_breakdown = _build_cost_breakdown(
            frontend_ac=float(frontend_ac_ops),
            frontend_mac=enc_macs,
            backbone_ac=0.0,
            backbone_mac=bb_macs,
            head_ac=0.0,
            head_mac=clf_macs,
            frontend_desc=f"Dense Linear({model.encoder.in_features}, {model.encoder.out_features}) front-end",
            backbone_desc=(
                "TimeConditionedS5 GLU mixing linears (variable-dt complex B/C/D + exp reported in supplemental)"
                if is_tc
                else "S5 GLU mixing linear layers (complex B/C/D reported in supplemental_untracked_mac_ops_per_sample)"
            ),
        )
        res_s5: dict[str, Any] = {
            "available": True,
            "methodology": "analytical_dense_ann_mac_estimate",
            "is_physical_hardware_measurement": False,
            "simulation_steps": float(seq_len) if isinstance(seq_len, float) else int(seq_len),
            "effective_ac_ops_per_sample": float(frontend_ac_ops),
            "dense_mac_ops_per_sample": dense_macs,
            "effective_mac_ops_per_sample": dense_macs,
            "synops_total_per_sample": float(frontend_ac_ops + dense_macs),
            "total_effective_ops_per_sample": float(frontend_ac_ops + dense_macs),
            "supplemental_untracked_mac_ops_per_sample": float(supplemental_s5_macs),
            "cost_breakdown": cost_breakdown,
            "layers": {
                "encoder_linear_macs": enc_macs,
                "backbone_mix_linear_macs": bb_macs,
                "classifier_macs": clf_macs,
                "s5_complex_projection_supplemental_macs": supplemental_s5_macs,
            },
        }
        if is_tc:
            res_s5["exp_ops_per_sample"] = exp_ops
            res_s5["layers"]["exp_ops_per_sample"] = exp_ops
        return res_s5

    if isinstance(model, TransformerBaseline):
        enc_macs = _count_linear_macs(model.input_proj, seq_len) + float(frontend_mac_ops)
        clf_macs = _count_linear_macs(model.classifier, 1)
        bb_linear_macs = 0.0
        supplemental_attn_macs = 0.0
        for layer in model.encoder.layers:
            d_model = int(layer.self_attn.embed_dim)
            bb_linear_macs += _count_linear_macs(layer.self_attn.out_proj, seq_len)
            bb_linear_macs += _count_linear_macs(layer.linear1, seq_len)
            bb_linear_macs += _count_linear_macs(layer.linear2, seq_len)
            # in_proj_weight (Q,K,V projections) + QK^T & Attn*V matmuls are not nn.Linear modules
            supplemental_attn_macs += float(seq_len * 3 * d_model * d_model + 2 * seq_len * seq_len * d_model)

        dense_macs = float(enc_macs + bb_linear_macs + clf_macs)
        cost_breakdown = _build_cost_breakdown(
            frontend_ac=float(frontend_ac_ops),
            frontend_mac=enc_macs,
            backbone_ac=0.0,
            backbone_mac=bb_linear_macs,
            head_ac=0.0,
            head_mac=clf_macs,
            frontend_desc=f"Dense Linear({model.input_proj.in_features}, {model.input_proj.out_features}) front-end",
            backbone_desc="Transformer out_proj + FFN linears (in_proj & QK^T/AV reported in supplemental)",
        )
        return {
            "available": True,
            "methodology": "analytical_dense_ann_mac_estimate",
            "is_physical_hardware_measurement": False,
            "simulation_steps": int(seq_len),
            "effective_ac_ops_per_sample": float(frontend_ac_ops),
            "dense_mac_ops_per_sample": dense_macs,
            "effective_mac_ops_per_sample": dense_macs,
            "synops_total_per_sample": float(frontend_ac_ops + dense_macs),
            "total_effective_ops_per_sample": float(frontend_ac_ops + dense_macs),
            "supplemental_untracked_mac_ops_per_sample": float(supplemental_attn_macs),
            "cost_breakdown": cost_breakdown,
            "layers": {
                "encoder_linear_macs": enc_macs,
                "backbone_linear_macs": bb_linear_macs,
                "classifier_macs": clf_macs,
                "attention_in_proj_and_matmul_supplemental_macs": supplemental_attn_macs,
            },
        }

    if isinstance(model, GRUBaseline):
        fe_macs = float(frontend_mac_ops)
        if isinstance(model.input_proj, nn.Sequential):
            for mod in model.input_proj.modules():
                if isinstance(mod, nn.Linear):
                    fe_macs += _count_linear_macs(mod, seq_len)
        bb_macs = _count_gru_macs(model.gru, seq_len)
        clf_macs = _count_linear_macs(model.classifier, 1)
        dense_macs = float(fe_macs + bb_macs + clf_macs)
        cost_breakdown = _build_cost_breakdown(
            frontend_ac=float(frontend_ac_ops),
            frontend_mac=fe_macs,
            backbone_ac=0.0,
            backbone_mac=bb_macs,
            head_ac=0.0,
            head_mac=clf_macs,
            frontend_desc="Optional input projection (0 MACs when input_proj_dim is null)",
            backbone_desc=f"{model.num_layers}-layer GRU recurrent MACs",
        )
        return {
            "available": True,
            "methodology": "analytical_dense_ann_mac_estimate",
            "is_physical_hardware_measurement": False,
            "simulation_steps": int(seq_len),
            "effective_ac_ops_per_sample": float(frontend_ac_ops),
            "dense_mac_ops_per_sample": dense_macs,
            "effective_mac_ops_per_sample": dense_macs,
            "synops_total_per_sample": float(frontend_ac_ops + dense_macs),
            "total_effective_ops_per_sample": float(frontend_ac_ops + dense_macs),
            "cost_breakdown": cost_breakdown,
            "layers": {
                "frontend_macs": fe_macs,
                "gru_macs": bb_macs,
                "classifier_macs": clf_macs,
            },
        }

    # Conventional ANN generic fallback: count Linear and GRU MACs analytically
    fe_macs = float(frontend_mac_ops)
    bb_macs = 0.0
    clf_macs = 0.0
    clf_mod = getattr(model, "classifier", None)
    enc_mod = getattr(model, "encoder", None) or getattr(model, "input_proj", None)
    enc_linears = set(enc_mod.modules()) if isinstance(enc_mod, nn.Module) else set()

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            if mod is clf_mod:
                clf_macs += _count_linear_macs(mod, 1)
            elif mod in enc_linears:
                fe_macs += _count_linear_macs(mod, seq_len)
            else:
                bb_macs += _count_linear_macs(mod, seq_len)
        elif isinstance(mod, nn.GRU):
            bb_macs += _count_gru_macs(mod, seq_len)

    dense_macs = float(fe_macs + bb_macs + clf_macs)
    cost_breakdown = _build_cost_breakdown(
        frontend_ac=float(frontend_ac_ops),
        frontend_mac=fe_macs,
        backbone_ac=0.0,
        backbone_mac=bb_macs,
        head_ac=0.0,
        head_mac=clf_macs,
        frontend_desc="Detected encoder/input_proj linear front-end",
        backbone_desc="Remaining analytical Linear/GRU backbone modules",
    )
    return {
        "available": True,
        "methodology": "analytical_dense_ann_mac_estimate",
        "is_physical_hardware_measurement": False,
        "simulation_steps": int(seq_len),
        "effective_ac_ops_per_sample": float(frontend_ac_ops),
        "dense_mac_ops_per_sample": dense_macs,
        "effective_mac_ops_per_sample": dense_macs,
        "synops_total_per_sample": float(frontend_ac_ops + dense_macs),
        "total_effective_ops_per_sample": float(frontend_ac_ops + dense_macs),
        "cost_breakdown": cost_breakdown,
        "layers": {},
    }
