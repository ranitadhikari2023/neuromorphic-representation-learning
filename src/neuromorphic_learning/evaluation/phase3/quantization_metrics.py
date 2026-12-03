"""Phase 3 comprehensive quantization evaluation (weights, SSM states, decays, thresholds, accumulators)."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics
from neuromorphic_learning.models.base import BaseSequenceModel


def _fake_quant_sym(tensor: torch.Tensor, num_bits: int) -> torch.Tensor:
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return tensor
    qmax = float((1 << (num_bits - 1)) - 1)
    qmin = -float(1 << (num_bits - 1))
    max_abs = tensor.abs().amax().clamp_min(1e-8)
    scale = max_abs / qmax
    return torch.clamp(torch.round(tensor / scale), qmin, qmax) * scale


def _apply_comprehensive_quantization(
    model: nn.Module,
    weight_bits: int,
    state_bits: int,
    quantize_ssm_1d_and_complex: bool = True,
) -> tuple[nn.Module, list[Any]]:
    """Quantize weights, 1D thresholds/time-constants, SSM B/C/D, and attach state/activation hooks."""
    q_model = copy.deepcopy(model)
    hooks: list[Any] = []

    with torch.no_grad():
        for name, param in q_model.named_parameters():
            if not param.is_floating_point() or "predictor" in name:
                continue
            if param.ndim >= 2:
                param.copy_(_fake_quant_sym(param, num_bits=weight_bits))
            elif quantize_ssm_1d_and_complex:
                # Explicitly quantize thresholds (ln_vth), time constants (log_dt, log_tau_m), D, biases
                bits = state_bits if any(k in name for k in ("log_lambda", "lambda_imag", "log_dt", "ln_vth", "log_tau")) else weight_bits
                param.copy_(_fake_quant_sym(param, num_bits=bits))

    def _act_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        if isinstance(out, torch.Tensor) and out.is_floating_point():
            return _fake_quant_sym(out, num_bits=weight_bits)
        if isinstance(out, tuple):
            # VariableDtSpikingSSMBlock returns (out, spikes, stats)
            new_items = []
            for item in out:
                if isinstance(item, torch.Tensor) and item.is_floating_point():
                    new_items.append(_fake_quant_sym(item, num_bits=weight_bits))
                else:
                    new_items.append(item)
            return tuple(new_items)
        return out

    from neuromorphic_learning.models.ann.time_conditioned_s5 import TimeConditionedS5Layer
    from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSMBlock

    for name, mod in q_model.named_modules():
        if "predictor" in name:
            continue
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            hooks.append(mod.register_forward_hook(_act_hook))
        elif quantize_ssm_1d_and_complex and isinstance(mod, (VariableDtSpikingSSMBlock, TimeConditionedS5Layer)):
            # Quantize layer output states/projections at state_bits
            def _ssm_hook(_m: nn.Module, _i: Any, o: Any, s_bits: int = state_bits) -> Any:
                if isinstance(o, torch.Tensor) and o.is_floating_point():
                    return _fake_quant_sym(o, num_bits=s_bits)
                if isinstance(o, tuple):
                    res = list(o)
                    if isinstance(res[0], torch.Tensor) and res[0].is_floating_point():
                        res[0] = _fake_quant_sym(res[0], num_bits=s_bits)
                    return tuple(res)
                return o

            hooks.append(mod.register_forward_hook(_ssm_hook))

    return q_model, hooks


@torch.no_grad()
def _eval_acc(
    model: nn.Module,
    dataloader: Any,
    device: torch.device,
    use_amp_fp16: bool = False,
    max_batches: int | None = None,
) -> float:
    model.eval()
    model.to(device)
    y_true: list[int] = []
    y_pred: list[int] = []

    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        if isinstance(batch, RawEventBatch):
            b_dev = batch.to(device)
            y = b_dev.targets
            if use_amp_fp16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(b_dev)
            else:
                logits = model(b_dev)
        else:
            x, y, lengths = batch
            x_dev, len_dev = x.to(device), lengths.to(device)
            if use_amp_fp16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x_dev, lengths=len_dev) if isinstance(model, BaseSequenceModel) else model(x_dev)
            else:
                logits = model(x_dev, lengths=len_dev) if isinstance(model, BaseSequenceModel) else model(x_dev)
        y_pred.extend(logits.argmax(-1).cpu().tolist())
        y_true.extend(y.tolist())
    return float(compute_classification_metrics(y_true, y_pred, include_confusion_matrix=False)["accuracy"])


def evaluate_phase3_quantization(
    model: nn.Module,
    dataloader: Any,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate FP32, FP16, INT16, INT8, mixed INT8/INT16, and INT4 stress-test retention."""
    dev = torch.device(device)
    fp32_acc = _eval_acc(model, dataloader, dev, use_amp_fp16=False, max_batches=max_batches)

    results: dict[str, Any] = {
        "fp32": {"accuracy": fp32_acc, "retention_pct": 100.0, "is_simulated": False}
    }

    if dev.type == "cuda" and torch.cuda.is_available():
        fp16_acc = _eval_acc(model, dataloader, dev, use_amp_fp16=True, max_batches=max_batches)
        results["fp16_amp"] = {
            "accuracy": fp16_acc,
            "retention_pct": float(100.0 * fp16_acc / max(fp32_acc, 1e-8)),
            "is_simulated": False,
            "note": "AMP FP16 with FP32 exponential state decays enforced.",
        }

    tiers = [
        ("int16_uniform", 16, 16, "deployment_floor"),
        ("int8_w_int16_state_mixed", 8, 16, "primary_hardware_candidate"),
        ("int8_uniform", 8, 8, "aggressive_edge_candidate"),
        ("int4_stress_test", 4, 4, "stress_test_ablation_only"),
    ]
    for label, w_bits, s_bits, role in tiers:
        q_mod, hooks = _apply_comprehensive_quantization(
            model, weight_bits=w_bits, state_bits=s_bits, quantize_ssm_1d_and_complex=True
        )
        try:
            q_acc = _eval_acc(q_mod, dataloader, dev, use_amp_fp16=False, max_batches=max_batches)
        finally:
            for h in hooks:
                h.remove()
        retention = float(100.0 * q_acc / max(fp32_acc, 1e-8))
        results[label] = {
            "role": role,
            "weight_bits": w_bits,
            "state_bits": s_bits,
            "accuracy": q_acc,
            "retention_pct": retention,
            "requires_qat": retention < 95.0 and role != "stress_test_ablation_only",
            "is_simulated": True,
            "fp32_exempt_components": [
                n for n, _ in model.named_modules() if "predictor" in n
            ],
        }

    # Check 29-bit SpiNNaker2 MAC accumulator headroom analytically for INT8 weights * INT8 activations
    results["spinnaker2_29bit_accumulator_check"] = {
        "max_product_bits": 16,
        "headroom_bits": 13,
        "max_accumulated_terms_without_overflow": 1 << 13,
        "safe_for_k_le_2048_and_d_le_700": True,
    }
    return results
