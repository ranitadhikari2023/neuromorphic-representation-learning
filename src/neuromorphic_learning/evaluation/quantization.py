"""Preliminary quantization sensitivity framework (FP32, FP16, INT8, INT4).

Clearly distinguishes native low-bit execution (FP16 CUDA / PyTorch dynamic INT8)
from simulated symmetric weight quantization (fake-quantized INT8/INT4).
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics
from neuromorphic_learning.models.base import BaseSequenceModel


def _fake_quantize_tensor_symmetric(tensor: torch.Tensor, num_bits: int) -> torch.Tensor:
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return tensor
    qmax = float((1 << (num_bits - 1)) - 1)
    qmin = -float(1 << (num_bits - 1))
    max_abs = tensor.abs().amax().clamp_min(1e-8)
    scale = max_abs / qmax
    q = torch.clamp(torch.round(tensor / scale), qmin, qmax)
    return q * scale


def _apply_simulated_weight_quantization(
    model: nn.Module,
    num_bits: int,
    include_1d_params: bool = False,
) -> nn.Module:
    q_model = copy.deepcopy(model)
    with torch.no_grad():
        for name, param in q_model.named_parameters():
            if not param.is_floating_point():
                continue
            # Preserve complex-valued / TorchScript predictor parameters untouched in FP32
            if param.is_complex() or "predictor" in name:
                continue
            if param.ndim >= 2 or (include_1d_params and param.ndim == 1):
                param.copy_(_fake_quantize_tensor_symmetric(param, num_bits=num_bits))
    return q_model


def _register_activation_fake_quant_hooks(
    model: nn.Module,
    num_bits: int,
) -> list[Any]:
    """Attach symmetric fake-quantization hooks on linear/SSM outputs (excluding TorchScript SDN)."""
    hooks: list[Any] = []

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        if isinstance(out, torch.Tensor) and out.is_floating_point():
            return _fake_quantize_tensor_symmetric(out, num_bits=num_bits)
        return out

    for name, mod in model.named_modules():
        if "predictor" in name:
            continue
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            hooks.append(mod.register_forward_hook(_hook))
    return hooks


@torch.no_grad()
def _eval_accuracy(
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
            batch_dev = batch.to(device)
            y = batch.targets
            if use_amp_fp16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(batch_dev)
            else:
                logits = model(batch_dev)
        else:
            x, y, lengths = batch
            x = x.to(device)
            lengths = lengths.to(device)
            if use_amp_fp16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x, lengths=lengths) if isinstance(model, BaseSequenceModel) else model(x)
            else:
                logits = model(x, lengths=lengths) if isinstance(model, BaseSequenceModel) else model(x)
        preds = logits.argmax(dim=-1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(y.tolist())

    return float(compute_classification_metrics(y_true, y_pred, include_confusion_matrix=False)["accuracy"])


def evaluate_quantization_sensitivity(
    model: nn.Module,
    dataloader: Any,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate FP32 baseline alongside FP16, INT8, and INT4 sensitivity checks."""
    dev = torch.device(device)
    base_param_count = sum(p.numel() for p in model.parameters())
    fp32_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    fp32_acc = _eval_accuracy(model, dataloader, dev, use_amp_fp16=False, max_batches=max_batches)

    results: dict[str, Any] = {
        "fp32": {
            "supported": True,
            "quantization_tier": "native",
            "is_native": True,
            "is_simulated": False,
            "execution_mode": "native_fp32",
            "accuracy": fp32_acc,
            "delta_acc_vs_fp32": 0.0,
            "weight_bytes": int(fp32_bytes),
        }
    }

    # FP16 (native AMP on CUDA)
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            fp16_acc = _eval_accuracy(model, dataloader, dev, use_amp_fp16=True, max_batches=max_batches)
            results["fp16"] = {
                "supported": True,
                "quantization_tier": "native",
                "is_native": True,
                "is_simulated": False,
                "execution_mode": "native_cuda_amp_fp16",
                "accuracy": fp16_acc,
                "delta_acc_vs_fp32": float(fp16_acc - fp32_acc),
                "theoretical_weight_bytes": int(base_param_count * 2),
            }
        except Exception as exc:
            results["fp16"] = {
                "supported": False,
                "quantization_tier": "unsupported",
                "is_native": True,
                "is_simulated": False,
                "reason": str(exc),
            }
    else:
        results["fp16"] = {
            "supported": False,
            "quantization_tier": "unsupported",
            "is_native": True,
            "is_simulated": False,
            "reason": "FP16 AMP evaluation requires CUDA device.",
        }

    # INT8: try PyTorch dynamic quantization on CPU when compatible, plus simulated weight checks
    try:
        cpu_model = copy.deepcopy(model).cpu().eval()
        # Only attempt native dynamic quant if model has no complex parameters (S5/SS4D use complex ops)
        has_complex = any(p.is_complex() for p in cpu_model.parameters()) or any(
            "S5" in type(m).__name__ or "SS4D" in type(m).__name__ for m in cpu_model.modules()
        )
        if not has_complex:
            q_dyn = torch.ao.quantization.quantize_dynamic(
                cpu_model, {nn.Linear, nn.GRU}, dtype=torch.qint8
            )
            int8_dyn_acc = _eval_accuracy(
                q_dyn, dataloader, torch.device("cpu"), use_amp_fp16=False, max_batches=max_batches
            )
            results["int8_dynamic_cpu"] = {
                "supported": True,
                "quantization_tier": "native",
                "is_native": True,
                "is_simulated": False,
                "execution_mode": "native_pytorch_dynamic_int8_cpu",
                "accuracy": int8_dyn_acc,
                "delta_acc_vs_fp32": float(int8_dyn_acc - fp32_acc),
                "theoretical_weight_bytes": int(base_param_count),
            }
        else:
            results["int8_dynamic_cpu"] = {
                "supported": False,
                "quantization_tier": "unsupported",
                "is_native": True,
                "is_simulated": False,
                "reason": "Architecture contains FFT/complex SSM operators unsupported by PyTorch dynamic INT8.",
            }
    except Exception as exc:
        results["int8_dynamic_cpu"] = {
            "supported": False,
            "quantization_tier": "unsupported",
            "is_native": True,
            "is_simulated": False,
            "reason": str(exc),
        }

    # Simulated symmetric weight-only + optional 1D/activation INT16, INT8, and INT4
    from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier

    is_phase2_tokenized = isinstance(model, TokenizedSequenceClassifier)
    for bits in (16, 8, 4):
        key = f"int{bits}_simulated"
        try:
            sim_model = _apply_simulated_weight_quantization(
                model,
                num_bits=bits,
                include_1d_params=is_phase2_tokenized,
            )
            hooks = _register_activation_fake_quant_hooks(sim_model, num_bits=bits) if is_phase2_tokenized else []
            try:
                sim_acc = _eval_accuracy(sim_model, dataloader, dev, use_amp_fp16=False, max_batches=max_batches)
            finally:
                for h in hooks:
                    h.remove()
            results[key] = {
                "supported": True,
                "quantization_tier": "simulated",
                "is_native": False,
                "is_simulated": True,
                "execution_mode": (
                    f"simulated_symmetric_int{bits}_weights_1d_and_activations"
                    if is_phase2_tokenized
                    else f"simulated_symmetric_int{bits}_weight_quantization"
                ),
                "accuracy": sim_acc,
                "delta_acc_vs_fp32": float(sim_acc - fp32_acc),
                "theoretical_weight_bytes": int((base_param_count * bits) // 8),
                "quantized_1d_parameters": is_phase2_tokenized,
                "quantized_activations": is_phase2_tokenized,
                "fp32_exempt_components": (
                    ["SDNNeuron.predictor (TorchScript)", "S4DKernel/SS4DBlock complex/rfft ops"]
                    if is_phase2_tokenized
                    else []
                ),
            }
        except Exception as exc:
            results[key] = {
                "supported": False,
                "quantization_tier": "unsupported",
                "is_native": False,
                "is_simulated": True,
                "reason": str(exc),
            }

    results["hardware_aware_readiness"] = {
        "target_precisions": ["int8", "int16"],
        "qat_implemented": True,
        "quantization_scope": (
            "Matrix weights, 1D biases/thresholds/time-constants, graded payloads, and Linear/Conv1d activations "
            "are simulated; TorchScript SDNNeuron predictor and FFT convolutions remain FP32."
            if is_phase2_tokenized
            else "Matrix parameters (ndim >= 2)."
        ),
        "notes": (
            "Simulated fixed-point evaluations are software approximations (is_simulated=True, is_native=False); "
            "physical silicon deployment targets SpiNNaker2 and Intel Loihi 2."
        ),
    }

    return results
