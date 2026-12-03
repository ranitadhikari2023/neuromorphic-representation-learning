"""Month-8 Decision Gate G3 evaluation and training-memory profiling utilities (WP4)."""

from __future__ import annotations

from typing import Any

import torch


def profile_training_step_peak_memory(
    fn: Any,
    device: torch.device,
) -> int:
    """Measure peak CUDA memory allocated during a single training step (bytes)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    torch.cuda.synchronize(device)
    return int(torch.cuda.max_memory_allocated(device))


def evaluate_gate_g3(
    sg_bptt_acc: float,
    local_acc: float,
    sg_bptt_peak_mem_bytes: int | None = None,
    local_peak_mem_bytes: int | None = None,
    sg_bptt_bwt: float | None = None,
    local_bwt: float | None = None,
) -> dict[str, Any]:
    """Evaluate Month-8 Decision Gate G3 competitiveness criteria.

    A local rule passes G3 iff BOTH:
    1. Accuracy drop ``sg_bptt_acc - local_acc <= 0.03`` (3.0 percentage points).
    2. Either ``>= 2.0x`` training state-memory reduction (``sg_mem / local_mem >= 2.0``)
       OR positive Backward Transfer advantage on Split-SHD (``local_bwt > sg_bptt_bwt`` and ``local_bwt > 0``).
    """
    acc_drop = float(sg_bptt_acc - local_acc)
    acc_ok = acc_drop <= 0.03

    mem_ratio: float | None = None
    mem_ok = False
    if sg_bptt_peak_mem_bytes and local_peak_mem_bytes and local_peak_mem_bytes > 0:
        mem_ratio = float(sg_bptt_peak_mem_bytes / local_peak_mem_bytes)
        mem_ok = mem_ratio >= 2.0

    bwt_gain: float | None = None
    bwt_ok = False
    if sg_bptt_bwt is not None and local_bwt is not None:
        bwt_gain = float(local_bwt - sg_bptt_bwt)
        bwt_ok = (local_bwt > 0.0) and (bwt_gain > 0.0)

    passed = acc_ok and (mem_ok or bwt_ok)
    return {
        "sg_bptt_accuracy": float(sg_bptt_acc),
        "local_accuracy": float(local_acc),
        "accuracy_drop": acc_drop,
        "accuracy_criterion_passed": acc_ok,
        "memory_reduction_ratio": mem_ratio,
        "memory_criterion_passed": mem_ok,
        "bwt_gain": bwt_gain,
        "bwt_criterion_passed": bwt_ok,
        "gate_g3_passed": passed,
        "fallback_action": "none" if passed else "retain_sg_bptt_parallel_scan_for_deployment",
    }
