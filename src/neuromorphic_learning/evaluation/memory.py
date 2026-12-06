"""Memory footprint measurement separating training and inference memory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.models.base import BaseSequenceModel, RawEventSequenceModel


def get_cpu_rss_bytes() -> int | None:
    """Return current process resident set size (RSS) in bytes when psutil is present."""
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def estimate_state_footprint_bytes(
    model: nn.Module,
    batch_size: int = 1,
    seq_len: int = 1,
) -> dict[str, Any]:
    """Estimate dynamic dynamic recurrent/membrane state footprint (bytes) per step."""
    from neuromorphic_learning.models.ann.gru import GRUBaseline
    from neuromorphic_learning.models.ann.s5 import S5Baseline
    from neuromorphic_learning.models.ann.time_conditioned_s5 import TimeConditionedS5
    from neuromorphic_learning.models.snn.rate_snn import RateCodedSNN
    from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import SpikingSSMBaseline
    from neuromorphic_learning.models.spiking_ssm.time_features import LogDtSequenceControl
    from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM
    from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier

    if isinstance(model, TokenizedSequenceClassifier):
        return estimate_state_footprint_bytes(model.backbone, batch_size=batch_size, seq_len=seq_len)
    if isinstance(model, LogDtSequenceControl):
        return estimate_state_footprint_bytes(model.inner, batch_size=batch_size, seq_len=seq_len)

    state_elements = 0
    details = ""
    if isinstance(model, RateCodedSNN):
        hidden_neurons = sum(int(lin.out_features) for lin in model.core.linears)
        readout_neurons = int(model.core.readout_linear.out_features)
        state_elements = int(batch_size * (hidden_neurons + readout_neurons))
        details = "RateCodedSNN membrane state (FP32: 4 bytes/neuron)"
    elif isinstance(model, GRUBaseline):
        dirs = 2 if model.gru.bidirectional else 1
        state_elements = int(batch_size * model.gru.num_layers * dirs * model.gru.hidden_size)
        details = "GRU hidden state (FP32: 4 bytes/unit)"
    elif isinstance(model, (S5Baseline, TimeConditionedS5)):
        n_layers = len(model.blocks)
        p_dim = int(model.blocks[0].ssm.state_dim)  # type: ignore[union-attr, arg-type]
        return {
            "state_elements_per_step": int(batch_size * n_layers * p_dim),
            "state_bytes": int(batch_size * n_layers * p_dim * 8),
            "notes": f"{type(model).__name__} complex64 diagonal state (8 bytes/state)",
        }
    elif isinstance(model, VariableDtSpikingSSM):
        n_layers = len(model.blocks)
        p_dim = int(model.state_dim)
        h_dim = int(model.d_model)
        mem_elems = int(batch_size * n_layers * h_dim) if model.spiking_mode == "sequential_reset" else 0
        ssm_elems = int(batch_size * n_layers * p_dim)
        return {
            "state_elements_per_step": ssm_elems + mem_elems,
            "state_bytes": int(ssm_elems * 8 + mem_elems * 4),
            "notes": (
                f"VariableDtSpikingSSM complex64 state ({ssm_elems}x8B) + "
                f"membrane state ({mem_elems}x4B, mode={model.spiking_mode})"
            ),
        }
    elif isinstance(model, SpikingSSMBaseline):
        n_layers = len(model.blocks)
        h_dim = int(model.blocks[0].h)  # type: ignore[arg-type]
        n_dim = int(model.blocks[0].d_state)  # type: ignore[arg-type]
        return {
            "state_elements_per_step": int(batch_size * n_layers * h_dim * (n_dim // 2)),
            "state_bytes": int(batch_size * n_layers * h_dim * (n_dim // 2) * 8),
            "notes": "SpikingSSMs recurrent complex state equivalent (8 bytes/complex element)",
        }

    return {
        "state_elements_per_step": state_elements,
        "state_bytes": int(state_elements * 4),
        "notes": details or f"Stateless or attention-cached (seq_len={seq_len})",
    }


@torch.no_grad()
def measure_inference_memory(
    model: nn.Module,
    sample_batch: torch.Tensor | RawEventBatch,
    lengths: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure static model footprint and peak GPU/CPU inference memory."""
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    param_count = int(sum(p.numel() for p in model.parameters()))
    trainable_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    param_bytes = int(
        sum(p.numel() * p.element_size() for p in model.parameters())
        + sum(b.numel() * b.element_size() for b in model.buffers())
    )

    ckpt_bytes: int | None = None
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        ckpt_bytes = int(Path(checkpoint_path).stat().st_size)

    peak_alloc = 0
    peak_reserved = 0
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    if isinstance(sample_batch, RawEventBatch):
        raw_in = sample_batch.to(dev)
        out = cast(RawEventSequenceModel, model).forward_with_stats(raw_in) if isinstance(model, BaseSequenceModel) else model(raw_in)
        bs = raw_in.batch_size
        tok_out = out.aux_stats.get("tokenization_output") if hasattr(out, "aux_stats") else None
        seq_len = int(tok_out.tokens.shape[1]) if tok_out is not None else 1
    else:
        x_in = sample_batch.to(dev)
        l_in = lengths.to(dev) if lengths is not None else None
        if isinstance(model, BaseSequenceModel):
            _ = model(x_in, lengths=l_in)
        else:
            _ = model(x_in)
        bs = int(sample_batch.shape[0])
        seq_len = int(sample_batch.shape[1]) if sample_batch.ndim >= 2 else 1

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
        peak_alloc = int(torch.cuda.max_memory_allocated(dev))
        peak_reserved = int(torch.cuda.max_memory_reserved(dev))

    state_info_per_sample = estimate_state_footprint_bytes(model, batch_size=1, seq_len=seq_len)
    state_info_batch = estimate_state_footprint_bytes(model, batch_size=bs, seq_len=seq_len)

    return {
        "parameter_count": param_count,
        "trainable_parameter_count": trainable_count,
        "parameter_and_buffer_bytes": param_bytes,
        "checkpoint_size_bytes": ckpt_bytes,
        "inference_peak_gpu_allocated_bytes": peak_alloc,
        "inference_peak_gpu_reserved_bytes": peak_reserved,
        "cpu_rss_bytes": get_cpu_rss_bytes(),
        "model_state_footprint_per_sample": state_info_per_sample,
        "model_state_footprint_batch": state_info_batch,
        "device": str(dev),
    }
