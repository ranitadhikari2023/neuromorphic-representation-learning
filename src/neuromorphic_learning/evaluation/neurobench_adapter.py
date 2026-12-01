"""NeuroBench 2.4.0 integration adapter preserving official metric definitions.

Supports:
- ``RateCodedSNN`` via ``neurobench.models.SNNTorchModel(model.core)``
- ``GRUBaseline`` via ``neurobench.models.TorchModel`` (with ``lengths`` stripped
  via preprocessor/wrapper so standard ``(B, T, F)`` batches run cleanly)
- Transparent reporting of layers/architectures not natively covered by
  NeuroBench 2.4.0 ``SUPPORTED_LAYERS`` (``TransformerBaseline``, ``S5Baseline``,
  ``SpikingSSMBaseline``).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from neurobench.benchmarks import Benchmark
from neurobench.metrics.static import ConnectionSparsity, Footprint, ParameterCount
from neurobench.metrics.workload import (
    ActivationSparsity,
    ClassificationAccuracy,
    SynapticOperations,
)
from neurobench.models import SNNTorchModel, TorchModel
from torch.utils.data import DataLoader, TensorDataset

from neuromorphic_learning.models.ann.gru import GRUBaseline
from neuromorphic_learning.models.snn.rate_snn import RateCodedSNN


class _RateSNNReadoutPostProcessor:
    """Pool SNNTorchModel spike output ``(B, T, C)`` into predicted class IDs ``(B,)``."""

    def __call__(self, spikes: torch.Tensor) -> torch.Tensor:
        return spikes.mean(dim=1).argmax(dim=-1)


class _ArgmaxPostProcessor:
    """Convert logits ``(B, C)`` into predicted class IDs ``(B,)`` for NeuroBench."""

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=-1)


class _LengthStrippingWrapper(nn.Module):
    """Wrap sequence models whose forward accepts ``(x, lengths=...)`` for TorchModel."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.inner = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.inner(x)
        return out


def check_neurobench_compatibility(model: nn.Module) -> tuple[bool, str]:
    """Check whether NeuroBench 2.4.0 natively hooks this model's core layers."""
    if isinstance(model, RateCodedSNN):
        return True, "Compatible via SNNTorchModel(model.core) with snn.SpikingNeuron & nn.Linear hooks"
    if isinstance(model, GRUBaseline):
        return (
            True,
            "Compatible via TorchModel wrapping nn.Linear and nn.GRU (note: NeuroBench 2.4.0 "
            "single_layer_MACs returns 0 for multi-step nn.GRU and counts only nn.Linear classifier MACs; "
            "custom analytical SynOps supplements full GRU MAC accounting).",
        )
    return (
        False,
        f"{type(model).__name__} relies on attention/FFT/complex-SSM layers outside NeuroBench 2.4.0 "
        "SUPPORTED_LAYERS (Linear, Conv, RNNBase, RNNCellBase); custom evaluation metrics apply.",
    )


def run_neurobench_evaluation(
    model: nn.Module,
    dataloader: DataLoader[Any],
    device: str = "cpu",
    max_batches: int | None = 5,
) -> dict[str, Any]:
    """Execute official NeuroBench 2.4.0 Algorithm Track metrics on compatible models."""
    compatible, note = check_neurobench_compatibility(model)
    if not compatible:
        return {
            "neurobench_compatible": False,
            "measurement_source": "custom_analytical_fallback",
            "compatibility_note": note,
            "supported_tracks": ["custom_framework_fallback"],
        }

    # Collect a bounded NeuroBench-formatted TensorDataset (inputs, targets)
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x, y, _lengths = batch
        if isinstance(model, RateCodedSNN):
            with torch.no_grad():
                x = model.encode_inputs(x)
        xs.append(x.cpu())
        ys.append(y.cpu())

    if not xs:
        return {"neurobench_compatible": False, "compatibility_note": "Empty dataloader."}

    nb_loader = DataLoader(
        TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0)),
        batch_size=dataloader.batch_size or 32,
        shuffle=False,
    )

    static_metrics = [Footprint, ParameterCount, ConnectionSparsity]
    workload_metrics = [ActivationSparsity, SynapticOperations, ClassificationAccuracy]

    if isinstance(model, RateCodedSNN):
        nb_model = SNNTorchModel(model.core, custom_forward=False)
        postprocessors: list[Any] = [_RateSNNReadoutPostProcessor()]
    else:
        nb_model = TorchModel(_LengthStrippingWrapper(model))
        postprocessors = [_ArgmaxPostProcessor()]

    bench = Benchmark(
        model=nb_model,
        dataloader=nb_loader,
        preprocessors=[],
        postprocessors=postprocessors,
        metric_list=[static_metrics, workload_metrics],
    )
    results = bench.run(quiet=True, device=device)
    bench.workload_metric_manager.cleanup_hooks(nb_model)

    return {
        "neurobench_compatible": True,
        "measurement_source": "official_neurobench_2.4.0",
        "compatibility_note": note,
        "neurobench_version": "2.4.0",
        "samples_evaluated": int(sum(t.shape[0] for t in xs)),
        "results": results,
    }
