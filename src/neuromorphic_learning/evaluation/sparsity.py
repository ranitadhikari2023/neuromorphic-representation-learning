"""Spike sparsity, firing statistics, and ANN activation sparsity metrics.

Mathematical Definitions
------------------------
For any recorded spiking tensor ``S`` with shape ``(B, T, N)`` (or ``(B, T, ...)``):
- Total spikes: ``N_spk = sum(S != 0)`` (or ``sum(S)`` for binary ``{0,1}`` spikes).
- Total neuron-steps: ``N_total = B * T * N``.
- Average firing rate (per neuron per timestep): ``r = N_spk / N_total``.
- Spike sparsity: ``sparsity = 1 - (N_spk / N_total) = count(S == 0) / N_total``.
- Average spikes per neuron (per sample): ``mean_n(sum_{b,t}(S[b, t, n]) / B)``.
- Fraction of silent neurons: ``mean_n(1[sum_{b,t}(S[b, t, n]) == 0])``.

ANN activation sparsity measures zero-valued outputs of non-spiking ANN layers
(e.g., ReLU) and is strictly separated from SNN spike sparsity.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def mask_spike_records(
    spike_records: dict[str, torch.Tensor],
    lengths: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Zero out padded timestep positions beyond ``lengths`` in recorded spike tensors."""
    if lengths is None or not spike_records:
        return spike_records
    len_flat = lengths.detach().to(torch.long).reshape(-1)
    masked: dict[str, torch.Tensor] = {}
    for name, spk in spike_records.items():
        if spk.ndim >= 2 and spk.shape[0] == len_flat.shape[0]:
            t_max = int(spk.shape[1])
            step_idx = torch.arange(t_max, device=spk.device).unsqueeze(0)
            valid_mask = step_idx < len_flat.to(spk.device).unsqueeze(1)
            while valid_mask.ndim < spk.ndim:
                valid_mask = valid_mask.unsqueeze(-1)
            masked[name] = spk * valid_mask.to(spk.dtype)
        else:
            masked[name] = spk
    return masked


class SpikeStatsAccumulator:
    """Accumulate exact spike counts and neuron activity distributions across batches."""

    def __init__(self) -> None:
        self._layer_spikes: dict[str, float] = {}
        self._layer_elements: dict[str, int] = {}
        self._layer_neuron_fired: dict[str, torch.Tensor] = {}
        self._layer_neuron_totals: dict[str, torch.Tensor] = {}
        self._samples_seen: int = 0

    def update(
        self,
        spike_records: dict[str, torch.Tensor],
        batch_size: int,
        lengths: torch.Tensor | None = None,
    ) -> None:
        if not spike_records:
            return
        records = mask_spike_records(spike_records, lengths=lengths) if lengths is not None else spike_records
        len_cpu = lengths.detach().cpu().to(torch.long).reshape(-1) if lengths is not None else None
        self._samples_seen += int(batch_size)
        for name, spk in records.items():
            spk_cpu = spk.detach().to(torch.float32).cpu()
            nz_count = float(torch.count_nonzero(spk_cpu).item())
            if len_cpu is not None and spk_cpu.ndim >= 2 and spk_cpu.shape[0] == len_cpu.shape[0]:
                valid_steps = int(len_cpu.clamp(min=0, max=spk_cpu.shape[1]).sum().item())
                trailing = int(spk_cpu[0, 0].numel()) if spk_cpu.ndim >= 3 else 1
                total_el = valid_steps * trailing
            else:
                total_el = int(spk_cpu.numel())
            self._layer_spikes[name] = self._layer_spikes.get(name, 0.0) + nz_count
            self._layer_elements[name] = self._layer_elements.get(name, 0) + total_el

            # Collapse batch & time axes -> per-neuron activity across (B, T)
            if spk_cpu.ndim >= 3:
                per_neuron = spk_cpu.reshape(spk_cpu.shape[0], spk_cpu.shape[1], -1).sum(dim=(0, 1))
            elif spk_cpu.ndim == 2:
                per_neuron = spk_cpu.sum(dim=0)
            else:
                per_neuron = spk_cpu.reshape(-1)

            fired_mask = per_neuron > 0
            if name not in self._layer_neuron_fired:
                self._layer_neuron_fired[name] = fired_mask
                self._layer_neuron_totals[name] = per_neuron
            else:
                self._layer_neuron_fired[name] = self._layer_neuron_fired[name] | fired_mask
                self._layer_neuron_totals[name] = self._layer_neuron_totals[name] + per_neuron

    def compute(self, exclude_input: bool = True) -> dict[str, Any]:
        if not self._layer_elements:
            return {"available": False, "reason": "No spike tensors recorded for this model."}

        per_layer: dict[str, Any] = {}
        total_spikes = 0.0
        total_elements = 0
        total_neurons = 0
        total_silent = 0
        sum_avg_spikes_per_neuron = 0.0
        n_samples = max(1, self._samples_seen)

        for name, el_count in self._layer_elements.items():
            spk_count = self._layer_spikes[name]
            rate = spk_count / max(1, el_count)
            sparsity = 1.0 - rate
            fired_vec = self._layer_neuron_fired[name]
            totals_vec = self._layer_neuron_totals[name]
            n_neurons = int(fired_vec.numel())
            n_silent = int((~fired_vec).sum().item())
            n_active = max(0, n_neurons - n_silent)
            mean_spk_sample = float(spk_count / n_samples)
            avg_spk_neuron = float((totals_vec / n_samples).mean().item()) if n_neurons > 0 else 0.0

            layer_entry = {
                "total_spikes": float(spk_count),
                "mean_spikes_per_sample": mean_spk_sample,
                "total_neuron_steps": int(el_count),
                "num_neurons": n_neurons,
                "active_neurons": n_active,
                "fraction_active_neurons": float(n_active / max(1, n_neurons)),
                "average_firing_rate": float(rate),
                "spike_sparsity": float(sparsity),
                "average_spikes_per_neuron_per_sample": avg_spk_neuron,
                "fraction_silent_neurons": float(n_silent / max(1, n_neurons)),
            }
            per_layer[name] = layer_entry

            if exclude_input and name == "input_spikes":
                continue
            total_spikes += spk_count
            total_elements += el_count
            total_neurons += n_neurons
            total_silent += n_silent
            sum_avg_spikes_per_neuron += float((totals_vec / n_samples).sum().item())

        used_input_fallback = False
        if total_elements == 0:
            # Fallback if only input spikes exist
            used_input_fallback = True
            for entry in per_layer.values():
                total_spikes += entry["total_spikes"]
                total_elements += entry["total_neuron_steps"]
                total_neurons += entry["num_neurons"]
                total_silent += int(round(entry["fraction_silent_neurons"] * entry["num_neurons"]))
                sum_avg_spikes_per_neuron += entry["average_spikes_per_neuron_per_sample"] * entry["num_neurons"]

        agg_rate = total_spikes / max(1, total_elements)
        total_active = max(0, total_neurons - total_silent)
        component_scope = (
            "input_spikes_only"
            if used_input_fallback
            else (
                "downstream_spiking_layers_excluding_input"
                if (exclude_input and "input_spikes" in per_layer)
                else "all_recorded_spiking_layers"
            )
        )
        result: dict[str, Any] = {
            "available": True,
            "component_scope": component_scope,
            "samples_evaluated": self._samples_seen,
            "total_spikes": float(total_spikes),
            "mean_spikes_per_sample": float(total_spikes / n_samples),
            "total_neuron_steps": int(total_elements),
            "total_neurons": int(total_neurons),
            "active_neurons": int(total_active),
            "fraction_active_neurons": float(total_active / max(1, total_neurons)),
            "average_firing_rate": float(agg_rate),
            "spike_sparsity": float(1.0 - agg_rate),
            "average_spikes_per_neuron_per_sample": float(
                sum_avg_spikes_per_neuron / max(1, total_neurons)
            ),
            "fraction_silent_neurons": float(total_silent / max(1, total_neurons)),
            "per_layer": per_layer,
        }
        if exclude_input and "input_spikes" in per_layer:
            result["input_spike_statistics"] = per_layer["input_spikes"]
        return result


@torch.no_grad()
def compute_ann_activation_sparsity(
    model: nn.Module,
    dataloader: Any,
    device: torch.device | str = "cpu",
    max_batches: int | None = 10,
) -> dict[str, Any]:
    """Measure zero-activation fraction on ANN non-linearities (ReLU/GELU/Sigmoid).

    Explicitly labelled as ``ann_activation_sparsity`` and never treated as
    equivalent to event-driven SNN spike sparsity.
    """
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    hooks = []
    stats = {"nonzero": 0, "total": 0}
    act_types = (nn.ReLU, nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh)

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        tensor = out[0] if isinstance(out, tuple) else out
        if isinstance(tensor, torch.Tensor):
            stats["nonzero"] += int(torch.count_nonzero(tensor).item())
            stats["total"] += int(tensor.numel())

    for mod in model.modules():
        if isinstance(mod, act_types):
            hooks.append(mod.register_forward_hook(_hook))

    try:
        from neuromorphic_learning.data.base import RawEventBatch

        for b_idx, batch in enumerate(dataloader):
            if max_batches is not None and b_idx >= max_batches:
                break
            if isinstance(batch, RawEventBatch):
                _ = model(batch.to(dev))
            else:
                x, _y, lengths = batch
                x = x.to(dev)
                lengths = lengths.to(dev)
                try:
                    _ = model(x, lengths=lengths)
                except TypeError:
                    _ = model(x)
    finally:
        for h in hooks:
            h.remove()

    if stats["total"] == 0:
        return {"available": False, "reason": "No tracked ANN activation modules fired."}
    return {
        "available": True,
        "metric_type": "ann_activation_sparsity_not_spike_sparsity",
        "nonzero_activations": stats["nonzero"],
        "total_activations": stats["total"],
        "ann_activation_sparsity": float(1.0 - (stats["nonzero"] / stats["total"])),
    }
