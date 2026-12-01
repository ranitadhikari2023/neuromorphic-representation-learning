"""Rate-coded Spiking Neural Network baseline using snnTorch.

Input Encoding Documentation
----------------------------
Continuous-valued inputs are converted to spike trains explicitly via one of two
documented modes (never mislabelled as event-driven tokenization):

1. ``rate_bernoulli``: Continuous inputs ``x`` are mapped into firing probabilities
   ``p in [0, 1]`` via ``sigmoid(gain * x + offset)`` (or clamping if already in
   ``[0, 1]``), then sampled across ``num_substeps`` simulation steps per input step
   using Bernoulli spike generation (consistent with ``snntorch.spikegen.rate``).
2. ``direct_spikes``: Pre-binned binary spike inputs (e.g. SHD/N-MNIST ``ToFrame``
   with ``normalize="binary"``) are fed directly step-by-step (optionally repeated
   over ``num_substeps``).
"""

from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import spikegen, surrogate

from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput, pool_sequence


def _resolve_surrogate(name: str, slope: float = 25.0):
    name_l = name.lower()
    if name_l == "fast_sigmoid":
        return surrogate.fast_sigmoid(slope=slope)
    if name_l == "atan":
        return surrogate.atan(alpha=2.0)
    if name_l == "sigmoid":
        return surrogate.sigmoid(slope=slope)
    raise ValueError(f"Unsupported surrogate gradient: {name}")


def encode_rate_spikes(
    x: torch.Tensor,
    mode: str = "rate_bernoulli",
    num_substeps: int = 1,
    gain: float = 1.0,
    offset: float = 0.0,
    prob_mapping: str = "sigmoid",
) -> torch.Tensor:
    """Convert input tensor ``(B, T, F)`` into spike tensor ``(B, T * num_substeps, F)``.

    Args:
        x: Input sequence tensor ``(B, T, F)``.
        mode: ``"rate_bernoulli"`` or ``"direct_spikes"``.
        num_substeps: Number of simulation substeps per input frame.
        gain: Scaling applied before probability mapping.
        offset: Bias applied before probability mapping.
        prob_mapping: ``"sigmoid"`` or ``"clamp"`` for probability conversion.
    """
    if mode == "direct_spikes":
        spikes = (x > 0).to(x.dtype)
        if num_substeps > 1:
            spikes = spikes.repeat_interleave(num_substeps, dim=1)
        return spikes

    if mode != "rate_bernoulli":
        raise ValueError(f"Unsupported rate coding mode: {mode}")

    scaled = gain * x + offset
    if prob_mapping == "sigmoid":
        probs = torch.sigmoid(scaled)
    elif prob_mapping == "clamp":
        probs = torch.clamp(scaled, 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported prob_mapping: {prob_mapping}")

    if num_substeps == 1:
        return torch.bernoulli(probs)

    # Expand each input frame into `num_substeps` Bernoulli rate samples via snntorch.spikegen.rate
    bsz, t_len, feat = probs.shape
    flat_probs = probs.reshape(bsz * t_len, feat)
    # spikegen.rate returns (num_substeps, B*T, F)
    rate_train: torch.Tensor = spikegen.rate(flat_probs, num_steps=num_substeps)
    return rate_train.permute(1, 0, 2).reshape(bsz, t_len * num_substeps, feat)


class _RateSNNStepCore(nn.Module):
    """Stateful per-timestep LIF core compatible with NeuroBench ``SNNTorchModel``."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        num_classes: int,
        beta: float = 0.9,
        threshold: float = 1.0,
        learn_beta: bool = False,
        learn_threshold: bool = False,
        reset_mechanism: str = "subtract",
        surrogate_name: str = "fast_sigmoid",
        surrogate_slope: float = 25.0,
        dropout: float = 0.1,
        readout_mode: str = "rate",
    ) -> None:
        super().__init__()
        self.readout_mode = readout_mode
        spike_grad = _resolve_surrogate(surrogate_name, slope=surrogate_slope)
        dims = [input_dim, *hidden_dims]
        self.linears = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_dims))]
        )
        self.lifs = nn.ModuleList(
            [
                snn.Leaky(
                    beta=beta,
                    threshold=threshold,
                    spike_grad=spike_grad,
                    learn_beta=learn_beta,
                    learn_threshold=learn_threshold,
                    reset_mechanism=reset_mechanism,
                    init_hidden=False,
                )
                for _ in hidden_dims
            ]
        )
        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout) if dropout > 0.0 else nn.Identity() for _ in hidden_dims]
        )
        self.readout_linear = nn.Linear(hidden_dims[-1], num_classes)
        self.readout_lif = snn.Leaky(
            beta=beta,
            threshold=threshold,
            spike_grad=spike_grad,
            learn_beta=learn_beta,
            learn_threshold=learn_threshold,
            reset_mechanism=reset_mechanism,
            init_hidden=False,
        )
        self._mems: list[torch.Tensor] = []
        self._readout_mem: torch.Tensor | None = None

    def reset(self) -> None:
        """Reset all membrane potentials prior to a new sequence batch."""
        self._mems = []
        self._readout_mem = None

    def step(self, x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Advance one simulation timestep on input ``x_t`` of shape ``(B, input_dim)``."""
        if not self._mems:
            self._mems = [lif.init_leaky() for lif in self.lifs]
            self._readout_mem = self.readout_lif.init_leaky()

        h = x_t
        layer_spikes: list[torch.Tensor] = []
        for idx, (linear, lif, drop) in enumerate(zip(self.linears, self.lifs, self.dropouts, strict=False)):
            cur = linear(h)
            spk, self._mems[idx] = lif(cur, self._mems[idx])
            layer_spikes.append(spk)
            h = drop(spk)

        out_cur = self.readout_linear(h)
        out_spk, self._readout_mem = self.readout_lif(out_cur, self._readout_mem)
        return out_spk, self._readout_mem, layer_spikes

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        """Single-step forward for NeuroBench ``SNNTorchModel`` matching ``readout_mode``."""
        out_spk, out_mem, _ = self.step(x_t)
        if self.readout_mode == "membrane":
            return out_mem
        if self.readout_mode == "hybrid":
            return out_mem + out_spk * 5.0
        return out_spk


class RateCodedSNN(BaseSequenceModel):
    """Rate-coded multi-layer LIF SNN baseline built on snnTorch."""

    model_family = "snn_rate"
    baseline_role = "sparse_operation_reference"

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        num_classes: int,
        beta: float = 0.9,
        threshold: float = 1.0,
        learn_beta: bool = False,
        learn_threshold: bool = False,
        reset_mechanism: str = "subtract",
        surrogate_name: str = "fast_sigmoid",
        surrogate_slope: float = 25.0,
        dropout: float = 0.1,
        input_encoding: str = "rate_bernoulli",
        num_substeps: int = 1,
        rate_gain: float = 1.0,
        rate_offset: float = 0.0,
        prob_mapping: str = "sigmoid",
        readout_mode: str = "rate",  # "rate" (mean output spikes) or "membrane" (mean readout mem)
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one hidden layer size.")
        self.input_encoding = input_encoding
        self.num_substeps = int(num_substeps)
        self.rate_gain = float(rate_gain)
        self.rate_offset = float(rate_offset)
        self.prob_mapping = prob_mapping
        self.readout_mode = readout_mode

        self.core = _RateSNNStepCore(
            input_dim=input_dim,
            hidden_dims=list(hidden_dims),
            num_classes=num_classes,
            beta=beta,
            threshold=threshold,
            learn_beta=learn_beta,
            learn_threshold=learn_threshold,
            reset_mechanism=reset_mechanism,
            surrogate_name=surrogate_name,
            surrogate_slope=surrogate_slope,
            dropout=dropout,
            readout_mode=readout_mode,
        )

    def encode_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Convert continuous/binned inputs into binary spike trains."""
        return encode_rate_spikes(
            x,
            mode=self.input_encoding,
            num_substeps=self.num_substeps,
            gain=self.rate_gain,
            offset=self.rate_offset,
            prob_mapping=self.prob_mapping,
        )

    def _run_sequence(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, list[list[torch.Tensor]], torch.Tensor, torch.Tensor]:
        spk_in = self.encode_inputs(x)
        t_steps = spk_in.shape[1]
        self.core.reset()

        n_hidden = len(self.core.lifs)
        hidden_rec: list[list[torch.Tensor]] = [[] for _ in range(n_hidden)]
        out_spk_rec: list[torch.Tensor] = []
        out_mem_rec: list[torch.Tensor] = []

        for step in range(t_steps):
            out_spk, out_mem, layer_spks = self.core.step(spk_in[:, step, :])
            out_spk_rec.append(out_spk)
            out_mem_rec.append(out_mem)
            for idx, spk in enumerate(layer_spks):
                hidden_rec[idx].append(spk)

        out_spk_seq = torch.stack(out_spk_rec, dim=1)  # (B, T_steps, C)
        out_mem_seq = torch.stack(out_mem_rec, dim=1)  # (B, T_steps, C)
        return spk_in, hidden_rec, out_spk_seq, out_mem_seq

    def extract_embeddings(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return length-masked mean spike activity of the final hidden LIF layer."""
        spk_in, hidden_rec, _out_spk_seq, _out_mem_seq = self._run_sequence(x)
        t_steps = spk_in.shape[1]
        last_hidden = torch.stack(hidden_rec[-1], dim=1)  # (B, T_steps, H)
        eff_lengths = (
            (lengths * self.num_substeps).clamp(min=1, max=t_steps)
            if lengths is not None
            else None
        )
        return pool_sequence(last_hidden, lengths=eff_lengths, mode="mean")

    def forward_with_stats(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> ModelOutput:
        spk_in, hidden_rec, out_spk_seq, out_mem_seq = self._run_sequence(x)
        bsz, t_steps, _ = spk_in.shape
        n_hidden = len(self.core.lifs)

        if lengths is not None:
            eff_lengths = (lengths * self.num_substeps).clamp(min=1, max=t_steps)
            mask = (
                torch.arange(t_steps, device=x.device).unsqueeze(0).expand(bsz, t_steps)
                < eff_lengths.unsqueeze(1)
            ).unsqueeze(-1).to(x.dtype)
            denom = mask.sum(dim=1).clamp_min(1.0)
            rate_logits = (out_spk_seq * mask).sum(dim=1) / denom
            mem_logits = (out_mem_seq * mask).sum(dim=1) / denom
        else:
            rate_logits = out_spk_seq.mean(dim=1)
            mem_logits = out_mem_seq.mean(dim=1)

        if self.readout_mode == "rate":
            logits = rate_logits * 10.0  # Scale mean firing rate [0,1] into cross-entropy range
        elif self.readout_mode == "membrane":
            logits = mem_logits
        elif self.readout_mode == "hybrid":
            logits = mem_logits + rate_logits * 5.0
        else:
            raise ValueError(f"Unsupported readout_mode: {self.readout_mode}")

        spike_records: dict[str, torch.Tensor] = {"input_spikes": spk_in.detach()}
        for idx in range(n_hidden):
            spike_records[f"hidden_{idx}"] = torch.stack(hidden_rec[idx], dim=1).detach()
        spike_records["readout"] = out_spk_seq.detach()

        return ModelOutput(
            logits=logits,
            spike_records=spike_records,
            aux_stats={"simulation_steps": t_steps, "input_encoding": self.input_encoding},
        )
