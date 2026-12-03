"""Spiking activation and reset dynamics for VariableDtSpikingSSM (WP2/WP3).

Supports:
- Mode A (``parallel_no_reset``): Binary-S4D-style parallel post-scan surrogate spiking.
- Mode B (``sequential_reset``): Explicit variable-Delta-t leaky membrane integration
  with hard/subtract threshold reset over K tokens.
- Binary {0, 1} spikes as well as 8-bit / 16-bit STE-quantized graded spike payloads
  that strictly preserve zero-valued sparsity.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import (
    piecewise_quadratic_surrogate,
)

SUPPORTED_SPIKING_MODES = ("parallel_no_reset", "sequential_reset")
SUPPORTED_OUTPUT_MODES = ("binary", "graded_8bit", "graded_16bit")


class SpikingSSMResetNeuron(nn.Module):
    """Post-SSM spiking nonlinearity with parallel or sequential variable-dt reset."""

    def __init__(
        self,
        d_model: int,
        spiking_mode: str = "parallel_no_reset",
        output_mode: str = "binary",
        learnable_vth: bool = True,
        init_vth: float = 1.0,
        init_tau_m_sec: float = 0.02,
        reset_mode: str = "subtract",
    ) -> None:
        super().__init__()
        if spiking_mode not in SUPPORTED_SPIKING_MODES:
            raise ValueError(
                f"Unsupported spiking_mode '{spiking_mode}'. Expected one of {SUPPORTED_SPIKING_MODES}."
            )
        if output_mode not in SUPPORTED_OUTPUT_MODES:
            raise ValueError(
                f"Unsupported output_mode '{output_mode}'. Expected one of {SUPPORTED_OUTPUT_MODES}."
            )
        if reset_mode not in ("subtract", "zero"):
            raise ValueError(f"Unsupported reset_mode '{reset_mode}'.")

        self.d_model = int(d_model)
        self.spiking_mode = str(spiking_mode)
        self.output_mode = str(output_mode)
        self.reset_mode = str(reset_mode)

        init_ln = math.log(max(1e-4, float(init_vth)))
        if learnable_vth:
            self.ln_vth = nn.Parameter(torch.full((d_model,), init_ln))
        else:
            self.register_buffer("ln_vth", torch.full((d_model,), init_ln))

        init_log_tau = math.log(max(1e-4, float(init_tau_m_sec)))
        self.log_tau_m = nn.Parameter(torch.full((d_model,), init_log_tau))

        self.graded_quantizer: nn.Module | None = None
        if output_mode in ("graded_8bit", "graded_16bit"):
            from neuromorphic_learning.tokenization.graded import GradedQuantizer

            bits = 8 if output_mode == "graded_8bit" else 16
            self.graded_quantizer = GradedQuantizer(bits=bits, symmetric=True)

    def get_threshold(self) -> torch.Tensor:
        return torch.exp(self.ln_vth.float().clamp(min=-6.0, max=4.0))

    def get_tau_m_sec(self) -> torch.Tensor:
        return torch.exp(self.log_tau_m.float().clamp(min=-7.0, max=2.0))

    def _emit_from_normalized(self, u_norm: torch.Tensor) -> torch.Tensor:
        s_bin = piecewise_quadratic_surrogate(u_norm - 1.0)
        if self.output_mode == "binary":
            return s_bin
        graded = s_bin * (1.0 + F.relu(u_norm - 1.0))
        if self.graded_quantizer is not None:
            graded = self.graded_quantizer(graded)
        return graded

    def forward(
        self,
        y: torch.Tensor,
        delta_t_sec: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        *,
        override_spiking_mode: str | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Apply spiking activation to ``y`` of shape ``(B, K, H)``."""
        mode = override_spiking_mode or self.spiking_mode
        if mode not in SUPPORTED_SPIKING_MODES:
            raise ValueError(f"Unsupported spiking_mode '{mode}'.")

        bsz, k_len, h_dim = y.shape
        vth = self.get_threshold().view(1, 1, h_dim)

        if mode == "parallel_no_reset":
            u_norm = y.float() / vth
            spikes = self._emit_from_normalized(u_norm)
            if valid_mask is not None:
                spikes = spikes * valid_mask.unsqueeze(-1).to(spikes.dtype)
            return spikes.to(y.dtype), {"membrane_final": u_norm[:, -1, :].detach()}

        # Mode B: sequential variable-Delta-t leaky integrate-and-reset
        if delta_t_sec is None:
            dt_s = torch.full((bsz, k_len), 0.01, dtype=torch.float32, device=y.device)
        else:
            dt_s = delta_t_sec.float()

        with torch.amp.autocast("cuda", enabled=False):
            tau_m = self.get_tau_m_sec().view(1, h_dim)  # (1, H)
            alpha = torch.exp(-dt_s.unsqueeze(-1) / tau_m.unsqueeze(1))  # (B, K, H)
            vth_2d = vth.view(1, h_dim)
            y_f = y.float()

            u = torch.zeros((bsz, h_dim), dtype=torch.float32, device=y.device)
            s_prev = torch.zeros((bsz, h_dim), dtype=torch.float32, device=y.device)
            out_list: list[torch.Tensor] = []

            for k in range(k_len):
                if self.reset_mode == "subtract":
                    u_cand = alpha[:, k, :] * u + y_f[:, k, :] - vth_2d * s_prev
                else:
                    u_cand = alpha[:, k, :] * u * (1.0 - s_prev) + y_f[:, k, :]

                if valid_mask is not None:
                    m_k = valid_mask[:, k].unsqueeze(-1).to(torch.float32)
                    u = m_k * u_cand + (1.0 - m_k) * u
                else:
                    u = u_cand

                u_norm_k = u / vth_2d
                s_bin_k = piecewise_quadratic_surrogate(u_norm_k - 1.0)
                if valid_mask is not None:
                    m_k = valid_mask[:, k].unsqueeze(-1).to(torch.float32)
                    s_bin_k = s_bin_k * m_k

                if self.output_mode == "binary":
                    s_emit_k = s_bin_k
                else:
                    s_emit_k = s_bin_k * (1.0 + F.relu(u_norm_k - 1.0))
                    if self.graded_quantizer is not None:
                        s_emit_k = self.graded_quantizer(s_emit_k)

                out_list.append(s_emit_k)
                s_prev = s_bin_k.detach()

            spikes_seq = torch.stack(out_list, dim=1)
        return spikes_seq.to(y.dtype), {"membrane_final": (u / vth_2d).detach()}
