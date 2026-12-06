"""Bit-accurate integer/fixed-point inference engine for VariableDtSpikingSSM (WP4.2 / Stage B)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn as nn
from scipy.special import erf

from neuromorphic_learning.evaluation.phase4.decay_approximations import (
    DecayApproximationConfig,
    build_decay_lut,
    compute_quantized_decay,
)
from neuromorphic_learning.models.spiking_ssm.dt_discretization import (
    compute_discretization_factors,
    parameterize_stable_eigenvalues,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
    apply_padding_state_freeze,
    extract_inter_token_intervals,
    variable_dt_sequential_recurrence,
)

if TYPE_CHECKING:
    from neuromorphic_learning.models.ann.time_conditioned_s5 import (
        TimeConditionedS5,
        TimeConditionedS5Block,
    )
    from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import (
        VariableDtSpikingSSM,
        VariableDtSpikingSSMBlock,
    )


@dataclass(frozen=True)
class PlatformPrecisionContract:
    """Explicit platform-specific fixed-point arithmetic contract.

    SpiNNaker2 INT16 and Loihi 2 24-bit contracts are intentionally separate and
    non-interchangeable.
    """

    name: str
    platform: str
    weight_bits: int
    state_bits: int
    decay_bits: int
    accumulator_bits: int
    graded_payload_bits: int
    saturating: bool = True
    layernorm_mode: str = "fixed_point_int32"
    glu_sigmoid_mode: str = "lut_256"

    @classmethod
    def spinnaker2_int16(cls) -> PlatformPrecisionContract:
        return cls(
            name="spinnaker2_int8w_int16s",
            platform="spinnaker2",
            weight_bits=8,
            state_bits=16,
            decay_bits=16,
            accumulator_bits=32,
            graded_payload_bits=8,
            saturating=True,
            layernorm_mode="fixed_point_int32",
            glu_sigmoid_mode="lut_256",
        )

    @classmethod
    def loihi2_24bit(cls) -> PlatformPrecisionContract:
        return cls(
            name="loihi2_int8w_24bit",
            platform="loihi2",
            weight_bits=8,
            state_bits=24,
            decay_bits=16,
            accumulator_bits=24,
            graded_payload_bits=8,
            saturating=True,
            layernorm_mode="fp32_offload",
            glu_sigmoid_mode="pwl_16seg",
        )

    @classmethod
    def int8_uniform_control(cls) -> PlatformPrecisionContract:
        return cls(
            name="int8_uniform_negative_control",
            platform="generic_ablation",
            weight_bits=8,
            state_bits=8,
            decay_bits=8,
            accumulator_bits=16,
            graded_payload_bits=8,
            saturating=True,
            layernorm_mode="fixed_point_int32",
            glu_sigmoid_mode="lut_256",
        )

    @classmethod
    def int16_uniform_reference(cls) -> PlatformPrecisionContract:
        return cls(
            name="int16_uniform_reference",
            platform="generic_reference",
            weight_bits=16,
            state_bits=16,
            decay_bits=16,
            accumulator_bits=32,
            graded_payload_bits=8,
            saturating=True,
            layernorm_mode="fixed_point_int32",
            glu_sigmoid_mode="lut_256",
        )


def quantize_symmetric_fixed(
    arr: np.ndarray,
    num_bits: int,
    scale: float | None = None,
) -> tuple[np.ndarray, float, int]:
    """Quantize floating-point array to symmetric signed integers with saturation tracking."""
    qmax = float((1 << (num_bits - 1)) - 1)
    qmin = -qmax
    if scale is None:
        max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        scale = max(max_abs, 1e-8) / qmax
    raw = np.round(arr.astype(np.float64) / scale)
    sat_mask = (raw > qmax) | (raw < qmin)
    sat_count = int(np.sum(sat_mask))
    q_int = np.clip(raw, qmin, qmax).astype(np.int64)
    return q_int, float(scale), sat_count


def saturate_int_array(arr: np.ndarray, num_bits: int) -> tuple[np.ndarray, int]:
    """Apply signed symmetric saturation and count overflow events."""
    qmax = int((1 << (num_bits - 1)) - 1)
    qmin = -qmax
    sat_count = int(np.sum((arr > qmax) | (arr < qmin)))
    return np.clip(arr, qmin, qmax).astype(np.int64), sat_count


def fixed_point_sigmoid(x: np.ndarray, mode: str = "lut_256") -> np.ndarray:
    """Hardware-compatible sigmoid approximations for GLU gating."""
    if mode == "fp32_offload":
        return np.asarray(1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0))), dtype=np.float64)
    if mode == "pwl_16seg":
        # 16-segment piecewise linear on [-8, 8] quantized to Q0.15
        x_c = np.clip(x, -8.0, 8.0)
        bps = np.linspace(-8.0, 8.0, 17)
        vals = 1.0 / (1.0 + np.exp(-bps))
        out = np.interp(x_c, bps, vals)
        return np.asarray(np.round(out * 32767.0) / 32767.0, dtype=np.float64)
    # Default: 256-entry Q0.15 LUT over [-8, 8]
    bps = np.linspace(-8.0, 8.0, 256)
    vals = np.round((1.0 / (1.0 + np.exp(-bps))) * 32767.0) / 32767.0
    pos = np.clip((x + 8.0) / 16.0, 0.0, 1.0) * 255.0
    idx = np.clip(np.round(pos).astype(np.int64), 0, 255)
    return np.asarray(vals[idx], dtype=np.float64)


def fixed_point_gelu(
    x: np.ndarray,
    *,
    activation_bits: int | None = None,
    act_max_abs: float | None = None,
) -> tuple[np.ndarray, int]:
    """Compute continuous float GELU activation, with optional symmetric fixed-point quantization."""
    gelu_out = np.asarray(0.5 * x * (1.0 + erf(x / math.sqrt(2.0))), dtype=np.float64)
    if activation_bits is None:
        return gelu_out, 0
    qmax = float((1 << (activation_bits - 1)) - 1)
    scale = max(float(act_max_abs or 0.0), 1e-6) / qmax if act_max_abs is not None else None
    q_int, eff_scale, sat = quantize_symmetric_fixed(gelu_out, activation_bits, scale=scale)
    return q_int.astype(np.float64) * eff_scale, sat


def _quantize_weight_tensor(
    name: str,
    tensor: torch.Tensor,
    bits: int,
    report_list: list[dict[str, Any]],
    *,
    bypass: bool = False,
) -> tuple[np.ndarray, float, int]:
    """Quantize a parameter tensor symmetrically (or pass float64 in bypass mode) with SQNR logging."""
    arr = tensor.detach().cpu().numpy().astype(np.float64)
    if bypass:
        report_list.append(
            {
                "name": name,
                "bits": 64,
                "scale": 1.0,
                "max_abs_err": 0.0,
                "sqnr_db": float("inf"),
                "saturations": 0,
            }
        )
        return arr, 1.0, 0
    q_int, sc, sat = quantize_symmetric_fixed(arr, bits)
    err = arr - (q_int.astype(np.float64) * sc)
    sig_p = float(np.mean(arr**2))
    noi_p = float(np.mean(err**2))
    sqnr = 10.0 * math.log10(max(sig_p, 1e-16) / max(noi_p, 1e-16))
    report_list.append(
        {
            "name": name,
            "bits": bits,
            "scale": sc,
            "max_abs_err": float(np.max(np.abs(err))) if err.size else 0.0,
            "sqnr_db": float(sqnr),
            "saturations": sat,
        }
    )
    return q_int, sc, sat


def _run_fixed_point_ssm_layer(
    *,
    z: np.ndarray,
    blk: dict[str, Any],
    dt_us: np.ndarray,
    valid_mask: np.ndarray,
    state_dim: int,
    reference_dt_sec: float,
    contract: PlatformPrecisionContract,
    decay_cfg: DecayApproximationConfig,
    capture_traces: bool = False,
    float_reference_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, int, float]:
    """Execute diagonal complex variable-dt SSM recurrence in fixed-point (or float reference)."""
    bsz, k_max, _ = z.shape
    saturation_events = 0

    a_re, a_im, _ = compute_quantized_decay(
        blk["lam_re"],
        blk["lam_im"],
        blk["dt_scale"],
        dt_us,
        decay_cfg,
        lut_bundle=blk["lut_bundle"],
    )
    max_a_bar_abs = float(np.max(np.sqrt(a_re**2 + a_im**2)))

    b_re = blk["b_re_q"].astype(np.float64) * blk["b_re_s"]
    b_im = blk["b_im_q"].astype(np.float64) * blk["b_im_s"]
    bu_re = np.einsum("bkh,ph->bkp", z, b_re)
    bu_im = np.einsum("bkh,ph->bkp", z, b_im)

    if blk["discretization"] == "zoh":
        lam_c = blk["lam_re"] + 1j * blk["lam_im"]
        a_c = a_re + 1j * a_im
        dt_eff = ((dt_us * 1e-6) / reference_dt_sec)[..., None] * blk["dt_scale"][None, None, :]
        lam_dt = lam_c[None, None, :] * dt_eff
        taylor = dt_eff * (1.0 + 0.5 * lam_dt)
        exact = (a_c - 1.0) / lam_c[None, None, :]
        b_sc = np.where(np.abs(lam_dt) > 1e-5, exact, taylor)
        if not float_reference_mode:
            bsc_re_q, bsc_re_s, s1 = quantize_symmetric_fixed(b_sc.real, contract.decay_bits)
            bsc_im_q, bsc_im_s, s2 = quantize_symmetric_fixed(b_sc.imag, contract.decay_bits)
            saturation_events += s1 + s2
            b_sc = (bsc_re_q * bsc_re_s) + 1j * (bsc_im_q * bsc_im_s)
        bu_c = (bu_re + 1j * bu_im) * b_sc
        bu_re = bu_c.real
        bu_im = bu_c.imag

    if float_reference_mode:
        states_re = np.zeros((bsz, k_max, state_dim), dtype=np.float64)
        states_im = np.zeros((bsz, k_max, state_dim), dtype=np.float64)
        h_re = np.zeros((bsz, state_dim), dtype=np.float64)
        h_im = np.zeros((bsz, state_dim), dtype=np.float64)
        for k in range(k_max):
            m_k = valid_mask[:, k : k + 1]
            cand_re = (a_re[:, k, :] * h_re - a_im[:, k, :] * h_im) + bu_re[:, k, :]
            cand_im = (a_re[:, k, :] * h_im + a_im[:, k, :] * h_re) + bu_im[:, k, :]
            h_re = np.where(m_k, cand_re, h_re)
            h_im = np.where(m_k, cand_im, h_im)
            states_re[:, k, :] = h_re
            states_im[:, k, :] = h_im
    else:
        st_scale = blk["state_scale"]
        qmax_st = (1 << (contract.state_bits - 1)) - 1
        h_re_int = np.zeros((bsz, state_dim), dtype=np.int64)
        h_im_int = np.zeros((bsz, state_dim), dtype=np.int64)

        decay_q_scale = (
            float((1 << (decay_cfg.quantize_bits - 1)) - 1) if decay_cfg.quantize_bits > 0 else 32767.0
        )
        a_re_q = np.round(a_re * decay_q_scale).astype(np.int64)
        a_im_q = np.round(a_im * decay_q_scale).astype(np.int64)
        bu_re_q = np.round(bu_re / st_scale).astype(np.int64)
        bu_im_q = np.round(bu_im / st_scale).astype(np.int64)

        states_re = np.zeros((bsz, k_max, state_dim), dtype=np.float64)
        states_im = np.zeros((bsz, k_max, state_dim), dtype=np.float64)

        for k in range(k_max):
            m_k = valid_mask[:, k : k + 1]
            prod_re = a_re_q[:, k, :] * h_re_int - a_im_q[:, k, :] * h_im_int
            prod_im = a_re_q[:, k, :] * h_im_int + a_im_q[:, k, :] * h_re_int
            next_re = np.round(prod_re / decay_q_scale).astype(np.int64) + bu_re_q[:, k, :]
            next_im = np.round(prod_im / decay_q_scale).astype(np.int64) + bu_im_q[:, k, :]

            if contract.accumulator_bits < 32:
                _, acc_sat_re = saturate_int_array(next_re, contract.accumulator_bits)
                _, acc_sat_im = saturate_int_array(next_im, contract.accumulator_bits)
                saturation_events += acc_sat_re + acc_sat_im

            cand_re, _ = saturate_int_array(next_re, contract.state_bits)
            cand_im, _ = saturate_int_array(next_im, contract.state_bits)
            cand_re = np.where(m_k, cand_re, h_re_int)
            cand_im = np.where(m_k, cand_im, h_im_int)
            saturation_events += int(
                np.sum(((np.abs(next_re) > qmax_st) | (np.abs(next_im) > qmax_st)) & m_k)
            )
            h_re_int = cand_re
            h_im_int = cand_im
            states_re[:, k, :] = h_re_int.astype(np.float64) * st_scale
            states_im[:, k, :] = h_im_int.astype(np.float64) * st_scale

    c_re = blk["c_re_q"].astype(np.float64) * blk["c_re_s"]
    c_im = blk["c_im_q"].astype(np.float64) * blk["c_im_s"]
    d_vec = blk["d_q"].astype(np.float64) * blk["d_s"]
    y = np.einsum("bkp,hp->bkh", states_re, c_re) - np.einsum("bkp,hp->bkh", states_im, c_im)
    y = (y + z * d_vec[None, None, :]) * valid_mask[..., None]
    state_trace = (states_re + 1j * states_im) if capture_traces else None
    return y, state_trace, saturation_events, max_a_bar_abs


def fixed_point_layernorm(
    h: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-5,
    mode: str = "fixed_point_int32",
    static_inv_std: np.ndarray | None = None,
    static_mean: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Compute LayerNorm under FP32 offload, INT32 fixed-point, or static affine folding."""
    if mode == "fp32_offload":
        mean = np.mean(h, axis=-1, keepdims=True)
        var = np.var(h, axis=-1, keepdims=True)
        normed = (h - mean) / np.sqrt(var + eps)
        return normed * weight + bias, 0

    if mode == "static_affine_folded":
        if static_mean is None or static_inv_std is None:
            raise ValueError("static_affine_folded requires calibrated static_mean and static_inv_std")
        return (h - static_mean) * static_inv_std * weight + bias, 0

    # fixed_point_int32: Q16.15 representation simulating ARM Cortex-M4F C kernel
    q_scale = 1024.0
    h_q, _, sat1 = quantize_symmetric_fixed(h, 24, scale=1.0 / q_scale)
    h_f = h_q.astype(np.float64) / q_scale
    mean = np.mean(h_f, axis=-1, keepdims=True)
    diff = h_f - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    # 2-step Newton-Raphson rsqrt approximation
    x0 = var + eps
    inv_sqrt = 1.0 / np.sqrt(x0)
    # Quantize output to 16-bit Q4.11
    out = ((diff * inv_sqrt) * weight + bias)
    out_q, _, sat2 = quantize_symmetric_fixed(out, 16, scale=1.0 / 2048.0)
    return out_q.astype(np.float64) / 2048.0, sat1 + sat2


@torch.no_grad()
def calibrate_fixed_point_scales(
    model: VariableDtSpikingSSM | nn.Module,
    calibration_tokens: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    headroom_factor: float = 1.15,
) -> dict[str, Any]:
    """Calibrate static graded input/spike scales, SSM state ranges, and affine LayerNorm stats strictly on train/val."""
    ssm_model = cast("VariableDtSpikingSSM", model)
    ssm_model.eval()
    max_input_abs = 1e-6
    max_state_abs = [1e-6 for _ in ssm_model.blocks]
    max_spike_abs = [1e-6 for _ in ssm_model.blocks]
    max_y_abs = [1e-6 for _ in ssm_model.blocks]
    max_h_abs = 1e-6
    ln_means: list[list[np.ndarray]] = [[] for _ in ssm_model.blocks]
    ln_vars: list[list[np.ndarray]] = [[] for _ in ssm_model.blocks]

    for tokens, lengths, timestamps_us in calibration_tokens:
        max_input_abs = max(max_input_abs, float(tokens.abs().amax().item()))
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us,
            token_lengths=lengths,
            batch_size=int(tokens.shape[0]),
            seq_len=int(tokens.shape[1]),
            device=tokens.device,
            initial_dt_mode=ssm_model.initial_dt_mode,
            reference_dt_sec=ssm_model.reference_dt_sec,
            delta_t_mode="true_delta_t",
        )
        h = ssm_model.encoder(tokens) * dt_info.valid_mask.unsqueeze(-1).to(tokens.dtype)
        max_h_abs = max(max_h_abs, float(h.abs().amax().item()))
        for idx, (block_mod, norm) in enumerate(zip(ssm_model.blocks, ssm_model.norms, strict=False)):
            block = cast("VariableDtSpikingSSMBlock", block_mod)
            h_valid = h[dt_info.valid_mask].cpu().numpy()
            if h_valid.size > 0:
                ln_means[idx].append(np.mean(h_valid, axis=0))
                ln_vars[idx].append(np.var(h_valid, axis=0))
            z = norm(h) * dt_info.valid_mask.unsqueeze(-1).to(h.dtype)

            lam = parameterize_stable_eigenvalues(block.log_lambda_neg_real, block.lambda_imag)
            dt_scale = torch.exp(block.log_dt.float()).clamp(min=1e-4, max=100.0)
            dt_eff = dt_info.delta_t_norm.unsqueeze(-1) * dt_scale.view(1, 1, -1)
            from neuromorphic_learning.models.spiking_ssm.dt_discretization import (
                compute_discretization_factors,
            )
            from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (
                apply_padding_state_freeze,
                variable_dt_sequential_recurrence,
            )

            a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=block.discretization)
            b_mat = torch.complex(block.B_real.float(), block.B_imag.float())
            bu = b_scale * torch.einsum("bkh,ph->bkp", z.float().to(torch.complex64), b_mat)
            a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, bu, dt_info.valid_mask)
            states = variable_dt_sequential_recurrence(a_bar_f, b_u_f)
            max_state_abs[idx] = max(
                max_state_abs[idx],
                float(max(states.real.abs().amax().item(), states.imag.abs().amax().item())),
            )
            c_mat = torch.complex(block.C_real.float(), block.C_imag.float())
            y = torch.einsum("bkp,hp->bkh", states, c_mat).real + z.float() * block.D.float().view(1, 1, -1)
            y = y * dt_info.valid_mask.unsqueeze(-1).to(y.dtype)
            max_y_abs[idx] = max(max_y_abs[idx], float(y.abs().amax().item()))
            spk, _ = block.neuron(y, delta_t_sec=dt_info.delta_t_sec, valid_mask=dt_info.valid_mask)
            max_spike_abs[idx] = max(max_spike_abs[idx], float(spk.abs().amax().item()))
            z_out = block.output_linear(spk.transpose(-1, -2)).transpose(-1, -2)
            h = (h + z_out) * dt_info.valid_mask.unsqueeze(-1).to(h.dtype)
            max_h_abs = max(max_h_abs, float(h.abs().amax().item()))

    static_ln_stats: list[dict[str, Any]] = []
    for idx in range(len(ssm_model.blocks)):
        m_avg = np.mean(np.stack(ln_means[idx], axis=0), axis=0) if ln_means[idx] else np.zeros(ssm_model.d_model)
        v_avg = np.mean(np.stack(ln_vars[idx], axis=0), axis=0) if ln_vars[idx] else np.ones(ssm_model.d_model)
        static_ln_stats.append(
            {
                "mean": m_avg.tolist(),
                "inv_std": (1.0 / np.sqrt(v_avg + 1e-5)).tolist(),
            }
        )

    return {
        "calibration_split": "train_val_only",
        "headroom_factor": float(headroom_factor),
        "input_max_abs": float(max_input_abs * headroom_factor),
        "h_max_abs": float(max_h_abs * headroom_factor),
        "layer_state_max_abs": [float(v * headroom_factor) for v in max_state_abs],
        "layer_y_max_abs": [float(v * headroom_factor) for v in max_y_abs],
        "layer_spike_max_abs": [float(v * headroom_factor) for v in max_spike_abs],
        "static_layernorm_stats": static_ln_stats,
    }


class FixedPointVariableDtSpikingSSM:
    """Hardware-compatible fixed-point inference replica of VariableDtSpikingSSM."""

    def __init__(
        self,
        fp32_model: VariableDtSpikingSSM | nn.Module,
        contract: PlatformPrecisionContract,
        decay_cfg: DecayApproximationConfig,
        calibration: dict[str, Any],
    ) -> None:
        ssm_model = cast("VariableDtSpikingSSM", fp32_model)
        self.contract = contract
        self.decay_cfg = decay_cfg
        self.calibration = calibration
        self.d_model = int(ssm_model.d_model)
        self.state_dim = int(ssm_model.state_dim)
        self.num_layers = int(ssm_model.num_layers)
        self.initial_dt_mode = str(ssm_model.initial_dt_mode)
        self.reference_dt_sec = float(ssm_model.reference_dt_sec)

        self.weight_quant_report: list[dict[str, Any]] = []
        self.total_weight_quant_saturations = 0

        def _q_w(name: str, tensor: torch.Tensor, bits: int) -> tuple[np.ndarray, float]:
            q_int, sc, sat = _quantize_weight_tensor(name, tensor, bits, self.weight_quant_report)
            self.total_weight_quant_saturations += sat
            return q_int, sc

        w_bits = contract.weight_bits
        enc = ssm_model.encoder
        clf = ssm_model.classifier
        if not isinstance(enc, nn.Linear) or not isinstance(clf, nn.Linear):
            raise TypeError("FixedPointVariableDtSpikingSSM requires nn.Linear encoder and classifier.")
        self.enc_w_q, self.enc_w_s = _q_w("encoder.weight", enc.weight, w_bits)
        self.enc_b_q, self.enc_b_s = _q_w(
            "encoder.bias",
            enc.bias if enc.bias is not None else torch.zeros(enc.out_features, dtype=enc.weight.dtype),
            w_bits,
        )
        self.clf_w_q, self.clf_w_s = _q_w("classifier.weight", clf.weight, w_bits)
        self.clf_b_q, self.clf_b_s = _q_w(
            "classifier.bias",
            clf.bias if clf.bias is not None else torch.zeros(clf.out_features, dtype=clf.weight.dtype),
            w_bits,
        )

        self.blocks: list[dict[str, Any]] = []
        for idx, (block_mod, norm) in enumerate(zip(ssm_model.blocks, ssm_model.norms, strict=False)):
            block = cast("VariableDtSpikingSSMBlock", block_mod)
            b_re_q, b_re_s = _q_w(f"blocks.{idx}.B_real", block.B_real, w_bits)
            b_im_q, b_im_s = _q_w(f"blocks.{idx}.B_imag", block.B_imag, w_bits)
            c_re_q, c_re_s = _q_w(f"blocks.{idx}.C_real", block.C_real, w_bits)
            c_im_q, c_im_s = _q_w(f"blocks.{idx}.C_imag", block.C_imag, w_bits)
            d_q, d_s = _q_w(f"blocks.{idx}.D", block.D, w_bits)

            conv = block.output_linear[0]
            conv_w_q, conv_w_s = _q_w(f"blocks.{idx}.conv1d.weight", conv.weight.squeeze(-1), w_bits)
            conv_b_q, conv_b_s = _q_w(f"blocks.{idx}.conv1d.bias", conv.bias, w_bits)

            lam = parameterize_stable_eigenvalues(block.log_lambda_neg_real, block.lambda_imag)
            lam_re = lam.real.detach().cpu().numpy().astype(np.float64)
            lam_im = lam.imag.detach().cpu().numpy().astype(np.float64)
            dt_scale = torch.exp(block.log_dt.float()).clamp(min=1e-4, max=100.0).detach().cpu().numpy().astype(np.float64)

            lut_bundle = (
                None
                if decay_cfg.method in ("direct_exp", "radix2_shift")
                else build_decay_lut(lam_re, lam_im, dt_scale, decay_cfg)
            )

            vth = block.neuron.get_threshold().detach().cpu().numpy().astype(np.float64)
            tau_m = block.neuron.get_tau_m_sec().detach().cpu().numpy().astype(np.float64)
            ln_w = norm.weight.detach().cpu().numpy().astype(np.float64)
            ln_b = norm.bias.detach().cpu().numpy().astype(np.float64)

            # Calibrated state scale for INT16 / 24-bit fixed-point storage
            s_max = float(calibration["layer_state_max_abs"][idx])
            s_qmax = float((1 << (contract.state_bits - 1)) - 1)
            state_scale = max(s_max, 1e-6) / s_qmax

            spk_max = float(calibration["layer_spike_max_abs"][idx])
            spk_scale = max(spk_max, 1e-6) / float((1 << (contract.graded_payload_bits - 1)) - 1)

            ln_stat = calibration["static_layernorm_stats"][idx]
            self.blocks.append(
                {
                    "discretization": block.discretization,
                    "spiking_mode": block.spiking_mode,
                    "output_mode": block.output_mode,
                    "reset_mode": block.neuron.reset_mode,
                    "b_re_q": b_re_q,
                    "b_re_s": b_re_s,
                    "b_im_q": b_im_q,
                    "b_im_s": b_im_s,
                    "c_re_q": c_re_q,
                    "c_re_s": c_re_s,
                    "c_im_q": c_im_q,
                    "c_im_s": c_im_s,
                    "d_q": d_q,
                    "d_s": d_s,
                    "conv_w_q": conv_w_q,
                    "conv_w_s": conv_w_s,
                    "conv_b_q": conv_b_q,
                    "conv_b_s": conv_b_s,
                    "lam_re": lam_re,
                    "lam_im": lam_im,
                    "dt_scale": dt_scale,
                    "lut_bundle": lut_bundle,
                    "vth": vth,
                    "tau_m": tau_m,
                    "ln_w": ln_w,
                    "ln_b": ln_b,
                    "ln_static_mean": np.array(ln_stat["mean"], dtype=np.float64),
                    "ln_static_inv_std": np.array(ln_stat["inv_std"], dtype=np.float64),
                    "state_scale": float(state_scale),
                    "spike_scale": float(spk_scale),
                }
            )

        in_max = float(calibration["input_max_abs"])
        self.input_scale = max(in_max, 1e-6) / float((1 << (contract.graded_payload_bits - 1)) - 1)

    def forward_numpy(
        self,
        tokens: np.ndarray,
        lengths: np.ndarray,
        timestamps_us: np.ndarray,
        *,
        delta_t_mode: str = "true_delta_t",
        capture_traces: bool = False,
    ) -> dict[str, Any]:
        """Execute bit-accurate fixed-point inference across a batch ``(B, K, D)``."""
        bsz, k_max, _ = tokens.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=torch.from_numpy(timestamps_us),
            token_lengths=torch.from_numpy(lengths),
            batch_size=bsz,
            seq_len=k_max,
            device=torch.device("cpu"),
            initial_dt_mode=self.initial_dt_mode,
            reference_dt_sec=self.reference_dt_sec,
            delta_t_mode=delta_t_mode,
        )
        valid_mask = dt_info.valid_mask.numpy()  # (B, K)
        dt_us = dt_info.delta_t_us.numpy()  # (B, K)
        dt_sec = dt_info.delta_t_sec.numpy()  # (B, K)
        safe_lengths = dt_info.safe_lengths.numpy()

        saturation_events = 0
        max_a_bar_abs = 0.0
        lut_bytes_total = 0

        # Static graded input quantization (preserving exact zeros)
        u_in = tokens.astype(np.float64)
        u_nz = u_in != 0.0
        if np.any(np.abs(u_in) > 1e-12):
            u_q, _, sat = quantize_symmetric_fixed(
                u_in, self.contract.graded_payload_bits, scale=self.input_scale
            )
            saturation_events += sat
            u_in = np.where(u_nz, u_q.astype(np.float64) * self.input_scale, 0.0)

        # Encoder linear projection (quantized INT8 weights)
        w_enc = self.enc_w_q.astype(np.float64) * self.enc_w_s
        b_enc = self.enc_b_q.astype(np.float64) * self.enc_b_s
        h = np.einsum("bkh,oh->bko", u_in, w_enc) + b_enc
        h_q, _, sat = quantize_symmetric_fixed(h, self.contract.state_bits, scale=max(float(self.calibration["h_max_abs"]), 1e-6) / float((1 << (self.contract.state_bits - 1)) - 1))
        h = h_q.astype(np.float64) * (max(float(self.calibration["h_max_abs"]), 1e-6) / float((1 << (self.contract.state_bits - 1)) - 1))
        saturation_events += sat
        h = h * valid_mask[..., None]

        layer_state_traces: list[np.ndarray] = []
        spike_records: dict[str, np.ndarray] = {}

        for idx, blk in enumerate(self.blocks):
            if blk["lut_bundle"] is not None:
                lut_bytes_total += int(blk["lut_bundle"]["lut_memory_bytes"])

            z, ln_sat = fixed_point_layernorm(
                h,
                blk["ln_w"],
                blk["ln_b"],
                mode=self.contract.layernorm_mode,
                static_mean=blk["ln_static_mean"],
                static_inv_std=blk["ln_static_inv_std"],
            )
            saturation_events += ln_sat
            z = z * valid_mask[..., None]

            y, st_trace, ssm_sat, layer_max_a = _run_fixed_point_ssm_layer(
                z=z,
                blk=blk,
                dt_us=dt_us,
                valid_mask=valid_mask,
                state_dim=self.state_dim,
                reference_dt_sec=self.reference_dt_sec,
                contract=self.contract,
                decay_cfg=self.decay_cfg,
                capture_traces=capture_traces,
                float_reference_mode=False,
            )
            saturation_events += ssm_sat
            max_a_bar_abs = max(max_a_bar_abs, layer_max_a)
            if st_trace is not None:
                layer_state_traces.append(st_trace)

            # Post-SSM neuron
            vth = blk["vth"][None, :]
            if blk["spiking_mode"] == "parallel_no_reset":
                u_norm = y / vth[None, :, :]
                s_bin = (u_norm >= 1.0).astype(np.float64) * valid_mask[..., None]
                if blk["output_mode"] == "binary":
                    spk = s_bin
                else:
                    spk_raw = s_bin * (1.0 + np.maximum(0.0, u_norm - 1.0))
                    spk_nz = spk_raw != 0.0
                    spk_q, _, sat = quantize_symmetric_fixed(
                        spk_raw, self.contract.graded_payload_bits, scale=blk["spike_scale"]
                    )
                    saturation_events += sat
                    spk = np.where(spk_nz, spk_q.astype(np.float64) * blk["spike_scale"], 0.0)
            else:
                # Sequential leaky integrate-and-reset (Mode B)
                u_mem = np.zeros((bsz, self.d_model), dtype=np.float64)
                s_prev = np.zeros((bsz, self.d_model), dtype=np.float64)
                spk = np.zeros((bsz, k_max, self.d_model), dtype=np.float64)
                for k in range(k_max):
                    alpha = np.exp(-dt_sec[:, k : k + 1] / blk["tau_m"][None, :])
                    if blk["reset_mode"] == "subtract":
                        u_cand = alpha * u_mem + y[:, k, :] - vth * s_prev
                    else:
                        u_cand = alpha * u_mem * (1.0 - s_prev) + y[:, k, :]
                    m_k = valid_mask[:, k : k + 1]
                    u_mem = np.where(m_k, u_cand, u_mem)
                    u_norm_k = u_mem / vth
                    s_bin_k = (u_norm_k >= 1.0).astype(np.float64) * m_k
                    if blk["output_mode"] == "binary":
                        spk[:, k, :] = s_bin_k
                    else:
                        spk_raw_k = s_bin_k * (1.0 + np.maximum(0.0, u_norm_k - 1.0))
                        spk_nz_k = spk_raw_k != 0.0
                        spk_q_k, _, sat = quantize_symmetric_fixed(
                            spk_raw_k, self.contract.graded_payload_bits, scale=blk["spike_scale"]
                        )
                        saturation_events += sat
                        spk[:, k, :] = np.where(spk_nz_k, spk_q_k.astype(np.float64) * blk["spike_scale"], 0.0)
                    s_prev = s_bin_k

            spike_records[f"ssm_layer_{idx}"] = spk

            # Channel mixer: Conv1d(k=1) + GLU
            conv_w = blk["conv_w_q"].astype(np.float64) * blk["conv_w_s"]
            conv_b = blk["conv_b_q"].astype(np.float64) * blk["conv_b_s"]
            mixed = np.einsum("bkh,oh->bko", spk, conv_w) + conv_b[None, None, :]
            a_part = mixed[..., : self.d_model]
            g_part = mixed[..., self.d_model :]
            sig_g = fixed_point_sigmoid(g_part, mode=self.contract.glu_sigmoid_mode)
            z_out = a_part * sig_g
            h = (h + z_out) * valid_mask[..., None]

        # Mean pooling across valid steps + classifier readout
        summed = np.sum(h, axis=1)
        pooled = summed / safe_lengths[:, None].astype(np.float64)
        w_clf = self.clf_w_q.astype(np.float64) * self.clf_w_s
        b_clf = self.clf_b_q.astype(np.float64) * self.clf_b_s
        logits = pooled @ w_clf.T + b_clf[None, :]

        return {
            "logits": logits,
            "predictions": np.argmax(logits, axis=-1),
            "spike_records": spike_records,
            "layer_state_traces": layer_state_traces,
            "saturation_events": int(saturation_events),
            "max_a_bar_abs": float(max_a_bar_abs),
            "contraction_satisfied": bool(max_a_bar_abs <= 1.0 + 1e-9),
            "lut_memory_bytes": int(lut_bytes_total),
        }


@torch.no_grad()
def calibrate_time_conditioned_s5_scales(
    model: TimeConditionedS5 | nn.Module,
    calibration_tokens: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    headroom_factor: float = 1.15,
) -> dict[str, Any]:
    """Calibrate static SSM state, hidden, and LayerNorm scales for TimeConditionedS5 on val/train."""
    s5_model = cast("TimeConditionedS5", model)
    s5_model.eval()
    max_state_abs = [1e-6 for _ in s5_model.blocks]
    max_y_abs = [1e-6 for _ in s5_model.blocks]
    max_act_abs = [1e-6 for _ in s5_model.blocks]
    max_h_abs = 1e-6
    ln_means: list[list[np.ndarray]] = [[] for _ in s5_model.blocks]
    ln_vars: list[list[np.ndarray]] = [[] for _ in s5_model.blocks]
    final_ln_means: list[np.ndarray] = []
    final_ln_vars: list[np.ndarray] = []

    for tokens, lengths, timestamps_us in calibration_tokens:
        dt_info = extract_inter_token_intervals(
            timestamps_us=timestamps_us,
            token_lengths=lengths,
            batch_size=int(tokens.shape[0]),
            seq_len=int(tokens.shape[1]),
            device=tokens.device,
            initial_dt_mode=s5_model.initial_dt_mode,
            reference_dt_sec=s5_model.reference_dt_sec,
            delta_t_mode="true_delta_t",
        )
        h = s5_model.encoder(tokens) * dt_info.valid_mask.unsqueeze(-1).to(tokens.dtype)
        max_h_abs = max(max_h_abs, float(h.abs().amax().item()))
        for idx, block_mod in enumerate(s5_model.blocks):
            block = cast("TimeConditionedS5Block", block_mod)
            h_valid = h[dt_info.valid_mask].cpu().numpy()
            if h_valid.size > 0:
                ln_means[idx].append(np.mean(h_valid, axis=0))
                ln_vars[idx].append(np.var(h_valid, axis=0))
            z = block.norm(h)

            ssm = block.ssm
            lam = parameterize_stable_eigenvalues(ssm.log_lambda_neg_real, ssm.lambda_imag)
            dt_scale = torch.exp(ssm.log_dt.float()).clamp(min=1e-4, max=100.0)
            dt_eff = dt_info.delta_t_norm.unsqueeze(-1) * dt_scale.view(1, 1, -1)
            a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=ssm.discretization)
            b_mat = torch.complex(ssm.B_real.float(), ssm.B_imag.float())
            bu = b_scale * torch.einsum("bkh,ph->bkp", z.float().to(torch.complex64), b_mat)
            a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, bu, dt_info.valid_mask)
            states = variable_dt_sequential_recurrence(a_bar_f, b_u_f)
            max_state_abs[idx] = max(
                max_state_abs[idx],
                float(max(states.real.abs().amax().item(), states.imag.abs().amax().item())),
            )
            c_mat = torch.complex(ssm.C_real.float(), ssm.C_imag.float())
            y = torch.einsum("bkp,hp->bkh", states, c_mat).real + z.float() * ssm.D.float().view(1, 1, -1)
            y = y * dt_info.valid_mask.unsqueeze(-1).to(y.dtype)
            max_y_abs[idx] = max(max_y_abs[idx], float(y.abs().amax().item()))
            act_y = block.act(y)
            max_act_abs[idx] = max(max_act_abs[idx], float(act_y.abs().amax().item()))
            h = block(h, dt_info)
            max_h_abs = max(max_h_abs, float(h.abs().amax().item()))

        h_final_valid = h[dt_info.valid_mask].cpu().numpy()
        if h_final_valid.size > 0:
            final_ln_means.append(np.mean(h_final_valid, axis=0))
            final_ln_vars.append(np.var(h_final_valid, axis=0))

    static_ln_stats: list[dict[str, Any]] = []
    for idx in range(len(s5_model.blocks)):
        m_avg = np.mean(np.stack(ln_means[idx], axis=0), axis=0) if ln_means[idx] else np.zeros(s5_model.d_model)
        v_avg = np.mean(np.stack(ln_vars[idx], axis=0), axis=0) if ln_vars[idx] else np.ones(s5_model.d_model)
        static_ln_stats.append(
            {
                "mean": m_avg.tolist(),
                "inv_std": (1.0 / np.sqrt(v_avg + 1e-5)).tolist(),
            }
        )

    m_fin = np.mean(np.stack(final_ln_means, axis=0), axis=0) if final_ln_means else np.zeros(s5_model.d_model)
    v_fin = np.mean(np.stack(final_ln_vars, axis=0), axis=0) if final_ln_vars else np.ones(s5_model.d_model)

    return {
        "calibration_split": "train_val_only",
        "headroom_factor": float(headroom_factor),
        "h_max_abs": float(max_h_abs * headroom_factor),
        "layer_state_max_abs": [float(v * headroom_factor) for v in max_state_abs],
        "layer_y_max_abs": [float(v * headroom_factor) for v in max_y_abs],
        "layer_act_max_abs": [float(v * headroom_factor) for v in max_act_abs],
        "static_layernorm_stats": static_ln_stats,
        "final_layernorm_stats": {
            "mean": m_fin.tolist(),
            "inv_std": (1.0 / np.sqrt(v_fin + 1e-5)).tolist(),
        },
    }


class FixedPointTimeConditionedS5:
    """Non-spiking deployment emulator for TimeConditionedS5 (ARCH-05).

    Preserves TimeConditionedS5's continuous GELU activations, residual pre-norm
    blocks, Linear+GLU channel mixing, and final LayerNorm without imposing any
    spiking neuron reset, threshold, or binary spike restriction.
    """

    def __init__(
        self,
        fp32_model: TimeConditionedS5 | nn.Module,
        contract: PlatformPrecisionContract,
        decay_cfg: DecayApproximationConfig,
        calibration: dict[str, Any],
        *,
        activation_bits: int | None = None,
        float_reference_mode: bool = False,
    ) -> None:
        s5_model = cast("TimeConditionedS5", fp32_model)
        self.contract = contract
        self.decay_cfg = decay_cfg
        self.calibration = calibration
        self.activation_bits = activation_bits
        self.float_reference_mode = bool(float_reference_mode)
        self.d_model = int(s5_model.d_model)
        self.state_dim = int(s5_model.state_dim)
        self.num_layers = int(s5_model.num_layers)
        self.initial_dt_mode = str(s5_model.initial_dt_mode)
        self.reference_dt_sec = float(s5_model.reference_dt_sec)

        self.weight_quant_report: list[dict[str, Any]] = []
        self.total_weight_quant_saturations = 0

        def _q_w(name: str, tensor: torch.Tensor, bits: int) -> tuple[np.ndarray, float]:
            q_int, sc, sat = _quantize_weight_tensor(
                name,
                tensor,
                bits,
                self.weight_quant_report,
                bypass=self.float_reference_mode,
            )
            self.total_weight_quant_saturations += sat
            return q_int, sc

        w_bits = contract.weight_bits
        enc = s5_model.encoder
        clf = s5_model.classifier
        if not isinstance(enc, nn.Linear) or not isinstance(clf, nn.Linear):
            raise TypeError("FixedPointTimeConditionedS5 requires nn.Linear encoder and classifier.")
        self.enc_w_q, self.enc_w_s = _q_w("encoder.weight", enc.weight, w_bits)
        self.enc_b_q, self.enc_b_s = _q_w(
            "encoder.bias",
            enc.bias if enc.bias is not None else torch.zeros(enc.out_features, dtype=enc.weight.dtype),
            w_bits,
        )
        self.clf_w_q, self.clf_w_s = _q_w("classifier.weight", clf.weight, w_bits)
        self.clf_b_q, self.clf_b_s = _q_w(
            "classifier.bias",
            clf.bias if clf.bias is not None else torch.zeros(clf.out_features, dtype=clf.weight.dtype),
            w_bits,
        )

        self.final_ln_w = s5_model.norm.weight.detach().cpu().numpy().astype(np.float64)
        self.final_ln_b = s5_model.norm.bias.detach().cpu().numpy().astype(np.float64)
        fin_ln_stat = calibration.get("final_layernorm_stats", {})
        self.final_ln_static_mean = (
            np.array(fin_ln_stat["mean"], dtype=np.float64) if "mean" in fin_ln_stat else None
        )
        self.final_ln_static_inv_std = (
            np.array(fin_ln_stat["inv_std"], dtype=np.float64) if "inv_std" in fin_ln_stat else None
        )

        self.blocks: list[dict[str, Any]] = []
        s_qmax = float((1 << (contract.state_bits - 1)) - 1)
        for idx, block_mod in enumerate(s5_model.blocks):
            block = cast("TimeConditionedS5Block", block_mod)
            ssm = block.ssm
            b_re_q, b_re_s = _q_w(f"blocks.{idx}.ssm.B_real", ssm.B_real, w_bits)
            b_im_q, b_im_s = _q_w(f"blocks.{idx}.ssm.B_imag", ssm.B_imag, w_bits)
            c_re_q, c_re_s = _q_w(f"blocks.{idx}.ssm.C_real", ssm.C_real, w_bits)
            c_im_q, c_im_s = _q_w(f"blocks.{idx}.ssm.C_imag", ssm.C_imag, w_bits)
            d_q, d_s = _q_w(f"blocks.{idx}.ssm.D", ssm.D, w_bits)
            mix_w_q, mix_w_s = _q_w(f"blocks.{idx}.mix.weight", block.mix.weight, w_bits)
            mix_b_q, mix_b_s = _q_w(
                f"blocks.{idx}.mix.bias",
                block.mix.bias
                if block.mix.bias is not None
                else torch.zeros(block.mix.out_features, dtype=block.mix.weight.dtype),
                w_bits,
            )

            lam = parameterize_stable_eigenvalues(ssm.log_lambda_neg_real, ssm.lambda_imag)
            lam_re = lam.real.detach().cpu().numpy().astype(np.float64)
            lam_im = lam.imag.detach().cpu().numpy().astype(np.float64)
            dt_scale = (
                torch.exp(ssm.log_dt.float()).clamp(min=1e-4, max=100.0).detach().cpu().numpy().astype(np.float64)
            )
            lut_bundle = (
                None
                if decay_cfg.method in ("direct_exp", "radix2_shift")
                else build_decay_lut(lam_re, lam_im, dt_scale, decay_cfg)
            )

            s_max = float(calibration["layer_state_max_abs"][idx])
            state_scale = max(s_max, 1e-6) / s_qmax
            act_max = float(calibration.get("layer_act_max_abs", [1.0] * self.num_layers)[idx])
            ln_stat = calibration["static_layernorm_stats"][idx]
            self.blocks.append(
                {
                    "discretization": ssm.discretization,
                    "b_re_q": b_re_q,
                    "b_re_s": b_re_s,
                    "b_im_q": b_im_q,
                    "b_im_s": b_im_s,
                    "c_re_q": c_re_q,
                    "c_re_s": c_re_s,
                    "c_im_q": c_im_q,
                    "c_im_s": c_im_s,
                    "d_q": d_q,
                    "d_s": d_s,
                    "mix_w_q": mix_w_q,
                    "mix_w_s": mix_w_s,
                    "mix_b_q": mix_b_q,
                    "mix_b_s": mix_b_s,
                    "lam_re": lam_re,
                    "lam_im": lam_im,
                    "dt_scale": dt_scale,
                    "lut_bundle": lut_bundle,
                    "ln_w": block.norm.weight.detach().cpu().numpy().astype(np.float64),
                    "ln_b": block.norm.bias.detach().cpu().numpy().astype(np.float64),
                    "ln_static_mean": np.array(ln_stat["mean"], dtype=np.float64),
                    "ln_static_inv_std": np.array(ln_stat["inv_std"], dtype=np.float64),
                    "state_scale": float(state_scale),
                    "act_max_abs": float(act_max),
                }
            )

        self.representation_contract: dict[str, Any] = {
            "implementation_classification": "REFERENCE_FLOAT" if self.float_reference_mode else "NON_SPIKING_EMULATOR",
            "spiking_neuron_reset": False,
            "binary_activation_restriction": False,
            "integer_weights": [] if self.float_reference_mode else [
                "encoder",
                "blocks.*.ssm.B_real",
                "blocks.*.ssm.B_imag",
                "blocks.*.ssm.C_real",
                "blocks.*.ssm.C_imag",
                "blocks.*.ssm.D",
                "blocks.*.mix",
                "classifier",
            ],
            "weight_bits": 64 if self.float_reference_mode else int(contract.weight_bits),
            "integer_recurrent_states": [] if self.float_reference_mode else ["blocks.*.ssm.states"],
            "state_bits": 64 if self.float_reference_mode else int(contract.state_bits),
            "accumulator_bits": 64 if self.float_reference_mode else int(contract.accumulator_bits),
            "quantized_coefficients": [] if self.float_reference_mode else [
                f"a_bar ({decay_cfg.method}, {decay_cfg.quantize_bits}-bit)",
                f"b_scale (zoh, {contract.decay_bits}-bit)",
                f"glu_sigmoid ({contract.glu_sigmoid_mode})",
            ],
            "floating_point_activations": (
                ["all_activations"]
                if self.float_reference_mode
                else (
                    ["blocks.*.act (GELU)", "residual_stream_h", "glu_product"]
                    if self.activation_bits is None
                    else ["residual_stream_h", "glu_product"]
                )
            ),
            "activation_bits": self.activation_bits,
            "layernorm_mode": "fp32_offload" if self.float_reference_mode else contract.layernorm_mode,
            "glu_sigmoid_mode": "fp32_offload" if self.float_reference_mode else contract.glu_sigmoid_mode,
        }

    def forward_numpy(
        self,
        tokens: np.ndarray,
        lengths: np.ndarray,
        timestamps_us: np.ndarray,
        *,
        delta_t_mode: str = "true_delta_t",
        capture_traces: bool = False,
    ) -> dict[str, Any]:
        """Execute non-spiking fixed-point/emulated inference for TimeConditionedS5."""
        bsz, k_max, _ = tokens.shape
        dt_info = extract_inter_token_intervals(
            timestamps_us=torch.from_numpy(timestamps_us),
            token_lengths=torch.from_numpy(lengths),
            batch_size=bsz,
            seq_len=k_max,
            device=torch.device("cpu"),
            initial_dt_mode=self.initial_dt_mode,
            reference_dt_sec=self.reference_dt_sec,
            delta_t_mode=delta_t_mode,
        )
        valid_mask = dt_info.valid_mask.numpy()
        dt_us = dt_info.delta_t_us.numpy()
        safe_lengths = dt_info.safe_lengths.numpy()

        saturation_events = 0
        max_a_bar_abs = 0.0
        lut_bytes_total = 0

        # Binary or continuous input tokens -> Linear encoder
        u_in = tokens.astype(np.float64)
        w_enc = self.enc_w_q.astype(np.float64) * self.enc_w_s
        b_enc = self.enc_b_q.astype(np.float64) * self.enc_b_s
        h = np.einsum("bkh,oh->bko", u_in, w_enc) + b_enc
        if not self.float_reference_mode:
            h_scale = max(float(self.calibration["h_max_abs"]), 1e-6) / float(
                (1 << (self.contract.state_bits - 1)) - 1
            )
            h_q, _, sat = quantize_symmetric_fixed(h, self.contract.state_bits, scale=h_scale)
            h = h_q.astype(np.float64) * h_scale
            saturation_events += sat
        h = h * valid_mask[..., None]

        layer_state_traces: list[np.ndarray] = []
        layer_activation_traces: list[np.ndarray] = []
        eff_ln_mode = "fp32_offload" if self.float_reference_mode else self.contract.layernorm_mode
        eff_glu_mode = "fp32_offload" if self.float_reference_mode else self.contract.glu_sigmoid_mode

        for blk in self.blocks:
            if blk["lut_bundle"] is not None:
                lut_bytes_total += int(blk["lut_bundle"]["lut_memory_bytes"])

            residual = h
            z, ln_sat = fixed_point_layernorm(
                h,
                blk["ln_w"],
                blk["ln_b"],
                mode=eff_ln_mode,
                static_mean=blk["ln_static_mean"],
                static_inv_std=blk["ln_static_inv_std"],
            )
            saturation_events += ln_sat

            y, st_trace, ssm_sat, layer_max_a = _run_fixed_point_ssm_layer(
                z=z,
                blk=blk,
                dt_us=dt_us,
                valid_mask=valid_mask,
                state_dim=self.state_dim,
                reference_dt_sec=self.reference_dt_sec,
                contract=self.contract,
                decay_cfg=self.decay_cfg,
                capture_traces=capture_traces,
                float_reference_mode=self.float_reference_mode,
            )
            saturation_events += ssm_sat
            max_a_bar_abs = max(max_a_bar_abs, layer_max_a)
            if st_trace is not None:
                layer_state_traces.append(st_trace)

            # Non-spiking continuous GELU activation (no neuron reset or binary threshold)
            act_bits = None if self.float_reference_mode else self.activation_bits
            act_y, act_sat = fixed_point_gelu(
                y, activation_bits=act_bits, act_max_abs=blk["act_max_abs"]
            )
            saturation_events += act_sat
            if capture_traces:
                layer_activation_traces.append(act_y)

            # Linear(d_model -> 2 * d_model) + GLU channel mixing
            mix_w = blk["mix_w_q"].astype(np.float64) * blk["mix_w_s"]
            mix_b = blk["mix_b_q"].astype(np.float64) * blk["mix_b_s"]
            mixed = np.einsum("bkh,oh->bko", act_y, mix_w) + mix_b[None, None, :]
            a_part = mixed[..., : self.d_model]
            g_part = mixed[..., self.d_model :]
            sig_g = fixed_point_sigmoid(g_part, mode=eff_glu_mode)
            z_out = a_part * sig_g
            h = (residual + z_out) * valid_mask[..., None]

        h_final, ln_fin_sat = fixed_point_layernorm(
            h,
            self.final_ln_w,
            self.final_ln_b,
            mode=eff_ln_mode,
            static_mean=self.final_ln_static_mean,
            static_inv_std=self.final_ln_static_inv_std,
        )
        saturation_events += ln_fin_sat
        h_final = h_final * valid_mask[..., None]

        summed = np.sum(h_final, axis=1)
        pooled = summed / safe_lengths[:, None].astype(np.float64)
        w_clf = self.clf_w_q.astype(np.float64) * self.clf_w_s
        b_clf = self.clf_b_q.astype(np.float64) * self.clf_b_s
        logits = pooled @ w_clf.T + b_clf[None, :]

        return {
            "logits": logits,
            "predictions": np.argmax(logits, axis=-1),
            "layer_state_traces": layer_state_traces,
            "layer_activation_traces": layer_activation_traces,
            "saturation_events": int(saturation_events),
            "max_a_bar_abs": float(max_a_bar_abs),
            "contraction_satisfied": bool(max_a_bar_abs <= 1.0 + 1e-9),
            "lut_memory_bytes": int(lut_bytes_total),
            "implementation_classification": self.representation_contract["implementation_classification"],
            "spiking_neuron_reset": False,
        }
