"""Hardware platform adapters, NIR structural bridge, and SpiNNaker2 C-kernel generator (WP4.3/WP4.4)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import torch.nn as nn

from neuromorphic_learning.evaluation.phase4.decay_approximations import DecayApproximationConfig
from neuromorphic_learning.evaluation.phase4.fixed_point import (
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
)


def check_nir_spiking_subgraph(model: nn.Module, input_dim: int) -> dict[str, Any]:
    """Verify what parts of VariableDtSpikingSSM export to NIR vs require custom ops."""
    try:
        import nir
        import nirtorch
    except ImportError as exc:
        return {"available": False, "reason": str(exc)}

    # Export the linear encoder + classifier readout as verifiable NIR Affine nodes,
    # and explicitly report unsupported VariableDtSpikingSSM operators (complex exp, LayerNorm, GLU).
    enc = getattr(model, "encoder", None)
    clf = getattr(model, "classifier", None)
    if not isinstance(enc, nn.Linear) or not isinstance(clf, nn.Linear):
        raise TypeError("check_nir_spiking_subgraph requires nn.Linear encoder and classifier modules.")
    enc_bias = enc.bias.detach().cpu().numpy() if enc.bias is not None else np.zeros(enc.out_features, dtype=np.float32)
    clf_bias = clf.bias.detach().cpu().numpy() if clf.bias is not None else np.zeros(clf.out_features, dtype=np.float32)
    nir_graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type=np.array([input_dim])),
            "encoder": nir.Affine(
                weight=enc.weight.detach().cpu().numpy(),
                bias=enc_bias,
            ),
            "classifier": nir.Affine(
                weight=clf.weight.detach().cpu().numpy(),
                bias=clf_bias,
            ),
            "output": nir.Output(output_type=np.array([clf.out_features])),
        },
        edges=[("input", "encoder"), ("encoder", "classifier"), ("classifier", "output")],
    )
    return {
        "available": True,
        "nir_version": getattr(nir, "__version__", "unknown"),
        "nirtorch_version": getattr(nirtorch, "__version__", "unknown"),
        "supported_nir_nodes_verified": ["Input", "Affine(encoder)", "Affine(classifier)", "Output"],
        "unsupported_by_stock_nir": [
            "VariableDtSpikingSSMBlock complex diagonal recurrence exp(A * dt_k)",
            "nn.LayerNorm(d_model)",
            "Conv1d(k=1) + nn.GLU sigmoid gating",
            "SpikingSSMResetNeuron variable-dt sequential_reset",
        ],
        "verified_node_count": len(nir_graph.nodes),
    }


def generate_spinnaker2_c_kernel_source() -> str:
    """Return the ARM Cortex-M4F fixed-point C kernel for VariableDtSpikingSSM."""
    kernel_path = Path(__file__).with_name("spinnaker2_kernel.c")
    if kernel_path.is_file():
        return kernel_path.read_text(encoding="utf-8")
    return r"""/* Fallback Phase 4 SpiNNaker2 ARM Cortex-M4F Fixed-Point Variable-dt SSM Kernel */
#include <stdint.h>

static inline int16_t sat_int16(int64_t x) {
    if (x > 32767) return 32767;
    if (x < -32767) return -32767;
    return (int16_t)x;
}

static inline int64_t div_round_32767(int64_t prod) {
    int64_t q = prod / 32767;
    int64_t r = prod % 32767;
    if (r > 16383) q += 1;
    else if (r < -16383) q -= 1;
    return q;
}

void var_dt_ssm_step_int16(
    int16_t *h_re,
    int16_t *h_im,
    const int16_t *a_re_q15,
    const int16_t *a_im_q15,
    const int16_t *bu_re,
    const int16_t *bu_im,
    uint32_t state_dim,
    uint32_t *saturation_counter
) {
    for (uint32_t p = 0; p < state_dim; ++p) {
        int64_t prod_re = ((int64_t)a_re_q15[p] * (int64_t)h_re[p])
                        - ((int64_t)a_im_q15[p] * (int64_t)h_im[p]);
        int64_t prod_im = ((int64_t)a_re_q15[p] * (int64_t)h_im[p])
                        + ((int64_t)a_im_q15[p] * (int64_t)h_re[p]);
        int64_t next_re = div_round_32767(prod_re) + (int64_t)bu_re[p];
        int64_t next_im = div_round_32767(prod_im) + (int64_t)bu_im[p];
        if (next_re > 32767 || next_re < -32767 || next_im > 32767 || next_im < -32767) {
            (*saturation_counter)++;
        }
        h_re[p] = sat_int16(next_re);
        h_im[p] = sat_int16(next_im);
    }
}
"""


class HardwarePlatformAdapter:
    """Unified adapter reporting SDK availability and executing available inference tiers."""

    def __init__(self, platform: str) -> None:
        self.platform = platform

    def check_sdk_status(self) -> dict[str, Any]:
        if self.platform == "loihi2":
            checks = {}
            for pkg in ("lava", "lava.lib.dl", "lava.magma.compiler.subcompilers.nc"):
                try:
                    mod = importlib.import_module(pkg)
                    checks[pkg] = {"available": True, "version": getattr(mod, "__version__", "unknown")}
                except Exception as exc:
                    checks[pkg] = {"available": False, "reason": str(exc)}
            return {
                "platform": "loihi2",
                "simulator_sdk_available": checks["lava"]["available"],
                "hardware_sdk_available": checks["lava.magma.compiler.subcompilers.nc"]["available"],
                "physical_board_available": False,
                "packages": checks,
                "blocker": (
                    None
                    if checks["lava"]["available"]
                    else "lava-nc / lava-dl / lava-loihi not installed in .venv; physical Loihi 2 requires INRC Linux/cloud node."
                ),
            }

        if self.platform == "spinnaker2":
            checks = {}
            for pkg in ("spinnaker2", "brian2", "nir", "nirtorch"):
                try:
                    mod = importlib.import_module(pkg)
                    checks[pkg] = {"available": True, "version": getattr(mod, "__version__", "unknown")}
                except Exception as exc:
                    checks[pkg] = {"available": False, "reason": str(exc)}
            return {
                "platform": "spinnaker2",
                "simulator_sdk_available": checks["spinnaker2"]["available"] or checks["brian2"]["available"],
                "hardware_sdk_available": checks["spinnaker2"]["available"],
                "physical_board_available": False,
                "packages": checks,
                "blocker": (
                    None
                    if checks["spinnaker2"]["available"]
                    else "py-spinnaker2 / brian2 not installed in .venv (requires spinnaker2/py-spinnaker2 Linux Docker container & physical board config)."
                ),
            }

        raise ValueError(f"Unsupported platform '{self.platform}'")

    def run_bit_accurate_software_tier(
        self,
        fp32_model: nn.Module,
        calibration: dict[str, Any],
        tokens: np.ndarray,
        lengths: np.ndarray,
        timestamps_us: np.ndarray,
        *,
        decay_method: str = "log1p_lut",
        lut_size: int = 256,
        capture_traces: bool = False,
    ) -> dict[str, Any]:
        """Run Tier 2 bit-accurate platform-specific fixed-point software inference."""
        contract = (
            PlatformPrecisionContract.loihi2_24bit()
            if self.platform == "loihi2"
            else PlatformPrecisionContract.spinnaker2_int16()
        )
        decay_cfg = DecayApproximationConfig(method=decay_method, lut_size=lut_size, quantize_bits=16)
        fx_model = FixedPointVariableDtSpikingSSM(
            fp32_model=fp32_model,
            contract=contract,
            decay_cfg=decay_cfg,
            calibration=calibration,
        )
        out = fx_model.forward_numpy(
            tokens=tokens,
            lengths=lengths,
            timestamps_us=timestamps_us,
            capture_traces=capture_traces,
        )
        out["contract_name"] = contract.name
        out["weight_quant_report"] = fx_model.weight_quant_report
        out["total_weight_quant_saturations"] = fx_model.total_weight_quant_saturations
        return out

    def write_spinnaker2_kernel_artifact(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(generate_spinnaker2_c_kernel_source(), encoding="utf-8")
        return p
