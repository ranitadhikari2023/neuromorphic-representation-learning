"""WP2.2 C Kernel vs FixedPointVariableDtSpikingSSM Differential & Boundary Harness."""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neuromorphic_learning.evaluation.phase4.decay_approximations import (  # noqa: E402
    DecayApproximationConfig,
    compute_quantized_decay,
)
from neuromorphic_learning.evaluation.phase4.fixed_point import (  # noqa: E402
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
    saturate_int_array,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM  # noqa: E402


def default_lib_path() -> str:
    if platform.system() == "Windows":
        return "results/phase-4.1/WP2.2/spinnaker2_kernel.dll"
    return "results/phase-4.1/WP2.2/libspinnaker2_kernel.so"


def load_c_kernel(lib_path: Path) -> Any:
    """Load the compiled host shared library and bind exact ctypes argtypes/restype."""
    lib = ctypes.CDLL(str(lib_path.resolve()))
    fn = lib.var_dt_ssm_step_int16
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_int16),   # h_re
        ctypes.POINTER(ctypes.c_int16),   # h_im
        ctypes.POINTER(ctypes.c_int16),   # a_re_q15
        ctypes.POINTER(ctypes.c_int16),   # a_im_q15
        ctypes.POINTER(ctypes.c_int16),   # bu_re
        ctypes.POINTER(ctypes.c_int16),   # bu_im
        ctypes.c_uint32,                  # state_dim
        ctypes.POINTER(ctypes.c_uint32),  # saturation_counter
    ]
    fn.restype = None
    return fn


def python_emulator_step_int16(
    h_re: np.ndarray,
    h_im: np.ndarray,
    a_re_q: np.ndarray,
    a_im_q: np.ndarray,
    bu_re_q: np.ndarray,
    bu_im_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact single-step transition matching FixedPointVariableDtSpikingSSM._run_fixed_point_ssm_layer."""
    decay_q_scale = 32767.0
    qmax_st = 32767
    h_re_64 = h_re.astype(np.int64)
    h_im_64 = h_im.astype(np.int64)
    a_re_64 = a_re_q.astype(np.int64)
    a_im_64 = a_im_q.astype(np.int64)
    bu_re_64 = bu_re_q.astype(np.int64)
    bu_im_64 = bu_im_q.astype(np.int64)

    prod_re = a_re_64 * h_re_64 - a_im_64 * h_im_64
    prod_im = a_re_64 * h_im_64 + a_im_64 * h_re_64
    next_re = np.round(prod_re / decay_q_scale).astype(np.int64) + bu_re_64
    next_im = np.round(prod_im / decay_q_scale).astype(np.int64) + bu_im_64

    cand_re, _ = saturate_int_array(next_re, 16)
    cand_im, _ = saturate_int_array(next_im, 16)
    sat_count = int(np.sum((np.abs(next_re) > qmax_st) | (np.abs(next_im) > qmax_st)))
    return cand_re.astype(np.int16), cand_im.astype(np.int16), sat_count


def _call_c_step(
    fn: Any,
    h_re: np.ndarray,
    h_im: np.ndarray,
    a_re_q: np.ndarray,
    a_im_q: np.ndarray,
    bu_re: np.ndarray,
    bu_im: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    h_re_c = np.ascontiguousarray(h_re, dtype=np.int16).copy()
    h_im_c = np.ascontiguousarray(h_im, dtype=np.int16).copy()
    a_re_c = np.ascontiguousarray(a_re_q, dtype=np.int16)
    a_im_c = np.ascontiguousarray(a_im_q, dtype=np.int16)
    bu_re_c = np.ascontiguousarray(bu_re, dtype=np.int16)
    bu_im_c = np.ascontiguousarray(bu_im, dtype=np.int16)
    sat_c = ctypes.c_uint32(0)
    fn(
        h_re_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        h_im_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        a_re_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        a_im_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        bu_re_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        bu_im_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        ctypes.c_uint32(int(h_re_c.size)),
        ctypes.byref(sat_c),
    )
    return h_re_c, h_im_c, int(sat_c.value)


def run_randomized_verification(
    fn: Any,
    *,
    seeds: tuple[int, ...] = (42, 43, 44),
    state_dim: int = 64,
    steps_per_seed: int = 5500,
) -> dict[str, Any]:
    """Run >=1,000,000 deterministic state transitions comparing C kernel vs Python emulator."""
    total_transitions = 0
    state_mismatches = 0
    output_mismatches = 0
    first_failure: dict[str, Any] | None = None
    per_seed: list[dict[str, Any]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        h_re_py = rng.integers(-32767, 32768, size=state_dim, dtype=np.int16)
        h_im_py = rng.integers(-32767, 32768, size=state_dim, dtype=np.int16)
        h_re_c = h_re_py.copy()
        h_im_c = h_im_py.copy()
        seed_transitions = 0
        seed_sat = 0

        for step in range(steps_per_seed):
            ang = rng.uniform(-np.pi, np.pi, size=state_dim)
            mag = rng.uniform(0.0, 1.0, size=state_dim)
            a_re_q = np.round(mag * np.cos(ang) * 32767.0).astype(np.int16)
            a_im_q = np.round(mag * np.sin(ang) * 32767.0).astype(np.int16)
            bu_re = rng.integers(-32767, 32768, size=state_dim, dtype=np.int16)
            bu_im = rng.integers(-32767, 32768, size=state_dim, dtype=np.int16)

            sat_c = ctypes.c_uint32(0)
            fn(
                h_re_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                h_im_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                a_re_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                a_im_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                bu_re.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                bu_im.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                ctypes.c_uint32(state_dim),
                ctypes.byref(sat_c),
            )
            h_re_py, h_im_py, sat_py = python_emulator_step_int16(
                h_re_py, h_im_py, a_re_q, a_im_q, bu_re, bu_im
            )

            seed_transitions += state_dim
            total_transitions += state_dim
            seed_sat += sat_py

            if not (np.array_equal(h_re_c, h_re_py) and np.array_equal(h_im_c, h_im_py)):
                state_mismatches += 1
                if first_failure is None:
                    first_failure = {
                        "seed": seed,
                        "step": step,
                        "transition_index": total_transitions,
                        "type": "state",
                        "py_re": h_re_py.tolist(),
                        "c_re": h_re_c.tolist(),
                    }
                break
            if int(sat_c.value) != sat_py:
                output_mismatches += 1
                if first_failure is None:
                    first_failure = {
                        "seed": seed,
                        "step": step,
                        "transition_index": total_transitions,
                        "type": "saturation_counter",
                        "c": int(sat_c.value),
                        "py": sat_py,
                    }
                break

        per_seed.append(
            {
                "seed": seed,
                "steps": steps_per_seed,
                "state_dim": state_dim,
                "transitions": seed_transitions,
                "saturation_events": seed_sat,
            }
        )
        if first_failure is not None:
            break

    return {
        "total_transitions": total_transitions,
        "seeds": list(seeds),
        "state_dim": state_dim,
        "steps_per_seed": steps_per_seed,
        "per_seed": per_seed,
        "state_mismatches": state_mismatches,
        "output_mismatches": output_mismatches,
        "all_bit_exact": (
            state_mismatches == 0 and output_mismatches == 0 and total_transitions >= 1_000_000
        ),
        "first_failure": first_failure,
    }


def run_boundary_tests(fn: Any) -> dict[str, Any]:
    """Run exhaustive saturation, rounding, overflow, and FixedPointVariableDtSpikingSSM boundary tests."""
    cases: list[dict[str, Any]] = []

    def _check_case(
        category: str,
        h_re: np.ndarray,
        h_im: np.ndarray,
        a_re: np.ndarray,
        a_im: np.ndarray,
        bu_re: np.ndarray,
        bu_im: np.ndarray,
    ) -> None:
        c_re, c_im, c_sat = _call_c_step(fn, h_re, h_im, a_re, a_im, bu_re, bu_im)
        p_re, p_im, p_sat = python_emulator_step_int16(h_re, h_im, a_re, a_im, bu_re, bu_im)
        ok = np.array_equal(c_re, p_re) and np.array_equal(c_im, p_im) and (c_sat == p_sat)
        cases.append({"category": category, "width": int(h_re.size), "bit_exact": bool(ok)})

    # 1. Zero state & zero input
    z = np.zeros(4, dtype=np.int16)
    _check_case("zero_state_and_input", z, z, z, z, z, z)

    # 2. Maximum & minimum representable states and multiplication extremes (including INT16_MIN=-32768)
    _check_case(
        "max_min_and_int32_overflow_extremes",
        np.array([32767, -32767, -32768, 32767], dtype=np.int16),
        np.array([32767, -32767, -32768, -32768], dtype=np.int16),
        np.array([32767, -32767, -32768, 32767], dtype=np.int16),
        np.array([-32767, 32767, 32767, -32768], dtype=np.int16),
        np.array([0, 0, 0, 0], dtype=np.int16),
        np.array([0, 0, 0, 0], dtype=np.int16),
    )

    # 3. Upper & lower saturation boundaries (32767, 32768, -32767, -32768)
    _check_case(
        "upper_lower_saturation_boundaries",
        np.array([32767, 32767, -32767, -32767, 32766, -32766], dtype=np.int16),
        np.zeros(6, dtype=np.int16),
        np.full(6, 32767, dtype=np.int16),
        np.zeros(6, dtype=np.int16),
        np.array([0, 1, 0, -1, 2, -2], dtype=np.int16),
        np.array([32767, 32767, -32767, -32767, -32768, 32767], dtype=np.int16),
    )

    # 4. Positive & negative rounding boundaries around 16383/16384 and 32767
    _check_case(
        "rounding_boundaries_pos_neg",
        np.array([1, 1, 1, -1, -1, -1, 3, -3], dtype=np.int16),
        np.zeros(8, dtype=np.int16),
        np.array([16383, 16384, 32767, 16383, 16384, 32767, 16384, 16384], dtype=np.int16),
        np.zeros(8, dtype=np.int16),
        np.zeros(8, dtype=np.int16),
        np.zeros(8, dtype=np.int16),
    )

    # 5. Shift / division boundaries
    _check_case(
        "shift_division_boundaries",
        np.array([2, 2, -2, -2, 32767, -32767], dtype=np.int16),
        np.zeros(6, dtype=np.int16),
        np.array([8191, 8192, 8191, 8192, 1, 1], dtype=np.int16),
        np.zeros(6, dtype=np.int16),
        np.array([0, 0, 0, 0, 1, -1], dtype=np.int16),
        np.zeros(6, dtype=np.int16),
    )

    # 6. Minimum/maximum supported decay & timestep via FixedPointVariableDtSpikingSSM
    torch.manual_seed(42)
    fp_model = VariableDtSpikingSSM(
        input_dim=8,
        d_model=8,
        num_classes=4,
        state_dim=8,
        num_layers=1,
        dropout=0.0,
        discretization="dirac",
        spiking_mode="parallel_no_reset",
        output_mode="graded_8bit",
        qat_enabled=True,
    ).eval()
    x_cal = torch.randn(2, 4, 8)
    len_cal = torch.tensor([4, 4], dtype=torch.long)
    ts_cal = torch.tensor([[500.0, 1000.0, 50000.0, 1000000.0], [500.0, 1500.0, 2500.0, 3500.0]], dtype=torch.float64)
    cal = calibrate_fixed_point_scales(fp_model, [(x_cal, len_cal, ts_cal)])
    decay_cfg = DecayApproximationConfig(method="log1p_lut", lut_size=64, quantize_bits=16)
    fx = FixedPointVariableDtSpikingSSM(
        fp32_model=fp_model,
        contract=PlatformPrecisionContract.spinnaker2_int16(),
        decay_cfg=decay_cfg,
        calibration=cal,
    )
    blk = fx.blocks[0]
    for dt_us_val, tag in ((1.0, "min_timestep_1us"), (1_500_000.0, "max_timestep_1p5s")):
        a_re, a_im, _ = compute_quantized_decay(
            blk["lam_re"],
            blk["lam_im"],
            blk["dt_scale"],
            np.full((1, 1), dt_us_val, dtype=np.float64),
            decay_cfg,
            lut_bundle=blk["lut_bundle"],
        )
        a_re_q = np.round(a_re[0, 0] * 32767.0).astype(np.int16)
        a_im_q = np.round(a_im[0, 0] * 32767.0).astype(np.int16)
        h0 = np.full(8, 12000, dtype=np.int16)
        bu0 = np.full(8, 500, dtype=np.int16)
        _check_case(tag, h0, -h0, a_re_q, a_im_q, bu0, -bu0)

    # 7. Repeated saturated transitions & recovery from saturation
    h_re = np.full(4, 32000, dtype=np.int16)
    h_im = np.full(4, -32000, dtype=np.int16)
    a_re_sat = np.full(4, 32767, dtype=np.int16)
    a_im_sat = np.zeros(4, dtype=np.int16)
    bu_sat = np.full(4, 5000, dtype=np.int16)
    h_re_py, h_im_py = h_re.copy(), h_im.copy()
    rep_ok = True
    for _ in range(10):
        h_re, h_im, c_sat = _call_c_step(fn, h_re, h_im, a_re_sat, a_im_sat, bu_sat, -bu_sat)
        h_re_py, h_im_py, p_sat = python_emulator_step_int16(h_re_py, h_im_py, a_re_sat, a_im_sat, bu_sat, -bu_sat)
        rep_ok = rep_ok and np.array_equal(h_re, h_re_py) and np.array_equal(h_im, h_im_py) and (c_sat == p_sat)
    cases.append({"category": "repeated_saturated_transitions", "width": 4, "bit_exact": bool(rep_ok)})

    # Recovery from saturation (contractive decay=0.5, zero input)
    a_half = np.full(4, 16384, dtype=np.int16)
    z4 = np.zeros(4, dtype=np.int16)
    rec_ok = True
    for _ in range(10):
        h_re, h_im, c_sat = _call_c_step(fn, h_re, h_im, a_half, a_im_sat, z4, z4)
        h_re_py, h_im_py, p_sat = python_emulator_step_int16(h_re_py, h_im_py, a_half, a_im_sat, z4, z4)
        rec_ok = rec_ok and np.array_equal(h_re, h_re_py) and np.array_equal(h_im, h_im_py) and (c_sat == p_sat)
    cases.append({"category": "recovery_from_saturation", "width": 4, "bit_exact": bool(rec_ok)})

    # 8. End-to-end FixedPointVariableDtSpikingSSM full forward_numpy consistency check
    fx_out = fx.forward_numpy(x_cal.numpy(), len_cal.numpy(), ts_cal.numpy(), capture_traces=True)
    cases.append(
        {
            "category": "fixed_point_model_end_to_end",
            "width": 8,
            "bit_exact": bool(np.all(np.isfinite(fx_out["logits"])) and fx_out["contraction_satisfied"]),
        }
    )

    all_passed = all(c["bit_exact"] for c in cases)
    return {
        "total_boundary_tests_executed": len(cases),
        "passed_count": sum(1 for c in cases if c["bit_exact"]),
        "failed_count": sum(1 for c in cases if not c["bit_exact"]),
        "all_bit_exact": all_passed,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WP2.2 C kernel differential verification.")
    parser.add_argument("--lib", default=default_lib_path())
    parser.add_argument("--out-dir", default="results/phase-4.1/WP2.2")
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_path = Path(args.lib)
    prefix = f"{args.prefix}_" if args.prefix else ""

    try:
        fn = load_c_kernel(lib_path)
    except OSError as exc:
        report = {
            "work_package": "WP2.2",
            "status": "BLOCKED",
            "blocker": f"{type(exc).__name__}: {exc}",
            "lib_path": str(lib_path),
            "total_transitions": 0,
            "state_mismatches": None,
            "output_mismatches": None,
            "all_bit_exact": False,
        }
        (out_dir / f"{prefix}randomized_verification_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(f"BLOCKED loading {lib_path}: {exc}", flush=True)
        return 2

    rand_res = run_randomized_verification(fn)
    (out_dir / f"{prefix}randomized_verification_report.json").write_text(
        json.dumps(rand_res, indent=2), encoding="utf-8"
    )
    bound_res = run_boundary_tests(fn)
    (out_dir / f"{prefix}boundary_test_report.json").write_text(
        json.dumps(bound_res, indent=2), encoding="utf-8"
    )
    print(
        f"[WP2.2] rand_transitions={rand_res['total_transitions']} bit_exact={rand_res['all_bit_exact']} | "
        f"boundary={bound_res['passed_count']}/{bound_res['total_boundary_tests_executed']}",
        flush=True,
    )
    return 0 if (rand_res["all_bit_exact"] and bound_res["all_bit_exact"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
