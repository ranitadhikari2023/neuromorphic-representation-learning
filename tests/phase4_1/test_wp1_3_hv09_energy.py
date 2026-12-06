"""Unit tests for WP1.3 HV-09 three-seed energy and GPU telemetry evaluation."""

from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from neuromorphic_learning.evaluation.energy import (
    EnergyCostModel,
    estimate_split_operation_energy,
)
from neuromorphic_learning.evaluation.phase4.energy_benchmark import (
    aggregate_three_seed_metrics,
    integrate_power_joules,
    parse_nvidia_smi_telemetry_line,
    run_thermally_idle_gpu_energy_protocol,
    validate_telemetry_trace,
    wait_for_thermal_idle,
)


def test_tier1_split_energy_proxy_horowitz_constants() -> None:
    """Verify Tier 1 proxy math matches Horowitz 2014 45nm constants (0.9 pJ AC, 4.6 pJ MAC)."""
    synops_report = {
        "effective_ac_ops_per_sample": 3_000_000.0,
        "effective_mac_ops_per_sample": 1_500_000.0,
        "cost_breakdown": {
            "frontend": {"ac_ops_per_sample": 1_000_000.0, "mac_ops_per_sample": 500_000.0},
            "backbone": {"ac_ops_per_sample": 1_500_000.0, "mac_ops_per_sample": 750_000.0},
            "head": {"ac_ops_per_sample": 500_000.0, "mac_ops_per_sample": 250_000.0},
        },
    }
    res = estimate_split_operation_energy(
        synops_report,
        cost_model=EnergyCostModel(ac_energy_pj=0.9, mac_energy_pj=4.6),
    )
    # Frontend: 1e6*0.9 pJ + 0.5e6*4.6 pJ = 0.9 uJ + 2.3 uJ = 3.2 uJ
    # Downstream (backbone+head): 2e6*0.9 pJ + 1e6*4.6 pJ = 1.8 uJ + 4.6 uJ = 6.4 uJ
    # Total = 9.6 uJ
    assert res["is_estimated"] is True
    assert math.isclose(res["component_breakdown"]["frontend"]["estimated_total_energy_uj"], 3.2, rel_tol=1e-9)
    assert math.isclose(res["component_breakdown"]["downstream"]["estimated_total_energy_uj"], 6.4, rel_tol=1e-9)
    assert math.isclose(res["estimated_total_energy_uj"], 9.6, rel_tol=1e-9)


def test_parse_nvidia_smi_telemetry_line_handles_na_and_invalid() -> None:
    """CSV parser extracts telemetry fields cleanly, handles [N/A], and rejects bad power."""
    valid = parse_nvidia_smi_telemetry_line("11.34, 41, 0, 2, 210, 5871, P0, [N/A]")
    assert valid is not None
    assert math.isclose(valid["power_watts"], 11.34, rel_tol=1e-9)
    assert math.isclose(valid["temp_c"], 41.0, rel_tol=1e-9)
    assert math.isclose(valid["util_gpu_pct"], 0.0, rel_tol=1e-9)
    assert math.isclose(valid["clock_sm_mhz"], 210.0, rel_tol=1e-9)
    assert valid["pstate"] == "P0"
    assert valid["power_limit_w"] is None

    assert parse_nvidia_smi_telemetry_line("[N/A], 41, 0, 0, 210, 5871, P0, 60") is None
    assert parse_nvidia_smi_telemetry_line("-1.5, 41, 0, 0, 210, 5871, P0, 60") is None
    assert parse_nvidia_smi_telemetry_line("malformed") is None


def test_integrate_power_joules_trapezoidal_and_dynamic_subtraction() -> None:
    """Linear ramp P(t) = 10 + 2*t over [0, 10] integrates cleanly to 200 J."""
    samples = [{"t_rel_sec": float(t), "power_watts": 10.0 + 2.0 * float(t)} for t in range(11)]
    stats = integrate_power_joules(samples, duration_sec=10.0)
    assert stats["num_samples"] == 11
    assert math.isclose(stats["energy_joules"], 200.0, rel_tol=1e-9)
    assert math.isclose(stats["mean_power_w"], 20.0, rel_tol=1e-9)
    assert math.isclose(stats["peak_power_w"], 30.0, rel_tol=1e-9)

    idle_power_w = 10.0
    dynamic_j = max(0.0, float(stats["energy_joules"]) - idle_power_w * 10.0)
    assert math.isclose(dynamic_j, 100.0, rel_tol=1e-9)


def test_wait_for_thermal_idle_verifies_cooldown_then_passes() -> None:
    """Cooldown waits through warm/active and P0 samples until 5 consecutive stable P8 idle polls occur."""
    sequence = [
        {"power_watts": 28.0, "temp_c": 57.0, "util_gpu_pct": 42.0},
        {"power_watts": 12.2, "temp_c": 51.0, "util_gpu_pct": 3.0},
        {"power_watts": 3.55, "temp_c": 44.0, "util_gpu_pct": 0.0},
        {"power_watts": 3.50, "temp_c": 43.8, "util_gpu_pct": 0.0},
        {"power_watts": 3.45, "temp_c": 43.6, "util_gpu_pct": 1.0},
        {"power_watts": 3.50, "temp_c": 43.5, "util_gpu_pct": 0.0},
        {"power_watts": 3.48, "temp_c": 43.4, "util_gpu_pct": 0.0},
    ]
    idx = {"i": 0}
    clock = {"t": 0.0}

    def fake_poll() -> dict[str, Any]:
        pos = min(idx["i"], len(sequence) - 1)
        idx["i"] += 1
        return sequence[pos]

    def fake_sleep(dt: float) -> None:
        clock["t"] += dt

    res = wait_for_thermal_idle(
        poll_fn=fake_poll,
        apps_fn=lambda: [],
        sleep_fn=fake_sleep,
        time_fn=lambda: clock["t"],
        poll_interval_sec=2.0,
        max_wait_sec=60.0,
        stable_samples=5,
    )
    assert res["achieved"] is True
    assert res["status"] == "THERMAL_IDLE_VERIFIED"
    assert res["cooldown_polls"] == 7
    assert res["stable_window_samples"] == 5


def test_wait_for_thermal_idle_blocks_on_external_apps_or_timeout() -> None:
    """Thermal idle gate blocks cleanly if another CUDA process holds the GPU."""
    clock = {"t": 0.0}

    def fake_sleep(dt: float) -> None:
        clock["t"] += dt

    res = wait_for_thermal_idle(
        poll_fn=lambda: {"power_watts": 11.0, "temp_c": 42.0, "util_gpu_pct": 0.0},
        apps_fn=lambda: [{"pid": "9999", "process_name": "other.exe", "used_memory": "512 MiB"}],
        sleep_fn=fake_sleep,
        time_fn=lambda: clock["t"],
        poll_interval_sec=5.0,
        max_wait_sec=10.0,
        stable_samples=5,
    )
    assert res["achieved"] is False
    assert res["status"] == "BLOCKED_THERMAL_IDLE_TIMEOUT"
    assert any("active_compute_apps=1" in r for r in res["rejection_reasons"])


def test_wait_for_thermal_idle_ignores_self_pid_when_enabled() -> None:
    """Runner's own idle CUDA context PID must not block thermal idle verification."""
    self_pid = str(os.getpid())
    clock = {"t": 0.0}

    def fake_sleep(dt: float) -> None:
        clock["t"] += dt

    res = wait_for_thermal_idle(
        poll_fn=lambda: {"power_watts": 3.5, "temp_c": 40.0, "util_gpu_pct": 0.0},
        apps_fn=lambda: [{"pid": self_pid, "process_name": "python.exe", "used_memory": "[N/A]"}],
        sleep_fn=fake_sleep,
        time_fn=lambda: clock["t"],
        poll_interval_sec=1.0,
        max_wait_sec=20.0,
        stable_samples=5,
        exclude_self_pid=True,
    )
    assert res["achieved"] is True
    assert res["status"] == "THERMAL_IDLE_VERIFIED"


def test_validate_telemetry_trace_rejects_defects() -> None:
    """QA validator catches gaps, negative/NaN power, external apps, and short runs."""
    bad_samples = [
        {"t_rel_sec": 0.0, "power_watts": 12.0, "util_gpu_pct": 10.0, "temp_c": 45.0},
        {"t_rel_sec": 2.5, "power_watts": float("nan"), "util_gpu_pct": 12.0, "temp_c": 45.0},
    ]
    qa = validate_telemetry_trace(
        bad_samples,
        duration_sec=5.0,
        mode="active",
        min_samples=10,
        max_allowed_gap_sec=1.0,
        active_compute_apps=[{"pid": "1"}],
        samples_completed=100,
        min_samples_completed=2264,
        min_duration_sec=10.0,
    )
    assert qa["valid"] is False
    joined = " ".join(qa["rejection_reasons"])
    assert "insufficient_samples" in joined
    assert "duration_sec" in joined
    assert "external_compute_apps" in joined
    assert "invalid_power_at_1" in joined
    assert "max_polling_gap_sec" in joined
    assert "samples_completed" in joined


def test_aggregate_three_seed_metrics_ddof1_and_missing_seed_guard() -> None:
    """Verify exact sample stdev (ddof=1) and rejection of incomplete seed maps."""
    agg = aggregate_three_seed_metrics({42: 30.0, 43: 32.0, 44: 34.0})
    assert math.isclose(agg["mean"], 32.0, rel_tol=1e-12)
    assert math.isclose(agg["std_ddof1"], statistics.stdev([30.0, 32.0, 34.0]), rel_tol=1e-12)

    with pytest.raises(ValueError, match="Missing required seeds"):
        aggregate_three_seed_metrics({42: 30.0, 43: 32.0})

    with pytest.raises(ValueError, match="Non-finite value"):
        aggregate_three_seed_metrics({42: 30.0, 43: float("nan"), 44: 34.0})


def test_run_thermally_idle_protocol_blocks_when_nvidia_smi_missing() -> None:
    """Protocol never fabricates energy values when nvidia-smi telemetry is unavailable."""
    with patch(
        "neuromorphic_learning.evaluation.phase4.energy_benchmark.query_nvidia_smi_telemetry",
        return_value=None,
    ), patch(
        "neuromorphic_learning.evaluation.phase4.energy_benchmark.query_nvidia_smi_device_info",
        return_value=None,
    ):
        res = run_thermally_idle_gpu_energy_protocol(
            workload_step_fn=lambda: 64,
            accuracy_measured=0.88,
        )
    assert res["is_measured"] is False
    assert res["status"] == "BLOCKED_GPU_TELEMETRY_UNAVAILABLE"


def test_wp1_3_report_schema_when_present() -> None:
    """Validate structural guarantees of generated WP1.3 report artifact if present on disk."""
    report_path = Path("results/phase-4.1/WP1.3/hv09_energy_report.json")
    if not report_path.exists():
        pytest.skip("WP1.3 hv09_energy_report.json not generated yet.")

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["work_package"] == "WP1.3"
    assert data["seeds"] == [42, 43, 44]
    assert set(data["configurations"].keys()) == {"ARCH-01", "ARCH-02", "K=16"}
    for name, entry in data["configurations"].items():
        assert "tier_1_energy_proxy" in entry, f"{name} missing Tier 1 proxy"
        assert "nvidia_gpu_power_telemetry" in entry, f"{name} missing GPU telemetry"
        assert set(entry["per_seed"].keys()) == {"42", "43", "44"}
        for seed_key, seed_res in entry["per_seed"].items():
            assert seed_res["tier_3_host_gpu_telemetry"]["status"] == "COMPLETED", (
                f"{name} seed {seed_key} telemetry did not complete"
            )
            assert seed_res["tier_3_host_gpu_telemetry"]["thermal_idle_verification"]["achieved"] is True
