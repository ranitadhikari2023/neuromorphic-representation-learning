"""Five-tier energy and power benchmarking framework with strict evidence separation (WP4.7 / HV-09)."""

from __future__ import annotations

import math
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np


def query_nvidia_smi_power_watts() -> tuple[float | None, float | None]:
    """Query instantaneous NVIDIA GPU power draw (W) and temperature (C) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        p_w = float(parts[0])
        temp_c = float(parts[1])
        return p_w, temp_c
    except Exception:
        return None, None


class PowerTelemetrySampler:
    """Background polling sampler for host GPU telemetry (Tier 3 host_compute_baseline)."""

    def __init__(self, poll_interval_sec: float = 0.08) -> None:
        self.poll_interval_sec = float(poll_interval_sec)
        self.samples: list[dict[str, float]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        t0 = time.perf_counter()
        while not self._stop_event.is_set():
            p_w, temp_c = query_nvidia_smi_power_watts()
            if p_w is not None:
                self.samples.append(
                    {
                        "t_rel_sec": float(time.perf_counter() - t0),
                        "power_watts": float(p_w),
                        "temp_c": float(temp_c) if temp_c is not None else float("nan"),
                    }
                )
            self._stop_event.wait(self.poll_interval_sec)

    def start(self) -> None:
        self.samples = []
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, float]]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return list(self.samples)


def integrate_power_joules(samples: list[dict[str, float]], duration_sec: float) -> dict[str, Any]:
    """Integrate timestamped power trace (W) over time (s) using trapezoidal rule."""
    if not samples:
        return {
            "num_samples": 0,
            "mean_power_w": None,
            "std_power_w": None,
            "peak_power_w": None,
            "energy_joules": None,
            "sampling_hz": 0.0,
        }
    t = np.array([s["t_rel_sec"] for s in samples], dtype=np.float64)
    p = np.array([s["power_watts"] for s in samples], dtype=np.float64)
    mean_p = float(np.mean(p))
    peak_p = float(np.max(p))
    std_p = float(np.std(p)) if p.size > 1 else 0.0
    if p.size >= 2 and (t[-1] - t[0]) > 1e-6:
        energy_j = float(np.trapezoid(p, t))
        # Scale to exact active duration if polling stopped slightly before/after
        span = float(t[-1] - t[0])
        if span > 0:
            energy_j = energy_j * (duration_sec / span)
        hz = float((p.size - 1) / span)
    else:
        energy_j = mean_p * duration_sec
        hz = 0.0
    return {
        "num_samples": int(p.size),
        "mean_power_w": mean_p,
        "std_power_w": std_p,
        "peak_power_w": peak_p,
        "energy_joules": energy_j,
        "sampling_hz": hz,
    }


def run_host_gpu_energy_protocol(
    *,
    workload_step_fn: Callable[[], int],
    accuracy_measured: float,
    warmup_sec: float = 5.0,
    idle_sec: float = 10.0,
    active_min_sec: float = 10.0,
    min_samples_completed: int = 2264,
    repetitions: int = 5,
    poll_interval_sec: float = 0.08,
) -> dict[str, Any]:
    """Execute the mandatory HV-09 energy measurement protocol on host GPU telemetry (Tier 3)."""
    p_check, _ = query_nvidia_smi_power_watts()
    if p_check is None:
        return {
            "tier": "tier_3_host_gpu_telemetry",
            "scope": "host_compute_baseline_not_neuromorphic_silicon",
            "is_estimated": False,
            "is_measured": False,
            "status": "unavailable",
            "reason": "nvidia-smi power.draw unavailable in current environment.",
        }

    # 1. Warm-up (>= 5 s)
    t_w0 = time.perf_counter()
    while (time.perf_counter() - t_w0) < warmup_sec:
        _ = workload_step_fn()

    # 2. Idle baseline (>= 10 s)
    idle_sampler = PowerTelemetrySampler(poll_interval_sec=poll_interval_sec)
    idle_sampler.start()
    time.sleep(idle_sec)
    idle_trace = idle_sampler.stop()
    idle_stats = integrate_power_joules(idle_trace, duration_sec=idle_sec)
    p_idle_w = float(idle_stats["mean_power_w"] or 0.0)

    # 3. Active workload repetitions (5 independent runs of frozen checkpoint)
    rep_records: list[dict[str, Any]] = []
    for rep_idx in range(repetitions):
        sampler = PowerTelemetrySampler(poll_interval_sec=poll_interval_sec)
        sampler.start()
        t_start = time.perf_counter()
        n_completed = 0
        while n_completed < min_samples_completed or (time.perf_counter() - t_start) < active_min_sec:
            n_completed += int(workload_step_fn())
        dur_sec = time.perf_counter() - t_start
        trace = sampler.stop()
        act_stats = integrate_power_joules(trace, duration_sec=dur_sec)

        total_j = float(act_stats["energy_joules"] or 0.0)
        dyn_j = max(0.0, total_j - p_idle_w * dur_sec)
        e_inf_mj = (total_j * 1000.0) / max(1, n_completed)
        e_dyn_mj = (dyn_j * 1000.0) / max(1, n_completed)
        e_correct_mj = e_inf_mj / max(accuracy_measured, 1e-6)

        rep_records.append(
            {
                "repetition": rep_idx + 1,
                "duration_sec": float(dur_sec),
                "samples_completed": int(n_completed),
                "telemetry_samples": int(act_stats["num_samples"]),
                "sampling_hz": float(act_stats["sampling_hz"]),
                "active_power_w": float(act_stats["mean_power_w"] or 0.0),
                "peak_power_w": float(act_stats["peak_power_w"] or 0.0),
                "dynamic_power_w": float(max(0.0, (act_stats["mean_power_w"] or 0.0) - p_idle_w)),
                "energy_per_inference_mj": float(e_inf_mj),
                "dynamic_energy_per_inference_mj": float(e_dyn_mj),
                "energy_per_correct_prediction_mj": float(e_correct_mj),
                "raw_power_trace": trace,
            }
        )

    e_inf_vals = [r["energy_per_inference_mj"] for r in rep_records]
    e_dyn_vals = [r["dynamic_energy_per_inference_mj"] for r in rep_records]
    p_act_vals = [r["active_power_w"] for r in rep_records]
    mean_e = float(statistics.mean(e_inf_vals))
    std_e = float(statistics.stdev(e_inf_vals)) if len(e_inf_vals) > 1 else 0.0
    # 95% CI using t_{0.975, df=4} = 2.776 for n=5
    t_crit = 2.776445 if len(e_inf_vals) == 5 else 1.96
    ci95 = t_crit * std_e / math.sqrt(max(1, len(e_inf_vals)))

    return {
        "tier": "tier_3_host_gpu_telemetry",
        "scope": "host_compute_baseline_not_neuromorphic_silicon",
        "is_estimated": False,
        "is_measured": True,
        "measurement_boundary": "NVIDIA GPU board telemetry via nvidia-smi (excludes host CPU/RAM/system wall power)",
        "instrumentation": {
            "tool": "nvidia-smi power.draw",
            "poll_interval_sec": poll_interval_sec,
            "calibration_status": "vendor_onboard_pmic",
        },
        "warmup_sec": float(warmup_sec),
        "idle_baseline": {
            "duration_sec": float(idle_sec),
            "idle_power_w": p_idle_w,
            "num_telemetry_samples": int(idle_stats["num_samples"]),
            "sampling_hz": float(idle_stats["sampling_hz"]),
            "raw_power_trace": idle_trace,
        },
        "repetitions": repetitions,
        "repetition_note": "5 repeated executions of the same frozen checkpoint (hardware/measurement repeatability, NOT independent training seeds).",
        "summary": {
            "idle_power_w": p_idle_w,
            "active_power_w_mean": float(statistics.mean(p_act_vals)),
            "active_power_w_std": float(statistics.stdev(p_act_vals)) if len(p_act_vals) > 1 else 0.0,
            "energy_per_inference_mj_mean": mean_e,
            "energy_per_inference_mj_std": std_e,
            "energy_per_inference_mj_ci95_halfwidth": float(ci95),
            "dynamic_energy_per_inference_mj_mean": float(statistics.mean(e_dyn_vals)),
            "energy_per_correct_prediction_mj_mean": float(
                statistics.mean([r["energy_per_correct_prediction_mj"] for r in rep_records])
            ),
        },
        "runs": rep_records,
    }


def get_physical_silicon_energy_blocker(platform: str) -> dict[str, Any]:
    """Explicitly document Tier 4-5 physical silicon energy unavailability without fabrication."""
    return {
        "tier": "tier_4_5_physical_silicon",
        "platform": platform,
        "category": "measured_energy",
        "is_estimated": False,
        "is_measured": False,
        "status": "BLOCKED_REQUIRES_PHYSICAL_HARDWARE",
        "energy_per_inference_mj": None,
        "energy_per_synaptic_event_pj": None,
        "reason": (
            f"Physical {platform} silicon hardware and vendor power telemetry probes are not provisioned. "
            "Tier 1 Horowitz analytical proxies and Tier 3 GPU host telemetry are never substituted."
        ),
    }
