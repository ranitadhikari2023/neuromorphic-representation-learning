"""Five-tier energy and power benchmarking framework with strict evidence separation (WP4.7 / HV-09)."""

from __future__ import annotations

import math
import os
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import numpy as np


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_optional_float(token: str) -> float | None:
    cleaned = token.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "NAN", "NONE"}:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_nvidia_smi_telemetry_line(line: str) -> dict[str, Any] | None:
    """Parse one CSV line from nvidia-smi detailed GPU telemetry query."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        return None
    p_w = _parse_optional_float(parts[0])
    if p_w is None or p_w < 0.0:
        return None
    temp_c = _parse_optional_float(parts[1]) if len(parts) > 1 else None
    util_gpu_pct = _parse_optional_float(parts[2]) if len(parts) > 2 else None
    util_mem_pct = _parse_optional_float(parts[3]) if len(parts) > 3 else None
    clock_sm_mhz = _parse_optional_float(parts[4]) if len(parts) > 4 else None
    clock_mem_mhz = _parse_optional_float(parts[5]) if len(parts) > 5 else None
    pstate_raw = parts[6].strip() if len(parts) > 6 else ""
    pstate = None if not pstate_raw or pstate_raw.upper() in {"N/A", "[N/A]"} else pstate_raw
    power_limit_w = _parse_optional_float(parts[7]) if len(parts) > 7 else None
    return {
        "power_watts": float(p_w),
        "temp_c": temp_c,
        "util_gpu_pct": util_gpu_pct,
        "util_mem_pct": util_mem_pct,
        "clock_sm_mhz": clock_sm_mhz,
        "clock_mem_mhz": clock_mem_mhz,
        "pstate": pstate,
        "power_limit_w": power_limit_w,
    }


def query_nvidia_smi_telemetry() -> dict[str, Any] | None:
    """Query instantaneous detailed GPU power/thermal/utilization/clock telemetry via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                (
                    "--query-gpu=power.draw,temperature.gpu,utilization.gpu,"
                    "utilization.memory,clocks.sm,clocks.mem,pstate,power.limit"
                ),
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        if not out:
            return None
        return parse_nvidia_smi_telemetry_line(out.splitlines()[0])
    except Exception:
        return None


def query_nvidia_smi_compute_apps() -> list[dict[str, str]] | None:
    """Return active GPU compute processes reported by nvidia-smi, or None if query fails."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        if not out:
            return []
        apps: list[dict[str, str]] = []
        for raw_line in out.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            apps.append(
                {
                    "pid": parts[0] if len(parts) > 0 else "",
                    "process_name": parts[1] if len(parts) > 1 else "",
                    "used_memory": parts[2] if len(parts) > 2 else "",
                }
            )
        return apps
    except Exception:
        return None


def query_nvidia_smi_device_info() -> dict[str, Any] | None:
    """Query static NVIDIA GPU device name, driver version, and UUID."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,uuid",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0] if len(parts) > 0 else "unknown",
            "driver_version": parts[1] if len(parts) > 1 else "unknown",
            "uuid": parts[2] if len(parts) > 2 else "unknown",
        }
    except Exception:
        return None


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

    def __init__(self, poll_interval_sec: float = 0.08, *, detailed: bool = False) -> None:
        self.poll_interval_sec = float(poll_interval_sec)
        self.detailed = bool(detailed)
        self.samples: list[dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        t0 = time.perf_counter()
        while not self._stop_event.is_set():
            if self.detailed:
                tel = query_nvidia_smi_telemetry()
                if tel is not None:
                    tel_sample: dict[str, Any] = {
                        "t_rel_sec": float(time.perf_counter() - t0),
                        "timestamp_utc": _utc_now_iso(),
                        **tel,
                    }
                    self.samples.append(tel_sample)
            else:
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

    def stop(self) -> list[dict[str, Any]]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return list(self.samples)


def integrate_power_joules(samples: list[dict[str, Any]], duration_sec: float) -> dict[str, Any]:
    """Integrate timestamped power trace (W) over time (s) using trapezoidal rule."""
    if not samples:
        return {
            "num_samples": 0,
            "mean_power_w": None,
            "min_power_w": None,
            "std_power_w": None,
            "peak_power_w": None,
            "energy_joules": None,
            "raw_trapezoid_joules": None,
            "sampling_hz": 0.0,
            "max_gap_sec": None,
            "mean_temp_c": None,
            "min_temp_c": None,
            "max_temp_c": None,
            "mean_util_gpu_pct": None,
            "max_util_gpu_pct": None,
        }
    t = np.array([float(s["t_rel_sec"]) for s in samples], dtype=np.float64)
    p = np.array([float(s["power_watts"]) for s in samples], dtype=np.float64)
    mean_p = float(np.mean(p))
    min_p = float(np.min(p))
    peak_p = float(np.max(p))
    std_p = float(np.std(p)) if p.size > 1 else 0.0
    max_gap = float(np.max(np.diff(t))) if t.size > 1 else 0.0
    if p.size >= 2 and (t[-1] - t[0]) > 1e-6:
        raw_trap_j = float(np.trapezoid(p, t))
        span = float(t[-1] - t[0])
        energy_j = raw_trap_j * (duration_sec / span) if span > 0 else raw_trap_j
        hz = float((p.size - 1) / span)
    else:
        raw_trap_j = mean_p * duration_sec
        energy_j = raw_trap_j
        hz = 0.0

    temps = [float(s["temp_c"]) for s in samples if s.get("temp_c") is not None and math.isfinite(float(s["temp_c"]))]
    utils = [
        float(s["util_gpu_pct"])
        for s in samples
        if s.get("util_gpu_pct") is not None and math.isfinite(float(s["util_gpu_pct"]))
    ]
    return {
        "num_samples": int(p.size),
        "mean_power_w": mean_p,
        "min_power_w": min_p,
        "std_power_w": std_p,
        "peak_power_w": peak_p,
        "energy_joules": energy_j,
        "raw_trapezoid_joules": raw_trap_j,
        "sampling_hz": hz,
        "max_gap_sec": max_gap,
        "mean_temp_c": float(np.mean(temps)) if temps else None,
        "min_temp_c": float(np.min(temps)) if temps else None,
        "max_temp_c": float(np.max(temps)) if temps else None,
        "mean_util_gpu_pct": float(np.mean(utils)) if utils else None,
        "max_util_gpu_pct": float(np.max(utils)) if utils else None,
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


def filter_external_compute_apps(
    apps: list[dict[str, str]] | None,
    *,
    exclude_pids: set[int] | None = None,
) -> list[dict[str, str]] | None:
    """Filter out known self/allowed PIDs so idle checks only flag external GPU processes."""
    if apps is None or not exclude_pids:
        return apps
    excluded_str = {str(p) for p in exclude_pids}
    return [a for a in apps if str(a.get("pid", "")).strip() not in excluded_str]


def wait_for_thermal_idle(
    *,
    max_temp_c: float = 51.0,
    max_temp_spread_c: float = 1.0,
    max_util_gpu_pct: float = 5.0,
    max_power_w: float = 6.0,
    max_power_spread_w: float = 3.0,
    stable_samples: int = 5,
    poll_interval_sec: float = 2.0,
    max_wait_sec: float = 240.0,
    exclude_self_pid: bool = True,
    exclude_pids: set[int] | None = None,
    poll_fn: Callable[[], dict[str, Any] | None] | None = None,
    apps_fn: Callable[[], list[dict[str, str]] | None] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    time_fn: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Wait until the GPU is idle with no external compute apps and stable cool temperature/power."""
    poll_tel = poll_fn or query_nvidia_smi_telemetry
    poll_apps = apps_fn or query_nvidia_smi_compute_apps
    do_sleep = sleep_fn or time.sleep
    now_fn = time_fn or time.monotonic

    ignored_pids = set(exclude_pids or set())
    if exclude_self_pid:
        ignored_pids.add(os.getpid())

    t_start = float(now_fn())
    polls: list[dict[str, Any]] = []
    window: list[dict[str, Any]] = []
    last_reasons: list[str] = []

    while True:
        elapsed = float(now_fn() - t_start)
        raw_apps = poll_apps()
        apps = filter_external_compute_apps(raw_apps, exclude_pids=ignored_pids)
        tel = poll_tel()
        if tel is None:
            last_reasons = ["nvidia_smi_telemetry_unavailable"]
            window.clear()
            if elapsed >= max_wait_sec:
                return {
                    "achieved": False,
                    "status": "BLOCKED_GPU_TELEMETRY_UNAVAILABLE",
                    "elapsed_sec": elapsed,
                    "cooldown_polls": len(polls),
                    "stable_window_samples": 0,
                    "active_compute_apps": apps or [],
                    "baseline_snapshot": None,
                    "rejection_reasons": last_reasons,
                    "cooldown_trace": polls,
                }
            do_sleep(poll_interval_sec)
            continue

        sample = {
            "t_rel_sec": elapsed,
            "timestamp_utc": _utc_now_iso(),
            **tel,
            "active_compute_apps": len(apps) if apps is not None else -1,
        }
        polls.append(sample)

        reasons: list[str] = []
        if apps is None:
            reasons.append("compute_apps_query_failed")
        elif len(apps) > 0:
            reasons.append(f"active_compute_apps={len(apps)}")

        util = tel.get("util_gpu_pct")
        if util is not None and float(util) > max_util_gpu_pct:
            reasons.append(f"util_gpu_pct={util:.1f}>{max_util_gpu_pct:.1f}")

        temp = tel.get("temp_c")
        if temp is not None and float(temp) > max_temp_c:
            reasons.append(f"temp_c={temp:.1f}>{max_temp_c:.1f}")

        p_w = float(tel["power_watts"])
        if p_w > max_power_w:
            reasons.append(f"power_watts={p_w:.2f}>{max_power_w:.2f}")

        if not reasons:
            window.append(sample)
            if len(window) > stable_samples:
                window = window[-stable_samples:]
            if len(window) == stable_samples:
                temps = [float(w["temp_c"]) for w in window if w.get("temp_c") is not None]
                powers = [float(w["power_watts"]) for w in window]
                temp_spread = (max(temps) - min(temps)) if len(temps) >= 2 else 0.0
                power_spread = (max(powers) - min(powers)) if len(powers) >= 2 else 0.0
                if temp_spread > max_temp_spread_c:
                    reasons.append(f"temp_spread_c={temp_spread:.2f}>{max_temp_spread_c:.2f}")
                if power_spread > max_power_spread_w:
                    reasons.append(f"power_spread_w={power_spread:.2f}>{max_power_spread_w:.2f}")
                if not reasons:
                    return {
                        "achieved": True,
                        "status": "THERMAL_IDLE_VERIFIED",
                        "elapsed_sec": elapsed,
                        "cooldown_polls": len(polls),
                        "stable_window_samples": len(window),
                        "active_compute_apps": [],
                        "baseline_snapshot": window[-1],
                        "temp_spread_c": float(temp_spread),
                        "power_spread_w": float(power_spread),
                        "rejection_reasons": [],
                        "cooldown_trace": polls,
                    }
        else:
            window.clear()

        last_reasons = reasons or [f"collecting_stable_window({len(window)}/{stable_samples})"]
        if elapsed >= max_wait_sec:
            return {
                "achieved": False,
                "status": "BLOCKED_THERMAL_IDLE_TIMEOUT",
                "elapsed_sec": elapsed,
                "cooldown_polls": len(polls),
                "stable_window_samples": len(window),
                "active_compute_apps": apps or [],
                "baseline_snapshot": polls[-1] if polls else None,
                "rejection_reasons": last_reasons,
                "cooldown_trace": polls,
            }
        do_sleep(poll_interval_sec)


def validate_telemetry_trace(
    samples: list[dict[str, Any]],
    *,
    duration_sec: float,
    mode: str,
    min_samples: int = 50,
    max_allowed_gap_sec: float = 1.0,
    active_compute_apps: list[dict[str, str]] | None = None,
    max_idle_util_pct: float = 5.0,
    max_idle_temp_c: float = 55.0,
    samples_completed: int | None = None,
    min_samples_completed: int = 0,
    min_duration_sec: float = 0.0,
) -> dict[str, Any]:
    """Validate GPU telemetry sample quality and completeness for idle or active windows."""
    reasons: list[str] = []
    if len(samples) < min_samples:
        reasons.append(f"insufficient_samples={len(samples)}<{min_samples}")
    if duration_sec <= 0.0 or duration_sec < min_duration_sec:
        reasons.append(f"duration_sec={duration_sec:.3f}<{min_duration_sec:.3f}")
    if active_compute_apps is not None and len(active_compute_apps) > 0:
        reasons.append(f"external_compute_apps={len(active_compute_apps)}")

    prev_t: float | None = None
    max_gap = 0.0
    powers: list[float] = []
    utils: list[float] = []
    temps: list[float] = []
    for idx, s in enumerate(samples):
        if "t_rel_sec" not in s or "power_watts" not in s:
            reasons.append(f"missing_required_fields_at_{idx}")
            continue
        t_val = float(s["t_rel_sec"])
        p_val = float(s["power_watts"])
        if not math.isfinite(t_val):
            reasons.append(f"non_finite_timestamp_at_{idx}")
        else:
            if prev_t is not None:
                gap = t_val - prev_t
                if gap < 0.0:
                    reasons.append(f"non_monotonic_timestamp_at_{idx}")
                elif gap > max_gap:
                    max_gap = gap
            prev_t = t_val
        if not math.isfinite(p_val) or p_val < 0.0:
            reasons.append(f"invalid_power_at_{idx}={p_val}")
        else:
            powers.append(p_val)
        if s.get("util_gpu_pct") is not None and math.isfinite(float(s["util_gpu_pct"])):
            utils.append(float(s["util_gpu_pct"]))
        if s.get("temp_c") is not None and math.isfinite(float(s["temp_c"])):
            temps.append(float(s["temp_c"]))

    if max_gap > max_allowed_gap_sec:
        reasons.append(f"max_polling_gap_sec={max_gap:.3f}>{max_allowed_gap_sec:.3f}")

    if mode == "idle":
        if utils and float(np.mean(utils)) > max_idle_util_pct:
            reasons.append(f"idle_mean_util_gpu_pct={float(np.mean(utils)):.2f}>{max_idle_util_pct:.2f}")
        if temps and float(np.max(temps)) > max_idle_temp_c:
            reasons.append(f"idle_max_temp_c={float(np.max(temps)):.2f}>{max_idle_temp_c:.2f}")
    elif mode == "active":
        if samples_completed is not None and samples_completed < min_samples_completed:
            reasons.append(f"samples_completed={samples_completed}<{min_samples_completed}")
        if not powers or float(np.mean(powers)) <= 0.0:
            reasons.append("non_positive_active_power")
    else:
        reasons.append(f"unknown_mode={mode}")

    return {
        "valid": len(reasons) == 0,
        "rejection_reasons": reasons,
        "num_samples": len(samples),
        "max_gap_sec": float(max_gap),
        "mean_power_w": float(np.mean(powers)) if powers else None,
        "mean_util_gpu_pct": float(np.mean(utils)) if utils else None,
        "max_temp_c": float(np.max(temps)) if temps else None,
    }


def aggregate_three_seed_metrics(
    seed_values: dict[int, float],
    *,
    expected_seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Compute unrounded mean and sample standard deviation (ddof=1) across three seeds."""
    missing = [s for s in expected_seeds if s not in seed_values]
    if missing:
        raise ValueError(f"Missing required seeds for 3-seed aggregation: {missing}")
    ordered = [float(seed_values[s]) for s in expected_seeds]
    for s, val in zip(expected_seeds, ordered, strict=True):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for seed {s}: {val}")
    arr = np.array(ordered, dtype=np.float64)
    return {
        "seeds": list(expected_seeds),
        "per_seed": {str(s): float(seed_values[s]) for s in expected_seeds},
        "n": len(expected_seeds),
        "mean": float(np.mean(arr)),
        "std_ddof1": float(np.std(arr, ddof=1)) if len(ordered) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_thermally_idle_gpu_energy_protocol(
    *,
    workload_step_fn: Callable[[], int],
    sync_fn: Callable[[], None] | None = None,
    accuracy_measured: float,
    warmup_sec: float = 5.0,
    idle_sec: float = 10.0,
    active_min_sec: float = 10.0,
    min_samples_completed: int = 2264,
    repetitions: int = 5,
    poll_interval_sec: float = 0.08,
    max_cooldown_sec: float = 300.0,
    idle_max_temp_c: float = 51.0,
    idle_max_power_w: float = 6.0,
    max_rep_retries: int = 1,
) -> dict[str, Any]:
    """Execute WP1.3 GPU energy protocol with pre-warmup thermal idle verification and QA gates."""
    device_info = query_nvidia_smi_device_info()
    tel_check = query_nvidia_smi_telemetry()
    if tel_check is None:
        return {
            "tier": "tier_3_host_gpu_telemetry",
            "category": "NVIDIA_GPU_POWER_TELEMETRY",
            "scope": "host_compute_baseline_not_neuromorphic_silicon",
            "is_estimated": False,
            "is_measured": False,
            "status": "BLOCKED_GPU_TELEMETRY_UNAVAILABLE",
            "reason": "nvidia-smi detailed GPU telemetry unavailable in current environment.",
        }

    if sync_fn is not None:
        sync_fn()

    # 1. Cooldown & thermal idle verification BEFORE warm-up
    idle_check = wait_for_thermal_idle(
        max_temp_c=idle_max_temp_c,
        max_power_w=idle_max_power_w,
        max_wait_sec=max_cooldown_sec,
    )
    if not idle_check["achieved"]:
        return {
            "tier": "tier_3_host_gpu_telemetry",
            "category": "NVIDIA_GPU_POWER_TELEMETRY",
            "scope": "host_compute_baseline_not_neuromorphic_silicon",
            "is_estimated": False,
            "is_measured": False,
            "status": idle_check["status"],
            "device_info": device_info,
            "thermal_idle_verification": idle_check,
            "reason": "GPU did not satisfy thermal idle stability criteria before measurement.",
        }

    # 2. Pre-warmup thermally-idle baseline (>= 10 s)
    idle_start_utc = _utc_now_iso()
    idle_sampler = PowerTelemetrySampler(poll_interval_sec=poll_interval_sec, detailed=True)
    idle_sampler.start()
    t_i0 = time.perf_counter()
    time.sleep(idle_sec)
    idle_dur = time.perf_counter() - t_i0
    idle_trace = idle_sampler.stop()
    idle_end_utc = _utc_now_iso()
    idle_apps_after = filter_external_compute_apps(
        query_nvidia_smi_compute_apps(),
        exclude_pids={os.getpid()},
    )
    idle_stats = integrate_power_joules(idle_trace, duration_sec=idle_dur)
    idle_qa = validate_telemetry_trace(
        idle_trace,
        duration_sec=idle_dur,
        mode="idle",
        min_samples=max(20, int(idle_dur * 4.0)),
        active_compute_apps=idle_apps_after,
        max_idle_util_pct=5.0,
        max_idle_temp_c=max(idle_max_temp_c + 3.0, 55.0),
    )
    if not idle_qa["valid"]:
        return {
            "tier": "tier_3_host_gpu_telemetry",
            "category": "NVIDIA_GPU_POWER_TELEMETRY",
            "scope": "host_compute_baseline_not_neuromorphic_silicon",
            "is_estimated": False,
            "is_measured": False,
            "status": "REJECTED_INVALID_IDLE_TELEMETRY",
            "device_info": device_info,
            "thermal_idle_verification": idle_check,
            "idle_qa": idle_qa,
            "reason": f"Idle baseline failed telemetry validation: {idle_qa['rejection_reasons']}",
        }

    p_idle_w = float((idle_stats["energy_joules"] or 0.0) / max(idle_dur, 1e-6))

    # 3. Warm-up (>= 5 s) AFTER thermally-idle baseline capture
    if sync_fn is not None:
        sync_fn()
    warmup_start_utc = _utc_now_iso()
    t_w0 = time.perf_counter()
    warmup_samples = 0
    while (time.perf_counter() - t_w0) < warmup_sec:
        warmup_samples += int(workload_step_fn())
    if sync_fn is not None:
        sync_fn()
    warmup_dur = time.perf_counter() - t_w0
    warmup_end_utc = _utc_now_iso()

    # 4. Isolated active repetitions (5 accepted repetitions)
    rep_records: list[dict[str, Any]] = []
    rejected_attempts: list[dict[str, Any]] = []

    for rep_idx in range(repetitions):
        accepted_rec: dict[str, Any] | None = None
        for attempt in range(max_rep_retries + 1):
            if sync_fn is not None:
                sync_fn()
            rep_start_utc = _utc_now_iso()
            sampler = PowerTelemetrySampler(poll_interval_sec=poll_interval_sec, detailed=True)
            sampler.start()
            t_start = time.perf_counter()
            n_completed = 0
            while n_completed < min_samples_completed or (time.perf_counter() - t_start) < active_min_sec:
                n_completed += int(workload_step_fn())
            if sync_fn is not None:
                sync_fn()
            dur_sec = time.perf_counter() - t_start
            trace = sampler.stop()
            rep_end_utc = _utc_now_iso()
            apps_after = filter_external_compute_apps(
                query_nvidia_smi_compute_apps(),
                exclude_pids={os.getpid()},
            )
            act_stats = integrate_power_joules(trace, duration_sec=dur_sec)
            rep_qa = validate_telemetry_trace(
                trace,
                duration_sec=dur_sec,
                mode="active",
                min_samples=max(20, int(active_min_sec * 4.0)),
                active_compute_apps=apps_after,
                samples_completed=n_completed,
                min_samples_completed=min_samples_completed,
                min_duration_sec=active_min_sec,
            )

            total_j = float(act_stats["energy_joules"] or 0.0)
            baseline_j = p_idle_w * dur_sec
            raw_delta_j = total_j - baseline_j
            dyn_j = max(0.0, raw_delta_j)
            e_inf_mj = (total_j * 1000.0) / max(1, n_completed)
            e_dyn_mj = (dyn_j * 1000.0) / max(1, n_completed)
            e_correct_mj = e_inf_mj / max(accuracy_measured, 1e-6)
            throughput_sps = float(n_completed / max(dur_sec, 1e-6))

            rec: dict[str, Any] = {
                "repetition": rep_idx + 1,
                "attempt": attempt + 1,
                "start_utc": rep_start_utc,
                "end_utc": rep_end_utc,
                "duration_sec": float(dur_sec),
                "samples_completed": int(n_completed),
                "throughput_sps": throughput_sps,
                "telemetry_samples": int(act_stats["num_samples"]),
                "sampling_hz": float(act_stats["sampling_hz"]),
                "max_gap_sec": act_stats["max_gap_sec"],
                "gross_energy_j": total_j,
                "baseline_energy_j": baseline_j,
                "raw_dynamic_delta_j": raw_delta_j,
                "dynamic_energy_j": dyn_j,
                "active_power_w": float(act_stats["mean_power_w"] or 0.0),
                "min_power_w": act_stats["min_power_w"],
                "peak_power_w": float(act_stats["peak_power_w"] or 0.0),
                "dynamic_power_w": float(max(0.0, (act_stats["mean_power_w"] or 0.0) - p_idle_w)),
                "mean_temp_c": act_stats["mean_temp_c"],
                "min_temp_c": act_stats["min_temp_c"],
                "max_temp_c": act_stats["max_temp_c"],
                "mean_util_gpu_pct": act_stats["mean_util_gpu_pct"],
                "max_util_gpu_pct": act_stats["max_util_gpu_pct"],
                "energy_per_inference_mj": float(e_inf_mj),
                "dynamic_energy_per_inference_mj": float(e_dyn_mj),
                "energy_per_correct_prediction_mj": float(e_correct_mj),
                "qa": rep_qa,
                "raw_power_trace": trace,
            }
            if rep_qa["valid"]:
                accepted_rec = rec
                break
            rejected_attempts.append({k: v for k, v in rec.items() if k != "raw_power_trace"})
            if attempt < max_rep_retries:
                time.sleep(2.0)

        if accepted_rec is None:
            return {
                "tier": "tier_3_host_gpu_telemetry",
                "category": "NVIDIA_GPU_POWER_TELEMETRY",
                "scope": "host_compute_baseline_not_neuromorphic_silicon",
                "is_estimated": False,
                "is_measured": False,
                "status": "FAILED_TELEMETRY_QA",
                "device_info": device_info,
                "thermal_idle_verification": idle_check,
                "rejected_attempts": rejected_attempts,
                "reason": f"Repetition {rep_idx + 1} failed telemetry QA after {max_rep_retries + 1} attempts.",
            }
        rep_records.append(accepted_rec)

    post_run_snapshot = query_nvidia_smi_telemetry()

    e_inf_vals = [float(r["energy_per_inference_mj"]) for r in rep_records]
    e_dyn_vals = [float(r["dynamic_energy_per_inference_mj"]) for r in rep_records]
    p_act_vals = [float(r["active_power_w"]) for r in rep_records]
    sps_vals = [float(r["throughput_sps"]) for r in rep_records]
    mean_e = float(statistics.mean(e_inf_vals))
    std_e = float(statistics.stdev(e_inf_vals)) if len(e_inf_vals) > 1 else 0.0
    mean_dyn = float(statistics.mean(e_dyn_vals))
    std_dyn = float(statistics.stdev(e_dyn_vals)) if len(e_dyn_vals) > 1 else 0.0
    t_crit = 2.776445 if len(e_inf_vals) == 5 else 1.96
    ci95 = t_crit * std_e / math.sqrt(max(1, len(e_inf_vals)))

    return {
        "tier": "tier_3_host_gpu_telemetry",
        "category": "NVIDIA_GPU_POWER_TELEMETRY",
        "scope": "host_compute_baseline_not_neuromorphic_silicon",
        "is_estimated": False,
        "is_measured": True,
        "status": "COMPLETED",
        "measurement_boundary": "NVIDIA GPU board telemetry via nvidia-smi (excludes host CPU/RAM/system wall power)",
        "device_info": device_info,
        "instrumentation": {
            "tool": "nvidia-smi",
            "fields": [
                "power.draw",
                "temperature.gpu",
                "utilization.gpu",
                "utilization.memory",
                "clocks.sm",
                "clocks.mem",
                "pstate",
                "power.limit",
            ],
            "poll_interval_sec": poll_interval_sec,
            "calibration_status": "vendor_onboard_pmic",
        },
        "thermal_idle_verification": {
            k: v for k, v in idle_check.items() if k != "cooldown_trace"
        },
        "cooldown_trace": idle_check.get("cooldown_trace", []),
        "idle_baseline": {
            "start_utc": idle_start_utc,
            "end_utc": idle_end_utc,
            "duration_sec": float(idle_dur),
            "idle_power_w": p_idle_w,
            "mean_temp_c": idle_stats["mean_temp_c"],
            "min_temp_c": idle_stats["min_temp_c"],
            "max_temp_c": idle_stats["max_temp_c"],
            "mean_util_gpu_pct": idle_stats["mean_util_gpu_pct"],
            "max_util_gpu_pct": idle_stats["max_util_gpu_pct"],
            "num_telemetry_samples": int(idle_stats["num_samples"]),
            "sampling_hz": float(idle_stats["sampling_hz"]),
            "qa": idle_qa,
            "raw_power_trace": idle_trace,
        },
        "warmup": {
            "start_utc": warmup_start_utc,
            "end_utc": warmup_end_utc,
            "duration_sec": float(warmup_dur),
            "samples_completed": int(warmup_samples),
        },
        "post_run_snapshot": post_run_snapshot,
        "repetitions": len(rep_records),
        "rejected_attempts": rejected_attempts,
        "repetition_note": (
            "5 repeated executions of the same frozen checkpoint (hardware repeatability within one seed, "
            "kept strictly separate from 3-seed variation)."
        ),
        "summary": {
            "idle_power_w": p_idle_w,
            "idle_mean_temp_c": idle_stats["mean_temp_c"],
            "active_power_w_mean": float(statistics.mean(p_act_vals)),
            "active_power_w_std": float(statistics.stdev(p_act_vals)) if len(p_act_vals) > 1 else 0.0,
            "throughput_sps_mean": float(statistics.mean(sps_vals)),
            "throughput_sps_std": float(statistics.stdev(sps_vals)) if len(sps_vals) > 1 else 0.0,
            "energy_per_inference_mj_mean": mean_e,
            "energy_per_inference_mj_std": std_e,
            "energy_per_inference_mj_ci95_halfwidth": float(ci95),
            "dynamic_energy_per_inference_mj_mean": mean_dyn,
            "dynamic_energy_per_inference_mj_std": std_dyn,
            "energy_per_correct_prediction_mj_mean": float(
                statistics.mean([float(r["energy_per_correct_prediction_mj"]) for r in rep_records])
            ),
            "active_mean_temp_c": float(
                statistics.mean([float(r["mean_temp_c"]) for r in rep_records if r.get("mean_temp_c") is not None])
            )
            if any(r.get("mean_temp_c") is not None for r in rep_records)
            else None,
            "active_max_temp_c": float(
                max(float(r["max_temp_c"]) for r in rep_records if r.get("max_temp_c") is not None)
            )
            if any(r.get("max_temp_c") is not None for r in rep_records)
            else None,
        },
        "runs": rep_records,
    }
