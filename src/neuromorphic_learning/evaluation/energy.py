"""Operation-based energy estimation vs. physical hardware measurement guardrails.

Never labels an estimated energy figure or an NVIDIA GPU power telemetry sample
as neuromorphic silicon (Loihi 2 / SpiNNaker2) energy.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EnergyCostModel:
    """Documented theoretical CMOS energy constants (Horowitz, ISSCC 2014, 45nm).

    Default values represent 32-bit floating-point MAC (4.6 pJ) and 32-bit
    accumulate AC (0.9 pJ) in 45nm CMOS, widely used in neuromorphic literature
    solely as an analytical proxy (NOT a physical silicon measurement).
    """

    name: str = "horowitz_45nm_fp32_proxy"
    ac_energy_pj: float = 0.9
    mac_energy_pj: float = 4.6
    notes: str = (
        "Analytical operation-count proxy only (Horowitz 2014, 45nm CMOS); "
        "excludes SRAM/DRAM movement, NoC packet routing, and static leakage."
    )


def estimate_operation_energy(
    effective_ac_ops: float,
    dense_mac_ops: float,
    cost_model: EnergyCostModel | None = None,
) -> dict[str, Any]:
    """Compute strictly labelled operation-based energy estimates in microjoules (uJ)."""
    cm = cost_model or EnergyCostModel()
    ac_pj = float(effective_ac_ops) * cm.ac_energy_pj
    mac_pj = float(dense_mac_ops) * cm.mac_energy_pj
    total_pj = ac_pj + mac_pj
    return {
        "category": "estimated_energy",
        "is_estimated": True,
        "is_measured": False,
        "cost_model": cm.name,
        "ac_energy_pj_per_op": cm.ac_energy_pj,
        "mac_energy_pj_per_op": cm.mac_energy_pj,
        "estimated_ac_energy_uj": float(ac_pj * 1e-6),
        "estimated_mac_energy_uj": float(mac_pj * 1e-6),
        "estimated_total_energy_uj": float(total_pj * 1e-6),
        "assumptions": cm.notes,
    }


def estimate_split_operation_energy(
    synops_summary: dict[str, Any],
    cost_model: EnergyCostModel | None = None,
) -> dict[str, Any]:
    """Compute analytical operation-count energy separated into front-end, backbone, and head."""
    cm = cost_model or EnergyCostModel()
    breakdown = synops_summary.get("cost_breakdown", {})

    def _part_energy(part_key: str) -> dict[str, float]:
        part = breakdown.get(part_key, {})
        ac_ops = float(part.get("ac_ops_per_sample", 0.0))
        mac_ops = float(part.get("mac_ops_per_sample", 0.0))
        ac_uj = ac_ops * cm.ac_energy_pj * 1e-6
        mac_uj = mac_ops * cm.mac_energy_pj * 1e-6
        return {
            "estimated_ac_energy_uj": float(ac_uj),
            "estimated_mac_energy_uj": float(mac_uj),
            "estimated_total_energy_uj": float(ac_uj + mac_uj),
        }

    total_ac = float(synops_summary.get("effective_ac_ops_per_sample", 0.0))
    total_mac = float(synops_summary.get("effective_mac_ops_per_sample", synops_summary.get("dense_mac_ops_per_sample", 0.0)))
    base = estimate_operation_energy(effective_ac_ops=total_ac, dense_mac_ops=total_mac, cost_model=cm)
    if breakdown:
        fe = _part_energy("frontend")
        bb = _part_energy("backbone")
        hd = _part_energy("head")
        total_uj = max(base["estimated_total_energy_uj"], 1e-12)
        base["component_breakdown"] = {
            "frontend": fe,
            "backbone": bb,
            "head": hd,
            "downstream": {
                "estimated_ac_energy_uj": float(bb["estimated_ac_energy_uj"] + hd["estimated_ac_energy_uj"]),
                "estimated_mac_energy_uj": float(bb["estimated_mac_energy_uj"] + hd["estimated_mac_energy_uj"]),
                "estimated_total_energy_uj": float(bb["estimated_total_energy_uj"] + hd["estimated_total_energy_uj"]),
            },
            "frontend_energy_fraction": float(fe["estimated_total_energy_uj"] / total_uj),
        }
    return base


def query_gpu_telemetry_note() -> dict[str, Any]:
    """Read instantaneous NVIDIA GPU power draw for host baseline transparency only."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        return {
            "available": True,
            "scope": "gpu_host_board_telemetry_not_neuromorphic_silicon",
            "raw": out,
        }
    except Exception as exc:
        return {
            "available": False,
            "scope": "gpu_host_board_telemetry_not_neuromorphic_silicon",
            "reason": str(exc),
        }


def get_measured_neuromorphic_energy_status() -> dict[str, Any]:
    """Explicitly report physical neuromorphic energy measurement availability."""
    return {
        "category": "measured_energy",
        "is_estimated": False,
        "is_measured": False,
        "status": "unavailable",
        "hardware": None,
        "limitation": (
            "Physical neuromorphic silicon (Intel Loihi 2 / SpiNNaker2) is not attached "
            "and institutional access is not yet provisioned during Phase 1. "
            "No physical E_syn or board energy measurements are claimed."
        ),
    }
