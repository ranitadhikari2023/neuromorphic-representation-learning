# WP1.3 — HV-09 Three-Seed Energy & GPU Telemetry Reference

**Wave:** Wave 1 — Reporting Integrity
**Work Package:** WP1.3
**Related Reports:**
- [hv09_energy_report.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.3/hv09_energy_report.md)
- [hv09_measurement_protocol.md](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.3/protocol/hv09_measurement_protocol.md)
- [wp1.3_manifest.json](file:///d:/neuromorphic-representation-learning/results/phase-4.1/WP1.3/wp1.3_manifest.json)
- Historical baseline (preserved unchanged): [hv09_energy_report.json](file:///d:/neuromorphic-representation-learning/results/phase-4/aggregated/hv09_energy_report.json)

## Summary of Results (Seeds `42`, `43`, `44`)

| Config | Tier 1 Horowitz Proxy (µJ, Mean ± Std) | GPU Gross Energy (mJ, Mean ± Std) | GPU Dynamic Energy (mJ, Mean ± Std) | GPU Idle Power (W) | GPU Throughput (sps) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ARCH-01** | 30.8979 ± 0.3628 | 66.0736 ± 10.9885 | 57.9323 ± 12.0258 | 3.2315 ± 0.0027 | 407.25 ± 59.44 |
| **ARCH-02** | 22.9586 ± 0.0202 | 44.7573 ± 0.5217 | 33.7901 ± 0.5780 | 3.5377 ± 0.0205 | 325.41 ± 3.65 |
| **K=16** | 5.9004 ± 0.0105 | 22.9927 ± 0.3962 | 18.5531 ± 0.3238 | 3.5218 ± 0.0360 | 796.08 ± 12.77 |

## Methodological & Preservation Guarantees

1. **Historical Phase 4 Preservation:** The legacy single-seed report at `results/phase-4/aggregated/hv09_energy_report.json` was left unmodified (verified SHA-256 `eaf16679cbc3115a67dbc1b0f8d81d12e149bd952fce8ea711b724de08202512`).
2. **WP1.1 & WP1.2 Preservation:** Commits `41b3462c2ed436160027887bdf54d3a7b9520b18` (WP1.1) and `7d0c87bbb99f181d5e59dee2dd8a3fdcd8fd2a0e` (WP1.2) and all existing Phase 0–4 checkpoints remain untouched.
3. **Strict Evidence Separation:** Tier 1 45nm operation proxies, Tier 3 host laptop GPU telemetry (`NVIDIA GeForce RTX 3050 Ti Laptop GPU`), and unavailable Tier 4–5 physical neuromorphic silicon measurements (`Loihi 2` / `SpiNNaker2`) are explicitly separated and never cross-labeled.

