"""WP4.7 / HV-09 Energy and Power Benchmarking (Tier 1 Analytical, Tier 3 Host GPU Telemetry, Tier 4-5 Blocker)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402

from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.energy import estimate_split_operation_energy  # noqa: E402
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    load_and_verify_checkpoint,
)
from neuromorphic_learning.evaluation.phase4.energy_benchmark import (  # noqa: E402
    get_physical_silicon_energy_blocker,
    run_host_gpu_energy_protocol,
)
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HV-09 energy and power benchmarking.")
    parser.add_argument("--out-dir", default="results/phase-4/aggregated")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )

    configs = [
        (
            "ARCH-01 (K=64 Dirac Graded8b QAT)",
            "results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/checkpoints/best_model.pt",
            64,
            8,
        ),
        (
            "ARCH-02 (K=64 Dirac Binary)",
            "results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_42/checkpoints/best_model.pt",
            64,
            None,
        ),
        (
            "K=16 (SigmaDelta Binary)",
            "results/phase-3/raw/wp2_shd/sigma_delta_k16/variable_dt_spiking_ssm/seed_42/checkpoints/best_model.pt",
            16,
            None,
        ),
    ]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_batches = list(
        torch.utils.data.DataLoader(
            raw_dm.test_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
        )
    )

    tier1_and_tier3_results: list[dict[str, Any]] = []
    for label, ckpt_p, budget, gbits in configs:
        model, tok, ver = load_and_verify_checkpoint(ckpt_p, expected_budget=budget, expected_graded_bits=gbits)
        model.eval().to(dev)
        tok.eval().to(dev)

        # Pre-tokenize batches on device for isolated backbone+readout GPU power measurement,
        # and evaluate accuracy + Tier 1 Horowitz analytical proxy
        pre_toks = []
        correct = 0
        total = 0
        syn_tot_ac = 0.0
        syn_tot_mac = 0.0
        with torch.no_grad():
            for tb in test_batches:
                b_dev = tb.to(dev)
                tout = tok(b_dev, max_tokens=256)
                safe_l = tout.token_lengths.clamp(min=1, max=max(1, int(tout.tokens.shape[1])))
                out = model.forward_with_stats(
                    tout.tokens,
                    lengths=safe_l,
                    timestamps_us=tout.token_timestamps_us,
                    durations_us=tout.sample_durations_us,
                )
                preds = out.logits.argmax(dim=-1)
                correct += int((preds == b_dev.targets).sum().item())
                total += b_dev.batch_size
                syn = estimate_theoretical_synops(
                    model=model,
                    spike_records=out.spike_records,
                    batch_size=b_dev.batch_size,
                    seq_len=float(safe_l.float().mean().item()),
                    frontend_ac_ops=float(tout.tokenizer_ac_ops_per_sample),
                    frontend_mac_ops=float(tout.tokenizer_mac_ops_per_sample),
                    input_is_binary=not bool(tout.is_graded),
                    input_is_graded=bool(tout.is_graded),
                    active_input_ops_per_sample=float(torch.count_nonzero(tout.tokens).item()) / b_dev.batch_size,
                    aux_stats=out.aux_stats,
                )
                syn_tot_ac += float(syn["effective_ac_ops_per_sample"]) * b_dev.batch_size
                syn_tot_mac += float(syn["effective_mac_ops_per_sample"]) * b_dev.batch_size
                pre_toks.append((b_dev, tout, safe_l))

        acc = correct / max(1, total)
        tier1_est = estimate_split_operation_energy(
            {
                "effective_ac_ops_per_sample": syn_tot_ac / max(1, total),
                "effective_mac_ops_per_sample": syn_tot_mac / max(1, total),
            }
        )

        # Tier 3 Host GPU Telemetry (5s warmup, 10s idle, >=10s / >=2264 samples active, 5 reps)
        if dev.type == "cuda":
            idx_state = {"i": 0}

            @torch.no_grad()
            def _step_gpu(batches: list[Any] = pre_toks, mod: torch.nn.Module = model, tkn: torch.nn.Module = tok, state: dict[str, int] = idx_state) -> int:
                b_dev, _, _ = batches[state["i"] % len(batches)]
                state["i"] += 1
                tout = tkn(b_dev, max_tokens=256)
                safe_l = tout.token_lengths.clamp(min=1, max=max(1, int(tout.tokens.shape[1])))
                _ = mod(
                    tout.tokens,
                    lengths=safe_l,
                    timestamps_us=tout.token_timestamps_us,
                    durations_us=tout.sample_durations_us,
                )
                torch.cuda.synchronize()
                return b_dev.batch_size

            tier3_gpu = run_host_gpu_energy_protocol(
                workload_step_fn=_step_gpu,
                accuracy_measured=acc,
                warmup_sec=5.0,
                idle_sec=10.0,
                active_min_sec=10.0,
                min_samples_completed=2264,
                repetitions=5,
                poll_interval_sec=0.08,
            )
            # Strip raw_power_trace arrays from summary JSON and store separately to keep report readable
            raw_traces_p = out_dir / f"hv09_raw_power_traces_{label.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')}.json"
            raw_traces_p.write_text(
                json.dumps(
                    {
                        "idle_trace": tier3_gpu.get("idle_baseline", {}).get("raw_power_trace", []),
                        "runs": [
                            {"rep": r["repetition"], "trace": r["raw_power_trace"]}
                            for r in tier3_gpu.get("runs", [])
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if "idle_baseline" in tier3_gpu:
                tier3_gpu["idle_baseline"].pop("raw_power_trace", None)
            for r in tier3_gpu.get("runs", []):
                r.pop("raw_power_trace", None)
            tier3_gpu["raw_power_traces_path"] = str(raw_traces_p)
        else:
            tier3_gpu = {"status": "unavailable_no_cuda"}

        tier1_and_tier3_results.append(
            {
                "config": label,
                "checkpoint_sha256": ver["checkpoint_sha256"],
                "accuracy": acc,
                "tier_1_analytical_proxy": tier1_est,
                "tier_3_host_gpu_telemetry": tier3_gpu,
            }
        )
        print(
            f"[HV-09] {label} | Tier1_est={tier1_est['estimated_total_energy_uj']:.2f}uJ | "
            f"Tier3_GPU={tier3_gpu.get('summary', {}).get('energy_per_inference_mj_mean', 'N/A')} mJ/sample",
            flush=True,
        )

    report = {
        "experiment_id": "HV-09",
        "title": "Energy and Power Benchmarking Across Evidence Tiers",
        "results": tier1_and_tier3_results,
        "tier_3_cpu_rapl_status": {
            "status": "UNAVAILABLE_WINDOWS_HOST",
            "reason": "Intel RAPL MSR / powercap sysfs not natively exposed in sandboxed Windows PowerShell.",
        },
        "tier_4_5_physical_silicon": {
            "loihi2": get_physical_silicon_energy_blocker("Intel Loihi 2"),
            "spinnaker2": get_physical_silicon_energy_blocker("SpiNNaker2"),
        },
        "provenance": build_phase4_provenance(
            experiment_id="HV-09",
            warmup_count=1,
            repetition_count=5,
            instrumentation={
                "telemetry_source": "nvidia-smi power.draw (Tier 3 GPU host baseline)",
                "sampling_frequency_hz": "~12.5 Hz (0.08s polling)",
                "calibration_status": "vendor_onboard_pmic",
            },
            repo_root=_REPO_ROOT,
        ),
    }
    out_p = out_dir / "hv09_energy_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
