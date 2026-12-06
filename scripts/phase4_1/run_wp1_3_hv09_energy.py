"""WP1.3: Execute reproducible three-seed HV-09 energy evaluation for ARCH-01, ARCH-02, and K=16.

Produces:
- Tier 1 analytical operation-count energy proxies (Horowitz 2014 45nm: 0.9 pJ AC, 4.6 pJ MAC)
- Tier 3 host NVIDIA GPU power telemetry under verified thermally-idle starting conditions
- Per-seed evidence, raw power telemetry traces, aggregated three-seed report, and manifest
  under results/phase-4.1/WP1.3/ without modifying any historical Phase 0-4 artifacts.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neuromorphic_learning.data.base import RawEventBatch  # noqa: E402
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.benchmark_runner import _SynOpsBatchAggregator  # noqa: E402
from neuromorphic_learning.evaluation.energy import (  # noqa: E402
    EnergyCostModel,
    estimate_split_operation_energy,
    get_measured_neuromorphic_energy_status,
)
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    DEFAULT_CALIBRATED_THRESHOLDS_PATH,
    load_and_verify_checkpoint,
    sha256_file,
)
from neuromorphic_learning.evaluation.phase4.energy_benchmark import (  # noqa: E402
    aggregate_three_seed_metrics,
    get_physical_silicon_energy_blocker,
    query_nvidia_smi_device_info,
    run_thermally_idle_gpu_energy_protocol,
)
from neuromorphic_learning.evaluation.sparsity import mask_spike_records  # noqa: E402
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops  # noqa: E402
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier  # noqa: E402
from neuromorphic_learning.utils.reproducibility import (  # noqa: E402
    get_git_metadata,
    get_hardware_metadata,
    get_package_versions,
    set_seed,
)

CONFIG_SPECS: dict[str, dict[str, Any]] = {
    "ARCH-01": {
        "slug": "arch01",
        "description": "VariableDtSpikingSSM (Dirac, graded_8bit QAT, K=64)",
        "ckpt_template": "results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_{seed}/checkpoints/best_model.pt",
        "budget": 64,
        "graded_bits": 8,
    },
    "ARCH-02": {
        "slug": "arch02",
        "description": "VariableDtSpikingSSM (Dirac, binary spikes, K=64)",
        "ckpt_template": "results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_{seed}/checkpoints/best_model.pt",
        "budget": 64,
        "graded_bits": None,
    },
    "K=16": {
        "slug": "k16",
        "description": "VariableDtSpikingSSM (ZOH, binary spikes, K=16)",
        "ckpt_template": "results/phase-3/raw/wp2_shd/sigma_delta_k16/variable_dt_spiking_ssm/seed_{seed}/checkpoints/best_model.pt",
        "budget": 16,
        "graded_bits": None,
    },
}

DEFAULT_SEEDS = [42, 43, 44]
HISTORICAL_HV09_PATH = _REPO_ROOT / "results" / "phase-4" / "aggregated" / "hv09_energy_report.json"


def _evaluate_tier1_cpu(
    *,
    ckpt_path: Path,
    budget: int,
    graded_bits: int | None,
    test_batches: list[RawEventBatch],
) -> dict[str, Any]:
    """Compute exact Tier 1 SynOps & Horowitz 45nm energy proxy over full test split on CPU."""
    t0 = time.perf_counter()
    model, tok, ver = load_and_verify_checkpoint(
        ckpt_path,
        expected_budget=budget,
        expected_graded_bits=graded_bits,
        calibrated_path=DEFAULT_CALIBRATED_THRESHOLDS_PATH,
    )
    pipeline = TokenizedSequenceClassifier(tokenizer=tok, backbone=model, adapter_mode="linear", max_tokens=256)
    pipeline.eval()

    agg = _SynOpsBatchAggregator()
    correct = 0
    total = 0
    token_counts: list[float] = []

    with torch.no_grad():
        for batch in test_batches:
            out = pipeline.forward_with_stats(batch)
            preds = out.logits.argmax(dim=-1)
            correct += int((preds == batch.targets).sum().item())
            total += int(batch.batch_size)

            tok_out = out.aux_stats["tokenization_output"]
            token_counts.extend(tok_out.token_lengths.detach().cpu().float().tolist())
            len_dev = out.aux_stats["safe_token_lengths"]
            masked = mask_spike_records(out.spike_records, lengths=len_dev)
            syn = estimate_theoretical_synops(
                pipeline,
                spike_records=masked,
                batch_size=int(batch.batch_size),
                seq_len=float(tok_out.token_lengths.float().mean().item()),
                aux_stats=out.aux_stats,
            )
            agg.update(syn, batch_size=int(batch.batch_size))

    synops_summary = agg.finalize()
    cost_model = EnergyCostModel(ac_energy_pj=0.9, mac_energy_pj=4.6)
    energy = estimate_split_operation_energy(synops_summary, cost_model=cost_model)
    elapsed_sec = float(time.perf_counter() - t0)

    return {
        "category": "TIER_1_ENERGY_PROXY",
        "is_estimated": True,
        "is_measured": False,
        "checkpoint_path": str(ckpt_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_verification": {
            "epoch": ver.get("epoch"),
            "best_val_acc": ver.get("best_val_acc"),
            "calibrated_threshold": ver.get("calibrated_threshold"),
            "tokenizer_budget": ver.get("tokenizer_budget"),
            "tokenizer_graded_bits": ver.get("tokenizer_graded_bits"),
        },
        "test_samples": total,
        "test_correct": correct,
        "test_accuracy": float(correct / max(1, total)),
        "mean_tokens_per_sample": float(np.mean(token_counts)) if token_counts else 0.0,
        "synops_summary": synops_summary,
        "energy_proxy": energy,
        "eval_duration_sec": elapsed_sec,
    }


def _run_tier3_gpu_for_seed(
    *,
    ckpt_path: Path,
    budget: int,
    graded_bits: int | None,
    accuracy_measured: float,
    test_batches: list[RawEventBatch],
    warmup_sec: float,
    idle_sec: float,
    active_min_sec: float,
    repetitions: int,
    poll_interval_sec: float,
    max_cooldown_sec: float,
    idle_max_temp_c: float,
    idle_max_power_w: float,
) -> dict[str, Any]:
    """Execute thermally-idle GPU telemetry protocol on CUDA for a single checkpoint."""
    if not torch.cuda.is_available():
        return {
            "tier": "tier_3_host_gpu_telemetry",
            "category": "NVIDIA_GPU_POWER_TELEMETRY",
            "scope": "host_compute_baseline_not_neuromorphic_silicon",
            "is_estimated": False,
            "is_measured": False,
            "status": "BLOCKED_CUDA_UNAVAILABLE",
            "reason": "torch.cuda.is_available() is False.",
        }

    dev = torch.device("cuda")
    model, tok, _ = load_and_verify_checkpoint(
        ckpt_path,
        expected_budget=budget,
        expected_graded_bits=graded_bits,
        calibrated_path=DEFAULT_CALIBRATED_THRESHOLDS_PATH,
    )
    pipeline = TokenizedSequenceClassifier(tokenizer=tok, backbone=model, adapter_mode="linear", max_tokens=256)
    pipeline.eval().to(dev)

    batch_idx = {"i": 0}
    n_batches = len(test_batches)

    @torch.no_grad()
    def _step_gpu() -> int:
        b = test_batches[batch_idx["i"] % n_batches]
        batch_idx["i"] += 1
        b_dev = b.to(dev)
        out = pipeline.forward_with_stats(b_dev)
        _ = int(out.logits.shape[0])
        return int(b.batch_size)

    try:
        res = run_thermally_idle_gpu_energy_protocol(
            workload_step_fn=_step_gpu,
            sync_fn=lambda: torch.cuda.synchronize(dev),
            accuracy_measured=accuracy_measured,
            warmup_sec=warmup_sec,
            idle_sec=idle_sec,
            active_min_sec=active_min_sec,
            min_samples_completed=2264,
            repetitions=repetitions,
            poll_interval_sec=poll_interval_sec,
            max_cooldown_sec=max_cooldown_sec,
            idle_max_temp_c=idle_max_temp_c,
            idle_max_power_w=idle_max_power_w,
            max_rep_retries=1,
        )
    finally:
        pipeline.to("cpu")
        torch.cuda.empty_cache()

    return res


def _strip_raw_traces(gpu_res: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate concise telemetry summary from dense per-sample raw power traces."""
    clean = dict(gpu_res)
    cooldown_trace = clean.pop("cooldown_trace", None)
    if cooldown_trace is None and isinstance(clean.get("thermal_idle_verification"), dict):
        tiv_copy = dict(clean["thermal_idle_verification"])
        cooldown_trace = tiv_copy.pop("cooldown_trace", [])
        clean["thermal_idle_verification"] = tiv_copy
    raw_traces: dict[str, Any] = {
        "cooldown_trace": cooldown_trace or [],
        "idle_raw_power_trace": gpu_res.get("idle_baseline", {}).get("raw_power_trace", []),
        "runs": [],
    }
    if isinstance(clean.get("idle_baseline"), dict):
        idle_copy = dict(clean["idle_baseline"])
        idle_copy.pop("raw_power_trace", None)
        clean["idle_baseline"] = idle_copy
    clean_runs: list[dict[str, Any]] = []
    for run in gpu_res.get("runs", []):
        r_copy = dict(run)
        raw_traces["runs"].append(
            {
                "repetition": run.get("repetition"),
                "attempt": run.get("attempt"),
                "raw_power_trace": r_copy.pop("raw_power_trace", []),
            }
        )
        clean_runs.append(r_copy)
    clean["runs"] = clean_runs
    return clean, raw_traces


def _load_historical_reference() -> dict[str, Any]:
    """Read historical Phase 4 HV-09 JSON without altering it."""
    if not HISTORICAL_HV09_PATH.exists():
        return {"present": False}
    hist_sha = sha256_file(HISTORICAL_HV09_PATH)
    hist_data = json.loads(HISTORICAL_HV09_PATH.read_text(encoding="utf-8"))
    prov = hist_data.get("provenance", {})
    summary: dict[str, Any] = {
        "present": True,
        "path": str(HISTORICAL_HV09_PATH.relative_to(_REPO_ROOT)).replace("\\", "/"),
        "sha256": hist_sha,
        "timestamp_utc": prov.get("generated_at_utc"),
        "python_version": prov.get("python_version"),
        "git_commit": prov.get("git_commit"),
        "benchmarks": {},
    }
    for item in hist_data.get("results", []):
        name = str(item.get("config", "unknown"))
        t1 = item.get("tier_1_analytical_proxy", {})
        t3 = item.get("tier_3_host_gpu_telemetry", {})
        t3_sum = t3.get("summary", {})
        summary["benchmarks"][name] = {
            "seed": prov.get("training_seed", 42),
            "checkpoint_sha256": item.get("checkpoint_sha256"),
            "test_accuracy": item.get("accuracy"),
            "tier1_total_energy_uj": t1.get("estimated_total_energy_uj"),
            "tier3_idle_power_w": t3_sum.get("idle_power_w"),
            "tier3_active_power_w_mean": t3_sum.get("active_power_w_mean"),
            "tier3_gross_energy_mj_mean": t3_sum.get("energy_per_inference_mj_mean"),
            "tier3_dynamic_energy_mj_mean": t3_sum.get("dynamic_energy_per_inference_mj_mean"),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="WP1.3 HV-09 Three-Seed Energy Benchmark Runner")
    parser.add_argument("--configs", nargs="+", default=["ARCH-01", "ARCH-02", "K=16"], choices=list(CONFIG_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "results" / "phase-4.1" / "WP1.3")
    parser.add_argument("--warmup-sec", type=float, default=5.0)
    parser.add_argument("--idle-sec", type=float, default=10.0)
    parser.add_argument("--active-min-sec", type=float, default=10.0)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--poll-interval-sec", type=float, default=0.08)
    parser.add_argument("--max-cooldown-sec", type=float, default=300.0)
    parser.add_argument("--idle-max-temp-c", type=float, default=51.0)
    parser.add_argument("--idle-max-power-w", type=float, default=6.0)
    parser.add_argument("--skip-existing", action="store_true", help="Reuse already-completed per-seed WP1.3 outputs.")
    parser.add_argument("--aggregate-only", action="store_true", help="Rebuild aggregated report from saved per-seed files.")
    args = parser.parse_args()

    set_seed(42, deterministic_cudnn=True, warn_only=True)
    out_dir: Path = args.out_dir
    t1_dir = out_dir / "tier1" / "per_seed"
    t3_dir = out_dir / "nvidia_telemetry" / "per_seed"
    raw_dir = out_dir / "nvidia_telemetry" / "raw"
    for d in (out_dir, t1_dir, t3_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in args.seeds]
    configs = list(args.configs)

    test_batches: list[RawEventBatch] = []
    if not args.aggregate_only:
        dm = build_shd_datamodule(
            data_root=_REPO_ROOT / "data",
            batch_size=64,
            eval_batch_size=64,
            val_fraction=0.1,
            seed=42,
            use_disk_cache=True,
            representation_mode="raw_events",
        )
        test_loader = torch.utils.data.DataLoader(
            dm.test_dataset,
            batch_size=64,
            shuffle=False,
            num_workers=0,
            collate_fn=dm.collate_fn,
        )
        test_batches = list(test_loader)
        total_samples = sum(b.batch_size for b in test_batches)
        if total_samples != 2264:
            raise RuntimeError(f"Expected 2264 SHD test samples, got {total_samples}")

    # Phase 1: Tier 1 CPU proxy across all requested configs & seeds (avoids warming GPU before Tier 3)
    tier1_results: dict[str, dict[int, dict[str, Any]]] = {c: {} for c in configs}
    for name in configs:
        spec = CONFIG_SPECS[name]
        slug = spec["slug"]
        for seed in seeds:
            t1_path = t1_dir / f"{slug}_seed{seed}.json"
            if (args.aggregate_only or args.skip_existing) and t1_path.exists():
                tier1_results[name][seed] = json.loads(t1_path.read_text(encoding="utf-8"))
                print(f"[WP1.3 Tier 1] Reused {t1_path.name}", flush=True)
                continue
            if args.aggregate_only:
                raise FileNotFoundError(f"Missing Tier 1 per-seed file in --aggregate-only mode: {t1_path}")
            ckpt_path = _REPO_ROOT / spec["ckpt_template"].format(seed=seed)
            print(f"[WP1.3 Tier 1] Evaluating {name} seed={seed} ...", flush=True)
            t1_res = _evaluate_tier1_cpu(
                ckpt_path=ckpt_path,
                budget=int(spec["budget"]),
                graded_bits=spec["graded_bits"],
                test_batches=test_batches,
            )
            t1_path.write_text(json.dumps(t1_res, indent=2), encoding="utf-8")
            tier1_results[name][seed] = t1_res
            print(
                f"  -> acc={t1_res['test_accuracy']:.4f}, total_energy_uj={t1_res['energy_proxy']['estimated_total_energy_uj']:.4f}",
                flush=True,
            )

    # Phase 2: Tier 3 NVIDIA GPU telemetry with mandatory thermal-idle verification before each run
    tier3_results: dict[str, dict[int, dict[str, Any]]] = {c: {} for c in configs}
    for name in configs:
        spec = CONFIG_SPECS[name]
        slug = spec["slug"]
        for seed in seeds:
            t3_path = t3_dir / f"{slug}_seed{seed}.json"
            raw_path = raw_dir / f"{slug}_seed{seed}_raw_traces.json"
            if (args.aggregate_only or args.skip_existing) and t3_path.exists():
                saved = json.loads(t3_path.read_text(encoding="utf-8"))
                if saved.get("status") == "COMPLETED" or args.aggregate_only:
                    tier3_results[name][seed] = saved
                    print(f"[WP1.3 Tier 3] Reused {t3_path.name}", flush=True)
                    continue
            if args.aggregate_only:
                raise FileNotFoundError(f"Missing Tier 3 per-seed file in --aggregate-only mode: {t3_path}")

            ckpt_path = _REPO_ROOT / spec["ckpt_template"].format(seed=seed)
            acc = float(tier1_results[name][seed]["test_accuracy"])
            print(f"[WP1.3 Tier 3] Waiting thermal idle & measuring {name} seed={seed} ...", flush=True)
            t3_full = _run_tier3_gpu_for_seed(
                ckpt_path=ckpt_path,
                budget=int(spec["budget"]),
                graded_bits=spec["graded_bits"],
                accuracy_measured=acc,
                test_batches=test_batches,
                warmup_sec=float(args.warmup_sec),
                idle_sec=float(args.idle_sec),
                active_min_sec=float(args.active_min_sec),
                repetitions=int(args.repetitions),
                poll_interval_sec=float(args.poll_interval_sec),
                max_cooldown_sec=float(args.max_cooldown_sec),
                idle_max_temp_c=float(args.idle_max_temp_c),
                idle_max_power_w=float(args.idle_max_power_w),
            )
            t3_clean, raw_traces = _strip_raw_traces(t3_full)
            t3_path.write_text(json.dumps(t3_clean, indent=2), encoding="utf-8")
            raw_path.write_text(json.dumps(raw_traces, indent=2), encoding="utf-8")
            tier3_results[name][seed] = t3_clean
            if t3_clean.get("status") == "COMPLETED":
                s_sum = t3_clean["summary"]
                print(
                    f"  -> status=COMPLETED idle={s_sum['idle_power_w']:.2f}W ({s_sum['idle_mean_temp_c']:.1f}C), "
                    f"gross={s_sum['energy_per_inference_mj_mean']:.3f}mJ, dyn={s_sum['dynamic_energy_per_inference_mj_mean']:.3f}mJ",
                    flush=True,
                )
            else:
                print(f"  -> status={t3_clean.get('status')}: {t3_clean.get('reason')}", flush=True)

    # Phase 3: Separate 3-seed aggregation for Tier 1 proxy vs NVIDIA GPU telemetry
    config_reports: dict[str, Any] = {}
    all_completed = True
    for name in configs:
        t1_seeds = tier1_results[name]
        t3_seeds = tier3_results[name]
        expected_tuple = tuple(seeds)

        t1_agg = {
            "category": "TIER_1_ENERGY_PROXY",
            "cost_model": "horowitz_45nm_fp32_proxy (0.9 pJ AC, 4.6 pJ MAC)",
            "is_estimated": True,
            "is_measured": False,
            "total_energy_uj": aggregate_three_seed_metrics(
                {s: float(t1_seeds[s]["energy_proxy"]["estimated_total_energy_uj"]) for s in seeds},
                expected_seeds=expected_tuple,
            ),
            "ac_energy_uj": aggregate_three_seed_metrics(
                {s: float(t1_seeds[s]["energy_proxy"]["estimated_ac_energy_uj"]) for s in seeds},
                expected_seeds=expected_tuple,
            ),
            "mac_energy_uj": aggregate_three_seed_metrics(
                {s: float(t1_seeds[s]["energy_proxy"]["estimated_mac_energy_uj"]) for s in seeds},
                expected_seeds=expected_tuple,
            ),
            "effective_ac_ops_per_sample": aggregate_three_seed_metrics(
                {s: float(t1_seeds[s]["synops_summary"]["effective_ac_ops_per_sample"]) for s in seeds},
                expected_seeds=expected_tuple,
            ),
            "effective_mac_ops_per_sample": aggregate_three_seed_metrics(
                {s: float(t1_seeds[s]["synops_summary"]["effective_mac_ops_per_sample"]) for s in seeds},
                expected_seeds=expected_tuple,
            ),
            "mean_tokens_per_sample": aggregate_three_seed_metrics(
                {s: float(t1_seeds[s]["mean_tokens_per_sample"]) for s in seeds},
                expected_seeds=expected_tuple,
            ),
            "test_accuracy": aggregate_three_seed_metrics(
                {s: float(t1_seeds[s]["test_accuracy"]) for s in seeds},
                expected_seeds=expected_tuple,
            ),
        }

        if all(t3_seeds[s].get("status") == "COMPLETED" for s in seeds):
            t3_agg: dict[str, Any] = {
                "category": "NVIDIA_GPU_POWER_TELEMETRY",
                "scope": "host_compute_baseline_not_neuromorphic_silicon",
                "is_estimated": False,
                "is_measured": True,
                "status": "COMPLETED",
                "gross_energy_per_inference_mj": aggregate_three_seed_metrics(
                    {s: float(t3_seeds[s]["summary"]["energy_per_inference_mj_mean"]) for s in seeds},
                    expected_seeds=expected_tuple,
                ),
                "dynamic_energy_per_inference_mj": aggregate_three_seed_metrics(
                    {s: float(t3_seeds[s]["summary"]["dynamic_energy_per_inference_mj_mean"]) for s in seeds},
                    expected_seeds=expected_tuple,
                ),
                "energy_per_correct_prediction_mj": aggregate_three_seed_metrics(
                    {s: float(t3_seeds[s]["summary"]["energy_per_correct_prediction_mj_mean"]) for s in seeds},
                    expected_seeds=expected_tuple,
                ),
                "idle_power_w": aggregate_three_seed_metrics(
                    {s: float(t3_seeds[s]["summary"]["idle_power_w"]) for s in seeds},
                    expected_seeds=expected_tuple,
                ),
                "active_power_w": aggregate_three_seed_metrics(
                    {s: float(t3_seeds[s]["summary"]["active_power_w_mean"]) for s in seeds},
                    expected_seeds=expected_tuple,
                ),
                "throughput_sps": aggregate_three_seed_metrics(
                    {s: float(t3_seeds[s]["summary"]["throughput_sps_mean"]) for s in seeds},
                    expected_seeds=expected_tuple,
                ),
                "idle_mean_temp_c": aggregate_three_seed_metrics(
                    {s: float(t3_seeds[s]["summary"]["idle_mean_temp_c"]) for s in seeds},
                    expected_seeds=expected_tuple,
                ),
                "active_mean_temp_c": aggregate_three_seed_metrics(
                    {s: float(t3_seeds[s]["summary"]["active_mean_temp_c"]) for s in seeds},
                    expected_seeds=expected_tuple,
                ),
                "within_seed_repeatability_gross_mj_std": {
                    str(s): float(t3_seeds[s]["summary"]["energy_per_inference_mj_std"]) for s in seeds
                },
                "within_seed_repeatability_dynamic_mj_std": {
                    str(s): float(t3_seeds[s]["summary"]["dynamic_energy_per_inference_mj_std"]) for s in seeds
                },
            }
        else:
            all_completed = False
            t3_agg = {
                "category": "NVIDIA_GPU_POWER_TELEMETRY",
                "status": "INCOMPLETE_OR_BLOCKED",
                "seed_statuses": {str(s): t3_seeds[s].get("status") for s in seeds},
            }

        per_seed_bundle = {
            str(s): {
                "tier_1_energy_proxy": t1_seeds[s],
                "tier_3_host_gpu_telemetry": t3_seeds[s],
                "raw_trace_file": f"nvidia_telemetry/raw/{CONFIG_SPECS[name]['slug']}_seed{s}_raw_traces.json",
            }
            for s in seeds
        }

        config_reports[name] = {
            "description": CONFIG_SPECS[name]["description"],
            "tier_1_energy_proxy": t1_agg,
            "nvidia_gpu_power_telemetry": t3_agg,
            "per_seed": per_seed_bundle,
        }

    # Audit consistency across idle thermal starting baselines across all 9 sessions
    idle_powers: list[float] = []
    idle_temps: list[float] = []
    for name in configs:
        for s in seeds:
            t3_s = tier3_results[name][s]
            if t3_s.get("status") == "COMPLETED":
                idle_powers.append(float(t3_s["summary"]["idle_power_w"]))
                if t3_s["summary"].get("idle_mean_temp_c") is not None:
                    idle_temps.append(float(t3_s["summary"]["idle_mean_temp_c"]))

    historical_ref = _load_historical_reference()
    report = {
        "work_package": "WP1.3",
        "benchmark": "HV-09",
        "title": "HV-09 Three-Seed Energy Evaluation (Tier 1 Proxy & NVIDIA GPU Telemetry)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED" if all_completed else "INCOMPLETE",
        "seeds": seeds,
        "git_metadata": get_git_metadata(),
        "hardware_metadata": get_hardware_metadata(),
        "gpu_device_info": query_nvidia_smi_device_info(),
        "package_versions": get_package_versions(["torch", "numpy", "tonic"]),
        "methodology_separation": {
            "tier_1_energy_proxy": "Analytical Horowitz (2014) 45nm CMOS operation counts (0.9 pJ AC, 4.6 pJ MAC). NOT physical silicon energy.",
            "nvidia_gpu_power_telemetry": "Host laptop RTX 3050 Ti GPU board telemetry via nvidia-smi under thermally idle pre-run gating. NOT neuromorphic silicon energy.",
            "neuromorphic_silicon_status": get_measured_neuromorphic_energy_status(),
            "physical_hardware_blockers": {
                "loihi2": get_physical_silicon_energy_blocker("Loihi 2"),
                "spinnaker2": get_physical_silicon_energy_blocker("SpiNNaker2"),
            },
            "cpu_rapl_status": {
                "available": False,
                "status": "UNAVAILABLE_WINDOWS_NO_RAPL_SYSFS",
                "reason": "Windows host lacks Linux /sys/class/powercap/intel-rapl interface.",
            },
        },
        "thermal_idle_session_audit": {
            "total_sessions": len(configs) * len(seeds),
            "verified_sessions": len(idle_powers),
            "idle_power_w_min": float(min(idle_powers)) if idle_powers else None,
            "idle_power_w_max": float(max(idle_powers)) if idle_powers else None,
            "idle_power_w_mean": float(statistics.mean(idle_powers)) if idle_powers else None,
            "idle_power_w_std": float(statistics.stdev(idle_powers)) if len(idle_powers) > 1 else 0.0,
            "idle_temp_c_min": float(min(idle_temps)) if idle_temps else None,
            "idle_temp_c_max": float(max(idle_temps)) if idle_temps else None,
        },
        "historical_phase4_seed42_reference": historical_ref,
        "historical_rerun_rationale": (
            "Historical Phase 4 seed-42 report (SHA-256 preserved untouched) was measured on Python 3.10.0 "
            "(git 120488b) before the WP0.1 Python 3.11.9 rebuild, lacked pre-run thermal idle verification "
            "(idle_power_w drifted from 6.995 W to 9.046 W across configs with warm-up preceding idle sampling), "
            "and omitted GPU temperature/utilization/clock traces. WP1.3 freshly measures all three seeds "
            "(42, 43, 44) under a single thermally-idle-verified protocol."
        ),
        "configurations": config_reports,
    }

    report_path = out_dir / "hv09_energy_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "work_package": "WP1.3",
        "generated_utc": report["timestamp_utc"],
        "status": report["status"],
        "protocol_file": "results/phase-4.1/WP1.3/protocol/hv09_measurement_protocol.md",
        "primary_report": "results/phase-4.1/WP1.3/hv09_energy_report.json",
        "primary_report_sha256": sha256_file(report_path),
        "historical_phase4_report_sha256": historical_ref.get("sha256"),
        "seeds": seeds,
        "configurations": configs,
        "checkpoints": {
            name: {
                str(s): {
                    "path": CONFIG_SPECS[name]["ckpt_template"].format(seed=s),
                    "sha256": sha256_file(_REPO_ROOT / CONFIG_SPECS[name]["ckpt_template"].format(seed=s)),
                }
                for s in seeds
            }
            for name in configs
        },
        "measurement_parameters": {
            "warmup_sec": float(args.warmup_sec),
            "idle_sec": float(args.idle_sec),
            "active_min_sec": float(args.active_min_sec),
            "min_samples_completed": 2264,
            "repetitions_per_seed": int(args.repetitions),
            "poll_interval_sec": float(args.poll_interval_sec),
            "max_cooldown_sec": float(args.max_cooldown_sec),
            "idle_max_temp_c": float(args.idle_max_temp_c),
            "idle_max_power_w": float(args.idle_max_power_w),
        },
        "environment": {
            "python_version": sys.version.split()[0],
            "packages": report["package_versions"],
            "git_metadata": report["git_metadata"],
            "hardware_metadata": report["hardware_metadata"],
            "gpu_device_info": report["gpu_device_info"],
        },
    }
    manifest_path = out_dir / "wp1.3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[WP1.3] Wrote {report_path} and {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
