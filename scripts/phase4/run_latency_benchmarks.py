"""WP4.7 / HV-08 Decomposed Latency, Throughput, and Real-Time Factor (q_RTF) Across Token Budgets."""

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
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    load_and_verify_checkpoint,
)
from neuromorphic_learning.evaluation.phase4.latency_benchmark import (  # noqa: E402
    measure_decomposed_latency,
)
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HV-08 latency and throughput scaling benchmarks.")
    parser.add_argument("--out-dir", default="results/phase-4/aggregated")
    parser.add_argument("--timed-iters", type=int, default=100)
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
    sample_b32 = next(
        iter(
            torch.utils.data.DataLoader(
                raw_dm.test_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
            )
        )
    )
    sample_b64 = next(
        iter(
            torch.utils.data.DataLoader(
                raw_dm.test_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
            )
        )
    )

    workloads = [
        (
            "K=16 (SigmaDelta Binary)",
            "results/phase-3/raw/wp2_shd/sigma_delta_k16/variable_dt_spiking_ssm/seed_42/checkpoints/best_model.pt",
            16,
            None,
        ),
        (
            "K=64 (ARCH-01 Dirac Graded8b QAT)",
            "results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/checkpoints/best_model.pt",
            64,
            8,
        ),
        (
            "K=64 (ARCH-02 Dirac Binary)",
            "results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_42/checkpoints/best_model.pt",
            64,
            None,
        ),
        (
            "K=100 (SigmaDelta Binary)",
            "results/phase-3/raw/wp2_shd/sigma_delta_k100/variable_dt_spiking_ssm/seed_42/checkpoints/best_model.pt",
            100,
            None,
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, ckpt, budget, gbits in workloads:
        model, tok, _ = load_and_verify_checkpoint(ckpt, expected_budget=budget, expected_graded_bits=gbits)
        for dev_str, threads in (("cpu", 1), ("cpu", 16), ("cuda", None)):
            if dev_str == "cuda" and not torch.cuda.is_available():
                continue
            r_b1 = measure_decomposed_latency(
                tokenizer=tok,
                backbone=model,
                sample_batch=sample_b32,
                device=dev_str,
                batch_size_target=1,
                warmup_iters=10,
                timed_iters=args.timed_iters,
                num_cpu_threads=threads,
            )
            r_b64 = measure_decomposed_latency(
                tokenizer=tok,
                backbone=model,
                sample_batch=sample_b64,
                device=dev_str,
                batch_size_target=64,
                warmup_iters=5,
                timed_iters=20,
                num_cpu_threads=threads,
            )
            rows.append(
                {
                    "workload": label,
                    "budget_k": budget,
                    "device": dev_str,
                    "cpu_threads": threads,
                    "b1": {k: v for k, v in r_b1.items() if k != "raw_vectors_ms"},
                    "b64": {k: v for k, v in r_b64.items() if k != "raw_vectors_ms"},
                }
            )
            print(
                f"[HV-08] {label} | {dev_str}(t={threads}) | B1_model_med={r_b1['T_model']['median_ms']:.2f}ms "
                f"(P95={r_b1['T_model']['p95_ms']:.2f}ms) | q_RTF={r_b1['q_RTF_model_median']:.4f}",
                flush=True,
            )

    report = {
        "experiment_id": "HV-08",
        "title": "Decomposed Latency, Throughput, and Real-Time Factor Across Token Budgets",
        "neuromorphic_hardware_latency_status": "BLOCKED_REQUIRES_PHYSICAL_HARDWARE",
        "results": rows,
        "provenance": build_phase4_provenance(
            experiment_id="HV-08",
            warmup_count=10,
            repetition_count=args.timed_iters,
            repo_root=_REPO_ROOT,
        ),
    }
    out_p = out_dir / "hv08_latency_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
