"""WP2.1 Stage C: Exact bit-identical differential validation on all 2,264 SHD test samples."""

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
from neuromorphic_learning.tokenization.graded import GradedSpikeTokenizer  # noqa: E402
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer  # noqa: E402


def _get_base_sigma_delta(tok: torch.nn.Module) -> SigmaDeltaTokenizer:
    if isinstance(tok, GradedSpikeTokenizer):
        base = tok.base_tokenizer
        assert isinstance(base, SigmaDeltaTokenizer)
        return base
    assert isinstance(tok, SigmaDeltaTokenizer)
    return tok


def validate_workload(
    label: str,
    ckpt_path: str,
    budget: int,
    graded_bits: int | None,
    test_loader: torch.utils.data.DataLoader[Any],
) -> dict[str, Any]:
    """Compare reference oracle vs event-driven tokenizer across all SHD test samples."""
    _, tok_opt, _ = load_and_verify_checkpoint(
        ckpt_path, expected_budget=budget, expected_graded_bits=graded_bits
    )
    tok_opt.eval().cpu()

    base_opt = _get_base_sigma_delta(tok_opt)
    assert base_opt.mode == "event_driven"

    # Build an independent reference oracle instance with identical weights/config
    _, tok_ref, _ = load_and_verify_checkpoint(
        ckpt_path, expected_budget=budget, expected_graded_bits=graded_bits
    )
    tok_ref.eval().cpu()
    base_ref = _get_base_sigma_delta(tok_ref)
    base_ref.mode = "reference"

    total_samples = 0
    mismatches_tokens = 0
    mismatches_timestamps = 0
    mismatches_lengths = 0
    dtype_or_shape_mismatches = 0

    with torch.no_grad():
        for batch in test_loader:
            out_opt = tok_opt(batch, max_tokens=256)
            out_ref = tok_ref(batch, max_tokens=256)

            bs = batch.batch_size
            total_samples += bs

            if (
                out_opt.tokens.shape != out_ref.tokens.shape
                or out_opt.tokens.dtype != out_ref.tokens.dtype
                or out_opt.token_lengths.shape != out_ref.token_lengths.shape
                or out_opt.token_lengths.dtype != out_ref.token_lengths.dtype
                or out_opt.token_timestamps_us is None
                or out_ref.token_timestamps_us is None
                or out_opt.token_timestamps_us.shape != out_ref.token_timestamps_us.shape
                or out_opt.token_timestamps_us.dtype != out_ref.token_timestamps_us.dtype
            ):
                dtype_or_shape_mismatches += bs
                continue

            for i in range(bs):
                if not torch.equal(out_opt.tokens[i], out_ref.tokens[i]):
                    mismatches_tokens += 1
                if not torch.equal(out_opt.token_timestamps_us[i], out_ref.token_timestamps_us[i]):
                    mismatches_timestamps += 1
                if not torch.equal(out_opt.token_lengths[i], out_ref.token_lengths[i]):
                    mismatches_lengths += 1

    passed = (
        total_samples == 2264
        and mismatches_tokens == 0
        and mismatches_timestamps == 0
        and mismatches_lengths == 0
        and dtype_or_shape_mismatches == 0
    )
    return {
        "workload": label,
        "budget_k": budget,
        "graded_bits": graded_bits,
        "total_samples": total_samples,
        "mismatches_tokens": mismatches_tokens,
        "mismatches_token_timestamps_us": mismatches_timestamps,
        "mismatches_token_lengths": mismatches_lengths,
        "dtype_or_shape_mismatches": dtype_or_shape_mismatches,
        "bit_identical": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WP2.1 exact differential validation on SHD test split.")
    parser.add_argument(
        "--out-path",
        default="results/phase-4.1/WP2.1/differential_validation_report.json",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=32,
        eval_batch_size=args.batch_size,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )
    test_loader = torch.utils.data.DataLoader(
        raw_dm.test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=raw_dm.collate_fn,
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

    results = []
    for label, ckpt, budget, gbits in workloads:
        res = validate_workload(label, ckpt, budget, gbits, test_loader)
        results.append(res)
        print(
            f"[WP2.1 Diff] {label} | samples={res['total_samples']} | "
            f"tok_err={res['mismatches_tokens']} ts_err={res['mismatches_token_timestamps_us']} "
            f"len_err={res['mismatches_token_lengths']} | bit_identical={res['bit_identical']}",
            flush=True,
        )

    all_passed = all(r["bit_identical"] for r in results)
    report = {
        "work_package": "WP2.1",
        "stage": "Stage C - Exact Differential Validation",
        "dataset": "SHD",
        "split": "test",
        "expected_samples": 2264,
        "batch_size": args.batch_size,
        "all_bit_identical": all_passed,
        "workloads": results,
    }
    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_p} (all_bit_identical={all_passed})", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
