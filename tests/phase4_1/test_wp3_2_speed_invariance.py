"""Tests for WP3.2 Speed Invariance: time-warp, per-sample dt norm, tokenizer policies, and queue."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuromorphic_learning.data.base import RawEventBatch  # noqa: E402
from neuromorphic_learning.evaluation.phase3.temporal_metrics import (  # noqa: E402
    adapt_sigma_delta_tokenizer,
    sample_log_uniform_alphas,
    scale_raw_event_batch_speed,
    warp_raw_event_batch,
    warp_raw_event_batch_per_sample,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (  # noqa: E402
    extract_inter_token_intervals,
)
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer  # noqa: E402
from scripts.phase4_1.run_wp3_2_speed_invariance import (  # noqa: E402
    BASELINE_AUDIT_PATH,
    PHASE3_S0_ROOT,
    QUEUE_PATH,
    build_execution_queue,
    run_baseline_audit,
)


def _sample_raw_batch() -> RawEventBatch:
    t = torch.tensor([1000.0, 2500.0, 4000.0, 500.0, 1500.0], dtype=torch.float64)
    x = torch.tensor([10, 20, 30, 5, 15], dtype=torch.int64)
    p = torch.tensor([1, 1, 1, 1, 1], dtype=torch.int8)
    events = torch.stack([t, x.to(torch.float64), p.to(torch.float64)], dim=-1)
    return RawEventBatch(
        events=events,
        t_us=t,
        x=x,
        p=p,
        event_counts=torch.tensor([3, 2], dtype=torch.int64),
        durations_us=torch.tensor([5000.0, 2000.0], dtype=torch.float64),
        targets=torch.tensor([4, 9], dtype=torch.int64),
    )


def test_time_warp_identity_scaling_and_determinism() -> None:
    batch = _sample_raw_batch()
    id_batch = warp_raw_event_batch(batch, 1.0)
    assert torch.allclose(id_batch.t_us, batch.t_us)
    assert torch.equal(id_batch.x, batch.x)
    assert torch.equal(id_batch.targets, batch.targets)

    fast_batch = scale_raw_event_batch_speed(batch, 2.0)
    assert torch.allclose(fast_batch.t_us, batch.t_us * 0.5)
    assert torch.allclose(fast_batch.durations_us, batch.durations_us * 0.5)
    assert torch.equal(fast_batch.x, batch.x)
    assert torch.equal(fast_batch.targets, batch.targets)

    # Per-sample scaling
    per_s = warp_raw_event_batch_per_sample(batch, [2.0, 0.5])
    assert torch.allclose(per_s.t_us[:3], batch.t_us[:3] * 2.0)
    assert torch.allclose(per_s.t_us[3:], batch.t_us[3:] * 0.5)

    # Deterministic LogUniform(0.5, 2.0)
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    a1 = sample_log_uniform_alphas(32, 0.5, 2.0, generator=g1)
    a2 = sample_log_uniform_alphas(32, 0.5, 2.0, generator=g2)
    assert torch.equal(a1, a2)
    assert float(a1.min()) >= 0.5 and float(a1.max()) <= 2.0


def test_per_sample_median_dt_normalization_invariance_and_edge_cases() -> None:
    ts = torch.tensor([[1000.0, 3000.0, 9000.0, 0.0], [500.0, 1500.0, 0.0, 0.0]], dtype=torch.float64)
    lengths = torch.tensor([3, 2], dtype=torch.long)

    info_1x = extract_inter_token_intervals(
        timestamps_us=ts,
        token_lengths=lengths,
        batch_size=2,
        seq_len=4,
        device=torch.device("cpu"),
        delta_t_mode="per_sample_median",
    )
    info_2x = extract_inter_token_intervals(
        timestamps_us=ts * 0.5,
        token_lengths=lengths,
        batch_size=2,
        seq_len=4,
        device=torch.device("cpu"),
        delta_t_mode="per_sample_median",
    )
    info_05x = extract_inter_token_intervals(
        timestamps_us=ts * 2.0,
        token_lengths=lengths,
        batch_size=2,
        seq_len=4,
        device=torch.device("cpu"),
        delta_t_mode="per_sample_median",
    )
    assert torch.allclose(info_1x.delta_t_norm, info_2x.delta_t_norm, atol=1e-5)
    assert torch.allclose(info_1x.delta_t_norm, info_05x.delta_t_norm, atol=1e-5)
    # Padded positions must be zero
    assert float(info_1x.delta_t_norm[0, 3]) == 0.0
    assert float(info_1x.delta_t_norm[1, 2]) == 0.0

    # Single-event / zero-timestamp edge case (no NaN / div-by-zero)
    ts_edge = torch.tensor([[0.0]], dtype=torch.float64)
    len_edge = torch.tensor([1], dtype=torch.long)
    info_edge = extract_inter_token_intervals(
        timestamps_us=ts_edge,
        token_lengths=len_edge,
        batch_size=1,
        seq_len=1,
        device=torch.device("cpu"),
        delta_t_mode="per_sample_median",
    )
    assert torch.isfinite(info_edge.delta_t_norm).all()
    assert float(info_edge.delta_t_norm[0, 0]) == 1.0


def test_tokenizer_policy_t0_vs_t1_equivalence() -> None:
    tok_t0 = SigmaDeltaTokenizer(
        input_channels=700,
        token_dim=700,
        threshold=2.0,
        norm_type="l1",
        step_us=500.0,
        reset_mode="soft_reset",
        binary_output=True,
        max_tokens=32,
        mode="event_driven",
    )
    tok_t1_id = adapt_sigma_delta_tokenizer(tok_t0, 1.0)
    assert tok_t1_id.step_us == tok_t0.step_us
    assert tok_t1_id.threshold == tok_t0.threshold

    alpha = 0.5
    tok_t1 = adapt_sigma_delta_tokenizer(tok_t0, alpha)
    assert tok_t1.step_us == 250.0
    assert tok_t1.threshold == 2.0  # Dimensionless threshold preserved

    batch = _sample_raw_batch()
    warped = warp_raw_event_batch(batch, alpha)
    out_orig = tok_t0(batch, max_tokens=32)
    out_t1 = tok_t1(warped, max_tokens=32)
    assert torch.equal(out_orig.token_lengths, out_t1.token_lengths)
    assert torch.equal(out_orig.tokens, out_t1.tokens)
    assert torch.allclose(out_t1.token_timestamps_us, out_orig.token_timestamps_us * alpha)


def test_wp3_2_queue_and_s0_baseline_audit() -> None:
    import json

    if PHASE3_S0_ROOT.is_dir():
        audit = run_baseline_audit()
    else:
        assert BASELINE_AUDIT_PATH.is_file()
        audit = json.loads(BASELINE_AUDIT_PATH.read_text(encoding="utf-8"))
    assert BASELINE_AUDIT_PATH.is_file()
    assert audit["all_s0_baselines_valid"] is True
    assert len(audit["seeds"]) == 3
    for seed_entry in audit["seeds"]:
        assert seed_entry["valid"] is True
        assert len(seed_entry["checkpoint_sha256"]) == 64
        assert float(seed_entry["test_accuracy"]) > 0.0

    queue = build_execution_queue()
    assert QUEUE_PATH.is_file()
    assert queue["total_train_jobs"] == 18
    assert queue["total_eval_conditions"] == 120
    eval_ids = [j["experiment_id"] for j in queue["eval_jobs"]]
    assert len(set(eval_ids)) == 120


def test_wp3_2_completed_results_and_manifest() -> None:
    import json
    import math
    import statistics

    import pandas as pd

    from scripts.phase4_1.run_wp3_2_speed_invariance import (
        MANIFEST_PATH,
        REPORT_PATH,
        RESULTS_CSV_PATH,
        WP3_2_ROOT,
    )

    assert RESULTS_CSV_PATH.is_file()
    df = pd.read_csv(RESULTS_CSV_PATH)
    assert len(df) == 40  # 4 settings x 2 policies x 5 speeds
    assert (df["valid_n"] == 3).all()

    for _, row in df.iterrows():
        vals = [float(row["seed_42"]), float(row["seed_43"]), float(row["seed_44"])]
        assert math.isclose(float(row["mean_acc"]), statistics.mean(vals), rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(float(row["std_acc_sample"]), statistics.stdev(vals), rel_tol=1e-9, abs_tol=1e-9)

    assert MANIFEST_PATH.is_file()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["all_120_conditions_valid"] is True
    assert manifest["queue_summary"]["completed_eval_conditions"] == 120
    assert REPORT_PATH.is_file()
    for p_name in ("accuracy_vs_speed.png", "accuracy_degradation_vs_speed.png", "tokenizer_policy_comparison.png"):
        assert (WP3_2_ROOT / "plots" / p_name).is_file()
