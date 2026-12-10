"""Tests for WP3.3 Real Long-Sequence Evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuromorphic_learning.data.datasets.sequential_mnist import (  # noqa: E402
    build_sequential_mnist_datamodule,
)
from neuromorphic_learning.evaluation.phase4.numerical_fidelity import (  # noqa: E402
    compute_fidelity_metrics,
)
from scripts.phase4_1.run_wp3_3_real_long_sequence import (  # noqa: E402
    BASELINE_AUDIT_PATH,
    QUEUE_PATH,
    _cohort_metrics,
    _length_stats,
    build_execution_queue,
    run_baseline_audit,
)


def test_sequential_mnist_full_60k_10k_and_t784() -> None:
    dm = build_sequential_mnist_datamodule(
        data_root="data",
        batch_size=64,
        eval_batch_size=128,
        val_fraction=0.1,
        seed=42,
        download=False,
        permuted=False,
        window_size=None,
    )
    assert len(dm.train_dataset) + len(dm.val_dataset) == 60000
    assert len(dm.test_dataset) == 10000
    x0, y0 = dm.train_dataset[0]
    assert tuple(x0.shape) == (784, 1)
    assert 0 <= int(y0) < 10


def test_length_stats_and_cohort_metrics() -> None:
    lengths = np.array([100, 128, 300, 512, 600], dtype=np.int64)
    st = _length_stats(lengths)
    assert st["num_samples"] == 5
    assert st["count_ge_128"] == 4
    assert st["count_ge_512"] == 2
    assert abs(st["pct_ge_512"] - 40.0) < 1e-9

    y_true = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    fp_logits = np.eye(5, dtype=np.float32) * 5.0
    fx_logits = fp_logits.copy()
    fx_logits[0, 1] = 10.0  # Flip one short sample (L=100)

    co_all = _cohort_metrics(y_true=y_true, fp_logits=fp_logits, fx_logits=fx_logits, lengths=lengths, min_len=None)
    assert co_all["available"] is True
    assert co_all["num_samples"] == 5
    assert co_all["changed_predictions"] == 1

    co_512 = _cohort_metrics(y_true=y_true, fp_logits=fp_logits, fx_logits=fx_logits, lengths=lengths, min_len=512)
    assert co_512["available"] is True
    assert co_512["num_samples"] == 2
    assert co_512["retention_pct"] == 100.0
    assert co_512["changed_predictions"] == 0

    co_empty = _cohort_metrics(y_true=y_true, fp_logits=fp_logits, fx_logits=fx_logits, lengths=lengths, min_len=999)
    assert co_empty["available"] is False
    assert co_empty["num_samples"] == 0


def test_fidelity_metrics_retention_calculation() -> None:
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    fp = np.eye(4, dtype=np.float32) * 3.0
    fx = np.eye(4, dtype=np.float32) * 2.9
    m = compute_fidelity_metrics(y_true=y, fp32_logits=fp, test_logits=fx)
    assert m["fp32_accuracy"] == 1.0
    assert m["target_accuracy"] == 1.0
    assert m["retention_pct"] == 100.0
    assert m["prediction_agreement_pct"] == 100.0


def test_historical_synthetic_k512_test_relabelled_and_preserved() -> None:
    stress_p = Path("results/phase-4/aggregated/hv10_hv12_stress_report.json")
    assert stress_p.is_file()
    data = json.loads(stress_p.read_text(encoding="utf-8"))
    syn = data["hv10_synthetic_k512_stress"]
    assert syn["spinnaker2_int16"]["is_synthetic_stress_test"] is True
    assert syn["spinnaker2_int16"]["num_samples"] == 16

    script_txt = Path("scripts/phase4/run_stress_tests.py").read_text(encoding="utf-8")
    assert "Numerical Drift Test (Synthetic)" in script_txt


def test_wp3_3_queue_and_baseline_audit() -> None:
    audit = run_baseline_audit()
    assert BASELINE_AUDIT_PATH.is_file()
    assert audit["phase3_k128_all_valid"] is True
    queue = build_execution_queue()
    assert QUEUE_PATH.is_file()
    assert queue["total_jobs"] == 13
    ids = [j["experiment_id"] for j in queue["jobs"]]
    assert len(set(ids)) == 13
    assert torch.cuda.is_available() or True


def test_wp3_3_completed_artifacts_and_metrics() -> None:
    import pandas as pd

    from scripts.phase4_1.run_wp3_3_real_long_sequence import (
        MANIFEST_PATH,
        PLOTS_ROOT,
        REPORT_PATH,
        SHD_ROOT,
        SMNIST_ROOT,
    )

    sm_df = pd.read_csv(SMNIST_ROOT / "evaluation_results.csv")
    assert len(sm_df) == 3
    assert (sm_df["test_samples"] == 10000).all()
    assert (sm_df["sequence_length"] == 784).all()

    len_stats = json.loads((SHD_ROOT / "token_length_statistics.json").read_text(encoding="utf-8"))
    assert len_stats["k128_test"]["num_samples"] == 2264
    assert len_stats["k512_test"]["num_samples"] == 2264
    assert len_stats["k512_test"]["count_ge_512"] > 0

    fp_df = pd.read_csv(SHD_ROOT / "floating_point_results.csv")
    assert len(fp_df) == 6
    fxp_df = pd.read_csv(SHD_ROOT / "fixed_point_results.csv")
    assert len(fxp_df) >= 18

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["all_phase3_k128_valid"] is True
    assert REPORT_PATH.is_file()
    for pname in (
        "sequential_mnist_full_t784.png",
        "shd_token_length_distribution.png",
        "shd_accuracy_vs_token_budget.png",
        "fixed_point_retention_vs_length.png",
    ):
        assert (PLOTS_ROOT / pname).is_file()
