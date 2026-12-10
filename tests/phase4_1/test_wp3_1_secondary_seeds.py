"""Tests for WP3.1 Phase 2 Secondary Seeds queue, validation, and 3-seed aggregation."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.phase4_1.run_wp3_1_secondary_seeds import (  # noqa: E402
    AGG_CSV_PATH,
    BASELINE_AUDIT_PATH,
    MANIFEST_PATH,
    QUEUE_PATH,
    REPORT_PATH,
    WP3_1_CELLS,
    WP3_1_ROOT,
    _extract_run_metrics,
    build_execution_queue,
    run_baseline_audit,
)


def test_wp3_1_baseline_audit_valid_seed42() -> None:
    if Path("experiments/phase-2").is_dir():
        audit = run_baseline_audit()
    else:
        assert BASELINE_AUDIT_PATH.is_file()
        audit = json.loads(BASELINE_AUDIT_PATH.read_text(encoding="utf-8"))
    assert BASELINE_AUDIT_PATH.is_file()
    assert audit["all_seven_seed42_valid"] is True
    assert len(audit["cells"]) == 7
    for cell in audit["cells"]:
        val = cell["seed42_validation"]
        assert val["valid"] is True
        assert val["seed"] == 42
        assert len(val["checkpoint_sha256"]) == 64
        if Path("experiments/phase-2").is_dir():
            assert Path(val["checkpoint_path"]).is_file()


def test_wp3_1_execution_queue_structure_and_uniqueness() -> None:
    queue = build_execution_queue()
    assert QUEUE_PATH.is_file()
    assert queue["total_jobs"] == 14
    jobs = queue["jobs"]
    assert len(jobs) == 14

    exp_ids = [j["experiment_id"] for j in jobs]
    assert len(set(exp_ids)) == 14

    out_dirs = [j["output_dir"] for j in jobs]
    assert len(set(out_dirs)) == 14
    for od in out_dirs:
        assert od.startswith(str(WP3_1_ROOT).replace("\\", "/"))
        assert not od.startswith("experiments/phase-2")

    for cell in WP3_1_CELLS:
        cell_jobs = [j for j in jobs if j["cell_id"] == cell["cell_id"]]
        assert sorted(j["seed"] for j in cell_jobs) == [43, 44]
        for j in cell_jobs:
            assert Path(j["config_file"]).is_file()
            assert j["status"] == "COMPLETED"


def test_wp3_1_three_seed_aggregation_and_manifest() -> None:
    assert AGG_CSV_PATH.is_file()
    df = pd.read_csv(AGG_CSV_PATH)
    assert len(df) == 7
    assert (df["valid_n"] == 3).all()

    for _, row in df.iterrows():
        vals = [float(row["seed_42_test_acc"]), float(row["seed_43_test_acc"]), float(row["seed_44_test_acc"])]
        assert math.isclose(float(row["test_acc_mean"]), statistics.mean(vals), rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(float(row["test_acc_std_sample"]), statistics.stdev(vals), rel_tol=1e-9, abs_tol=1e-9)

    assert MANIFEST_PATH.is_file()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["work_package"] == "WP3.1"
    assert manifest["all_seven_seed42_valid"] is True
    assert manifest["all_cells_three_seeds_valid"] is True
    assert manifest["queue_summary"] == {"total_jobs": 14, "completed_jobs": 14}
    assert REPORT_PATH.is_file()


def test_wp3_1_missing_result_detection(tmp_path: Path) -> None:
    res = _extract_run_metrics(tmp_path / "nonexistent", expected_seed=43)
    assert res["valid"] is False
    assert len(res["errors"]) > 0


def test_wp3_1_historical_phase2_csv_untouched() -> None:
    hist_csv = Path("results/phase-2/aggregated_comparison.csv")
    if hist_csv.is_file():
        text = hist_csv.read_text(encoding="utf-8")
        # Historical Phase 2 CSV still has n_seeds=1 for alif_ssm K=16
        assert "alif_ssm,alif,16.0,1," in text
    else:
        # In clean CI (where results/phase-2/* is gitignored), verify historical seed-42
        # preservation via tracked WP3.1 baseline audit and 3-seed comparison artifacts.
        assert BASELINE_AUDIT_PATH.is_file()
        assert AGG_CSV_PATH.is_file()
        audit = json.loads(BASELINE_AUDIT_PATH.read_text(encoding="utf-8"))
        assert audit["all_seven_seed42_valid"] is True
        audit_by_cell = {c["cell_id"]: c["seed42_validation"]["test_accuracy"] for c in audit["cells"]}
        df = pd.read_csv(AGG_CSV_PATH)
        for _, row in df.iterrows():
            assert math.isclose(
                float(row["seed_42_test_acc"]),
                float(audit_by_cell[str(row["cell_id"])]),
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
