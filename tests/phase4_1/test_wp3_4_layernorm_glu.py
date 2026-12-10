"""Tests for WP3.4 LayerNorm and GLU Alternatives: variants, BatchNorm folding, op accounting, and queue."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import (  # noqa: E402
    LearnedAffineScale,
    MaskedBatchNorm1d,
    VariableDtSpikingSSM,
)
from scripts.phase4_1.run_wp3_4_layernorm_glu import (  # noqa: E402
    BASELINE_AUDIT_PATH,
    QUEUE_PATH,
    build_execution_queue,
    build_operation_accounting,
    count_inference_operations,
    run_baseline_audit,
)


def _dummy_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    x = torch.randn(4, 16, 700)
    lengths = torch.tensor([16, 12, 10, 8], dtype=torch.long)
    ts = torch.cumsum(torch.full((4, 16), 5000.0, dtype=torch.float64), dim=1)
    return x, lengths, ts


def test_a1_norm_free_learned_scaling_gradients_and_qat() -> None:
    m = VariableDtSpikingSSM(
        input_dim=700,
        d_model=128,
        num_classes=20,
        state_dim=64,
        num_layers=2,
        discretization="dirac",
        qat_enabled=True,
        norm_mode="learned_scale",
        glu_mode="glu",
    )
    assert all(isinstance(n, LearnedAffineScale) for n in m.norms)
    assert not any(isinstance(n, nn.LayerNorm) for n in m.norms)
    x, lengths, ts = _dummy_inputs()
    out = m(x, lengths=lengths, timestamps_us=ts)
    assert out.shape == (4, 20)
    out.sum().backward()
    for n in m.norms:
        assert n.weight.grad is not None and n.weight.grad.abs().sum().item() > 0.0
        assert n.bias.grad is not None and n.bias.grad.abs().sum().item() > 0.0


def test_a2_folded_batchnorm_training_and_inference_parity() -> None:
    m = VariableDtSpikingSSM(
        input_dim=700,
        d_model=128,
        num_classes=20,
        state_dim=64,
        num_layers=2,
        discretization="dirac",
        qat_enabled=True,
        norm_mode="folded_batchnorm",
        glu_mode="glu",
    )
    assert all(isinstance(n, MaskedBatchNorm1d) for n in m.norms)
    x, lengths, ts = _dummy_inputs()
    m.train()
    for _ in range(3):
        out = m(x, lengths=lengths, timestamps_us=ts)
        out.sum().backward()
        m.zero_grad(set_to_none=True)

    m.eval()
    with torch.no_grad():
        unfurled = m(x, lengths=lengths, timestamps_us=ts)
        folded = m.fold_batchnorm_for_inference()
        assert not any(isinstance(n, MaskedBatchNorm1d) for n in folded.norms)
        assert all(isinstance(n, LearnedAffineScale) for n in folded.norms)
        folded_out = folded(x, lengths=lengths, timestamps_us=ts)
        assert torch.allclose(unfurled, folded_out, atol=1e-5)


def test_a3_hard_sigmoid_and_a4_relu_variants() -> None:
    x, lengths, ts = _dummy_inputs()
    for gmode in ("hard_sigmoid", "relu"):
        m = VariableDtSpikingSSM(
            input_dim=700,
            d_model=128,
            num_classes=20,
            state_dim=64,
            num_layers=2,
            discretization="dirac",
            qat_enabled=True,
            norm_mode="layernorm",
            glu_mode=gmode,
        )
        for blk in m.blocks:
            assert not any(isinstance(sub, nn.GLU) for sub in blk.output_linear.modules())
        out = m(x, lengths=lengths, timestamps_us=ts)
        assert out.shape == (4, 20)
        out.sum().backward()


def test_operation_accounting_consistency() -> None:
    b0 = count_inference_operations("layernorm", "glu")
    a1 = count_inference_operations("learned_scale", "glu")
    a2 = count_inference_operations("folded_batchnorm", "glu")
    a3 = count_inference_operations("layernorm", "hard_sigmoid")
    a4 = count_inference_operations("layernorm", "relu")

    assert b0["training_only_ops_excluded"] is True
    assert a1["off_neurocore_ops_per_token"] < b0["off_neurocore_ops_per_token"]
    assert a2["off_neurocore_ops_per_token"] == a1["off_neurocore_ops_per_token"]
    assert a3["off_neurocore_ops_per_token"] < b0["off_neurocore_ops_per_token"]
    assert a4["off_neurocore_ops_per_token"] < a3["off_neurocore_ops_per_token"]
    assert a1["norm_rsqrt_calls_per_token"] == 0
    assert a3["gating_exp_calls_per_token"] == 0
    assert a4["gating_exp_calls_per_token"] == 0


def test_wp3_4_queue_and_historical_2747_audit() -> None:
    audit = run_baseline_audit()
    assert BASELINE_AUDIT_PATH.is_file()
    assert audit["historical_static_affine_folded_result"] is not None
    assert abs(float(audit["historical_static_affine_folded_result"]["accuracy"]) - 0.2747) < 1e-3

    inv = build_operation_accounting()
    assert len(inv) == 5

    q = build_execution_queue()
    assert QUEUE_PATH.is_file()
    assert q["total_jobs"] == 15
    assert len({j["experiment_id"] for j in q["jobs"]}) == 15
    assert json.loads(QUEUE_PATH.read_text(encoding="utf-8"))["total_jobs"] == 15


def test_wp3_4_completed_results_pareto_and_manifest() -> None:
    import csv

    from scripts.phase4_1.run_wp3_4_layernorm_glu import WP3_4_ROOT

    comp_path = WP3_4_ROOT / "comparisons" / "wp3_4_comparison.csv"
    pareto_path = WP3_4_ROOT / "comparisons" / "pareto_frontier.csv"
    manifest_path = WP3_4_ROOT / "manifest.json"
    report_path = WP3_4_ROOT / "reports" / "wp3_4_completion_report.md"

    assert comp_path.is_file()
    assert pareto_path.is_file()
    assert manifest_path.is_file()
    assert report_path.is_file()

    with comp_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    by_id = {r["variant_id"]: r for r in rows}
    assert set(by_id.keys()) == {"B0", "A1", "A2", "A3", "A4"}
    assert float(by_id["A2"]["mean_acc"]) > 0.80
    for r in rows:
        assert int(r["valid_n"]) == 3

    with pareto_path.open("r", encoding="utf-8") as f:
        pareto_rows = list(csv.DictReader(f))
    assert {r["variant_id"] for r in pareto_rows} == {"A1", "A4"}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["work_package"] == "WP3.4"
    assert len(manifest["variants_summary"]) == 5
    assert sum(int(v["valid_n"]) for v in manifest["variants_summary"]) == 15

    for plot_name in (
        "accuracy_delta_by_variant.png",
        "accuracy_vs_off_neurocore_ops.png",
        "operation_breakdown.png",
    ):
        assert (WP3_4_ROOT / "plots" / plot_name).is_file()
