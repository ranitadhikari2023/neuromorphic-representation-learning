"""WP4.5 / HV-10 Long-Sequence Stress Test (SHD K=128 & Numerical Drift Test (Synthetic) K=512) + HV-12 Archive Gate Check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    load_and_verify_checkpoint,
)
from neuromorphic_learning.evaluation.phase4.decay_approximations import DecayApproximationConfig  # noqa: E402
from neuromorphic_learning.evaluation.phase4.fixed_point import (  # noqa: E402
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
)
from neuromorphic_learning.evaluation.phase4.numerical_fidelity import compute_fidelity_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402
from neuromorphic_learning.models.spiking_ssm.dt_discretization import (  # noqa: E402
    compute_discretization_factors,
    parameterize_stable_eigenvalues,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (  # noqa: E402
    apply_padding_state_freeze,
    extract_inter_token_intervals,
    variable_dt_sequential_recurrence,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HV-10 long-sequence stress tests and HV-12 gate check.")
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
    val_loader = torch.utils.data.DataLoader(
        raw_dm.val_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        raw_dm.test_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )

    # 1. Real SHD K=128 Workload (using Phase 3 K=128 checkpoint)
    k128_ckpt = Path("results/phase-3/raw/wp2_shd/sigma_delta_k128/variable_dt_spiking_ssm/seed_42/checkpoints/best_model.pt")
    m128, tok128, ver128 = load_and_verify_checkpoint(k128_ckpt, expected_budget=128, expected_graded_bits=None)
    m128.eval().cpu()
    tok128.eval().cpu()

    cal_128 = []
    for idx_v, vb in enumerate(val_loader):
        if idx_v >= 6:
            break
        tv = tok128(vb, max_tokens=256)
        cal_128.append((tv.tokens, tv.token_lengths.clamp(min=1, max=max(1, int(tv.tokens.shape[1]))), tv.token_timestamps_us))
    cal_stats_128 = calibrate_fixed_point_scales(m128, cal_128)

    fp_l_128, y_128, tok_128_batches = [], [], []
    with torch.no_grad():
        for tb in test_loader:
            tt = tok128(tb, max_tokens=256)
            safe_l = tt.token_lengths.clamp(min=1, max=max(1, int(tt.tokens.shape[1])))
            fp_l_128.append(m128(tt.tokens, lengths=safe_l, timestamps_us=tt.token_timestamps_us).numpy())
            y_128.append(tb.targets.numpy())
            tok_128_batches.append((tt.tokens.numpy(), safe_l.numpy(), tt.token_timestamps_us.numpy()))
    fp_logits_128 = np.concatenate(fp_l_128, axis=0)
    y_true_128 = np.concatenate(y_128, axis=0)

    k128_evals: dict[str, Any] = {}
    for pname, contract in (
        ("spinnaker2_int16", PlatformPrecisionContract.spinnaker2_int16()),
        ("loihi2_24bit", PlatformPrecisionContract.loihi2_24bit()),
    ):
        fx = FixedPointVariableDtSpikingSSM(
            fp32_model=m128,
            contract=contract,
            decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16),
            calibration=cal_stats_128,
        )
        fx_l, sat_tot, max_a = [], 0, 0.0
        for t_a, l_a, ts_a in tok_128_batches:
            res = fx.forward_numpy(t_a, l_a, ts_a)
            fx_l.append(res["logits"])
            sat_tot += int(res["saturation_events"])
            max_a = max(max_a, float(res["max_a_bar_abs"]))
        fid = compute_fidelity_metrics(
            y_true=y_true_128, fp32_logits=fp_logits_128, test_logits=np.concatenate(fx_l, axis=0)
        )
        k128_evals[pname] = {
            "fidelity": fid,
            "saturation_events": sat_tot,
            "max_a_bar_abs": max_a,
            "contraction_satisfied": bool(max_a <= 1.0 + 1e-6),
        }

    # 2. Numerical Drift Test (Synthetic) at K=512 (explicitly tagged synthetic; NOT real-data task evidence)
    arch01_ckpt = Path("results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/checkpoints/best_model.pt")
    m512, _, _ = load_and_verify_checkpoint(arch01_ckpt, expected_budget=64, expected_graded_bits=8)
    m512.eval().cpu()

    rng = np.random.default_rng(42)
    bs_syn, k_syn = 16, 512
    x_syn = torch.from_numpy((rng.random((bs_syn, k_syn, 700)) > 0.96).astype(np.float32) * rng.uniform(0.2, 1.5, (bs_syn, k_syn, 700)).astype(np.float32))
    dts_syn = rng.uniform(500.0, 25000.0, size=(bs_syn, k_syn))
    ts_syn = torch.from_numpy(np.cumsum(dts_syn, axis=1).astype(np.float64))
    len_syn = torch.full((bs_syn,), k_syn, dtype=torch.long)

    cal_512 = calibrate_fixed_point_scales(m512, [(x_syn[:4], len_syn[:4], ts_syn[:4])])
    with torch.no_grad():
        dt_syn = extract_inter_token_intervals(
            timestamps_us=ts_syn, token_lengths=len_syn, batch_size=bs_syn, seq_len=k_syn, device=torch.device("cpu")
        )
        fp_h = m512.encoder(x_syn)
        fp_z0 = m512.norms[0](fp_h)
        blk0 = m512.blocks[0]
        lam0 = parameterize_stable_eigenvalues(blk0.log_lambda_neg_real, blk0.lambda_imag)
        dt_sc0 = torch.exp(blk0.log_dt.float()).clamp(min=1e-4, max=100.0)
        a_b0, b_s0 = compute_discretization_factors(lam0, dt_syn.delta_t_norm.unsqueeze(-1) * dt_sc0.view(1, 1, -1), method=blk0.discretization)
        bu0 = b_s0 * torch.einsum("bkh,ph->bkp", fp_z0.float().to(torch.complex64), torch.complex(blk0.B_real.float(), blk0.B_imag.float()))
        ab0, bu0 = apply_padding_state_freeze(a_b0, bu0, dt_syn.valid_mask)
        fp_states_512 = variable_dt_sequential_recurrence(ab0, bu0).numpy()
        fp_logits_512 = m512(x_syn, lengths=len_syn, timestamps_us=ts_syn).numpy()

    k512_stress: dict[str, Any] = {}
    for pname, contract in (
        ("spinnaker2_int16", PlatformPrecisionContract.spinnaker2_int16()),
        ("loihi2_24bit", PlatformPrecisionContract.loihi2_24bit()),
    ):
        fx512 = FixedPointVariableDtSpikingSSM(
            fp32_model=m512,
            contract=contract,
            decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16),
            calibration=cal_512,
        )
        out512 = fx512.forward_numpy(x_syn.numpy(), len_syn.numpy(), ts_syn.numpy(), capture_traces=True)
        fx_states = out512["layer_state_traces"][0]
        # Track relative state drift at k = 64, 128, 256, 512
        drift_by_k = {}
        for k_mark in (64, 128, 256, 512):
            num = float(np.linalg.norm(fx_states[:, :k_mark, :] - fp_states_512[:, :k_mark, :]))
            den = max(float(np.linalg.norm(fp_states_512[:, :k_mark, :])), 1e-12)
            drift_by_k[f"k_{k_mark}_rel_l2"] = num / den
        k512_stress[pname] = {
            "test_label": "Numerical Drift Test (Synthetic)",
            "is_synthetic_stress_test": True,
            "seq_len": k_syn,
            "num_samples": bs_syn,
            "state_drift_by_horizon": drift_by_k,
            "logit_mae": float(np.mean(np.abs(out512["logits"] - fp_logits_512))),
            "logit_cosine_sim": float(
                np.mean(
                    np.sum(out512["logits"] * fp_logits_512, axis=-1)
                    / np.maximum(np.linalg.norm(out512["logits"], axis=-1) * np.linalg.norm(fp_logits_512, axis=-1), 1e-12)
                )
            ),
            "saturation_events": int(out512["saturation_events"]),
            "contraction_satisfied": bool(out512["contraction_satisfied"]),
        }

    # 3. HV-12 Cross-Modal Gate Check (strictly honest archive verification)
    ssc_ok = all((Path("data/raw/SSC") / f).is_file() for f in ("ssc_train.h5", "ssc_valid.h5", "ssc_test.h5"))
    dvs_ok = Path("data/raw/DVSGesture").exists() and any(Path("data/raw/DVSGesture").iterdir())
    hv12_status = {
        "experiment_id": "HV-12",
        "status": "READY" if (ssc_ok or dvs_ok) else "BLOCKED_MISSING_ARCHIVE",
        "ssc_archive_present": ssc_ok,
        "dvs128_archive_present": dvs_ok,
        "checkpoints_available": False,
        "note": "No cross-modal hardware results fabricated on synthetic data; blocked until raw SSC/DVS128 archives and full-dataset checkpoints exist.",
    }

    report = {
        "experiments": ["HV-10", "HV-12"],
        "hv10_shd_k128_stress": {
            "checkpoint_sha256": ver128["checkpoint_sha256"],
            "num_samples": int(y_true_128.size),
            "results": k128_evals,
        },
        "hv10_synthetic_k512_stress": k512_stress,
        "hv12_cross_modal_status": hv12_status,
        "provenance": build_phase4_provenance(
            experiment_id="HV-10",
            architecture_id="ARCH-01 / K128",
            repo_root=_REPO_ROOT,
        ),
    }
    out_p = out_dir / "hv10_hv12_stress_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
