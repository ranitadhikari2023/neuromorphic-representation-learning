"""WP4.2 / Stage B (HV-03, HV-06, HV-07): Fixed-Point Conversion, Decay LUTs, and Causal Δt Validation."""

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
from neuromorphic_learning.evaluation.phase4.decay_approximations import (  # noqa: E402
    SUPPORTED_DECAY_METHODS,
    DecayApproximationConfig,
    benchmark_decay_methods,
)
from neuromorphic_learning.evaluation.phase4.fixed_point import (  # noqa: E402
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
)
from neuromorphic_learning.evaluation.phase4.numerical_fidelity import compute_fidelity_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402
from neuromorphic_learning.models.spiking_ssm.dt_discretization import (  # noqa: E402
    parameterize_stable_eigenvalues,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage B fixed-point conversion and decay LUT validation.")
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

    models_spec = [
        (
            "ARCH-01",
            Path("results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/checkpoints/best_model.pt"),
            Path("results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/fp32_reference/shd_diag32_fp32_traces.npz"),
            Path("results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_42/fp32_reference/shd_test_fp32_reference.npz"),
            8,
        ),
        (
            "ARCH-01-ZOH",
            Path("results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit/seed_42/checkpoints/best_model.pt"),
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-01-ZOH/seed_42/shd_diag32_fp32_traces.npz"),
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-01-ZOH/seed_42/shd_test_fp32_reference.npz"),
            8,
        ),
        (
            "ARCH-02",
            Path("results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_42/checkpoints/best_model.pt"),
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-02/seed_42/shd_diag32_fp32_traces.npz"),
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-02/seed_42/shd_test_fp32_reference.npz"),
            None,
        ),
    ]

    val_loader = torch.utils.data.DataLoader(
        raw_dm.val_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        raw_dm.test_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
    )

    fidelity_results: list[dict[str, Any]] = []
    decay_benchmark_rows: list[dict[str, Any]] = []
    non_spiking_ops_ablation: list[dict[str, Any]] = []
    causal_hv07_rows: list[dict[str, Any]] = []

    for arch_id, ckpt_p, diag_npz_p, full_ref_npz_p, graded_bits in models_spec:
        model, tokenizer, ver = load_and_verify_checkpoint(
            ckpt_p, expected_budget=64, expected_graded_bits=graded_bits
        )
        model.eval().cpu()
        tokenizer.eval().cpu()

        # Pre-extract train/val calibration tokens (never test split)
        cal_batches = []
        for vb in val_loader:
            tok_v = tokenizer(vb, max_tokens=256)
            cal_batches.append(
                (
                    tok_v.tokens,
                    tok_v.token_lengths.clamp(min=1, max=max(1, int(tok_v.tokens.shape[1]))),
                    tok_v.token_timestamps_us,
                )
            )
        cal_stats = calibrate_fixed_point_scales(model, cal_batches)

        # Load canonical 32-sample and 2,264-sample FP32 references
        diag_ref = np.load(diag_npz_p)
        full_ref = np.load(full_ref_npz_p)
        fp32_states = [diag_ref["layer_0_states"], diag_ref["layer_1_states"]]
        valid_mask_32 = (
            np.arange(diag_ref["tokens"].shape[1])[None, :] < diag_ref["lengths"][:, None]
        )

        # Extract all 2,264 SHD test tokens once for exact matched-input evaluation
        test_tok_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for tb in test_loader:
            tok_t = tokenizer(tb, max_tokens=256)
            safe_l = tok_t.token_lengths.clamp(min=1, max=max(1, int(tok_t.tokens.shape[1])))
            test_tok_batches.append(
                (tok_t.tokens.numpy(), safe_l.numpy(), tok_t.token_timestamps_us.numpy())
            )

        contracts = [
            PlatformPrecisionContract.spinnaker2_int16(),
            PlatformPrecisionContract.loihi2_24bit(),
            PlatformPrecisionContract.int16_uniform_reference(),
            PlatformPrecisionContract.int8_uniform_control(),
        ]
        for contract in contracts:
            decay_cfg = DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=contract.decay_bits)
            fx = FixedPointVariableDtSpikingSSM(
                fp32_model=model, contract=contract, decay_cfg=decay_cfg, calibration=cal_stats
            )
            diag_out = fx.forward_numpy(
                diag_ref["tokens"], diag_ref["lengths"], diag_ref["timestamps_us"], capture_traces=True
            )
            diag_fid = compute_fidelity_metrics(
                y_true=diag_ref["targets"],
                fp32_logits=diag_ref["logits"],
                test_logits=diag_out["logits"],
                fp32_states=fp32_states,
                test_states=diag_out["layer_state_traces"],
                valid_mask=valid_mask_32,
            )

            # Full 2,264-sample SHD test evaluation
            all_fx_logits = []
            sat_full = 0
            max_a_bar = 0.0
            for t_arr, l_arr, ts_arr in test_tok_batches:
                res_b = fx.forward_numpy(t_arr, l_arr, ts_arr)
                all_fx_logits.append(res_b["logits"])
                sat_full += int(res_b["saturation_events"])
                max_a_bar = max(max_a_bar, float(res_b["max_a_bar_abs"]))
            fx_logits_full = np.concatenate(all_fx_logits, axis=0)
            full_fid = compute_fidelity_metrics(
                y_true=full_ref["targets"],
                fp32_logits=full_ref["logits"],
                test_logits=fx_logits_full,
            )

            mean_sqnr = float(np.mean([w["sqnr_db"] for w in fx.weight_quant_report]))
            max_w_err = float(np.max([w["max_abs_err"] for w in fx.weight_quant_report]))
            fidelity_results.append(
                {
                    "architecture_id": arch_id,
                    "contract": contract.name,
                    "platform": contract.platform,
                    "weight_bits": contract.weight_bits,
                    "state_bits": contract.state_bits,
                    "decay_bits": contract.decay_bits,
                    "mean_weight_sqnr_db": mean_sqnr,
                    "max_weight_abs_err": max_w_err,
                    "max_a_bar_abs": max_a_bar,
                    "contraction_satisfied": bool(max_a_bar <= 1.0 + 1e-6),
                    "saturation_events_full_test": sat_full,
                    "diag32_fidelity": diag_fid,
                    "full_2264_fidelity": full_fid,
                }
            )
            print(
                f"[HV-03/06] {arch_id} | {contract.name} | full_acc={full_fid['target_accuracy']:.4f} "
                f"(ret={full_fid['retention_pct']:.2f}%, d={full_fid['delta_accuracy_pp']:+.2f}pp) | "
                f"state_L2={diag_fid['state_relative_l2_error_mean']:.4f} | sat={sat_full}",
                flush=True,
            )

        # For primary ARCH-01: benchmark all 5 decay methods x LUT sizes, non-spiking op ablations, and HV-07 causal interventions
        if arch_id == "ARCH-01":
            blk0 = model.blocks[0]
            lam = parameterize_stable_eigenvalues(blk0.log_lambda_neg_real, blk0.lambda_imag)
            dt_sc = torch.exp(blk0.log_dt.float()).clamp(min=1e-4, max=100.0).detach().numpy()
            sample_dts = full_ref["delta_t_us_concat"][:2048]
            decay_benchmark_rows = benchmark_decay_methods(
                lam.real.detach().numpy(),
                lam.imag.detach().numpy(),
                dt_sc,
                sample_dts,
                methods=SUPPORTED_DECAY_METHODS,
                lut_sizes=(64, 128, 256, 512),
                quantize_bits=16,
                timing_reps=30,
            )

            # Decay method impact on full 2,264 SHD accuracy + HV-07 causal interventions
            for method, l_sz in (
                ("direct_exp", 0),
                ("uniform_lut", 256),
                ("log1p_lut", 64),
                ("log1p_lut", 128),
                ("log1p_lut", 256),
                ("log1p_lut", 512),
                ("pwl", 128),
                ("radix2_shift", 0),
            ):
                d_cfg = DecayApproximationConfig(method=method, lut_size=max(4, l_sz), quantize_bits=16)
                fx_d = FixedPointVariableDtSpikingSSM(
                    fp32_model=model,
                    contract=PlatformPrecisionContract.spinnaker2_int16(),
                    decay_cfg=d_cfg,
                    calibration=cal_stats,
                )
                for dt_mode in ("true_delta_t", "shuffled_delta_t", "uniform_reference"):
                    if method not in ("direct_exp", "log1p_lut") and dt_mode != "true_delta_t":
                        continue
                    if method == "log1p_lut" and l_sz != 256 and dt_mode != "true_delta_t":
                        continue
                    lgs = []
                    for t_arr, l_arr, ts_arr in test_tok_batches:
                        lgs.append(fx_d.forward_numpy(t_arr, l_arr, ts_arr, delta_t_mode=dt_mode)["logits"])
                    fid = compute_fidelity_metrics(
                        y_true=full_ref["targets"],
                        fp32_logits=full_ref["logits"],
                        test_logits=np.concatenate(lgs, axis=0),
                    )
                    causal_hv07_rows.append(
                        {
                            "decay_method": method,
                            "lut_size": l_sz,
                            "delta_t_mode": dt_mode,
                            "accuracy": fid["target_accuracy"],
                            "delta_acc_vs_fp32_pp": fid["delta_accuracy_pp"],
                            "retention_pct": fid["retention_pct"],
                        }
                    )

            # Non-spiking ops ablation (LayerNorm + GLU variants)
            for ln_m in ("fp32_offload", "fixed_point_int32", "static_affine_folded"):
                for glu_m in ("fp32_offload", "lut_256", "pwl_16seg"):
                    if ln_m == "static_affine_folded" and glu_m != "lut_256":
                        continue
                    c_ab = PlatformPrecisionContract(
                        name=f"ablation_{ln_m}_{glu_m}",
                        platform="ablation",
                        weight_bits=8,
                        state_bits=16,
                        decay_bits=16,
                        accumulator_bits=32,
                        graded_payload_bits=8,
                        layernorm_mode=ln_m,
                        glu_sigmoid_mode=glu_m,
                    )
                    fx_ab = FixedPointVariableDtSpikingSSM(
                        fp32_model=model,
                        contract=c_ab,
                        decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16),
                        calibration=cal_stats,
                    )
                    lgs = []
                    for t_arr, l_arr, ts_arr in test_tok_batches:
                        lgs.append(fx_ab.forward_numpy(t_arr, l_arr, ts_arr)["logits"])
                    fid = compute_fidelity_metrics(
                        y_true=full_ref["targets"],
                        fp32_logits=full_ref["logits"],
                        test_logits=np.concatenate(lgs, axis=0),
                    )
                    non_spiking_ops_ablation.append(
                        {
                            "layernorm_mode": ln_m,
                            "glu_sigmoid_mode": glu_m,
                            "accuracy": fid["target_accuracy"],
                            "delta_acc_vs_fp32_pp": fid["delta_accuracy_pp"],
                            "retention_pct": fid["retention_pct"],
                            "prediction_agreement_pct": fid["prediction_agreement_pct"],
                        }
                    )

    # Gate P4-HV2 summary metrics (excluding negative INT8 uniform control from min retention check)
    valid_contracts = [
        r for r in fidelity_results if r["contract"] != "int8_uniform_negative_control"
    ]
    min_ret = min(r["full_2264_fidelity"]["retention_pct"] for r in valid_contracts)
    max_a = max(r["max_a_bar_abs"] for r in fidelity_results)
    primary_sp2 = next(
        r
        for r in fidelity_results
        if r["architecture_id"] == "ARCH-01" and r["contract"] == "spinnaker2_int8w_int16s"
    )
    primary_l2 = next(
        r
        for r in fidelity_results
        if r["architecture_id"] == "ARCH-01" and r["contract"] == "loihi2_int8w_24bit"
    )

    report = {
        "experiments": ["HV-03", "HV-06", "HV-07"],
        "gate_p4_hv2_summary": {
            "min_retention_pct_passing_contracts": float(min_ret),
            "max_a_bar_abs": float(max_a),
            "primary_spinnaker2_delta_acc_pp": float(primary_sp2["full_2264_fidelity"]["delta_accuracy_pp"]),
            "primary_loihi2_delta_acc_pp": float(primary_l2["full_2264_fidelity"]["delta_accuracy_pp"]),
        },
        "precision_fidelity_chain": fidelity_results,
        "decay_approximation_microbench": decay_benchmark_rows,
        "hv07_end_to_end_decay_and_causal": causal_hv07_rows,
        "non_spiking_ops_ablation": non_spiking_ops_ablation,
        "provenance": build_phase4_provenance(
            experiment_id="HV-03",
            architecture_id="ARCH-01",
            precision_contract="INT8w/INT16s (SpiNNaker2) & INT8w/24-bit (Loihi 2)",
            repo_root=_REPO_ROOT,
        ),
    }

    out_p = out_dir / "stage_b_fidelity_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
