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
    FixedPointTimeConditionedS5,
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
    calibrate_time_conditioned_s5_scales,
)
from neuromorphic_learning.evaluation.phase4.numerical_fidelity import compute_fidelity_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402
from neuromorphic_learning.models.ann.time_conditioned_s5 import TimeConditionedS5  # noqa: E402
from neuromorphic_learning.models.spiking_ssm.dt_discretization import (  # noqa: E402
    compute_discretization_factors,
    parameterize_stable_eigenvalues,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (  # noqa: E402
    apply_padding_state_freeze,
    extract_inter_token_intervals,
    variable_dt_sequential_recurrence,
)


@torch.no_grad()
def _collect_tcs5_fp32_references(
    model: TimeConditionedS5,
    tokenizer: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader[Any],
    *,
    diag_count: int = 32,
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Compute full 2,264-sample and 32-sample diagnostic FP32 references for TimeConditionedS5."""
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    test_tok_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    all_dt_us: list[np.ndarray] = []

    diag_tokens: list[np.ndarray] = []
    diag_lengths: list[int] = []
    diag_ts: list[np.ndarray] = []
    diag_targets: list[int] = []
    diag_logits: list[np.ndarray] = []
    diag_states: list[list[np.ndarray]] = [[] for _ in model.blocks]
    collected = 0

    for tb in test_loader:
        tok_t = tokenizer(tb, max_tokens=256)
        safe_l = tok_t.token_lengths.clamp(min=1, max=max(1, int(tok_t.tokens.shape[1])))
        dt_info = extract_inter_token_intervals(
            timestamps_us=tok_t.token_timestamps_us,
            token_lengths=safe_l,
            batch_size=int(tok_t.tokens.shape[0]),
            seq_len=int(tok_t.tokens.shape[1]),
            device=tok_t.tokens.device,
            initial_dt_mode=model.initial_dt_mode,
            reference_dt_sec=model.reference_dt_sec,
            delta_t_mode="true_delta_t",
        )
        out = model.forward_with_stats(
            tok_t.tokens,
            lengths=safe_l,
            timestamps_us=tok_t.token_timestamps_us,
            durations_us=tok_t.sample_durations_us,
        )
        logits_np = out.logits.detach().cpu().numpy()
        targets_np = tb.targets.detach().cpu().numpy()
        all_logits.append(logits_np)
        all_targets.append(targets_np)
        test_tok_batches.append((tok_t.tokens.numpy(), safe_l.numpy(), tok_t.token_timestamps_us.numpy()))

        dt_np = dt_info.delta_t_us.detach().cpu().numpy()
        lens_np = safe_l.detach().cpu().numpy()
        for i in range(int(tok_t.tokens.shape[0])):
            all_dt_us.append(dt_np[i, : int(lens_np[i])])

        if collected < diag_count:
            take = min(diag_count - collected, int(tok_t.tokens.shape[0]))
            tok_sub = tok_t.tokens[:take]
            len_sub = safe_l[:take]
            ts_sub = tok_t.token_timestamps_us[:take]
            dt_sub = extract_inter_token_intervals(
                timestamps_us=ts_sub,
                token_lengths=len_sub,
                batch_size=take,
                seq_len=int(tok_sub.shape[1]),
                device=tok_sub.device,
                initial_dt_mode=model.initial_dt_mode,
                reference_dt_sec=model.reference_dt_sec,
                delta_t_mode="true_delta_t",
            )
            h = model.encoder(tok_sub) * dt_sub.valid_mask.unsqueeze(-1).to(tok_sub.dtype)
            for l_idx, blk in enumerate(model.blocks):
                z = blk.norm(h)
                ssm = blk.ssm
                lam = parameterize_stable_eigenvalues(ssm.log_lambda_neg_real, ssm.lambda_imag)
                dt_sc = torch.exp(ssm.log_dt.float()).clamp(min=1e-4, max=100.0)
                dt_eff = dt_sub.delta_t_norm.unsqueeze(-1) * dt_sc.view(1, 1, -1)
                a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=ssm.discretization)
                b_mat = torch.complex(ssm.B_real.float(), ssm.B_imag.float())
                bu = b_scale * torch.einsum("bkh,ph->bkp", z.float().to(torch.complex64), b_mat)
                a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, bu, dt_sub.valid_mask)
                states = variable_dt_sequential_recurrence(a_bar_f, b_u_f)
                diag_states[l_idx].append(states.detach().cpu().numpy())
                h = blk(h, dt_sub)
            diag_tokens.append(tok_sub.detach().cpu().numpy())
            diag_lengths.extend(len_sub.detach().cpu().tolist())
            diag_ts.append(ts_sub.detach().cpu().numpy())
            diag_targets.extend(targets_np[:take].tolist())
            diag_logits.append(logits_np[:take])
            collected += take

    diag_k_max = max(arr.shape[1] for arr in diag_tokens)
    d_tok_pad = np.zeros((collected, diag_k_max, diag_tokens[0].shape[2]), dtype=np.float32)
    d_ts_pad = np.zeros((collected, diag_k_max), dtype=np.float64)
    off = 0
    for arr_t, arr_ts in zip(diag_tokens, diag_ts, strict=True):
        b_n, k_n, _ = arr_t.shape
        d_tok_pad[off : off + b_n, :k_n] = arr_t
        d_ts_pad[off : off + b_n, :k_n] = arr_ts
        off += b_n

    diag_ref: dict[str, Any] = {
        "tokens": d_tok_pad,
        "lengths": np.array(diag_lengths, dtype=np.int64),
        "timestamps_us": d_ts_pad,
        "targets": np.array(diag_targets, dtype=np.int64),
        "logits": np.concatenate(diag_logits, axis=0),
    }
    for l_idx, st_chunks in enumerate(diag_states):
        st_pad = np.zeros((collected, diag_k_max, st_chunks[0].shape[2]), dtype=np.complex64)
        off_s = 0
        for st_a in st_chunks:
            b_n, k_n, _ = st_a.shape
            st_pad[off_s : off_s + b_n, :k_n] = st_a
            off_s += b_n
        diag_ref[f"layer_{l_idx}_states"] = st_pad

    full_ref = {
        "targets": np.concatenate(all_targets, axis=0),
        "logits": np.concatenate(all_logits, axis=0),
        "delta_t_us_concat": np.concatenate(all_dt_us, axis=0),
    }
    return diag_ref, full_ref, test_tok_batches


def run_stage_b_evaluation(
    *,
    out_dir: Path = Path("results/phase-4/aggregated"),
    archs: list[str] | None = None,
    seed: int = 42,
    report_filename: str = "stage_b_fidelity_report.json",
) -> dict[str, Any]:
    """Run Stage B fixed-point conversion, decay LUT, and non-spiking op validation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = set(archs or ["ARCH-01", "ARCH-01-ZOH", "ARCH-02"])

    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )

    models_spec: list[tuple[str, Path, Path | None, Path | None, int | None]] = [
        (
            "ARCH-01",
            Path(f"results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_{seed}/checkpoints/best_model.pt"),
            Path(f"results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_{seed}/fp32_reference/shd_diag32_fp32_traces.npz")
            if seed == 42
            else None,
            Path(f"results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_{seed}/fp32_reference/shd_test_fp32_reference.npz")
            if seed == 42
            else None,
            8,
        ),
        (
            "ARCH-01-ZOH",
            Path(f"results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit/seed_{seed}/checkpoints/best_model.pt"),
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-01-ZOH/seed_42/shd_diag32_fp32_traces.npz")
            if seed == 42
            else None,
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-01-ZOH/seed_42/shd_test_fp32_reference.npz")
            if seed == 42
            else None,
            8,
        ),
        (
            "ARCH-02",
            Path(f"results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_{seed}/checkpoints/best_model.pt"),
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-02/seed_42/shd_diag32_fp32_traces.npz")
            if seed == 42
            else None,
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-02/seed_42/shd_test_fp32_reference.npz")
            if seed == 42
            else None,
            None,
        ),
        (
            "ARCH-04",
            Path(f"results/phase-3/raw/wp2_shd/sigma_delta_k64/time_conditioned_s5/seed_{seed}/checkpoints/best_model.pt"),
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-04/seed_42/shd_diag32_fp32_traces.npz")
            if seed == 42
            else None,
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-04/seed_42/shd_test_fp32_reference.npz")
            if seed == 42
            else None,
            None,
        ),
        (
            "ARCH-05",
            Path(f"results/phase-3/raw/wp2_shd/sigma_delta_k64/time_conditioned_s5/seed_{seed}/checkpoints/best_model.pt"),
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-04/seed_42/shd_diag32_fp32_traces.npz")
            if seed == 42
            else None,
            Path("results/phase-4/predeployment/comparison_fp32_references/ARCH-04/seed_42/shd_test_fp32_reference.npz")
            if seed == 42
            else None,
            None,
        ),
    ]
    models_spec = [spec for spec in models_spec if spec[0] in selected]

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
        is_tcs5 = isinstance(model, TimeConditionedS5)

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
        cal_stats = (
            calibrate_time_conditioned_s5_scales(model, cal_batches)
            if is_tcs5
            else calibrate_fixed_point_scales(model, cal_batches)
        )

        if is_tcs5 and (diag_npz_p is None or full_ref_npz_p is None or not diag_npz_p.is_file() or not full_ref_npz_p.is_file()):
            diag_ref, full_ref, test_tok_batches = _collect_tcs5_fp32_references(model, tokenizer, test_loader)
        else:
            assert diag_npz_p is not None and full_ref_npz_p is not None
            diag_ref = dict(np.load(diag_npz_p))
            full_ref = dict(np.load(full_ref_npz_p))
            test_tok_batches = []
            for tb in test_loader:
                tok_t = tokenizer(tb, max_tokens=256)
                safe_l = tok_t.token_lengths.clamp(min=1, max=max(1, int(tok_t.tokens.shape[1])))
                test_tok_batches.append(
                    (tok_t.tokens.numpy(), safe_l.numpy(), tok_t.token_timestamps_us.numpy())
                )

        fp32_states = [diag_ref["layer_0_states"], diag_ref["layer_1_states"]]
        valid_mask_32 = (
            np.arange(diag_ref["tokens"].shape[1])[None, :] < diag_ref["lengths"][:, None]
        )

        if arch_id == "ARCH-04":
            assert is_tcs5
            ref_contract = PlatformPrecisionContract(
                name="fp32_continuous_ann_reference",
                platform="host_fp32",
                weight_bits=32,
                state_bits=32,
                decay_bits=32,
                accumulator_bits=64,
                graded_payload_bits=0,
                saturating=False,
                layernorm_mode="fp32_offload",
                glu_sigmoid_mode="fp32_offload",
            )
            ref_decay = DecayApproximationConfig(method="direct_exp", lut_size=4, quantize_bits=0)
            fx_ref = FixedPointTimeConditionedS5(
                fp32_model=model,
                contract=ref_contract,
                decay_cfg=ref_decay,
                calibration=cal_stats,
                float_reference_mode=True,
            )
            diag_out = fx_ref.forward_numpy(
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
            all_ref_logits = [
                fx_ref.forward_numpy(t_arr, l_arr, ts_arr)["logits"] for t_arr, l_arr, ts_arr in test_tok_batches
            ]
            full_fid = compute_fidelity_metrics(
                y_true=full_ref["targets"],
                fp32_logits=full_ref["logits"],
                test_logits=np.concatenate(all_ref_logits, axis=0),
            )
            fidelity_results.append(
                {
                    "architecture_id": "ARCH-04",
                    "seed": seed,
                    "checkpoint_sha256": ver["checkpoint_sha256"],
                    "parameter_count": int(sum(p.numel() for p in model.parameters())),
                    "contract": ref_contract.name,
                    "platform": ref_contract.platform,
                    "implementation_classification": "REFERENCE_FP32",
                    "evidence_level": "1_reference_fp32_evaluation",
                    "spiking_neuron_reset": False,
                    "weight_bits": 32,
                    "state_bits": 32,
                    "decay_bits": 32,
                    "mean_weight_sqnr_db": float("inf"),
                    "max_weight_abs_err": 0.0,
                    "max_a_bar_abs": 1.0,
                    "contraction_satisfied": True,
                    "saturation_events_full_test": 0,
                    "diag32_fidelity": diag_fid,
                    "full_2264_fidelity": full_fid,
                }
            )
            print(
                f"[HV-03/06] ARCH-04 s{seed} | FP32_REF | full_acc={full_fid['target_accuracy']:.4f} "
                f"(ret={full_fid['retention_pct']:.2f}%, mae={full_fid['logit_mae']:.6f})",
                flush=True,
            )
            continue

        contracts = [
            PlatformPrecisionContract.spinnaker2_int16(),
            PlatformPrecisionContract.loihi2_24bit(),
            PlatformPrecisionContract.int16_uniform_reference(),
            PlatformPrecisionContract.int8_uniform_control(),
        ]
        for contract in contracts:
            decay_cfg = DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=contract.decay_bits)
            fx: FixedPointTimeConditionedS5 | FixedPointVariableDtSpikingSSM = (
                FixedPointTimeConditionedS5(
                    fp32_model=model, contract=contract, decay_cfg=decay_cfg, calibration=cal_stats
                )
                if is_tcs5
                else FixedPointVariableDtSpikingSSM(
                    fp32_model=model, contract=contract, decay_cfg=decay_cfg, calibration=cal_stats
                )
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
            entry_res: dict[str, Any] = {
                "architecture_id": arch_id,
                "seed": seed,
                "checkpoint_sha256": ver["checkpoint_sha256"],
                "parameter_count": int(sum(p.numel() for p in model.parameters())),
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
            if is_tcs5:
                assert isinstance(fx, FixedPointTimeConditionedS5)
                entry_res["implementation_classification"] = "NON_SPIKING_EMULATOR"
                entry_res["evidence_level"] = "3_software_deployment_emulation"
                entry_res["spiking_neuron_reset"] = False
                entry_res["representation_contract"] = fx.representation_contract
            fidelity_results.append(entry_res)
            print(
                f"[HV-03/06] {arch_id} s{seed} | {contract.name} | full_acc={full_fid['target_accuracy']:.4f} "
                f"(ret={full_fid['retention_pct']:.2f}%, d={full_fid['delta_accuracy_pp']:+.2f}pp) | "
                f"state_L2={diag_fid['state_relative_l2_error_mean']:.4f} | sat={sat_full}",
                flush=True,
            )

        # Decay method + causal delta_t + non-spiking ops sweeps for primary ARCH-01 or ARCH-05
        if arch_id in ("ARCH-01", "ARCH-05"):
            blk0 = model.blocks[0]
            ssm_mod = blk0.ssm if is_tcs5 else blk0
            lam = parameterize_stable_eigenvalues(ssm_mod.log_lambda_neg_real, ssm_mod.lambda_imag)  # type: ignore[arg-type]
            dt_sc = torch.exp(ssm_mod.log_dt.float()).clamp(min=1e-4, max=100.0).detach().numpy()  # type: ignore[operator]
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
                fx_d: FixedPointTimeConditionedS5 | FixedPointVariableDtSpikingSSM = (
                    FixedPointTimeConditionedS5(
                        fp32_model=model,
                        contract=PlatformPrecisionContract.spinnaker2_int16(),
                        decay_cfg=d_cfg,
                        calibration=cal_stats,
                    )
                    if is_tcs5
                    else FixedPointVariableDtSpikingSSM(
                        fp32_model=model,
                        contract=PlatformPrecisionContract.spinnaker2_int16(),
                        decay_cfg=d_cfg,
                        calibration=cal_stats,
                    )
                )
                for dt_mode in ("true_delta_t", "shuffled_delta_t", "uniform_reference"):
                    if method not in ("direct_exp", "log1p_lut") and dt_mode != "true_delta_t":
                        continue
                    if method == "log1p_lut" and l_sz != 256 and dt_mode != "true_delta_t":
                        continue
                    lgs = [fx_d.forward_numpy(t_arr, l_arr, ts_arr, delta_t_mode=dt_mode)["logits"] for t_arr, l_arr, ts_arr in test_tok_batches]
                    fid = compute_fidelity_metrics(
                        y_true=full_ref["targets"],
                        fp32_logits=full_ref["logits"],
                        test_logits=np.concatenate(lgs, axis=0),
                    )
                    causal_hv07_rows.append(
                        {
                            "architecture_id": arch_id,
                            "decay_method": method,
                            "lut_size": l_sz,
                            "delta_t_mode": dt_mode,
                            "accuracy": fid["target_accuracy"],
                            "delta_acc_vs_fp32_pp": fid["delta_accuracy_pp"],
                            "retention_pct": fid["retention_pct"],
                        }
                    )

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
                    fx_ab: FixedPointTimeConditionedS5 | FixedPointVariableDtSpikingSSM = (
                        FixedPointTimeConditionedS5(
                            fp32_model=model,
                            contract=c_ab,
                            decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16),
                            calibration=cal_stats,
                        )
                        if is_tcs5
                        else FixedPointVariableDtSpikingSSM(
                            fp32_model=model,
                            contract=c_ab,
                            decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16),
                            calibration=cal_stats,
                        )
                    )
                    lgs = [fx_ab.forward_numpy(t_arr, l_arr, ts_arr)["logits"] for t_arr, l_arr, ts_arr in test_tok_batches]
                    fid = compute_fidelity_metrics(
                        y_true=full_ref["targets"],
                        fp32_logits=full_ref["logits"],
                        test_logits=np.concatenate(lgs, axis=0),
                    )
                    non_spiking_ops_ablation.append(
                        {
                            "architecture_id": arch_id,
                            "layernorm_mode": ln_m,
                            "glu_sigmoid_mode": glu_m,
                            "accuracy": fid["target_accuracy"],
                            "delta_acc_vs_fp32_pp": fid["delta_accuracy_pp"],
                            "retention_pct": fid["retention_pct"],
                            "prediction_agreement_pct": fid["prediction_agreement_pct"],
                        }
                    )

    valid_contracts = [
        r for r in fidelity_results if r["contract"] != "int8_uniform_negative_control"
    ]
    min_ret = min(r["full_2264_fidelity"]["retention_pct"] for r in valid_contracts)
    max_a = max(r["max_a_bar_abs"] for r in fidelity_results)
    primary_arch = "ARCH-01" if any(r["architecture_id"] == "ARCH-01" for r in fidelity_results) else sorted(selected)[0]
    primary_sp2 = next(
        (r for r in fidelity_results if r["architecture_id"] == primary_arch and r["contract"] == "spinnaker2_int8w_int16s"),
        fidelity_results[0],
    )
    primary_l2 = next(
        (r for r in fidelity_results if r["architecture_id"] == primary_arch and r["contract"] == "loihi2_int8w_24bit"),
        fidelity_results[0],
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
            architecture_id=",".join(sorted(selected)),
            training_seed=seed,
            precision_contract="INT8w/INT16s (SpiNNaker2) & INT8w/24-bit (Loihi 2)",
            repo_root=_REPO_ROOT,
        ),
    }

    out_p = out_dir / report_filename
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage B fixed-point conversion and decay LUT validation.")
    parser.add_argument("--out-dir", default="results/phase-4/aggregated")
    parser.add_argument("--archs", nargs="+", default=["ARCH-01", "ARCH-01-ZOH", "ARCH-02"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-filename", default="stage_b_fidelity_report.json")
    args = parser.parse_args()
    run_stage_b_evaluation(
        out_dir=Path(args.out_dir),
        archs=list(args.archs),
        seed=int(args.seed),
        report_filename=str(args.report_filename),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
