"""WP4.4 / Stage C & D (HV-04, HV-05): Full-Model Multi-Core Mapping & 2,264-Sample Validation."""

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
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    load_and_verify_checkpoint,
)
from neuromorphic_learning.evaluation.phase4.decay_approximations import DecayApproximationConfig  # noqa: E402
from neuromorphic_learning.evaluation.phase4.fixed_point import (  # noqa: E402
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
)
from neuromorphic_learning.evaluation.phase4.memory_estimator import (  # noqa: E402
    estimate_detailed_hardware_memory,
)
from neuromorphic_learning.evaluation.phase4.numerical_fidelity import compute_fidelity_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.partitioning import (  # noqa: E402
    partition_for_loihi2,
    partition_for_spinnaker2,
)
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage C/D full K=64 deployment validation (HV-04, HV-05).")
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

    specs = [
        (
            "ARCH-01",
            "results/phase-4/predeployment/arch01_dirac_graded8b_qat/seed_{seed}/checkpoints/best_model.pt",
            8,
            [42, 43, 44],
        ),
        (
            "ARCH-01-ZOH",
            "results/phase-3/raw/wp2_shd/graded_sd_8b_k64/variable_dt_spiking_ssm_graded_8bit/seed_{seed}/checkpoints/best_model.pt",
            8,
            [42, 43, 44],
        ),
        (
            "ARCH-02",
            "results/phase-3/raw/wp3_ablations/discretization/k64_dirac/seed_{seed}/checkpoints/best_model.pt",
            None,
            [42, 43, 44],
        ),
        (
            "ARCH-02-ZOH-QAT",
            "results/phase-3/raw/wp3_ablations/qat/k64_int8w_int16s/seed_{seed}/checkpoints/best_model.pt",
            None,
            [42, 43, 44],
        ),
    ]

    full_runs: list[dict[str, Any]] = []

    for arch_id, tmpl, graded_bits, seeds in specs:
        for seed in seeds:
            ckpt_p = Path(tmpl.format(seed=seed))
            model, tokenizer, ver = load_and_verify_checkpoint(
                ckpt_p, expected_budget=64, expected_graded_bits=graded_bits
            )
            model.eval().cpu()
            tokenizer.eval().cpu()

            cal_batches = []
            for vb in val_loader:
                tv = tokenizer(vb, max_tokens=256)
                cal_batches.append(
                    (tv.tokens, tv.token_lengths.clamp(min=1, max=max(1, int(tv.tokens.shape[1]))), tv.token_timestamps_us)
                )
            cal_stats = calibrate_fixed_point_scales(model, cal_batches)

            # Extract test tokens + compute FP32 reference & packet volume stats
            fp32_logits_l, y_l, tok_batches = [], [], []
            active_input_elems = 0
            total_valid_tokens = 0
            spk_l0_active = 0
            spk_l1_active = 0
            with torch.no_grad():
                for tb in test_loader:
                    tt = tokenizer(tb, max_tokens=256)
                    safe_l = tt.token_lengths.clamp(min=1, max=max(1, int(tt.tokens.shape[1])))
                    out_fp = model.forward_with_stats(
                        tt.tokens, lengths=safe_l, timestamps_us=tt.token_timestamps_us
                    )
                    fp32_logits_l.append(out_fp.logits.numpy())
                    y_l.append(tb.targets.numpy())
                    tok_batches.append((tt.tokens.numpy(), safe_l.numpy(), tt.token_timestamps_us.numpy()))
                    active_input_elems += int(torch.count_nonzero(tt.tokens).item())
                    total_valid_tokens += int(tt.token_lengths.sum().item())
                    spk_l0_active += int(torch.count_nonzero(out_fp.spike_records["ssm_layer_0"]).item())
                    spk_l1_active += int(torch.count_nonzero(out_fp.spike_records["ssm_layer_1"]).item())

            fp32_logits = np.concatenate(fp32_logits_l, axis=0)
            y_true = np.concatenate(y_l, axis=0)
            fp32_metrics = compute_classification_metrics(
                y_true.tolist(), np.argmax(fp32_logits, axis=-1).tolist(), num_classes=20
            )

            # Bit-accurate fixed-point evaluation for SpiNNaker2 INT16 and Loihi 2 24-bit
            decay_cfg = DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16)
            platform_evals: dict[str, Any] = {}
            for pname, contract in (
                ("spinnaker2_int16", PlatformPrecisionContract.spinnaker2_int16()),
                ("loihi2_24bit", PlatformPrecisionContract.loihi2_24bit()),
            ):
                fx = FixedPointVariableDtSpikingSSM(
                    fp32_model=model, contract=contract, decay_cfg=decay_cfg, calibration=cal_stats
                )
                fx_l = []
                sat_tot = 0
                for t_a, l_a, ts_a in tok_batches:
                    r = fx.forward_numpy(t_a, l_a, ts_a)
                    fx_l.append(r["logits"])
                    sat_tot += int(r["saturation_events"])
                fx_logits = np.concatenate(fx_l, axis=0)
                fx_preds = np.argmax(fx_logits, axis=-1)
                fid = compute_fidelity_metrics(y_true=y_true, fp32_logits=fp32_logits, test_logits=fx_logits)
                cm = compute_classification_metrics(y_true.tolist(), fx_preds.tolist(), num_classes=20)
                platform_evals[pname] = {
                    "fidelity": fid,
                    "f1_macro": float(cm["f1_macro"]),
                    "confusion_matrix": cm["confusion_matrix"],
                    "saturation_events": sat_tot,
                    "execution_tier": "tier_2_bit_accurate_fixed_point_sw",
                    "physical_hardware_executed": False,
                }

                # Determinism check (3 runs on first 32 samples) on seed 42
                if seed == 42:
                    t0_a, l0_a, ts0_a = tok_batches[0]
                    p_ref = fx.forward_numpy(t0_a[:32], l0_a[:32], ts0_a[:32])["predictions"]
                    det_ok = all(
                        np.array_equal(p_ref, fx.forward_numpy(t0_a[:32], l0_a[:32], ts0_a[:32])["predictions"])
                        for _ in range(3)
                    )
                    platform_evals[pname]["determinism_3x_diag32"] = bool(det_ok)

            n_samples = int(y_true.size)
            payload_bytes_per_event = 1 if graded_bits == 8 else 0  # +4B AER header nominal
            packet_bytes_per_sample = (active_input_elems + spk_l0_active + spk_l1_active) / n_samples * (4 + payload_bytes_per_event)

            mem_sp2 = estimate_detailed_hardware_memory(model, weight_bits=8, state_bits=16, decay_lut_entries=256)
            part_sp2 = partition_for_spinnaker2(model)
            part_l2 = partition_for_loihi2(model)

            full_runs.append(
                {
                    "architecture_id": arch_id,
                    "seed": seed,
                    "payload_mode": "graded_8bit" if graded_bits == 8 else "binary",
                    "checkpoint_sha256": ver["checkpoint_sha256"],
                    "fp32_accuracy": float(fp32_metrics["accuracy"]),
                    "fp32_f1_macro": float(fp32_metrics["f1_macro"]),
                    "packet_and_sparsity": {
                        "mean_valid_tokens_per_sample": float(total_valid_tokens / n_samples),
                        "mean_active_input_events_per_sample": float(active_input_elems / n_samples),
                        "mean_layer0_spikes_per_sample": float(spk_l0_active / n_samples),
                        "mean_layer1_spikes_per_sample": float(spk_l1_active / n_samples),
                        "estimated_noc_bytes_per_sample": float(packet_bytes_per_sample),
                    },
                    "platform_evals": platform_evals,
                    "spinnaker2_memory_kib": mem_sp2["total_data_sram_kib"],
                    "spinnaker2_cores": part_sp2["total_cores_allocated"],
                    "loihi2_neurocores": part_l2["total_neurocores_allocated"],
                }
            )
            print(
                f"[HV-04/05] {arch_id} s{seed} | FP32={fp32_metrics['accuracy']:.4f} | "
                f"SP2_INT16={platform_evals['spinnaker2_int16']['fidelity']['target_accuracy']:.4f} | "
                f"L2_24b={platform_evals['loihi2_24bit']['fidelity']['target_accuracy']:.4f}",
                flush=True,
            )

    # Aggregate 3-seed summaries per architecture (HV-04 & HV-05 comparison)
    summaries: dict[str, Any] = {}
    for arch_id, _, _, _ in specs:
        rows = [r for r in full_runs if r["architecture_id"] == arch_id]
        fp_accs = [r["fp32_accuracy"] for r in rows]
        sp2_accs = [r["platform_evals"]["spinnaker2_int16"]["fidelity"]["target_accuracy"] for r in rows]
        l2_accs = [r["platform_evals"]["loihi2_24bit"]["fidelity"]["target_accuracy"] for r in rows]
        noc_bytes = [r["packet_and_sparsity"]["estimated_noc_bytes_per_sample"] for r in rows]
        summaries[arch_id] = {
            "n_seeds": len(rows),
            "payload_mode": rows[0]["payload_mode"],
            "fp32_acc_mean": float(np.mean(fp_accs)),
            "fp32_acc_std": float(np.std(fp_accs, ddof=1)),
            "spinnaker2_int16_acc_mean": float(np.mean(sp2_accs)),
            "spinnaker2_int16_acc_std": float(np.std(sp2_accs, ddof=1)),
            "loihi2_24bit_acc_mean": float(np.mean(l2_accs)),
            "loihi2_24bit_acc_std": float(np.std(l2_accs, ddof=1)),
            "delta_sp2_vs_fp32_pp": float((np.mean(sp2_accs) - np.mean(fp_accs)) * 100.0),
            "delta_l2_vs_fp32_pp": float((np.mean(l2_accs) - np.mean(fp_accs)) * 100.0),
            "mean_noc_bytes_per_sample": float(np.mean(noc_bytes)),
            "spinnaker2_cores": rows[0]["spinnaker2_cores"],
            "loihi2_neurocores": rows[0]["loihi2_neurocores"],
        }

    report = {
        "experiments": ["HV-04", "HV-05"],
        "gate_p4_hv3_summary": {
            "full_2264_executed": True,
            "primary_arch01_sp2_delta_pp": summaries["ARCH-01"]["delta_sp2_vs_fp32_pp"],
            "primary_arch01_l2_delta_pp": summaries["ARCH-01"]["delta_l2_vs_fp32_pp"],
            "physical_hardware_executed": False,
        },
        "architecture_summaries": summaries,
        "per_seed_runs": full_runs,
        "provenance": build_phase4_provenance(
            experiment_id="HV-04",
            architecture_id="ARCH-01..ARCH-02",
            training_seed=[42, 43, 44],
            precision_contract="INT8w/(INT16s SpiNNaker2 & 24-bit Loihi 2)",
            repo_root=_REPO_ROOT,
        ),
    }
    out_p = out_dir / "hv04_hv05_full_deployment_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
