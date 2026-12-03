"""WP4.1 / Stage A: Train combined ARCH-01 checkpoints (Dirac + GradedSigmaDelta K=64 + QAT) and generate 2,264-sample FP32 reference."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neuromorphic_learning.data.base import RawEventBatch, SequenceDataModule  # noqa: E402
from neuromorphic_learning.data.datasets.phase3.token_cache import (  # noqa: E402
    FrozenTokenDataset,
    build_frozen_token_datamodule,
    frozen_token_collate,
)
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark  # noqa: E402
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    load_and_verify_checkpoint,
    load_calibrated_sigma_delta,
    sha256_file,
)
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402
from neuromorphic_learning.models.registry import build_model  # noqa: E402
from neuromorphic_learning.models.spiking_ssm.dt_discretization import (  # noqa: E402
    compute_discretization_factors,
    parameterize_stable_eigenvalues,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_dynamics import (  # noqa: E402
    apply_padding_state_freeze,
    extract_inter_token_intervals,
    variable_dt_sequential_recurrence,
)
from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier  # noqa: E402
from neuromorphic_learning.tokenization.graded import GradedQuantizer  # noqa: E402
from neuromorphic_learning.training.trainer import train_baseline_experiment  # noqa: E402
from neuromorphic_learning.utils.config import load_config  # noqa: E402


class _GradedFrozenWrapper(torch.utils.data.Dataset[tuple[dict[str, Any], int]]):
    def __init__(self, base_ds: FrozenTokenDataset, bits: int = 8) -> None:
        self.base_ds = base_ds
        self.quant = GradedQuantizer(bits=bits, symmetric=True)
        self.targets = base_ds.targets
        self.token_dim = base_ds.token_dim

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> tuple[dict[str, Any], int]:
        sample, lbl = self.base_ds[idx]
        s_copy = dict(sample)
        s_copy["tokens"] = self.quant(sample["tokens"])
        s_copy["is_graded"] = True
        return s_copy, lbl


def _wrap_graded_dm(dm: SequenceDataModule, bits: int = 8) -> SequenceDataModule:
    return SequenceDataModule(
        train_dataset=_GradedFrozenWrapper(dm.train_dataset, bits=bits),  # type: ignore[arg-type]
        val_dataset=_GradedFrozenWrapper(dm.val_dataset, bits=bits),  # type: ignore[arg-type]
        test_dataset=_GradedFrozenWrapper(dm.test_dataset, bits=bits),  # type: ignore[arg-type]
        metadata=dm.metadata,
        batch_size=dm.batch_size,
        eval_batch_size=dm.eval_batch_size,
        num_workers=0,
        pin_memory=dm.pin_memory,
        seed=dm.seed,
        collate_fn=frozen_token_collate,
    )


def _is_run_complete(run_dir: Path) -> bool:
    return (
        (run_dir / "checkpoints" / "best_model.pt").is_file()
        and (run_dir / "config.resolved.yaml").is_file()
        and (run_dir / "benchmark_report.json").is_file()
        and (run_dir / "run_status.json").is_file()
        and json.loads((run_dir / "run_status.json").read_text(encoding="utf-8")).get("state") == "COMPLETED"
    )


@torch.no_grad()
def generate_full_fp32_reference(
    *,
    model: torch.nn.Module,
    tokenizer: torch.nn.Module,
    raw_dm: SequenceDataModule,
    out_dir: Path,
    diagnostic_count: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run deterministic FP32 inference over all 2,264 SHD test samples and save traces."""
    dev = torch.device(device)
    model.eval().to(dev)
    tokenizer.eval().to(dev)

    test_loader = torch.utils.data.DataLoader(
        raw_dm.test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=raw_dm.collate_fn,
    )

    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_token_counts: list[np.ndarray] = []
    all_timestamps_list: list[np.ndarray] = []
    all_delta_t_list: list[np.ndarray] = []
    all_spike_counts_per_sample: list[np.ndarray] = []

    diag_tokens: list[np.ndarray] = []
    diag_lengths: list[int] = []
    diag_timestamps: list[np.ndarray] = []
    diag_targets: list[int] = []
    diag_logits: list[np.ndarray] = []
    diag_layer_states: list[list[np.ndarray]] = [[] for _ in range(getattr(model, "num_layers", 2))]
    diag_layer_spikes: list[list[np.ndarray]] = [[] for _ in range(getattr(model, "num_layers", 2))]

    collected_diag = 0
    for batch in test_loader:
        assert isinstance(batch, RawEventBatch)
        b_dev = batch.to(dev)
        tok_out = tokenizer(b_dev, max_tokens=256)
        k_max = int(tok_out.tokens.shape[1])
        safe_l = tok_out.token_lengths.clamp(min=1, max=max(1, k_max))

        dt_info = extract_inter_token_intervals(
            timestamps_us=tok_out.token_timestamps_us,
            token_lengths=safe_l,
            batch_size=b_dev.batch_size,
            seq_len=k_max,
            device=dev,
            initial_dt_mode=getattr(model, "initial_dt_mode", "onset"),
            reference_dt_sec=getattr(model, "reference_dt_sec", 0.01),
            delta_t_mode="true_delta_t",
        )
        out = model.forward_with_stats(
            tok_out.tokens,
            lengths=safe_l,
            timestamps_us=tok_out.token_timestamps_us,
            durations_us=tok_out.sample_durations_us,
        )

        logits_np = out.logits.detach().cpu().numpy()
        targets_np = batch.targets.detach().cpu().numpy()
        lens_np = tok_out.token_lengths.detach().cpu().numpy()
        ts_np = tok_out.token_timestamps_us.detach().cpu().numpy()
        dt_np = dt_info.delta_t_us.detach().cpu().numpy()

        all_logits.append(logits_np)
        all_targets.append(targets_np)
        all_token_counts.append(lens_np)
        for i in range(b_dev.batch_size):
            k = int(lens_np[i])
            all_timestamps_list.append(ts_np[i, :k])
            all_delta_t_list.append(dt_np[i, :k])

        if out.spike_records:
            spk_sum = np.zeros((b_dev.batch_size,), dtype=np.float64)
            for s_t in out.spike_records.values():
                spk_sum += (s_t.detach().cpu().numpy() != 0).sum(axis=(1, 2))
            all_spike_counts_per_sample.append(spk_sum)

        # Capture canonical 32-sample diagnostic traces (including intermediate SSM complex states)
        if collected_diag < diagnostic_count:
            take = min(diagnostic_count - collected_diag, b_dev.batch_size)
            tok_sub = tok_out.tokens[:take]
            len_sub = safe_l[:take]
            ts_sub = tok_out.token_timestamps_us[:take]
            dt_sub = extract_inter_token_intervals(
                timestamps_us=ts_sub,
                token_lengths=len_sub,
                batch_size=take,
                seq_len=k_max,
                device=dev,
                initial_dt_mode=getattr(model, "initial_dt_mode", "onset"),
                reference_dt_sec=getattr(model, "reference_dt_sec", 0.01),
            )
            diag_tokens.append(tok_sub.detach().cpu().numpy())
            diag_lengths.extend(len_sub.detach().cpu().tolist())
            diag_timestamps.append(ts_sub.detach().cpu().numpy())
            diag_targets.extend(targets_np[:take].tolist())
            diag_logits.append(logits_np[:take])

            if hasattr(model, "blocks") and hasattr(model, "norms"):
                h = model.encoder(tok_sub) * dt_sub.valid_mask.unsqueeze(-1).to(tok_sub.dtype)
                for l_idx, (blk, norm) in enumerate(zip(model.blocks, model.norms, strict=False)):
                    z = norm(h) * dt_sub.valid_mask.unsqueeze(-1).to(h.dtype)
                    lam = parameterize_stable_eigenvalues(blk.log_lambda_neg_real, blk.lambda_imag)
                    dt_scale = torch.exp(blk.log_dt.float()).clamp(min=1e-4, max=100.0)
                    dt_eff = dt_sub.delta_t_norm.unsqueeze(-1) * dt_scale.view(1, 1, -1)
                    a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=blk.discretization)
                    b_mat = torch.complex(blk.B_real.float(), blk.B_imag.float())
                    bu = b_scale * torch.einsum("bkh,ph->bkp", z.float().to(torch.complex64), b_mat)
                    a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, bu, dt_sub.valid_mask)
                    states = variable_dt_sequential_recurrence(a_bar_f, b_u_f)
                    diag_layer_states[l_idx].append(states.detach().cpu().numpy())

                    z_out, spk, _ = blk(z, dt_sub)
                    diag_layer_spikes[l_idx].append(spk.detach().cpu().numpy())
                    h = (h + z_out) * dt_sub.valid_mask.unsqueeze(-1).to(h.dtype)
            elif hasattr(model, "blocks"):
                h = model.encoder(tok_sub) * dt_sub.valid_mask.unsqueeze(-1).to(tok_sub.dtype)
                for l_idx, blk in enumerate(model.blocks):
                    if hasattr(blk, "norm") and hasattr(blk, "ssm"):
                        z = blk.norm(h)
                        ssm = blk.ssm
                        lam = parameterize_stable_eigenvalues(ssm.log_lambda_neg_real, ssm.lambda_imag)
                        dt_scale = torch.exp(ssm.log_dt.float()).clamp(min=1e-4, max=100.0)
                        dt_eff = dt_sub.delta_t_norm.unsqueeze(-1) * dt_scale.view(1, 1, -1)
                        a_bar, b_scale = compute_discretization_factors(lam=lam, dt_eff=dt_eff, method=ssm.discretization)
                        b_mat = torch.complex(ssm.B_real.float(), ssm.B_imag.float())
                        bu = b_scale * torch.einsum("bkh,ph->bkp", z.float().to(torch.complex64), b_mat)
                        a_bar_f, b_u_f = apply_padding_state_freeze(a_bar, bu, dt_sub.valid_mask)
                        states = variable_dt_sequential_recurrence(a_bar_f, b_u_f)
                        diag_layer_states[l_idx].append(states.detach().cpu().numpy())
                        h = blk(h, dt_sub)

            collected_diag += take

    logits_full = np.concatenate(all_logits, axis=0)
    targets_full = np.concatenate(all_targets, axis=0)
    preds_full = np.argmax(logits_full, axis=-1)
    token_counts_full = np.concatenate(all_token_counts, axis=0)
    metrics = compute_classification_metrics(targets_full.tolist(), preds_full.tolist(), num_classes=20)

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_npz = out_dir / "shd_test_fp32_reference.npz"
    np.savez_compressed(
        ref_npz,
        logits=logits_full,
        predictions=preds_full,
        targets=targets_full,
        token_counts=token_counts_full,
        spike_counts=np.concatenate(all_spike_counts_per_sample, axis=0) if all_spike_counts_per_sample else np.zeros_like(targets_full),
        timestamps_concat=np.concatenate(all_timestamps_list, axis=0),
        delta_t_us_concat=np.concatenate(all_delta_t_list, axis=0),
    )

    # Pad diagnostic arrays to uniform max K across the 32-sample subset
    diag_k_max = max(arr.shape[1] for arr in diag_tokens)
    d_tok_pad = np.zeros((collected_diag, diag_k_max, diag_tokens[0].shape[2]), dtype=np.float32)
    d_ts_pad = np.zeros((collected_diag, diag_k_max), dtype=np.float64)
    offset = 0
    for arr_t, arr_ts in zip(diag_tokens, diag_timestamps, strict=False):
        b_n, k_n, _ = arr_t.shape
        d_tok_pad[offset : offset + b_n, :k_n] = arr_t
        d_ts_pad[offset : offset + b_n, :k_n] = arr_ts
        offset += b_n

    diag_dict: dict[str, Any] = {
        "tokens": d_tok_pad,
        "lengths": np.array(diag_lengths, dtype=np.int64),
        "timestamps_us": d_ts_pad,
        "targets": np.array(diag_targets, dtype=np.int64),
        "logits": np.concatenate(diag_logits, axis=0),
    }
    for l_idx in range(len(diag_layer_states)):
        if diag_layer_states[l_idx]:
            st_pad = np.zeros((collected_diag, diag_k_max, diag_layer_states[l_idx][0].shape[2]), dtype=np.complex64)
            off = 0
            for st_a in diag_layer_states[l_idx]:
                b_n, k_n, _ = st_a.shape
                st_pad[off : off + b_n, :k_n] = st_a
                off += b_n
            diag_dict[f"layer_{l_idx}_states"] = st_pad
        if diag_layer_spikes[l_idx]:
            sp_pad = np.zeros((collected_diag, diag_k_max, diag_layer_spikes[l_idx][0].shape[2]), dtype=np.float32)
            off = 0
            for sp_a in diag_layer_spikes[l_idx]:
                b_n, k_n, _ = sp_a.shape
                sp_pad[off : off + b_n, :k_n] = sp_a
                off += b_n
            diag_dict[f"layer_{l_idx}_spikes"] = sp_pad

    diag_npz = out_dir / "shd_diag32_fp32_traces.npz"
    np.savez_compressed(diag_npz, **diag_dict)

    return {
        "num_test_samples": int(targets_full.size),
        "accuracy": float(metrics["accuracy"]),
        "f1_macro": float(metrics["f1_macro"]),
        "mean_tokens": float(np.mean(token_counts_full)),
        "min_tokens": int(np.min(token_counts_full)),
        "max_tokens": int(np.max(token_counts_full)),
        "fp32_reference_npz": str(ref_npz),
        "fp32_reference_sha256": sha256_file(ref_npz),
        "diag32_traces_npz": str(diag_npz),
        "diag32_traces_sha256": sha256_file(diag_npz),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and verify Phase 4 Stage A checkpoints.")
    parser.add_argument("--config", default="configs/phase-4/checkpoint_preparation.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    prep_cfg = load_config(args.config)
    proto_cfg = load_config("configs/phase-4/benchmark_protocol.yaml")
    seeds = [int(s) for s in (args.seeds or prep_cfg["seed_list"])]
    out_root = Path(prep_cfg["output_root"])
    out_root.mkdir(parents=True, exist_ok=True)

    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=int(prep_cfg["training"]["batch_size"]),
        eval_batch_size=int(prep_cfg["training"]["eval_batch_size"]),
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )

    tokenizer, theta_k64, cal_entry = load_calibrated_sigma_delta(
        budget=64,
        graded_bits=8,
        calibrated_path=prep_cfg["calibrated_thresholds_json"],
    )

    # Reuse existing Phase 3 continuous SigmaDelta K=64 token cache if present
    cached_dm = build_frozen_token_datamodule(
        raw_dm=raw_dm,
        tokenizer=tokenizer.base_tokenizer,  # type: ignore[attr-defined]
        cache_dir=Path("data/processed/phase3_token_caches"),
        cache_tag="shd_sigma_delta_k64_s42_cont",
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_tokens=256,
        seed=42,
    )
    cached_dm = _wrap_graded_dm(cached_dm, bits=8)

    arch01_runs: list[dict[str, Any]] = []
    for seed in seeds:
        run_dir = out_root / "arch01_dirac_graded8b_qat" / f"seed_{seed}"
        if not _is_run_complete(run_dir):
            cfg = {
                "project": {
                    "name": "neuromorphic-representation-learning",
                    "phase": "phase-4",
                    "stream": "stream-3-hardware-validation",
                },
                "reproducibility": {
                    **proto_cfg["reproducibility"],
                    "seed": seed,
                },
                "paths": proto_cfg["paths"],
                "tracking": proto_cfg["tracking"],
                "dataset": {
                    "name": "shd",
                    "representation_mode": "raw_events",
                    "split_policy": "official_speaker_heldout_test_val_stratified_s42",
                    "batch_size": int(prep_cfg["training"]["batch_size"]),
                    "eval_batch_size": int(prep_cfg["training"]["eval_batch_size"]),
                    "val_fraction": 0.1,
                },
                "tokenizer": {
                    "name": "graded_spike",
                    "payload_bits": 8,
                    "symmetric": True,
                    "qat_enabled": True,
                    "target_tokens": 64,
                    "checkpoint_path": "sigma_delta_cal_k64_graded8b",
                    "threshold": theta_k64,
                    "base_tokenizer": {
                        **prep_cfg["tokenizer"]["base_tokenizer"],
                        "threshold": theta_k64,
                    },
                },
                "model": dict(prep_cfg["model"]),
                "learning_rule": {"name": "sg_bptt"},
                "quantization": {"mode": "qat_int8_int16"},
                "training": dict(prep_cfg["training"]),
                "benchmark": {
                    "warmup_iters": 5,
                    "timed_iters": 15,
                    "quantization_max_batches": 10,
                    "neurobench_max_batches": 5,
                    "evaluate_embeddings": False,
                },
            }
            backbone = build_model(cfg, input_dim=700, num_classes=20)
            backbone.tokenizer_name = tokenizer.encoder_type  # type: ignore[attr-defined]
            print(f"[Stage A] Training ARCH-01 Dirac+Graded8b+QAT seed={seed} -> {run_dir}", flush=True)
            summary = train_baseline_experiment(
                cfg=cfg,
                datamodule=cached_dm,
                model=backbone,
                run_dir=run_dir,
                enable_mlflow=not args.no_mlflow,
            )
            pipe = TokenizedSequenceClassifier(tokenizer=tokenizer, backbone=backbone, max_tokens=256)
            evaluate_full_benchmark(
                model=pipe,
                datamodule=raw_dm,
                cfg=cfg,
                device=summary["device"],
                checkpoint_path=summary["checkpoint_path"],
                resolved_config_path=summary["resolved_config_path"],
                output_json_path=run_dir / "benchmark_report.json",
                mlflow_run_id=summary.get("mlflow_run_id"),
                enable_mlflow=not args.no_mlflow,
            )
        else:
            print(f"[Stage A] Reusing verified ARCH-01 seed={seed} -> {run_dir}", flush=True)

        ckpt_path = run_dir / "checkpoints" / "best_model.pt"
        verified_model, verified_tok, ver_info = load_and_verify_checkpoint(
            ckpt_path,
            expected_model_overrides={
                "discretization": "dirac",
                "output_mode": "graded_8bit",
                "qat_enabled": True,
                "d_model": 128,
                "state_dim": 64,
                "num_layers": 2,
            },
            expected_budget=64,
            expected_graded_bits=8,
            calibrated_path=prep_cfg["calibrated_thresholds_json"],
        )
        ref_info = generate_full_fp32_reference(
            model=verified_model,
            tokenizer=verified_tok,
            raw_dm=raw_dm,
            out_dir=run_dir / "fp32_reference",
            diagnostic_count=int(prep_cfg["diagnostic_subset_size"]),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        arch01_runs.append(
            {
                "architecture_id": "ARCH-01",
                "seed": seed,
                "verification": ver_info,
                "fp32_reference": ref_info,
                "resolved_config_sha256": sha256_file(run_dir / "config.resolved.yaml"),
            }
        )

    # Verify frozen Phase 3 comparison checkpoints (read-only)
    comparison_records: list[dict[str, Any]] = []
    for arch_id, spec in prep_cfg["comparison_checkpoints"].items():
        for seed in seeds:
            ckpt_p = Path(spec["path_template"].format(seed=seed))
            g_bits = 8 if spec["output_mode"] == "graded_8bit" else None
            m, t, v_info = load_and_verify_checkpoint(
                ckpt_p,
                expected_budget=int(spec["target_tokens"]),
                expected_graded_bits=g_bits,
                calibrated_path=prep_cfg["calibrated_thresholds_json"],
            )
            entry: dict[str, Any] = {
                "architecture_id": arch_id,
                "seed": seed,
                "verification": v_info,
            }
            if seed == 42:
                ref_dir = out_root / "comparison_fp32_references" / arch_id / f"seed_{seed}"
                entry["fp32_reference"] = generate_full_fp32_reference(
                    model=m,
                    tokenizer=t,
                    raw_dm=raw_dm,
                    out_dir=ref_dir,
                    diagnostic_count=int(prep_cfg["diagnostic_subset_size"]),
                    device="cuda" if torch.cuda.is_available() else "cpu",
                )
            comparison_records.append(entry)

    accs = [r["fp32_reference"]["accuracy"] for r in arch01_runs]
    manifest = {
        "stage": "Stage A — Pre-Deployment Checkpoint Preparation",
        "generated_at_epoch_sec": time.time(),
        "calibrated_k64_threshold": theta_k64,
        "calibrated_k64_reference": cal_entry,
        "arch01_combined_summary": {
            "seeds": seeds,
            "accuracies": accs,
            "mean_accuracy": float(np.mean(accs)),
            "std_accuracy": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "mean_tokens_test": float(np.mean([r["fp32_reference"]["mean_tokens"] for r in arch01_runs])),
            "all_combined_checkpoints_verified": all(
                r["verification"]["all_tensors_finite"] and r["verification"]["state_dict_key_parity"]
                for r in arch01_runs
            ),
        },
        "arch01_runs": arch01_runs,
        "comparison_checkpoints": comparison_records,
        "provenance": build_phase4_provenance(
            experiment_id="HV-04",
            architecture_id="ARCH-01",
            training_seed=seeds,
            precision_contract="FP32+STE_QAT_INT8w_INT16s",
            repo_root=_REPO_ROOT,
        ),
    }
    manifest_p = out_root / "stage_a_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["arch01_combined_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
