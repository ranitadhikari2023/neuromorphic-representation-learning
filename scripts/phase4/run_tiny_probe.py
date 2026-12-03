"""WP4.3 / HV-02 Early Hardware Probe: Compact 1-layer Mode B Probe + 100 Repeated Runs + Platform Audits."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neuromorphic_learning.data.base import RawEventBatch, SequenceDataModule  # noqa: E402
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (  # noqa: E402
    load_calibrated_sigma_delta,
    sha256_file,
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
from neuromorphic_learning.evaluation.phase4.platform_adapter import (  # noqa: E402
    HardwarePlatformAdapter,
    check_nir_spiking_subgraph,
)
from neuromorphic_learning.evaluation.phase4.provenance import build_phase4_provenance  # noqa: E402
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM  # noqa: E402
from neuromorphic_learning.utils.config import load_config  # noqa: E402
from neuromorphic_learning.utils.reproducibility import set_seed  # noqa: E402


def _downsample_64ch_raw_batch(batch: RawEventBatch) -> RawEventBatch:
    """Map 700 cochlear channels to 64 downsampled channels preserving exact timestamps."""
    x_64 = torch.clamp((batch.x.long() * 64) // 700, 0, 63).to(batch.x.dtype)
    events = torch.stack([batch.t_us.to(torch.float64), x_64.to(torch.float64), batch.p.to(torch.float64)], dim=-1)
    return RawEventBatch(
        events=events,
        t_us=batch.t_us,
        x=x_64,
        p=batch.p,
        event_counts=batch.event_counts,
        durations_us=batch.durations_us,
        targets=batch.targets,
    )


def _train_or_load_probe(
    *,
    raw_dm: SequenceDataModule,
    probe_dir: Path,
    output_mode: str,
    cfg: dict[str, Any],
) -> tuple[VariableDtSpikingSSM, Any, Path]:
    set_seed(int(cfg["seed"]))
    graded_bits = 8 if output_mode == "graded_8bit" else None
    tok, _, _ = load_calibrated_sigma_delta(
        budget=int(cfg["dataset"]["target_tokens"]),
        graded_bits=graded_bits,
        input_channels=64,
    )
    # Adjust threshold proportionally to 64/700 or calibrated K=32 on 64-ch slice (preserve raw_events scale)
    if hasattr(tok, "base_tokenizer"):
        tok.base_tokenizer.threshold = float(cfg["dataset"]["calibrated_k32_threshold"])
    else:
        tok.threshold = float(cfg["dataset"]["calibrated_k32_threshold"])

    ckpt_p = probe_dir / f"probe_{output_mode}.pt"
    pm = cfg["probe_model"]
    model = VariableDtSpikingSSM(
        input_dim=64,
        d_model=int(pm["d_model"]),
        num_classes=int(pm["num_classes"]),
        state_dim=int(pm["state_dim"]),
        num_layers=int(pm["num_layers"]),
        dropout=0.0,
        pooling=str(pm["pooling"]),
        discretization=str(pm["discretization"]),
        spiking_mode=str(pm["spiking_mode"]),
        output_mode=output_mode,
        recurrence_mode="parallel",
        initial_dt_mode=str(pm["initial_dt_mode"]),
        delta_t_mode=str(pm["delta_t_mode"]),
        reference_dt_sec=float(pm["reference_dt_sec"]),
        qat_enabled=bool(pm["qat_enabled"]),
        qat_weight_bits=int(pm["qat_weight_bits"]),
        qat_state_bits=int(pm["qat_state_bits"]),
    )

    if ckpt_p.is_file():
        saved = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        model.eval()
        return model, tok, ckpt_p

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    tok.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(pm["learning_rate"]), weight_decay=1e-4)
    crit = torch.nn.CrossEntropyLoss()

    # Pre-tokenize train/val on 64-ch slice for fast reproducible training
    def _tokenize_split(ds: Any) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn)
        items = []
        with torch.no_grad():
            for b in loader:
                b_64 = _downsample_64ch_raw_batch(b).to(dev)
                tout = tok(b_64, max_tokens=64)
                safe_l = tout.token_lengths.clamp(min=1, max=max(1, int(tout.tokens.shape[1])))
                items.append((tout.tokens.cpu(), safe_l.cpu(), tout.token_timestamps_us.cpu(), b.targets.cpu()))
        return items

    train_batches = _tokenize_split(raw_dm.train_dataset)
    model.train()
    for _epoch in range(int(pm["epochs"])):
        for t_x, t_l, t_ts, t_y in train_batches:
            opt.zero_grad(set_to_none=True)
            logits = model(t_x.to(dev), lengths=t_l.to(dev), timestamps_us=t_ts.to(dev))
            loss = crit(logits, t_y.to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval().cpu()
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "output_mode": output_mode}, ckpt_p)
    return model, tok, ckpt_p


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute HV-02 early tiny hardware probe.")
    parser.add_argument("--config", default="configs/phase-4/probe/early_probe.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    probe_dir = Path(cfg["output_dir"])
    probe_dir.mkdir(parents=True, exist_ok=True)

    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
        max_test_samples=int(cfg["dataset"]["num_probe_samples"]),
    )

    loihi_adapter = HardwarePlatformAdapter("loihi2")
    sp2_adapter = HardwarePlatformAdapter("spinnaker2")
    loihi_sdk = loihi_adapter.check_sdk_status()
    sp2_sdk = sp2_adapter.check_sdk_status()

    probe_results: list[dict[str, Any]] = []
    for output_mode in cfg["probe_model"]["output_modes"]:
        model, tok, ckpt_p = _train_or_load_probe(
            raw_dm=raw_dm, probe_dir=probe_dir, output_mode=output_mode, cfg=cfg
        )
        model.eval().cpu()
        tok.eval().cpu()

        # Calibration strictly on val subset
        val_loader = torch.utils.data.DataLoader(
            raw_dm.val_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
        )
        cal_batches = []
        for idx_v, vb in enumerate(val_loader):
            if idx_v >= 4:
                break
            b_64 = _downsample_64ch_raw_batch(vb)
            t_v = tok(b_64, max_tokens=64)
            cal_batches.append(
                (t_v.tokens, t_v.token_lengths.clamp(min=1, max=max(1, int(t_v.tokens.shape[1]))), t_v.token_timestamps_us)
            )
        cal_stats = calibrate_fixed_point_scales(model, cal_batches)

        # Evaluate 256-sample SHD probe in FP32 vs SpiNNaker2 INT16 vs Loihi 2 24-bit
        test_loader = torch.utils.data.DataLoader(
            raw_dm.test_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=raw_dm.collate_fn
        )
        fp_logits_all, y_all, tok_batches = [], [], []
        fp_spk_counts = []
        with torch.no_grad():
            for tb in test_loader:
                b_64 = _downsample_64ch_raw_batch(tb)
                tout = tok(b_64, max_tokens=64)
                safe_l = tout.token_lengths.clamp(min=1, max=max(1, int(tout.tokens.shape[1])))
                out_fp = model.forward_with_stats(tout.tokens, lengths=safe_l, timestamps_us=tout.token_timestamps_us)
                fp_logits_all.append(out_fp.logits.numpy())
                y_all.append(tb.targets.numpy())
                fp_spk_counts.append((out_fp.spike_records["ssm_layer_0"].numpy() != 0).sum(axis=(1, 2)))
                tok_batches.append((tout.tokens.numpy(), safe_l.numpy(), tout.token_timestamps_us.numpy()))

        fp_logits = np.concatenate(fp_logits_all, axis=0)
        y_true = np.concatenate(y_all, axis=0)
        fp_spk = np.concatenate(fp_spk_counts, axis=0)
        fp_acc = float(compute_classification_metrics(y_true.tolist(), np.argmax(fp_logits, axis=-1).tolist(), num_classes=20)["accuracy"])

        decay_cfg = DecayApproximationConfig(method="log1p_lut", lut_size=64, quantize_bits=16)

        platform_evals: dict[str, Any] = {}
        for pname, contract in (
            ("spinnaker2_int16", PlatformPrecisionContract.spinnaker2_int16()),
            ("loihi2_24bit", PlatformPrecisionContract.loihi2_24bit()),
        ):
            fx = FixedPointVariableDtSpikingSSM(
                fp32_model=model, contract=contract, decay_cfg=decay_cfg, calibration=cal_stats
            )
            fx_logits_list, fx_spk_list = [], []
            sat_tot = 0
            for t_a, l_a, ts_a in tok_batches:
                res = fx.forward_numpy(t_a, l_a, ts_a)
                fx_logits_list.append(res["logits"])
                fx_spk_list.append((res["spike_records"]["ssm_layer_0"] != 0).sum(axis=(1, 2)))
                sat_tot += int(res["saturation_events"])
            fx_logits = np.concatenate(fx_logits_list, axis=0)
            fx_spk = np.concatenate(fx_spk_list, axis=0)
            fid = compute_fidelity_metrics(y_true=y_true, fp32_logits=fp_logits, test_logits=fx_logits)
            spk_corr = float(np.corrcoef(fp_spk, fx_spk)[0, 1]) if np.std(fp_spk) > 0 and np.std(fx_spk) > 0 else 1.0

            # 100 repeated probe executions on first batch for runtime stability & determinism check
            rep_t0 = time.perf_counter()
            ref_rep_pred = None
            deterministic_100 = True
            t0_a, l0_a, ts0_a = tok_batches[0]
            for _ in range(int(cfg["execution"]["repeated_runs"])):
                r_out = fx.forward_numpy(t0_a[:1], l0_a[:1], ts0_a[:1])
                if ref_rep_pred is None:
                    ref_rep_pred = r_out["predictions"].copy()
                elif not np.array_equal(ref_rep_pred, r_out["predictions"]):
                    deterministic_100 = False
            rep_ms = ((time.perf_counter() - rep_t0) / int(cfg["execution"]["repeated_runs"])) * 1000.0

            platform_evals[pname] = {
                "fidelity": fid,
                "spike_count_correlation_r": spk_corr,
                "saturation_events": sat_tot,
                "repeated_100_runs_deterministic": deterministic_100,
                "mean_repeated_sw_step_ms": float(rep_ms),
            }

        mem_est = estimate_detailed_hardware_memory(
            model, weight_bits=8, state_bits=16, decay_lut_entries=64, spiking_mode="sequential_reset"
        )
        sp2_part = partition_for_spinnaker2(model, decay_lut_entries=64, encoder_out_tile=32, ssm_state_tile=16)
        l2_part = partition_for_loihi2(model, decay_lut_entries=64)
        nir_audit = check_nir_spiking_subgraph(model, input_dim=64)
        c_kernel_path = sp2_adapter.write_spinnaker2_kernel_artifact(
            probe_dir / f"spinnaker2_probe_{output_mode}_kernel.c"
        )

        probe_results.append(
            {
                "output_mode": output_mode,
                "checkpoint_path": str(ckpt_p),
                "checkpoint_sha256": sha256_file(ckpt_p),
                "num_probe_samples": int(y_true.size),
                "fp32_accuracy": fp_acc,
                "platform_fixed_point_evals": platform_evals,
                "memory_estimate": mem_est,
                "spinnaker2_partition": sp2_part,
                "loihi2_partition": l2_part,
                "nir_audit": nir_audit,
                "spinnaker2_c_kernel_generated": str(c_kernel_path),
            }
        )
        print(
            f"[HV-02] {output_mode} | FP32={fp_acc:.4f} | "
            f"SP2_INT16={platform_evals['spinnaker2_int16']['fidelity']['target_accuracy']:.4f} | "
            f"L2_24b={platform_evals['loihi2_24bit']['fidelity']['target_accuracy']:.4f}",
            flush=True,
        )

    report = {
        "experiment_id": "HV-02",
        "title": "Early Tiny Embedding and Recurrent-Layer Hardware Probe",
        "sdk_availability": {"loihi2": loihi_sdk, "spinnaker2": sp2_sdk},
        "physical_hardware_executed": False,
        "external_sdk_simulator_executed": False,
        "bit_accurate_software_probe_executed": True,
        "repeated_runs_per_variant": int(cfg["execution"]["repeated_runs"]),
        "probe_results": probe_results,
        "provenance": build_phase4_provenance(
            experiment_id="HV-02",
            precision_contract="Dirac + Mode B sequential_reset + INT8w/(INT16s & 24-bit) + 64-entry log1p LUT",
            repetition_count=int(cfg["execution"]["repeated_runs"]),
            repo_root=_REPO_ROOT,
        ),
    }
    out_p = probe_dir / "hv02_early_probe_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
