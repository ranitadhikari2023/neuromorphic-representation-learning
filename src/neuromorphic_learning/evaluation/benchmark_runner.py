"""Unified end-to-end baseline benchmark evaluation orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch

from neuromorphic_learning import __version__ as PACKAGE_VERSION
from neuromorphic_learning.data.base import RawEventBatch, SequenceDataModule
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics
from neuromorphic_learning.evaluation.embeddings import (
    collect_backbone_and_tokenizer_embeddings,
    collect_model_embeddings,
    evaluate_embedding_quality,
    evaluate_temporal_sensitivity,
)
from neuromorphic_learning.evaluation.energy import (
    estimate_split_operation_energy,
    get_measured_neuromorphic_energy_status,
)
from neuromorphic_learning.evaluation.latency import measure_inference_latency
from neuromorphic_learning.evaluation.memory import measure_inference_memory
from neuromorphic_learning.evaluation.neurobench_adapter import run_neurobench_evaluation
from neuromorphic_learning.evaluation.quantization import evaluate_quantization_sensitivity
from neuromorphic_learning.evaluation.sparsity import (
    SpikeStatsAccumulator,
    compute_ann_activation_sparsity,
    mask_spike_records,
)
from neuromorphic_learning.evaluation.synops import (
    _build_cost_breakdown,
    estimate_theoretical_synops,
)
from neuromorphic_learning.evaluation.tokens import TokenStatsAccumulator
from neuromorphic_learning.models.base import BaseSequenceModel, RawEventSequenceModel
from neuromorphic_learning.tracking.mlflow_logger import MLflowTracker
from neuromorphic_learning.utils.reproducibility import generate_run_id, get_hardware_metadata


class _SynOpsBatchAggregator:
    """Sample-weighted aggregator for per-batch SynOps and front-end/backbone breakdowns."""

    def __init__(self) -> None:
        self._total_samples = 0
        self._scalar_sums: dict[str, float] = {}
        self._breakdown_sums: dict[str, dict[str, float]] = {
            "frontend": {"ac": 0.0, "mac": 0.0},
            "backbone": {"ac": 0.0, "mac": 0.0},
            "head": {"ac": 0.0, "mac": 0.0},
        }
        self._breakdown_descs: dict[str, str] = {}
        self._layer_scalars: dict[str, float] = {}
        self._layer_dicts: dict[str, dict[str, float]] = {}
        self._template_meta: dict[str, Any] = {}

    def update(self, batch_syn: dict[str, Any], batch_size: int) -> None:
        bs = max(1, int(batch_size))
        self._total_samples += bs
        self._template_meta = batch_syn

        for key in (
            "effective_ac_ops_per_sample",
            "dense_mac_ops_per_sample",
            "effective_mac_ops_per_sample",
            "dense_equivalent_ops_per_sample",
            "supplemental_untracked_mac_ops_per_sample",
        ):
            if key in batch_syn:
                self._scalar_sums[key] = self._scalar_sums.get(key, 0.0) + float(batch_syn[key]) * bs

        cb = batch_syn.get("cost_breakdown", {})
        for part in ("frontend", "backbone", "head"):
            part_dict = cb.get(part, {})
            self._breakdown_sums[part]["ac"] += float(part_dict.get("ac_ops_per_sample", 0.0)) * bs
            self._breakdown_sums[part]["mac"] += float(part_dict.get("mac_ops_per_sample", 0.0)) * bs
            if "description" in part_dict:
                self._breakdown_descs[part] = str(part_dict["description"])

        for lname, lval in batch_syn.get("layers", {}).items():
            if isinstance(lval, (int, float)):
                self._layer_scalars[lname] = self._layer_scalars.get(lname, 0.0) + float(lval) * bs
            elif isinstance(lval, dict):
                bucket = self._layer_dicts.setdefault(lname, {})
                for sub_k, sub_v in lval.items():
                    if isinstance(sub_v, (int, float)):
                        bucket[sub_k] = bucket.get(sub_k, 0.0) + float(sub_v) * bs

    def finalize(self) -> dict[str, Any]:
        n = max(1, self._total_samples)
        mean_ac = self._scalar_sums.get("effective_ac_ops_per_sample", 0.0) / n
        mean_mac = self._scalar_sums.get("dense_mac_ops_per_sample", 0.0) / n
        mean_eff_mac = self._scalar_sums.get("effective_mac_ops_per_sample", mean_mac * n) / n

        layers_out: dict[str, Any] = {k: float(v / n) for k, v in self._layer_scalars.items()}
        for lname, sub_map in self._layer_dicts.items():
            layers_out[lname] = {k: float(v / n) for k, v in sub_map.items()}

        cost_breakdown = _build_cost_breakdown(
            frontend_ac=self._breakdown_sums["frontend"]["ac"] / n,
            frontend_mac=self._breakdown_sums["frontend"]["mac"] / n,
            backbone_ac=self._breakdown_sums["backbone"]["ac"] / n,
            backbone_mac=self._breakdown_sums["backbone"]["mac"] / n,
            head_ac=self._breakdown_sums["head"]["ac"] / n,
            head_mac=self._breakdown_sums["head"]["mac"] / n,
            frontend_desc=self._breakdown_descs.get("frontend", "Front-end operations"),
            backbone_desc=self._breakdown_descs.get("backbone", "Backbone operations"),
            head_desc=self._breakdown_descs.get("head", "Linear classifier head"),
        )

        summary: dict[str, Any] = {
            "available": bool(self._template_meta.get("available", True)),
            "methodology": self._template_meta.get("methodology", "unknown"),
            "is_physical_hardware_measurement": False,
            "simulation_steps": self._template_meta.get("simulation_steps"),
            "samples_evaluated": int(self._total_samples),
            "effective_ac_ops_per_sample": float(mean_ac),
            "dense_mac_ops_per_sample": float(mean_mac),
            "effective_mac_ops_per_sample": float(mean_eff_mac),
            "synops_total_per_sample": float(mean_ac + mean_eff_mac),
            "total_effective_ops_per_sample": float(mean_ac + mean_eff_mac),
            "cost_breakdown": cost_breakdown,
            "layers": layers_out,
        }
        if "dense_equivalent_ops_per_sample" in self._scalar_sums:
            mean_dense_eq = self._scalar_sums["dense_equivalent_ops_per_sample"] / n
            summary["dense_equivalent_ops_per_sample"] = float(mean_dense_eq)
            summary["synops_reduction_ratio"] = float(1.0 - mean_ac / max(1.0, mean_dense_eq))
        if "supplemental_untracked_mac_ops_per_sample" in self._scalar_sums:
            summary["supplemental_untracked_mac_ops_per_sample"] = float(
                self._scalar_sums["supplemental_untracked_mac_ops_per_sample"] / n
            )
        return summary


@torch.no_grad()
def evaluate_full_benchmark(
    model: BaseSequenceModel,
    datamodule: SequenceDataModule,
    cfg: dict[str, Any],
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
    resolved_config_path: str | Path | None = None,
    output_json_path: str | Path | None = None,
    mlflow_run_id: str | None = None,
    enable_mlflow: bool = False,
) -> dict[str, Any]:
    """Run all standardized metrics and NeuroBench checks on the test split."""
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    bench_cfg = cfg.get("benchmark", {})
    warmup_iters = int(bench_cfg.get("warmup_iters", 5))
    timed_iters = int(bench_cfg.get("timed_iters", 15))
    nb_max_batches = bench_cfg.get("neurobench_max_batches", 5)
    quant_max_batches = bench_cfg.get("quantization_max_batches", 5)
    eval_embeddings = bool(bench_cfg.get("evaluate_embeddings", False))
    seed = int(cfg.get("reproducibility", {}).get("seed", 42))

    test_loader = datamodule.test_dataloader()
    y_true: list[int] = []
    y_pred: list[int] = []
    spike_accum = SpikeStatsAccumulator()
    synops_accum = _SynOpsBatchAggregator()
    token_accum = TokenStatsAccumulator(encoder_type=str(getattr(model, "tokenizer_name", "unspecified")))

    first_batch_x: torch.Tensor | RawEventBatch | None = None
    first_batch_len: torch.Tensor | None = None
    last_spike_records: dict[str, torch.Tensor] = {}
    last_bs = 1

    for batch in test_loader:
        if isinstance(batch, RawEventBatch):
            if first_batch_x is None:
                first_batch_x = batch
                first_batch_len = None
            batch_dev = batch.to(dev)
            y = batch.targets
            out = cast(RawEventSequenceModel, model).forward_with_stats(batch_dev)
            tok_out = out.aux_stats.get("tokenization_output") if out.aux_stats else None
            bs = batch.batch_size
            len_dev = (
                out.aux_stats.get("safe_token_lengths")
                if out.aux_stats and "safe_token_lengths" in out.aux_stats
                else (tok_out.token_lengths if tok_out is not None else None)
            )
            seq_len = (
                float(tok_out.token_lengths.float().mean().item())
                if tok_out is not None
                else float(len_dev.float().mean().item() if len_dev is not None else 1.0)
            )
        else:
            x, y, lengths = batch
            if first_batch_x is None:
                first_batch_x = x.clone()
                first_batch_len = lengths.clone()
            x_dev = x.to(dev)
            len_dev = lengths.to(dev)
            out = model.forward_with_stats(x_dev, lengths=len_dev)
            tok_out = out.aux_stats.get("tokenization_output") if out.aux_stats else None
            bs = int(x.shape[0])
            seq_len = float(lengths.float().mean().item()) if lengths is not None else float(x.shape[1])

        preds = out.logits.argmax(dim=-1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(y.tolist())

        if tok_out is not None:
            token_accum.update(tok_out)

        masked_records = mask_spike_records(out.spike_records, lengths=len_dev) if out.spike_records else {}
        if masked_records:
            spike_accum.update(masked_records, batch_size=bs, lengths=len_dev)
            last_spike_records = masked_records
        last_bs = bs

        batch_syn = estimate_theoretical_synops(
            model,
            spike_records=masked_records,
            batch_size=bs,
            seq_len=seq_len,
            aux_stats=out.aux_stats,
        )
        synops_accum.update(batch_syn, batch_size=bs)

    task_metrics = compute_classification_metrics(
        y_true,
        y_pred,
        num_classes=datamodule.metadata.num_classes,
        include_confusion_matrix=True,
    )
    task_metrics["evaluation_split"] = "test"
    spike_stats = spike_accum.compute(exclude_input=True)
    ann_sparsity = (
        {"available": False, "reason": "Spiking model evaluated via spike_sparsity"}
        if spike_stats.get("available")
        else compute_ann_activation_sparsity(model, test_loader, device=dev, max_batches=10)
    )

    synops_summary = synops_accum.finalize()
    token_stats = token_accum.compute()
    est_energy = estimate_split_operation_energy(synops_summary)
    meas_energy = get_measured_neuromorphic_energy_status()

    assert first_batch_x is not None
    latency_metrics = measure_inference_latency(
        model,
        sample_batch=first_batch_x,
        lengths=first_batch_len,
        device=dev,
        warmup_iters=warmup_iters,
        timed_iters=timed_iters,
    )
    memory_metrics = measure_inference_memory(
        model,
        sample_batch=first_batch_x,
        lengths=first_batch_len,
        device=dev,
        checkpoint_path=checkpoint_path,
    )
    quant_metrics = evaluate_quantization_sensitivity(
        model,
        test_loader,
        device=dev,
        max_batches=quant_max_batches,
    )
    nb_metrics = run_neurobench_evaluation(
        model,
        test_loader,
        device=str(dev),
        max_batches=nb_max_batches,
    )

    embedding_report: dict[str, Any]
    tokenizer_embedding_report: dict[str, Any]
    temporal_report: dict[str, Any]
    if eval_embeddings:
        try:
            c_grid = bench_cfg.get("linear_probe_c_grid", [0.1, 1.0, 10.0])
            if hasattr(model, "extract_tokenizer_embeddings"):
                z_train, tz_train, y_train_arr = collect_backbone_and_tokenizer_embeddings(
                    model, datamodule.train_dataloader(), device=dev
                )
                z_val, tz_val, y_val_arr = collect_backbone_and_tokenizer_embeddings(
                    model, datamodule.val_dataloader(), device=dev
                )
                z_test, tz_test, y_test_arr = collect_backbone_and_tokenizer_embeddings(
                    model, test_loader, device=dev
                )
                tokenizer_embedding_report = evaluate_embedding_quality(
                    embeddings=tz_test,
                    labels=y_test_arr,
                    train_embeddings=tz_train,
                    train_labels=y_train_arr,
                    val_embeddings=tz_val,
                    val_labels=y_val_arr,
                    seed=seed,
                    c_grid=c_grid,
                    standardize=True,
                )
            else:
                z_train, y_train_arr = collect_model_embeddings(model, datamodule.train_dataloader(), device=dev)
                z_val, y_val_arr = collect_model_embeddings(model, datamodule.val_dataloader(), device=dev)
                z_test, y_test_arr = collect_model_embeddings(model, test_loader, device=dev)
                tokenizer_embedding_report = {
                    "available": False,
                    "reason": "Model has no separate front-end tokenizer embedding interface.",
                }

            embedding_report = evaluate_embedding_quality(
                embeddings=z_test,
                labels=y_test_arr,
                train_embeddings=z_train,
                train_labels=y_train_arr,
                val_embeddings=z_val,
                val_labels=y_val_arr,
                seed=seed,
                c_grid=c_grid,
                standardize=True,
            )
            embedding_report["validation_split_metrics"] = evaluate_embedding_quality(
                embeddings=z_val,
                labels=y_val_arr,
                train_embeddings=z_train,
                train_labels=y_train_arr,
                seed=seed,
                standardize=True,
            )
            temporal_report = evaluate_temporal_sensitivity(
                model,
                test_loader,
                device=dev,
                seed=seed,
                max_batches=bench_cfg.get("temporal_sensitivity_max_batches", 10),
            )
        except NotImplementedError as exc:
            embedding_report = {"available": False, "reason": str(exc)}
            tokenizer_embedding_report = {"available": False, "reason": str(exc)}
            temporal_report = {"available": False, "reason": str(exc)}
    else:
        embedding_report = {
            "available": False,
            "reason": "Skipped by config (set benchmark.evaluate_embeddings=true to enable).",
        }
        tokenizer_embedding_report = {
            "available": False,
            "reason": "Skipped by config (set benchmark.evaluate_embeddings=true to enable).",
        }
        temporal_report = {
            "available": False,
            "reason": "Skipped by config (set benchmark.evaluate_embeddings=true to enable).",
        }

    hw_meta = get_hardware_metadata()
    report: dict[str, Any] = {
        "dataset": datamodule.metadata.name,
        "evaluation_split": "test",
        "tokenizer": str(cfg.get("tokenizer", {}).get("name")) if cfg.get("tokenizer") else getattr(model, "tokenizer_name", None),
        "model_architecture": str(cfg.get("model", {}).get("architecture", model.model_family)),
        "model_family": model.model_family,
        "model_version": PACKAGE_VERSION,
        "baseline_role": getattr(model, "baseline_role", "baseline"),
        "seed": seed,
        "device": str(dev),
        "hardware": hw_meta,
        "task_performance": task_metrics,
        "token_statistics": token_stats,
        "latency_and_throughput": latency_metrics,
        "spike_statistics": spike_stats,
        "ann_activation_sparsity": ann_sparsity,
        "synaptic_operations": synops_summary,
        "energy_estimated": est_energy,
        "energy_measured": meas_energy,
        "memory_footprint": memory_metrics,
        "quantization_sensitivity": quant_metrics,
        "neurobench": nb_metrics,
        "embedding_quality": embedding_report,
        "tokenizer_embedding_quality": tokenizer_embedding_report,
        "temporal_sensitivity": temporal_report,
        "last_batch_size": last_bs,
        "has_spike_records": bool(last_spike_records),
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if enable_mlflow:
        track_cfg = cfg.get("tracking", {})
        tracker = MLflowTracker(
            tracking_uri=str(
                track_cfg.get("tracking_uri", "file:///D:/neuromorphic-representation-learning/mlruns")
            ),
            experiment_name=str(track_cfg.get("experiment_name", "neuromorphic-representation-learning")),
        )
        proj_cfg = cfg.get("project", {})
        phase_name = str(proj_cfg.get("phase", "phase-1"))
        stream_name = str(proj_cfg.get("stream", "stream-1-tokenization"))
        tok_cfg = cfg.get("tokenizer", {})
        tok_name = tok_cfg.get("name") if isinstance(tok_cfg, dict) else None
        if not tok_name:
            tok_name = getattr(model, "tokenizer_name", None)
        if tok_name or phase_name == "phase-2":
            run_name = generate_run_id(
                phase=phase_name,
                stream=stream_name,
                dataset=str(report["dataset"]),
                backbone=str(report["model_architecture"]),
                seed=seed,
                tokenizer=str(tok_name) if tok_name else None,
            )
        else:
            run_name = f"bench_{report['dataset']}_{report['model_architecture']}_s{report['seed']}"
        tracker.start_run(
            run_name=run_name,
            tags={
                "stage": "benchmark",
                "evaluation_split": "test",
                "parent_mlflow_run_id": mlflow_run_id or "",
                "baseline_role": report["baseline_role"],
            },
        )
        quant_supported = [
            k for k, v in quant_metrics.items() if isinstance(v, dict) and v.get("supported")
        ]
        tracker.log_params(
            {
                "dataset_name": datamodule.metadata.name,
                "dataset": cfg.get("dataset", {"name": datamodule.metadata.name}),
                "model_architecture": report["model_architecture"],
                "model_family": report["model_family"],
                "model_version": PACKAGE_VERSION,
                "baseline_role": report["baseline_role"],
                "model": cfg.get("model", {}),
                "training": cfg.get("training", {}),
                "seed": seed,
                "parameter_count": memory_metrics["parameter_count"],
                "trainable_parameter_count": memory_metrics["trainable_parameter_count"],
                "device": str(dev),
                "hardware": {
                    "os": hw_meta.get("os"),
                    "python_version": hw_meta.get("python_version"),
                    "gpu_name": hw_meta.get("gpu_name"),
                    "torch_cuda_version": hw_meta.get("torch_cuda_version"),
                },
                "quantization_supported_modes": quant_supported,
                "checkpoint_path": str(checkpoint_path) if checkpoint_path else "",
                "resolved_config_path": str(resolved_config_path) if resolved_config_path else "",
            }
        )
        cost_bd = synops_summary.get("cost_breakdown", {})
        energy_bd = est_energy.get("component_breakdown", {})
        flat_metrics: dict[str, float] = {
            "bench_accuracy": float(task_metrics["accuracy"]),
            "bench_f1_macro": float(task_metrics["f1_macro"]),
            "bench_single_latency_ms": float(latency_metrics["single_sample"]["model_inference"]["mean_ms"]),
            "bench_batch_latency_ms": float(latency_metrics["batched"]["model_inference"]["mean_ms"]),
            "bench_samples_per_sec": float(latency_metrics["batched"]["samples_per_sec"]),
            "bench_effective_ac_ops": float(synops_summary["effective_ac_ops_per_sample"]),
            "bench_dense_mac_ops": float(synops_summary["dense_mac_ops_per_sample"]),
            "bench_effective_mac_ops": float(synops_summary["effective_mac_ops_per_sample"]),
            "bench_frontend_mac_ops": float(cost_bd.get("frontend", {}).get("mac_ops_per_sample", 0.0)),
            "bench_backbone_mac_ops": float(cost_bd.get("backbone", {}).get("mac_ops_per_sample", 0.0)),
            "bench_frontend_mac_fraction": float(cost_bd.get("frontend_mac_fraction", 0.0)),
            "bench_estimated_energy_uj": float(est_energy["estimated_total_energy_uj"]),
            "bench_frontend_energy_uj": float(energy_bd.get("frontend", {}).get("estimated_total_energy_uj", 0.0)),
            "bench_backbone_energy_uj": float(energy_bd.get("backbone", {}).get("estimated_total_energy_uj", 0.0)),
            "bench_param_count": float(memory_metrics["parameter_count"]),
        }
        if spike_stats.get("available"):
            flat_metrics["bench_spike_sparsity"] = float(spike_stats["spike_sparsity"])
            flat_metrics["bench_avg_firing_rate"] = float(spike_stats["average_firing_rate"])
            flat_metrics["bench_mean_spikes_per_sample"] = float(spike_stats["mean_spikes_per_sample"])
            flat_metrics["bench_active_neurons"] = float(spike_stats["active_neurons"])
        if token_stats.get("available"):
            flat_metrics["bench_mean_tokens_per_sample"] = float(token_stats["mean_tokens_per_sample"])
            if token_stats.get("average_tokens_per_sec") is not None:
                flat_metrics["bench_tokens_per_sec"] = float(token_stats["average_tokens_per_sec"])
            if token_stats.get("token_sparsity") is not None:
                flat_metrics["bench_token_sparsity"] = float(token_stats["token_sparsity"])
            tok_cost = token_stats.get("tokenizer_computational_cost", {})
            flat_metrics["bench_tokenizer_ac_ops"] = float(tok_cost.get("effective_ac_ops_per_sample", 0.0))
            flat_metrics["bench_tokenizer_mac_ops"] = float(tok_cost.get("dense_mac_ops_per_sample", 0.0))
        if embedding_report.get("available"):
            probe = embedding_report.get("frozen_linear_probe", {})
            if probe.get("available"):
                flat_metrics["bench_probe_test_acc"] = float(probe["accuracy"])
                if "validation" in probe:
                    flat_metrics["bench_probe_val_acc"] = float(probe["validation"]["accuracy"])
            sep = embedding_report.get("separability", {})
            if sep.get("available"):
                flat_metrics["bench_fisher_ratio"] = float(sep["fisher_discriminant_ratio"])
        if tokenizer_embedding_report.get("available"):
            tprobe = tokenizer_embedding_report.get("frozen_linear_probe", {})
            if tprobe.get("available"):
                flat_metrics["bench_tokenizer_probe_test_acc"] = float(tprobe["accuracy"])
            tsep = tokenizer_embedding_report.get("separability", {})
            if tsep.get("available"):
                flat_metrics["bench_tokenizer_fisher_ratio"] = float(tsep["fisher_discriminant_ratio"])
        for q_key in ("fp32", "fp16", "int16_simulated", "int8_simulated", "int4_simulated"):
            if quant_metrics.get(q_key, {}).get("supported"):
                flat_metrics[f"bench_quant_{q_key}_acc"] = float(quant_metrics[q_key]["accuracy"])
        tracker.log_metrics(flat_metrics)
        if output_json_path is not None:
            tracker.log_artifact(output_json_path)
        if resolved_config_path is not None and Path(resolved_config_path).is_file():
            tracker.log_artifact(resolved_config_path)
        tracker.end_run("FINISHED")

    return report
