"""Unified end-to-end baseline benchmark evaluation orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from neuromorphic_learning.data.base import SequenceDataModule
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics
from neuromorphic_learning.evaluation.energy import (
    estimate_operation_energy,
    get_measured_neuromorphic_energy_status,
)
from neuromorphic_learning.evaluation.latency import measure_inference_latency
from neuromorphic_learning.evaluation.memory import measure_inference_memory
from neuromorphic_learning.evaluation.neurobench_adapter import run_neurobench_evaluation
from neuromorphic_learning.evaluation.quantization import evaluate_quantization_sensitivity
from neuromorphic_learning.evaluation.sparsity import (
    SpikeStatsAccumulator,
    compute_ann_activation_sparsity,
)
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops
from neuromorphic_learning.models.base import BaseSequenceModel
from neuromorphic_learning.tracking.mlflow_logger import MLflowTracker


@torch.no_grad()
def evaluate_full_benchmark(
    model: BaseSequenceModel,
    datamodule: SequenceDataModule,
    cfg: dict[str, Any],
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
    output_json_path: str | Path | None = None,
    mlflow_run_id: str | None = None,
    enable_mlflow: bool = False,
) -> dict[str, Any]:
    """Run all Phase 1 standardized metrics and NeuroBench checks on the test split."""
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    bench_cfg = cfg.get("benchmark", {})
    warmup_iters = int(bench_cfg.get("warmup_iters", 5))
    timed_iters = int(bench_cfg.get("timed_iters", 15))
    nb_max_batches = bench_cfg.get("neurobench_max_batches", 5)
    quant_max_batches = bench_cfg.get("quantization_max_batches", 5)

    test_loader = datamodule.test_dataloader()
    y_true: list[int] = []
    y_pred: list[int] = []
    spike_accum = SpikeStatsAccumulator()

    first_batch_x: torch.Tensor | None = None
    first_batch_len: torch.Tensor | None = None
    last_spike_records: dict[str, torch.Tensor] = {}
    last_bs = 1

    # Accumulate theoretical SynOps across test batches weighted by sample count
    total_ac_ops = 0.0
    total_mac_ops = 0.0
    total_samples = 0
    synops_meta: dict[str, Any] = {}

    for x, y, lengths in test_loader:
        if first_batch_x is None:
            first_batch_x = x.clone()
            first_batch_len = lengths.clone()
        x_dev = x.to(dev)
        len_dev = lengths.to(dev)
        out = model.forward_with_stats(x_dev, lengths=len_dev)
        preds = out.logits.argmax(dim=-1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(y.tolist())

        bs = int(x.shape[0])
        seq_len = int(x.shape[1])
        if out.spike_records:
            spike_accum.update(out.spike_records, batch_size=bs)
            last_spike_records = out.spike_records
        last_bs = bs

        batch_syn = estimate_theoretical_synops(
            model,
            spike_records=out.spike_records,
            batch_size=bs,
            seq_len=seq_len,
        )
        total_ac_ops += float(batch_syn.get("effective_ac_ops_per_sample", 0.0)) * bs
        total_mac_ops += float(batch_syn.get("dense_mac_ops_per_sample", 0.0)) * bs
        total_samples += bs
        synops_meta = batch_syn

    task_metrics = compute_classification_metrics(
        y_true,
        y_pred,
        num_classes=datamodule.metadata.num_classes,
        include_confusion_matrix=True,
    )
    spike_stats = spike_accum.compute(exclude_input=True)
    ann_sparsity = (
        {"available": False, "reason": "Spiking model evaluated via spike_sparsity"}
        if spike_stats.get("available")
        else compute_ann_activation_sparsity(model, test_loader, device=dev, max_batches=10)
    )

    mean_ac = total_ac_ops / max(1, total_samples)
    mean_mac = total_mac_ops / max(1, total_samples)
    synops_summary = {
        **synops_meta,
        "samples_evaluated": total_samples,
        "effective_ac_ops_per_sample": float(mean_ac),
        "dense_mac_ops_per_sample": float(mean_mac),
    }

    est_energy = estimate_operation_energy(effective_ac_ops=mean_ac, dense_mac_ops=mean_mac)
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

    report: dict[str, Any] = {
        "dataset": datamodule.metadata.name,
        "model_architecture": str(cfg.get("model", {}).get("architecture", model.model_family)),
        "model_family": model.model_family,
        "seed": int(cfg.get("reproducibility", {}).get("seed", 42)),
        "device": str(dev),
        "task_performance": task_metrics,
        "latency_and_throughput": latency_metrics,
        "spike_statistics": spike_stats,
        "ann_activation_sparsity": ann_sparsity,
        "synaptic_operations": synops_summary,
        "energy_estimated": est_energy,
        "energy_measured": meas_energy,
        "memory_footprint": memory_metrics,
        "quantization_sensitivity": quant_metrics,
        "neurobench": nb_metrics,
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
        run_name = f"bench_{report['dataset']}_{report['model_architecture']}_s{report['seed']}"
        tracker.start_run(run_name=run_name, tags={"stage": "benchmark", "parent_mlflow_run_id": mlflow_run_id or ""})
        flat_metrics: dict[str, float] = {
            "bench_accuracy": float(task_metrics["accuracy"]),
            "bench_f1_macro": float(task_metrics["f1_macro"]),
            "bench_single_latency_ms": float(latency_metrics["single_sample"]["model_inference"]["mean_ms"]),
            "bench_batch_latency_ms": float(latency_metrics["batched"]["model_inference"]["mean_ms"]),
            "bench_samples_per_sec": float(latency_metrics["batched"]["samples_per_sec"]),
            "bench_effective_ac_ops": float(mean_ac),
            "bench_dense_mac_ops": float(mean_mac),
            "bench_estimated_energy_uj": float(est_energy["estimated_total_energy_uj"]),
            "bench_param_count": float(memory_metrics["parameter_count"]),
        }
        if spike_stats.get("available"):
            flat_metrics["bench_spike_sparsity"] = float(spike_stats["spike_sparsity"])
            flat_metrics["bench_avg_firing_rate"] = float(spike_stats["average_firing_rate"])
        tracker.log_metrics(flat_metrics)
        if output_json_path is not None:
            tracker.log_artifact(output_json_path)
        tracker.end_run("FINISHED")

    return report
