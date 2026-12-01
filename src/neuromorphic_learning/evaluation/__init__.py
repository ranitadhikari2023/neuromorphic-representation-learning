"""Unified benchmarking and standardized evaluation metrics."""

from neuromorphic_learning.evaluation.accuracy import (
    compute_classification_metrics,
    compute_lm_metrics,
)
from neuromorphic_learning.evaluation.benchmark_runner import evaluate_full_benchmark
from neuromorphic_learning.evaluation.embeddings import (
    collect_model_embeddings,
    compute_classwise_embedding_stats,
    compute_embedding_dimensionality,
    compute_embedding_separability,
    evaluate_embedding_quality,
    evaluate_frozen_linear_probe,
    evaluate_temporal_sensitivity,
    summarize_token_budget_curve,
)
from neuromorphic_learning.evaluation.energy import (
    EnergyCostModel,
    estimate_operation_energy,
    estimate_split_operation_energy,
    get_measured_neuromorphic_energy_status,
    query_gpu_telemetry_note,
)
from neuromorphic_learning.evaluation.latency import measure_inference_latency
from neuromorphic_learning.evaluation.memory import (
    estimate_state_footprint_bytes,
    measure_inference_memory,
)
from neuromorphic_learning.evaluation.neurobench_adapter import (
    check_neurobench_compatibility,
    run_neurobench_evaluation,
)
from neuromorphic_learning.evaluation.quantization import evaluate_quantization_sensitivity
from neuromorphic_learning.evaluation.sparsity import (
    SpikeStatsAccumulator,
    compute_ann_activation_sparsity,
)
from neuromorphic_learning.evaluation.synops import estimate_theoretical_synops
from neuromorphic_learning.evaluation.tokens import (
    TokenizationOutput,
    TokenStatsAccumulator,
    compute_token_generation_metrics,
)

__all__ = [
    "EnergyCostModel",
    "SpikeStatsAccumulator",
    "TokenStatsAccumulator",
    "TokenizationOutput",
    "check_neurobench_compatibility",
    "collect_model_embeddings",
    "compute_ann_activation_sparsity",
    "compute_classification_metrics",
    "compute_classwise_embedding_stats",
    "compute_embedding_dimensionality",
    "compute_embedding_separability",
    "compute_lm_metrics",
    "compute_token_generation_metrics",
    "estimate_operation_energy",
    "estimate_split_operation_energy",
    "estimate_state_footprint_bytes",
    "estimate_theoretical_synops",
    "evaluate_embedding_quality",
    "evaluate_frozen_linear_probe",
    "evaluate_full_benchmark",
    "evaluate_quantization_sensitivity",
    "evaluate_temporal_sensitivity",
    "get_measured_neuromorphic_energy_status",
    "measure_inference_latency",
    "measure_inference_memory",
    "query_gpu_telemetry_note",
    "run_neurobench_evaluation",
    "summarize_token_budget_curve",
]
