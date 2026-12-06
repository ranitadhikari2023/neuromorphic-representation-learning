"""Phase 4 Stream 3 hardware validation, fixed-point conversion, and co-design package."""

from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (
    calibrate_and_save_checkpoint,
    load_and_verify_checkpoint,
    load_calibrated_sigma_delta,
    sha256_bytes,
    sha256_file,
)
from neuromorphic_learning.evaluation.phase4.decay_approximations import (
    DecayApproximationConfig,
    benchmark_decay_methods,
    compute_quantized_decay,
)
from neuromorphic_learning.evaluation.phase4.fixed_point import (
    FixedPointTimeConditionedS5,
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
    calibrate_time_conditioned_s5_scales,
)
from neuromorphic_learning.evaluation.phase4.memory_estimator import (
    estimate_detailed_hardware_memory,
)
from neuromorphic_learning.evaluation.phase4.numerical_fidelity import (
    compute_fidelity_metrics,
    compute_weight_sqnr_db,
)
from neuromorphic_learning.evaluation.phase4.partitioning import (
    partition_for_loihi2,
    partition_for_spinnaker2,
)
from neuromorphic_learning.evaluation.phase4.provenance import (
    build_phase4_provenance,
    evaluate_phase4_gates,
)

__all__ = [
    "DecayApproximationConfig",
    "FixedPointTimeConditionedS5",
    "FixedPointVariableDtSpikingSSM",
    "PlatformPrecisionContract",
    "benchmark_decay_methods",
    "build_phase4_provenance",
    "calibrate_and_save_checkpoint",
    "calibrate_fixed_point_scales",
    "calibrate_time_conditioned_s5_scales",
    "compute_fidelity_metrics",
    "compute_quantized_decay",
    "compute_weight_sqnr_db",
    "estimate_detailed_hardware_memory",
    "evaluate_phase4_gates",
    "load_and_verify_checkpoint",
    "load_calibrated_sigma_delta",
    "partition_for_loihi2",
    "partition_for_spinnaker2",
    "sha256_bytes",
    "sha256_file",
]
