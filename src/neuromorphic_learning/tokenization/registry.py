"""Factory registry for Phase 2 event tokenizers."""

from __future__ import annotations

from typing import Any

from neuromorphic_learning.tokenization.base import (
    BaseEventTokenizer,
    FixedFrameControlTokenizer,
)


def list_supported_tokenizers() -> tuple[str, ...]:
    """Return canonical Phase 2 tokenizer names."""
    return (
        "fixed_frame_control",
        "sigma_delta",
        "alif",
        "brf",
        "graded_spike",
        "dvs_spatial_patch",
    )


def build_tokenizer(cfg: dict[str, Any], num_channels: int = 700) -> BaseEventTokenizer:
    """Instantiate a Phase 2 event tokenizer from a resolved YAML config dictionary."""
    t_cfg = cfg.get("tokenizer", {})
    name = str(t_cfg.get("name", "")).lower()

    if name in ("fixed_frame_control", "fixed_frame", "toframe"):
        return FixedFrameControlTokenizer(
            input_channels=num_channels,
            n_time_bins=int(t_cfg.get("n_time_bins", 100)),
            time_window=t_cfg.get("time_window"),
            normalize=str(t_cfg.get("normalize", "binary")),
        )

    if name == "sigma_delta":
        from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer

        return SigmaDeltaTokenizer(
            input_channels=num_channels,
            token_dim=int(t_cfg.get("token_dim", num_channels)),
            threshold=float(t_cfg.get("threshold", 15.0)),
            norm_type=str(t_cfg.get("norm_type", "l2")),
            tau_r_us=t_cfg.get("tau_r_us"),
            step_us=float(t_cfg.get("step_us", 500.0)),
            reset_mode=str(t_cfg.get("reset_mode", "error_feedback")),
            binary_output=bool(t_cfg.get("binary_output", False)),
            max_tokens=t_cfg.get("max_tokens", 256),
            learnable_proj=bool(t_cfg.get("learnable_proj", False)),
        )

    if name in ("alif", "lif"):
        from neuromorphic_learning.tokenization.alif import ALIFTokenizer

        return ALIFTokenizer(
            input_channels=num_channels,
            token_dim=int(t_cfg.get("token_dim", 128)),
            dt_us=float(t_cfg.get("dt_us", 1000.0)),
            max_steps=int(t_cfg.get("max_steps", 1000)),
            tau_m_range_ms=tuple(t_cfg.get("tau_m_range_ms", (2.0, 20.0))),  # type: ignore[arg-type]
            tau_a_range_ms=tuple(t_cfg.get("tau_a_range_ms", (50.0, 500.0))),  # type: ignore[arg-type]
            beta_a=0.0 if name == "lif" else float(t_cfg.get("beta_a", 1.8)),
            v_th0=float(t_cfg.get("v_th0", 1.0)),
            min_active_spikes=int(t_cfg.get("min_active_spikes", 1)),
            target_tokens=float(t_cfg.get("target_tokens", 64.0)),
            lambda_tok=float(t_cfg.get("lambda_tok", 0.1)),
            lambda_spk=float(t_cfg.get("lambda_spk", 0.01)),
            max_tokens=t_cfg.get("max_tokens", 256),
            use_checkpointing=bool(t_cfg.get("use_checkpointing", False)),
            learnable_tau=bool(t_cfg.get("learnable_tau", True)),
            learnable_beta=False if name == "lif" else bool(t_cfg.get("learnable_beta", True)),
        )

    if name in ("brf", "rf"):
        from neuromorphic_learning.tokenization.brf import BRFTokenizer

        return BRFTokenizer(
            input_channels=num_channels,
            token_dim=int(t_cfg.get("token_dim", 128)),
            dt_us=float(t_cfg.get("dt_us", 1000.0)),
            max_steps=int(t_cfg.get("max_steps", 1000)),
            freq_range_hz=tuple(t_cfg.get("freq_range_hz", (2.0, 100.0))),  # type: ignore[arg-type]
            b_min=float(t_cfg.get("b_min", 1.0)),
            theta_0=float(t_cfg.get("theta_0", 0.3)),
            q_decay=float(t_cfg.get("q_decay", 0.9)),
            q_gamma=float(t_cfg.get("q_gamma", 0.5)),
            refractory_mode="hard_reset" if name == "rf" else str(t_cfg.get("refractory_mode", "balanced")),
            learnable_omega=bool(t_cfg.get("learnable_omega", True)),
            min_active_spikes=int(t_cfg.get("min_active_spikes", 1)),
            target_tokens=float(t_cfg.get("target_tokens", 64.0)),
            lambda_tok=float(t_cfg.get("lambda_tok", 0.1)),
            lambda_spk=float(t_cfg.get("lambda_spk", 0.01)),
            max_tokens=t_cfg.get("max_tokens", 256),
        )

    if name in ("graded_spike", "graded"):
        from neuromorphic_learning.tokenization.graded import GradedSpikeTokenizer

        base_cfg = {"tokenizer": dict(t_cfg.get("base_tokenizer", {"name": "alif"}))}
        base_tok = build_tokenizer(base_cfg, num_channels=num_channels)
        return GradedSpikeTokenizer(
            base_tokenizer=base_tok,
            payload_bits=int(t_cfg.get("payload_bits", 8)),
            symmetric=bool(t_cfg.get("symmetric", True)),
            qat_enabled=bool(t_cfg.get("qat_enabled", True)),
        )

    if name in ("dvs_spatial_patch", "spatial_patch"):
        from neuromorphic_learning.data.datasets.phase3.dvs_gesture_raw_events import (
            SpatialPatchEventTokenizer,
        )

        return SpatialPatchEventTokenizer(
            width=int(t_cfg.get("width", 32)),
            height=int(t_cfg.get("height", 32)),
            patch_size=int(t_cfg.get("patch_size", 4)),
            token_dim=int(t_cfg.get("token_dim", 64)),
            threshold=float(t_cfg.get("threshold", 24.0)),
            step_us=float(t_cfg.get("step_us", 5000.0)),
            max_tokens=t_cfg.get("max_tokens", 128),
            binary_output=bool(t_cfg.get("binary_output", True)),
        )

    raise ValueError(f"Unsupported tokenizer '{name}'. Supported: {list_supported_tokenizers()}")
