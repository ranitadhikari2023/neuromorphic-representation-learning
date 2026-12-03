"""Unified model factory from YAML configuration dictionaries."""

from __future__ import annotations

from typing import Any

from neuromorphic_learning.models.ann.gru import GRUBaseline
from neuromorphic_learning.models.ann.s5 import S5Baseline
from neuromorphic_learning.models.ann.time_conditioned_s5 import TimeConditionedS5
from neuromorphic_learning.models.ann.transformer import TransformerBaseline
from neuromorphic_learning.models.base import BaseSequenceModel
from neuromorphic_learning.models.snn.rate_snn import RateCodedSNN
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import SpikingSSMBaseline
from neuromorphic_learning.models.spiking_ssm.time_features import LogDtSequenceControl
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM


def build_model(
    cfg: dict[str, Any],
    input_dim: int,
    num_classes: int,
) -> BaseSequenceModel:
    """Instantiate a baseline model from resolved experiment configuration."""
    m_cfg = cfg.get("model", {})
    arch = str(m_cfg.get("architecture", "")).lower()

    if arch in ("gru", "ann_gru"):
        return GRUBaseline(
            input_dim=input_dim,
            hidden_dim=int(m_cfg.get("hidden_dim", 128)),
            num_classes=num_classes,
            num_layers=int(m_cfg.get("num_layers", 2)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            bidirectional=bool(m_cfg.get("bidirectional", False)),
            pooling=str(m_cfg.get("pooling", "last")),
            input_proj_dim=m_cfg.get("input_proj_dim"),
        )

    if arch in ("transformer", "ann_transformer"):
        return TransformerBaseline(
            input_dim=input_dim,
            d_model=int(m_cfg.get("d_model", 128)),
            num_classes=num_classes,
            nhead=int(m_cfg.get("nhead", 4)),
            num_layers=int(m_cfg.get("num_layers", 2)),
            dim_feedforward=int(m_cfg.get("dim_feedforward", 256)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            max_seq_len=int(m_cfg.get("max_seq_len", 2048)),
            pooling=str(m_cfg.get("pooling", "mean")),
        )

    if arch in ("s5", "ann_s5"):
        return S5Baseline(
            input_dim=input_dim,
            d_model=int(m_cfg.get("d_model", 128)),
            num_classes=num_classes,
            state_dim=int(m_cfg.get("state_dim", 64)),
            num_layers=int(m_cfg.get("num_layers", 2)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            pooling=str(m_cfg.get("pooling", "mean")),
        )

    if arch in ("snn_rate", "rate_snn", "lif_snn"):
        hidden_dims = m_cfg.get("hidden_dims", [128, 128])
        return RateCodedSNN(
            input_dim=input_dim,
            hidden_dims=[int(h) for h in hidden_dims],
            num_classes=num_classes,
            beta=float(m_cfg.get("beta", 0.9)),
            threshold=float(m_cfg.get("threshold", 1.0)),
            learn_beta=bool(m_cfg.get("learn_beta", False)),
            learn_threshold=bool(m_cfg.get("learn_threshold", False)),
            reset_mechanism=str(m_cfg.get("reset_mechanism", "subtract")),
            surrogate_name=str(m_cfg.get("surrogate_name", "fast_sigmoid")),
            surrogate_slope=float(m_cfg.get("surrogate_slope", 25.0)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            input_encoding=str(m_cfg.get("input_encoding", "rate_bernoulli")),
            num_substeps=int(m_cfg.get("num_substeps", 1)),
            rate_gain=float(m_cfg.get("rate_gain", 1.0)),
            rate_offset=float(m_cfg.get("rate_offset", 0.0)),
            prob_mapping=str(m_cfg.get("prob_mapping", "sigmoid")),
            readout_mode=str(m_cfg.get("readout_mode", "rate")),
        )

    if arch in ("spiking_ssm", "spiking_ssms", "sdn_ss4d"):
        return SpikingSSMBaseline(
            input_dim=input_dim,
            d_model=int(m_cfg.get("d_model", 128)),
            num_classes=num_classes,
            d_state=int(m_cfg.get("d_state", 64)),
            num_layers=int(m_cfg.get("num_layers", 2)),
            neuron_type=str(m_cfg.get("neuron_type", "sdn")),
            dropout=float(m_cfg.get("dropout", 0.1)),
            bidirectional=bool(m_cfg.get("bidirectional", False)),
            pooling=str(m_cfg.get("pooling", "mean")),
        )

    if arch in ("time_conditioned_s5", "tc_s5", "variable_dt_s5"):
        return TimeConditionedS5(
            input_dim=input_dim,
            d_model=int(m_cfg.get("d_model", 128)),
            num_classes=num_classes,
            state_dim=int(m_cfg.get("state_dim", m_cfg.get("d_state", 64))),
            num_layers=int(m_cfg.get("num_layers", 2)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            pooling=str(m_cfg.get("pooling", "mean")),
            discretization=str(m_cfg.get("discretization", "zoh")),
            recurrence_mode=str(m_cfg.get("recurrence_mode", "parallel")),
            initial_dt_mode=str(m_cfg.get("initial_dt_mode", "onset")),
            delta_t_mode=str(m_cfg.get("delta_t_mode", "true_delta_t")),
            speed_scale=float(m_cfg.get("speed_scale", 1.0)),
            reference_dt_sec=float(m_cfg.get("reference_dt_sec", 0.01)),
        )

    if arch in ("variable_dt_spiking_ssm", "var_dt_spiking_ssm", "spiking_ssm_var_dt"):
        return VariableDtSpikingSSM(
            input_dim=input_dim,
            d_model=int(m_cfg.get("d_model", 128)),
            num_classes=num_classes,
            state_dim=int(m_cfg.get("state_dim", m_cfg.get("d_state", 64))),
            num_layers=int(m_cfg.get("num_layers", 2)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            pooling=str(m_cfg.get("pooling", "mean")),
            discretization=str(m_cfg.get("discretization", "zoh")),
            spiking_mode=str(m_cfg.get("spiking_mode", "parallel_no_reset")),
            output_mode=str(m_cfg.get("output_mode", "binary")),
            recurrence_mode=str(m_cfg.get("recurrence_mode", "parallel")),
            initial_dt_mode=str(m_cfg.get("initial_dt_mode", "onset")),
            delta_t_mode=str(m_cfg.get("delta_t_mode", "true_delta_t")),
            speed_scale=float(m_cfg.get("speed_scale", 1.0)),
            reference_dt_sec=float(m_cfg.get("reference_dt_sec", 0.01)),
            learnable_vth=bool(m_cfg.get("learnable_vth", True)),
            qat_enabled=bool(m_cfg.get("qat_enabled", False)),
            qat_weight_bits=int(m_cfg.get("qat_weight_bits", 8)),
            qat_state_bits=int(m_cfg.get("qat_state_bits", 16)),
        )

    if arch in ("s5_log_dt", "s5_plus_log_dt"):
        inner_s5 = S5Baseline(
            input_dim=input_dim + 1,
            d_model=int(m_cfg.get("d_model", 128)),
            num_classes=num_classes,
            state_dim=int(m_cfg.get("state_dim", m_cfg.get("d_state", 64))),
            num_layers=int(m_cfg.get("num_layers", 2)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            pooling=str(m_cfg.get("pooling", "mean")),
        )
        return LogDtSequenceControl(
            inner_backbone=inner_s5,
            initial_dt_mode=str(m_cfg.get("initial_dt_mode", "onset")),
            delta_t_mode=str(m_cfg.get("delta_t_mode", "true_delta_t")),
            speed_scale=float(m_cfg.get("speed_scale", 1.0)),
            reference_dt_sec=float(m_cfg.get("reference_dt_sec", 0.01)),
        )

    if arch in ("spiking_ssm_log_dt", "spiking_ssm_plus_log_dt"):
        inner_ssm = SpikingSSMBaseline(
            input_dim=input_dim + 1,
            d_model=int(m_cfg.get("d_model", 128)),
            num_classes=num_classes,
            d_state=int(m_cfg.get("d_state", m_cfg.get("state_dim", 64))),
            num_layers=int(m_cfg.get("num_layers", 2)),
            neuron_type=str(m_cfg.get("neuron_type", "sdn")),
            dropout=float(m_cfg.get("dropout", 0.1)),
            bidirectional=bool(m_cfg.get("bidirectional", False)),
            pooling=str(m_cfg.get("pooling", "mean")),
        )
        return LogDtSequenceControl(
            inner_backbone=inner_ssm,
            initial_dt_mode=str(m_cfg.get("initial_dt_mode", "onset")),
            delta_t_mode=str(m_cfg.get("delta_t_mode", "true_delta_t")),
            speed_scale=float(m_cfg.get("speed_scale", 1.0)),
            reference_dt_sec=float(m_cfg.get("reference_dt_sec", 0.01)),
        )

    raise ValueError(f"Unsupported model architecture: {arch}")
