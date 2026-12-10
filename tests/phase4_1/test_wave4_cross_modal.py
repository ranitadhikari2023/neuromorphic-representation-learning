"""Wave 4 regression tests for cross-modal data, tokenization, and fixed-point inference."""

from __future__ import annotations

import numpy as np
import torch

from neuromorphic_learning.data.base import sparse_event_collate
from neuromorphic_learning.data.datasets.phase3.dvs_gesture_raw_events import (
    SpatialPatchEventTokenizer,
    serialize_dvs_events_to_channels,
)
from neuromorphic_learning.evaluation.phase4.decay_approximations import DecayApproximationConfig
from neuromorphic_learning.evaluation.phase4.fixed_point import (
    FixedPointVariableDtSpikingSSM,
    PlatformPrecisionContract,
    calibrate_fixed_point_scales,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer
from neuromorphic_learning.utils.reproducibility import set_seed


def test_nmnist_channel_serialization_bounds_and_order() -> None:
    dtype = np.dtype([("t", "<i8"), ("x", "<i8"), ("y", "<i8"), ("p", "<i8")])
    events = np.array(
        [(3000, 33, 33, 1), (1000, 0, 0, 0), (2000, 1, 0, 1), (2500, 99, 99, 5)],
        dtype=dtype,
    )
    t_t, ch_t, p_t, dur = serialize_dvs_events_to_channels(events, width=34, height=34)
    assert t_t.tolist() == [1000, 2000, 2500, 3000]
    assert ch_t.tolist() == [0, 3, 2311, 2311]
    assert p_t.tolist() == [1, 1, 1, 1]
    assert dur == 3000.0


def test_nmnist_empty_events_serialization() -> None:
    dtype = np.dtype([("t", "<i8"), ("x", "<i8"), ("y", "<i8"), ("p", "<i8")])
    events = np.empty(0, dtype=dtype)
    t_t, ch_t, p_t, dur = serialize_dvs_events_to_channels(events, width=34, height=34)
    assert t_t.numel() == 0
    assert ch_t.numel() == 0
    assert p_t.numel() == 0
    assert dur == 1.0


def test_sigma_delta_nmnist_deterministic_tokenization() -> None:
    tok = SigmaDeltaTokenizer(
        input_channels=2312,
        token_dim=2312,
        threshold=10.0,
        norm_type="l1",
        step_us=500.0,
        reset_mode="soft_reset",
        binary_output=False,
        max_tokens=32,
        mode="event_driven",
    )
    s1 = {
        "t_us": torch.arange(500, 10500, 500, dtype=torch.int64),
        "x": torch.arange(20, dtype=torch.int64) * 100 % 2312,
        "p": torch.ones(20, dtype=torch.int8),
        "duration_us": 10000.0,
    }
    s_empty = {
        "t_us": torch.empty(0, dtype=torch.int64),
        "x": torch.empty(0, dtype=torch.int64),
        "p": torch.empty(0, dtype=torch.int8),
        "duration_us": 1.0,
    }
    batch = sparse_event_collate([(s1, 3), (s_empty, 7)], num_channels=2312)
    out1 = tok(batch)
    out2 = tok(batch)
    assert out1.tokens.shape[0] == 2
    assert out1.tokens.shape[2] == 2312
    assert int(out1.token_lengths[0].item()) >= 1
    assert int(out1.token_lengths[1].item()) == 0
    assert torch.allclose(out1.tokens, out2.tokens)
    assert torch.equal(out1.token_timestamps_us, out2.token_timestamps_us)


def test_spatial_patch_tokenizer_edge_cases_and_monotonic_timestamps() -> None:
    tok = SpatialPatchEventTokenizer(
        width=32,
        height=32,
        patch_size=4,
        token_dim=64,
        threshold=4.0,
        step_us=5000.0,
        max_tokens=8,
        binary_output=False,
    )
    s_long = {
        "t_us": torch.arange(1000, 201000, 1000, dtype=torch.int64),
        "x": torch.arange(200, dtype=torch.int64) * 17 % 2048,
        "p": torch.ones(200, dtype=torch.int8),
        "duration_us": 200000.0,
    }
    s_empty = {
        "t_us": torch.empty(0, dtype=torch.int64),
        "x": torch.empty(0, dtype=torch.int64),
        "p": torch.empty(0, dtype=torch.int8),
        "duration_us": 1.0,
    }
    batch = sparse_event_collate([(s_long, 0), (s_empty, 1)], num_channels=2048)
    out = tok(batch)
    assert out.tokens.shape[1] <= 8
    assert out.tokens.shape[2] == 64
    assert int(out.token_lengths[0].item()) <= 8
    assert int(out.token_lengths[1].item()) == 0
    ts0 = out.token_timestamps_us[0, : int(out.token_lengths[0].item())]
    assert torch.all(ts0[1:] > ts0[:-1])


def test_cross_modal_fixed_point_compatibility_sp2_and_l2() -> None:
    set_seed(42)
    for input_dim, num_classes in [(2312, 10), (64, 11)]:
        model = VariableDtSpikingSSM(
            input_dim=input_dim,
            d_model=64,
            num_classes=num_classes,
            state_dim=32,
            num_layers=2,
            dropout=0.0,
            pooling="mean",
            discretization="dirac",
            spiking_mode="parallel_no_reset",
            output_mode="graded_8bit",
            recurrence_mode="parallel",
            initial_dt_mode="onset",
            delta_t_mode="true_delta_t",
            reference_dt_sec=0.01,
            qat_enabled=True,
        ).eval()

        x = torch.randn(4, 12, input_dim) * 0.5
        ts = torch.arange(1, 13, dtype=torch.float64).unsqueeze(0).expand(4, 12) * 1000.0
        lengths = torch.tensor([12, 10, 8, 6], dtype=torch.long)

        with torch.no_grad():
            fp_logits = model(x, lengths=lengths, timestamps_us=ts)
            assert torch.isfinite(fp_logits).all()

        scales = calibrate_fixed_point_scales(
            model,
            [(x, lengths, ts)],
        )
        for contract in (
            PlatformPrecisionContract.spinnaker2_int16(),
            PlatformPrecisionContract.loihi2_24bit(),
        ):
            fx_model = FixedPointVariableDtSpikingSSM(
                fp32_model=model,
                contract=contract,
                decay_cfg=DecayApproximationConfig(method="log1p_lut", lut_size=256, quantize_bits=16),
                calibration=scales,
            )
            fx_out = fx_model.forward_numpy(
                x.numpy().astype(np.float32),
                lengths.numpy(),
                ts.numpy(),
            )
            assert fx_out["logits"].shape == (4, num_classes)
            assert np.isfinite(fx_out["logits"]).all()
            assert fx_out["max_a_bar_abs"] <= 1.0 + 1e-6
