"""WP2.1 Differential & Edge-Case Tests for Event-Driven SigmaDeltaTokenizer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuromorphic_learning.data.base import RawEventBatch, sparse_event_collate
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer


def _make_batch(
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    num_channels: int = 32,
    *,
    validate: bool = True,
) -> RawEventBatch:
    items = []
    for idx, (t_us, x, p, dur) in enumerate(samples):
        items.append(
            (
                {
                    "t_us": t_us.astype(np.int64),
                    "x": x.astype(np.int64),
                    "p": p.astype(np.int8),
                    "duration_us": float(dur),
                },
                idx % 5,
            )
        )
    return sparse_event_collate(items, num_channels=num_channels, validate=validate)


def _assert_bit_identical(
    tok_opt: SigmaDeltaTokenizer,
    batch: RawEventBatch,
    *,
    max_tokens: int | None = 64,
) -> None:
    out_opt = tok_opt(batch, max_tokens=max_tokens)
    out_ref = tok_opt.forward_reference(batch, max_tokens=max_tokens)

    assert out_opt.tokens.shape == out_ref.tokens.shape
    assert out_opt.tokens.dtype == out_ref.tokens.dtype
    assert out_opt.token_lengths.shape == out_ref.token_lengths.shape
    assert out_opt.token_lengths.dtype == out_ref.token_lengths.dtype
    assert out_opt.token_timestamps_us is not None
    assert out_ref.token_timestamps_us is not None
    assert out_opt.token_timestamps_us.shape == out_ref.token_timestamps_us.shape
    assert out_opt.token_timestamps_us.dtype == out_ref.token_timestamps_us.dtype

    assert torch.equal(out_opt.tokens, out_ref.tokens)
    assert torch.equal(out_opt.token_lengths, out_ref.token_lengths)
    assert torch.equal(out_opt.token_timestamps_us, out_ref.token_timestamps_us)


def test_default_mode_and_oracle_separation() -> None:
    tok = SigmaDeltaTokenizer(input_channels=16, threshold=10.0)
    assert tok.mode == "event_driven"

    tok_ref = SigmaDeltaTokenizer(input_channels=16, threshold=10.0, mode="reference")
    assert tok_ref.mode == "reference"


@pytest.mark.parametrize("reset_mode", ["soft_reset", "error_feedback"])
@pytest.mark.parametrize("binary_output", [True, False])
def test_edge_cases_l1_pure_integrator(reset_mode: str, binary_output: bool) -> None:
    rng = np.random.default_rng(123)
    samples = [
        # 1. Empty event sequence
        (np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int8), 50000.0),
        # 2. Very few events (below threshold)
        (np.array([100, 700], dtype=np.int64), np.array([1, 2], dtype=np.int64), np.array([1, 1], dtype=np.int8), 10000.0),
        # 3. Simultaneous timestamps + repeated channel events
        (
            np.array([500, 500, 500, 500, 1000, 1000], dtype=np.int64),
            np.array([3, 3, 3, 7, 3, 7], dtype=np.int64),
            np.array([1, 1, 1, 1, 1, 1], dtype=np.int8),
            5000.0,
        ),
        # 4. Exact 500 us window boundaries & final partial window
        (
            np.array([0, 499, 500, 999, 1000, 1499, 1500, 1750], dtype=np.int64),
            np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64),
            np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int8),
            1800.0,
        ),
        # 5. High-event-density sample
        (
            np.sort(rng.integers(0, 200000, size=2000, dtype=np.int64)),
            rng.integers(0, 32, size=2000, dtype=np.int64),
            np.ones(2000, dtype=np.int8),
            200000.0,
        ),
        # 6. Out-of-order timestamps
        (
            np.array([3000, 100, 2500, 100, 1500, 499, 500], dtype=np.int64),
            np.array([1, 2, 3, 2, 4, 5, 6], dtype=np.int64),
            np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.int8),
            4000.0,
        ),
    ]
    batch = _make_batch(samples, num_channels=32, validate=False)
    tok = SigmaDeltaTokenizer(
        input_channels=32,
        token_dim=32,
        threshold=4.0,
        norm_type="l1",
        tau_r_us=None,
        step_us=500.0,
        reset_mode=reset_mode,
        binary_output=binary_output,
        max_tokens=32,
        mode="event_driven",
    )
    _assert_bit_identical(tok, batch, max_tokens=32)
    # Also test B=1 individually for each edge case
    for i in range(len(samples)):
        b1 = _make_batch([samples[i]], num_channels=32, validate=False)
        _assert_bit_identical(tok, b1, max_tokens=32)


@pytest.mark.parametrize("norm_type", ["l1", "l2", "linf", "per_channel"])
@pytest.mark.parametrize("tau_r_us", [None, 10000.0])
@pytest.mark.parametrize("reset_mode", ["soft_reset", "error_feedback"])
@pytest.mark.parametrize("token_dim", [32, 16])
def test_general_configs_differential_equivalence(
    norm_type: str,
    tau_r_us: float | None,
    reset_mode: str,
    token_dim: int,
) -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(99)
    samples = []
    for b in range(4):
        if b == 0:
            samples.append(
                (np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int8), 10000.0)
            )
            continue
        n_ev = 150 + b * 50
        t_us = np.sort(rng.integers(0, 40000, size=n_ev, dtype=np.int64))
        x = rng.integers(0, 32, size=n_ev, dtype=np.int64)
        p = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_ev)
        samples.append((t_us, x, p, 40000.0))

    batch = _make_batch(samples, num_channels=32)
    tok = SigmaDeltaTokenizer(
        input_channels=32,
        token_dim=token_dim,
        threshold=2.5,
        norm_type=norm_type,
        tau_r_us=tau_r_us,
        step_us=500.0,
        reset_mode=reset_mode,
        binary_output=True,
        max_tokens=24,
        mode="event_driven",
    )
    _assert_bit_identical(tok, batch, max_tokens=24)

    # Also test B=1 on a non-empty sample
    b1 = _make_batch([samples[1]], num_channels=32)
    _assert_bit_identical(tok, b1, max_tokens=24)


def test_max_tokens_truncation_and_empty_fallback() -> None:
    # Fractional projected weights can trigger empty_trig fallback when delta < 1.0
    torch.manual_seed(7)
    t_us = np.array([100, 200, 300, 600, 700, 1200, 1800, 2400], dtype=np.int64)
    x = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    p = np.ones(8, dtype=np.int8)
    batch = _make_batch([(t_us, x, p, 3000.0)], num_channels=16)

    tok = SigmaDeltaTokenizer(
        input_channels=16,
        token_dim=12,
        threshold=0.3,
        norm_type="linf",
        tau_r_us=None,
        step_us=500.0,
        reset_mode="error_feedback",
        binary_output=True,
        max_tokens=2,
        mode="event_driven",
    )
    _assert_bit_identical(tok, batch, max_tokens=2)
