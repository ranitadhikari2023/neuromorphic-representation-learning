"""Unit tests for Phase 4 continuous-time decay approximations and contraction guarantees."""

from __future__ import annotations

import unittest

import numpy as np

from neuromorphic_learning.evaluation.phase4.decay_approximations import (
    SUPPORTED_DECAY_METHODS,
    DecayApproximationConfig,
    benchmark_decay_methods,
    compute_quantized_decay,
)


class TestDecayApproximations(unittest.TestCase):
    """Contract tests for exp(A * dt) approximation strategies and |A_bar| <= 1.0."""

    def test_all_decay_methods_satisfy_contraction_and_bounds(self) -> None:
        rng = np.random.default_rng(42)
        p_dim = 16
        lam_re = -np.exp(rng.uniform(-3.0, 0.5, size=p_dim))
        lam_im = rng.uniform(-10.0, 10.0, size=p_dim)
        dt_scale = np.exp(rng.uniform(-1.0, 1.0, size=p_dim))
        dt_us = np.array([[1.0, 500.0, 7996.0, 50000.0, 2000000.0]], dtype=np.float64)

        for method in SUPPORTED_DECAY_METHODS:
            cfg = DecayApproximationConfig(method=method, lut_size=128, quantize_bits=16, enforce_contraction=True)
            a_re, a_im, _ = compute_quantized_decay(lam_re, lam_im, dt_scale, dt_us, cfg)
            mags = np.sqrt(a_re**2 + a_im**2)
            self.assertLessEqual(float(np.max(mags)), 1.0 + 1e-9, f"Contraction violated for {method}")
            self.assertTrue(np.all(np.isfinite(a_re)))
            self.assertTrue(np.all(np.isfinite(a_im)))

    def test_log1p_lut_beats_uniform_lut_on_wide_dt_range(self) -> None:
        lam_re = np.array([-0.5, -2.0], dtype=np.float64)
        lam_im = np.array([3.0, -4.0], dtype=np.float64)
        dt_scale = np.ones(2, dtype=np.float64)
        dt_us = np.geomspace(1.0, 1_000_000.0, 50)[None, :]
        rows = benchmark_decay_methods(
            lam_re, lam_im, dt_scale, dt_us, methods=("uniform_lut", "log1p_lut", "pwl"), lut_sizes=(128,), timing_reps=5
        )
        by_m = {r["method"]: r for r in rows}
        self.assertLess(by_m["log1p_lut"]["mean_decay_error"], by_m["uniform_lut"]["mean_decay_error"])
        self.assertLess(by_m["pwl"]["mean_decay_error"], by_m["log1p_lut"]["mean_decay_error"])


if __name__ == "__main__":
    unittest.main()
