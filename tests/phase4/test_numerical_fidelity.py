"""Unit tests for Phase 4 numerical fidelity metrics and SQNR calculations."""

from __future__ import annotations

import unittest

import numpy as np

from neuromorphic_learning.evaluation.phase4.numerical_fidelity import (
    compute_fidelity_metrics,
    compute_weight_sqnr_db,
)


class TestNumericalFidelity(unittest.TestCase):
    """Contract tests for fidelity metrics across conversion chain tiers."""

    def test_fidelity_metrics_exact_and_perturbed(self) -> None:
        y_true = np.array([0, 1, 2, 3], dtype=np.int64)
        fp_logits = np.eye(4, dtype=np.float64) * 5.0
        ts_logits = fp_logits + np.array([[0.05, 0.0, 0.0, 0.0]] * 4)

        m = compute_fidelity_metrics(y_true=y_true, fp32_logits=fp_logits, test_logits=ts_logits)
        self.assertAlmostEqual(m["fp32_accuracy"], 1.0)
        self.assertAlmostEqual(m["target_accuracy"], 1.0)
        self.assertAlmostEqual(m["delta_accuracy_pp"], 0.0)
        self.assertAlmostEqual(m["prediction_agreement_pct"], 100.0)
        self.assertGreater(m["logit_cosine_similarity_mean"], 0.999)

    def test_weight_sqnr(self) -> None:
        fp = np.linspace(-1.0, 1.0, 1000)
        q = np.round(fp * 127.0) / 127.0
        res = compute_weight_sqnr_db(fp, q)
        self.assertGreater(res["sqnr_db"], 40.0)
        self.assertLess(res["max_abs_err"], 0.01)


if __name__ == "__main__":
    unittest.main()
