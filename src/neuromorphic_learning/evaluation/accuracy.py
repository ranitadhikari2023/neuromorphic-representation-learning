"""Task performance evaluation metrics for classification and LM extensions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int | None = None,
    include_confusion_matrix: bool = True,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1-score, and optional confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.shape != y_p.shape or y_t.size == 0:
        raise ValueError(f"Mismatched or empty label arrays: {y_t.shape} vs {y_p.shape}")

    acc = float(accuracy_score(y_t, y_p))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_t, y_p, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_t, y_p, average="weighted", zero_division=0
    )

    result: dict[str, Any] = {
        "accuracy": acc,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "num_samples": int(y_t.size),
    }
    if include_confusion_matrix:
        labels = list(range(num_classes)) if num_classes is not None else None
        cm = confusion_matrix(y_t, y_p, labels=labels)
        result["confusion_matrix"] = cm.tolist()
    return result


def compute_lm_metrics(mean_cross_entropy_loss: float) -> dict[str, float]:
    """Compute cross-entropy loss and perplexity for language modelling extensions."""
    ppl = float(math.exp(min(float(mean_cross_entropy_loss), 50.0)))
    return {
        "cross_entropy_loss": float(mean_cross_entropy_loss),
        "perplexity": ppl,
    }
