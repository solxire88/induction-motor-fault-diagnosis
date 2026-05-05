"""Metric computation, McNemar test, and CV comparison utilities."""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    task: str,
) -> dict:
    """Compute the standard suite of classification metrics.

    Args:
        y_true, y_pred: int label arrays.
        y_proba: probability scores (or decision scores). May be None.
        task: 'binary' or 'multiclass'.
    """
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    out["roc_auc"] = _safe_auc(y_true, y_proba, task)
    return out


def _safe_auc(y_true: np.ndarray, y_proba: Optional[np.ndarray], task: str) -> float:
    """ROC-AUC with graceful handling of missing probabilities and decision_function output."""
    if y_proba is None:
        return float("nan")
    try:
        if task == "binary":
            scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
            return float(roc_auc_score(y_true, scores))
        # Multiclass — need 2-D proba
        if y_proba.ndim != 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def mcnemar_test(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> dict:
    """McNemar paired test on two classifiers' predictions.

    Returns {'b': discordant_a_correct, 'c': discordant_b_correct, 'statistic': chi2, 'p_value': p}.
    Uses continuity-corrected chi-square approximation.
    """
    from scipy.stats import chi2 as chi2_dist

    correct_a = y_pred_a == y_true
    correct_b = y_pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = float(1 - chi2_dist.cdf(stat, df=1))
    return {"b": b, "c": c, "statistic": float(stat), "p_value": p}


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix with a fixed label list (so label order is consistent across models)."""
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
