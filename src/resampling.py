"""SMOTE wrapper that only fires when the dataset is meaningfully imbalanced."""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE

from . import config


def imbalance_ratio(y: np.ndarray) -> float:
    """Ratio of largest class size to smallest class size (1.0 = perfectly balanced)."""
    _, counts = np.unique(y, return_counts=True)
    return float(counts.max() / counts.min())


def apply_smote_if_needed(
    X: np.ndarray,
    y: np.ndarray,
    threshold: float = 1.5,
    random_state: int = config.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Apply SMOTE only if class imbalance ratio exceeds `threshold`.

    Returns (X_out, y_out, applied). When the dataset is balanced enough,
    returns the originals untouched and `applied=False`.
    """
    ratio = imbalance_ratio(y)
    if ratio <= threshold:
        print(f"SMOTE skipped — class ratio {ratio:.3f} ≤ threshold {threshold}")
        return X, y, False
    print(f"Applying SMOTE — class ratio {ratio:.3f} > threshold {threshold}")
    sm = SMOTE(random_state=random_state)
    X_out, y_out = sm.fit_resample(X, y)
    return X_out, y_out, True
