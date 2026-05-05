"""Train/test splitting, target construction, scaling helpers."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

from . import config


def build_binary_target(df: pd.DataFrame, code_col: str = "fault_code") -> np.ndarray:
    """Return int8 array — 0 for Healthy, 1 for any Faulty class."""
    return (~df[code_col].astype(str).isin([config.HEALTHY_CODE])).astype(np.int8).to_numpy()


def build_multiclass_target(df: pd.DataFrame, code_col: str = "fault_code") -> tuple[np.ndarray, LabelEncoder]:
    """Encode `fault_code` as int labels using sklearn LabelEncoder. Returns (y, encoder)."""
    le = LabelEncoder()
    y = le.fit_transform(df[code_col].astype(str).to_numpy())
    return y, le


def group_split(
    X: pd.DataFrame,
    groups: np.ndarray,
    test_size: float = 0.2,
    random_state: int = config.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Single GroupShuffleSplit. Returns (train_idx, test_idx) into X.

    The same split must be applied to every target (binary, multiclass) so the
    train/test partition is identical across tasks.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, groups=groups))
    return train_idx, test_idx


def make_groups(df: pd.DataFrame, source_col: str = "source_file", exp_col: str = "experiment") -> np.ndarray:
    """Composite group key — one string per (source_file, experiment) pair."""
    return (df[source_col].astype(str) + "__" + df[exp_col].astype(str)).to_numpy()


def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    """Fit a StandardScaler on training data only."""
    sc = StandardScaler()
    sc.fit(X_train)
    return sc


def drop_low_variance(
    X: pd.DataFrame, threshold: float = 1e-8
) -> tuple[pd.DataFrame, list[str], VarianceThreshold]:
    """Remove near-zero-variance columns. Returns (X_kept, kept_columns, fitted_selector)."""
    sel = VarianceThreshold(threshold=threshold)
    sel.fit(X.values)
    mask = sel.get_support()
    kept = [c for c, k in zip(X.columns, mask) if k]
    return X[kept], kept, sel


def feature_columns(df: pd.DataFrame, meta: Iterable[str]) -> list[str]:
    """Return all DataFrame columns excluding metadata + window_id."""
    bad = set(meta) | {"window_id"}
    return [c for c in df.columns if c not in bad]
