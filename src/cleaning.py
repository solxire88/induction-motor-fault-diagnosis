"""Cleaning helpers: outlier flagging (MAD), monotonicity check, dtype downcast."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def flag_outliers_mad(
    df: pd.DataFrame,
    cols: Sequence[str],
    k: float = 6.0,
    group_col: str = "source_file",
) -> pd.Series:
    """Flag rows whose value in any of `cols` lies beyond median ± k·MAD per group.

    Uses Median Absolute Deviation (robust scale). Returns a boolean Series
    aligned with df.index — True means at least one sensor is an outlier in that row.

    Args:
        df: input DataFrame.
        cols: numeric columns to check.
        k: cutoff multiple of MAD (default 6 ≈ 4σ for Gaussian data).
        group_col: column to group by (e.g. each recording file).
    """
    flag = pd.Series(False, index=df.index)
    for _, sub in df.groupby(group_col, observed=True):
        for col in cols:
            x = sub[col].to_numpy(dtype=float)
            med = np.nanmedian(x)
            mad = np.nanmedian(np.abs(x - med))
            if mad == 0:
                continue
            lo, hi = med - k * 1.4826 * mad, med + k * 1.4826 * mad
            flag.loc[sub.index] |= (sub[col] < lo) | (sub[col] > hi)
    return flag


def check_monotonic(df: pd.DataFrame, time_col: str = "time_s", group_col: str = "source_file") -> pd.DataFrame:
    """Per-group check: is `time_col` strictly increasing?

    Returns a DataFrame with columns [group, n_rows, monotonic_increasing, n_resets].
    """
    rows = []
    for name, sub in df.groupby(group_col, observed=True):
        diffs = np.diff(sub[time_col].to_numpy())
        rows.append(
            {
                group_col: name,
                "n_rows": len(sub),
                "monotonic_increasing": bool((diffs > 0).all()),
                "n_resets": int((diffs <= 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def downcast_floats(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Cast specified columns to float32 in place. Returns the same DataFrame."""
    for col in cols:
        if col in df.columns and df[col].dtype != np.float32:
            df[col] = df[col].astype(np.float32)
    return df


def memory_mb(df: pd.DataFrame) -> float:
    """Total memory footprint of a DataFrame in MB."""
    return float(df.memory_usage(deep=True).sum() / 1024**2)
