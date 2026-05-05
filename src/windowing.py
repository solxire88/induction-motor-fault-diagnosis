"""Windowing utilities. Builds an index of fixed-length windows from grouped time series."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def make_window_index(
    df: pd.DataFrame,
    window_samples: int,
    overlap: float,
    group_cols: Sequence[str] = ("source_file",),
    meta_cols: Sequence[str] = ("label", "fault_code", "load", "experiment", "source_file"),
    time_col: str = "time_s",
) -> pd.DataFrame:
    """Create a metadata DataFrame describing each window — one row per window.

    The original signal is **not** copied. Each row carries the absolute index
    range (`start_idx`, `end_idx`) into the source DataFrame. Downstream code
    can then call `df.iloc[start_idx:end_idx]` to retrieve the samples.

    Args:
        df: source DataFrame with a monotonic per-group time axis.
        window_samples: number of samples per window.
        overlap: fractional overlap, e.g. 0.5 for 50%.
        group_cols: columns whose unique combinations define recordings.
        meta_cols: metadata columns to attach to each window (taken from the first row of the group).
        time_col: name of the time column to capture window start/end timestamps.

    Returns:
        DataFrame with columns:
        ``window_id, start_idx, end_idx, start_time_s, end_time_s, <group_cols...>, <meta_cols...>``.
        ``window_id`` is a unique integer per window starting at 0.
    """
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    step = max(1, int(round(window_samples * (1 - overlap))))

    rows = []
    wid = 0
    # groupby preserves DataFrame ordering, but we also need original positional indices
    df = df.reset_index(drop=True)
    for keys, sub in df.groupby(list(group_cols), observed=True, sort=False):
        sub_idx = sub.index.to_numpy()        # positional indices into df
        n = len(sub_idx)
        if n < window_samples:
            continue
        starts = np.arange(0, n - window_samples + 1, step)
        meta_first = sub.iloc[0]
        time_arr = sub[time_col].to_numpy()
        for s in starts:
            e = s + window_samples
            row = {
                "window_id": wid,
                "start_idx": int(sub_idx[s]),
                "end_idx": int(sub_idx[e - 1]) + 1,        # exclusive
                "start_time_s": float(time_arr[s]),
                "end_time_s": float(time_arr[e - 1]),
            }
            for col in meta_cols:
                row[col] = meta_first[col]
            rows.append(row)
            wid += 1
    return pd.DataFrame(rows)


def n_windows_per_signal(n_samples: int, window_samples: int, overlap: float) -> int:
    """Closed-form count of windows for a single signal of `n_samples` samples."""
    step = max(1, int(round(window_samples * (1 - overlap))))
    if n_samples < window_samples:
        return 0
    return (n_samples - window_samples) // step + 1


def iter_window_signals(
    df: pd.DataFrame,
    win_meta: pd.DataFrame,
    sensor_cols: Iterable[str],
) -> Iterable[tuple[int, dict[str, np.ndarray], pd.Series]]:
    """Generator yielding (window_id, {sensor: array}, meta_row) for each window.

    Streams signals one window at a time so memory stays bounded.
    """
    sensor_cols = list(sensor_cols)
    for _, row in win_meta.iterrows():
        s, e = int(row["start_idx"]), int(row["end_idx"])
        signals = {col: df[col].to_numpy()[s:e] for col in sensor_cols}
        yield int(row["window_id"]), signals, row
