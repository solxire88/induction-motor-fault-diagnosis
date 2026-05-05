"""Sanity tests for src/windowing.py."""
import numpy as np
import pandas as pd
import pytest

from src import windowing


def _dummy_df(n_per_file: int = 100_000, n_files: int = 2) -> pd.DataFrame:
    """Two-file dummy DataFrame with monotonic time and constant metadata."""
    frames = []
    fs = 1000
    for i in range(n_files):
        t = np.arange(n_per_file) / fs
        frames.append(pd.DataFrame({
            "time_s": t,
            "Accelerometer 1 (m/s^2)": np.sin(2 * np.pi * 5 * t),
            "label": "Healthy",
            "fault_code": "H_H",
            "load": "Loaded",
            "experiment": i + 1,
            "source_file": f"file_{i}.csv",
        }))
    return pd.concat(frames, ignore_index=True)


def test_n_windows_per_signal_closed_form():
    assert windowing.n_windows_per_signal(420_000, 8_400, 0.5) == 99
    assert windowing.n_windows_per_signal(100, 50, 0.5) == 3
    assert windowing.n_windows_per_signal(40, 50, 0.5) == 0
    # No overlap → step == window length
    assert windowing.n_windows_per_signal(100, 50, 0.0) == 2


def test_make_window_index_count_matches_closed_form():
    df = _dummy_df(n_per_file=100_000, n_files=2)
    win = windowing.make_window_index(
        df=df,
        window_samples=10_000,
        overlap=0.5,
        group_cols=("source_file", "experiment"),
    )
    expected_per_file = windowing.n_windows_per_signal(100_000, 10_000, 0.5)
    assert len(win) == expected_per_file * 2


def test_make_window_index_indices_align_with_time():
    df = _dummy_df(n_per_file=100_000, n_files=1)
    win = windowing.make_window_index(
        df=df, window_samples=10_000, overlap=0.5, group_cols=("source_file",),
    )
    # First window should start at the very first sample
    assert win.iloc[0]["start_idx"] == 0
    assert win.iloc[0]["start_time_s"] == pytest.approx(df.iloc[0]["time_s"])
    # Window step in samples = 5_000 (50% overlap)
    assert win.iloc[1]["start_idx"] == 5_000


def test_make_window_index_does_not_cross_groups():
    """Windows from one recording must never include indices from another."""
    df = _dummy_df(n_per_file=100_000, n_files=2)
    win = windowing.make_window_index(
        df=df, window_samples=10_000, overlap=0.5,
        group_cols=("source_file", "experiment"),
    )
    # For each window verify its index range falls inside one source_file
    for _, row in win.iterrows():
        s, e = int(row["start_idx"]), int(row["end_idx"])
        unique = df.iloc[s:e]["source_file"].unique()
        assert len(unique) == 1, f"window spans multiple files: {unique}"


def test_invalid_overlap_raises():
    df = _dummy_df(n_per_file=1000, n_files=1)
    with pytest.raises(ValueError):
        windowing.make_window_index(df, window_samples=100, overlap=1.0)
    with pytest.raises(ValueError):
        windowing.make_window_index(df, window_samples=100, overlap=-0.1)
