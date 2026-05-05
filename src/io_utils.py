"""Lightweight I/O helpers — parquet, joblib, json, metrics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from . import config


def load_parquet(path: Path | str) -> pd.DataFrame:
    """Read parquet via pyarrow."""
    return pd.read_parquet(path)


def save_parquet(df: pd.DataFrame, path: Path | str) -> Path:
    """Write parquet via pyarrow, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def save_joblib(obj: Any, path: Path | str) -> Path:
    """Pickle an object via joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_joblib(path: Path | str) -> Any:
    """Load a joblib pickle."""
    return joblib.load(path)


def save_json(obj: Any, path: Path | str) -> Path:
    """Pretty-print a JSON-serializable object to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=str)
    return path


def save_metrics(df: pd.DataFrame, name: str, subdir: Path = config.METRICS_DIR) -> tuple[Path, Path]:
    """Persist a metrics DataFrame as both CSV and JSON. Returns (csv_path, json_path)."""
    subdir = Path(subdir)
    subdir.mkdir(parents=True, exist_ok=True)
    csv_path = subdir / f"{name}.csv"
    json_path = subdir / f"{name}.json"
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)
    return csv_path, json_path


def save_table(df: pd.DataFrame, name: str, subdir: Path = config.TABLES_DIR) -> Path:
    """Persist a summary DataFrame as CSV under reports/tables/."""
    subdir = Path(subdir)
    subdir.mkdir(parents=True, exist_ok=True)
    path = subdir / f"{name}.csv"
    df.to_csv(path, index=False)
    return path
