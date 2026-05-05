"""Reusable plotting helpers. Every saver writes PNG@300dpi (and optionally SVG)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from . import config

# Academic style — used everywhere
sns.set_theme(context="paper", style="whitegrid", font_scale=1.0)
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
    }
)


def save_fig(fig: Figure, name: str, subdir: str, also_svg: bool = False) -> Path:
    """Save a figure under reports/figures/<subdir>/<name>.png at 300 dpi.

    Args:
        fig: matplotlib Figure.
        name: filename without extension.
        subdir: subfolder under reports/figures/ (e.g. "01_data_understanding").
        also_svg: if True, also writes an SVG copy alongside.

    Returns:
        Path to the PNG file.
    """
    out_dir = config.FIGS_DIR / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    if also_svg:
        fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    return png


def class_bar(
    counts: pd.Series,
    title: str,
    xlabel: str = "Class",
    ylabel: str = "Count",
    annotate_pct: bool = True,
) -> Figure:
    """Bar plot of class counts with optional percent annotations."""
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = counts.sort_values(ascending=False)
    palette = sns.color_palette("viridis", n_colors=len(counts))
    bars = ax.bar(counts.index.astype(str), counts.values, color=palette)
    if annotate_pct:
        total = counts.sum()
        for bar, v in zip(bars, counts.values):
            pct = 100 * v / total
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return fig


def confusion_grid(
    cms: dict[str, np.ndarray],
    class_names: Sequence[str],
    title: str = "Confusion matrices",
    ncols: int = 3,
    normalize: bool = False,
) -> Figure:
    """Small-multiples grid of confusion matrices, one per model."""
    n = len(cms)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.0 * nrows), squeeze=False)
    axes_flat = axes.ravel()
    for i, (name, cm) in enumerate(cms.items()):
        ax = axes_flat[i]
        m = cm.astype(float)
        if normalize:
            row_sum = m.sum(axis=1, keepdims=True)
            m = np.divide(m, row_sum, where=row_sum != 0)
        sns.heatmap(
            m,
            annot=True,
            fmt=".2f" if normalize else ".0f",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            annot_kws={"size": 8},
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Pred")
        ax.set_ylabel("True")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def roc_overlay(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    title: str = "ROC curves",
) -> Figure:
    """Overlay ROC curves. curves[name] = (fpr, tpr, auc)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    return fig


def pr_overlay(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    title: str = "Precision-recall curves",
) -> Figure:
    """Overlay PR curves. curves[name] = (precision, recall, ap)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (prec, rec, ap) in curves.items():
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    return fig


def metric_bar(
    df: pd.DataFrame,
    metric: str,
    model_col: str = "model",
    title: str | None = None,
    hue: str | None = None,
) -> Figure:
    """Horizontal bar plot of a metric across models."""
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(df) + 2))
    sub = df.sort_values(metric, ascending=True)
    if hue and hue in sub.columns:
        sns.barplot(data=sub, y=model_col, x=metric, hue=hue, ax=ax)
    else:
        sns.barplot(data=sub, y=model_col, x=metric, ax=ax, palette="viridis")
    ax.set_title(title or f"{metric} by model")
    ax.set_xlim(0, 1)
    return fig


def feature_dist_grid(
    df: pd.DataFrame,
    features: Sequence[str],
    hue: str,
    ncols: int = 4,
    title: str = "Feature distributions",
) -> Figure:
    """KDE small-multiples for top features, colored by class."""
    n = len(features)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 2.5 * nrows), squeeze=False)
    axes_flat = axes.ravel()
    for i, feat in enumerate(features):
        ax = axes_flat[i]
        for cls, sub in df.groupby(hue, observed=True):
            sns.kdeplot(sub[feat].dropna(), ax=ax, label=str(cls), linewidth=1.0)
        ax.set_title(feat, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
        if i == 0:
            ax.legend(fontsize=7, loc="best")
    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def windowing_diagram(window_samples: int, overlap: float, total_samples: int = 30000) -> Figure:
    """Schematic showing how fixed windows + overlap tile a long signal."""
    step = int(window_samples * (1 - overlap))
    fig, ax = plt.subplots(figsize=(11, 3))
    t = np.arange(total_samples)
    sig = np.sin(2 * np.pi * 5 * t / total_samples)
    ax.plot(t, sig, color="0.4", linewidth=0.8)
    starts = list(range(0, total_samples - window_samples + 1, step))
    cmap = sns.color_palette("Set2", n_colors=len(starts))
    for i, s in enumerate(starts):
        ax.axvspan(s, s + window_samples, color=cmap[i % len(cmap)], alpha=0.25)
        ax.text(
            s + window_samples / 2,
            1.15,
            f"w{i}",
            ha="center",
            fontsize=8,
            color="black",
        )
    ax.set_title(f"Windowing: {window_samples} samples, {int(overlap*100)}% overlap")
    ax.set_xlabel("Sample index")
    ax.set_ylim(-1.4, 1.4)
    return fig


def small_multiples_signals(
    samples: dict[str, dict[str, np.ndarray]],
    sensors: Iterable[str],
    fs: int,
    title: str,
    seconds: float = 0.01,
) -> Figure:
    """One row per sensor, one column per class — first `seconds` of each signal.

    Args:
        samples: outer key = class label, inner dict = {sensor_name: 1D array}.
        sensors: ordered list of sensor names (rows).
        fs: sample rate.
        title: figure title.
        seconds: length to plot.
    """
    sensors = list(sensors)
    classes = list(samples.keys())
    n_show = int(seconds * fs)
    fig, axes = plt.subplots(
        len(sensors),
        len(classes),
        figsize=(2.6 * len(classes), 1.7 * len(sensors)),
        sharex=True,
        squeeze=False,
    )
    t = np.arange(n_show) / fs
    for r, sensor in enumerate(sensors):
        for c, cls in enumerate(classes):
            ax = axes[r, c]
            x = samples[cls].get(sensor)
            if x is not None and len(x) >= n_show:
                ax.plot(t, x[:n_show], linewidth=0.6)
            if r == 0:
                ax.set_title(cls, fontsize=8)
            if c == 0:
                ax.set_ylabel(sensor.split(" ")[0], fontsize=8)
            ax.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel("Time (s)", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
