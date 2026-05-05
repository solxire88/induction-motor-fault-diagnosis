"""Feature extraction — time-domain, frequency-domain, envelope, and temperature features.

All sensor windows are treated as 1-D float arrays. Functions return flat dicts of scalar features.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew


# ---------------------------------------------------------------------------
# Time-domain features
# ---------------------------------------------------------------------------


def time_domain(x: np.ndarray) -> Dict[str, float]:
    """Compute classic time-domain features from a 1-D signal.

    Returns 14 features:
        mean, std, var, min, max, ptp (peak-to-peak), rms,
        skew, kurt, crest, shape, impulse, margin, zcr (zero-crossing rate).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return {k: float("nan") for k in (
            "mean","std","var","min","max","ptp","rms","skew","kurt",
            "crest","shape","impulse","margin","zcr",
        )}
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if n > 1 else 0.0
    var = float(std**2)
    mx = float(x.max()); mn = float(x.min())
    ptp = mx - mn
    rms = float(np.sqrt(np.mean(x**2)))
    abs_mean = float(np.mean(np.abs(x)))
    sqrt_abs_mean = float(np.mean(np.sqrt(np.abs(x))) ** 2)
    peak = float(np.max(np.abs(x)))

    # Avoid divide-by-zero with tiny epsilon
    eps = 1e-12
    crest = peak / (rms + eps)
    shape = rms / (abs_mean + eps)
    impulse = peak / (abs_mean + eps)
    margin = peak / (sqrt_abs_mean + eps)

    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))

    return {
        "mean": mean, "std": std, "var": var, "min": mn, "max": mx, "ptp": ptp,
        "rms": rms, "skew": float(skew(x)), "kurt": float(kurtosis(x)),
        "crest": crest, "shape": shape, "impulse": impulse, "margin": margin,
        "zcr": zcr,
    }


# ---------------------------------------------------------------------------
# Frequency-domain features
# ---------------------------------------------------------------------------


def _spectrum(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Single-sided amplitude spectrum (mean removed)."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(x)) / n
    return f, mag


def frequency_domain(x: np.ndarray, fs: int, bands: list[tuple[float, float]] | None = None) -> Dict[str, float]:
    """FFT-based features from a 1-D signal.

    Returns 7 spectral shape features plus one band-energy ratio per band.
    Default bands: 0–500, 500–2000, 2000–10000, 10000–min(21000, fs/2).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 4:
        return {}

    f, mag = _spectrum(x, fs)
    p = mag**2
    p_sum = p.sum() + 1e-12
    p_norm = p / p_sum

    centroid = float((f * p_norm).sum())
    spread = float(np.sqrt(((f - centroid) ** 2 * p_norm).sum()))
    if spread > 0:
        z = (f - centroid) / spread
        sk = float((z**3 * p_norm).sum())
        ku = float((z**4 * p_norm).sum())
    else:
        sk = ku = 0.0
    entropy = float(-(p_norm[p_norm > 0] * np.log(p_norm[p_norm > 0])).sum())
    dom_idx = int(p.argmax())
    dom_freq = float(f[dom_idx])
    dom_mag = float(mag[dom_idx])

    feats = {
        "spec_centroid": centroid,
        "spec_spread": spread,
        "spec_skew": sk,
        "spec_kurt": ku,
        "spec_entropy": entropy,
        "dom_freq": dom_freq,
        "dom_mag": dom_mag,
    }

    if bands is None:
        nyq = fs / 2
        bands = [(0, 500), (500, 2000), (2000, 10000), (10000, min(21000, nyq))]
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        feats[f"band_{int(lo)}_{int(hi)}_energy"] = float(p[m].sum())
    return feats


# ---------------------------------------------------------------------------
# Envelope features (Hilbert)
# ---------------------------------------------------------------------------


def envelope_features(x: np.ndarray, fs: int) -> Dict[str, float]:
    """Hilbert-envelope features (4): env_mean, env_std, env_kurt, env_dom_freq.

    Diagnostic for bearing/rotor faults — the envelope's spectrum highlights
    low-frequency modulation hidden inside high-frequency carriers.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 4:
        return {"env_mean": float("nan"), "env_std": float("nan"),
                "env_kurt": float("nan"), "env_dom_freq": float("nan")}
    env = np.abs(sp_signal.hilbert(x - x.mean()))
    env_mean = float(env.mean())
    env_std = float(env.std(ddof=1)) if len(env) > 1 else 0.0
    env_kurt = float(kurtosis(env))
    f, mag = _spectrum(env - env_mean, fs)
    band = (f > 0) & (f <= 500)
    if band.any():
        env_dom = float(f[band][mag[band].argmax()])
    else:
        env_dom = float("nan")
    return {"env_mean": env_mean, "env_std": env_std,
            "env_kurt": env_kurt, "env_dom_freq": env_dom}


# ---------------------------------------------------------------------------
# Temperature features (slow signal — only stats + slope)
# ---------------------------------------------------------------------------


def temperature_features(x: np.ndarray) -> Dict[str, float]:
    """Mean / std / linear-slope of a slow temperature signal."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return {"temp_mean": float(x.mean()) if n else float("nan"),
                "temp_std": 0.0, "temp_slope": 0.0}
    t = np.arange(n, dtype=float)
    slope = float(np.polyfit(t, x, 1)[0])
    return {"temp_mean": float(x.mean()), "temp_std": float(x.std(ddof=1)), "temp_slope": slope}


# ---------------------------------------------------------------------------
# Combined per-window feature row
# ---------------------------------------------------------------------------


def compute_features_for_window(
    signals: Dict[str, np.ndarray],
    fs: int,
    accel_cols: list[str],
    mic_col: str,
    temp_col: str,
) -> Dict[str, float]:
    """Run every feature function over every sensor and return a flat dict.

    Naming convention: ``{sensor_short}_{feature}`` where sensor_short is the
    column name with spaces and units stripped.
    """
    def short(col: str) -> str:
        return col.split(" ")[0].lower() + (col[col.find(" ")+1] if "Acceler" in col else "")

    out: Dict[str, float] = {}
    for col in accel_cols + [mic_col]:
        x = signals[col]
        prefix = _prefix(col, accel_cols)
        for k, v in time_domain(x).items():
            out[f"{prefix}_{k}"] = v
        for k, v in frequency_domain(x, fs).items():
            out[f"{prefix}_{k}"] = v
        for k, v in envelope_features(x, fs).items():
            out[f"{prefix}_{k}"] = v
    for k, v in temperature_features(signals[temp_col]).items():
        out[k] = v
    return out


def _prefix(col: str, accel_cols: list[str]) -> str:
    """Short, valid-identifier prefix per sensor, e.g. 'acc1', 'mic'."""
    if col in accel_cols:
        return f"acc{accel_cols.index(col) + 1}"
    if "Microphone" in col:
        return "mic"
    if "Temperature" in col:
        return "temp"
    return col.split(" ")[0].lower()


def feature_dictionary(accel_cols: list[str], mic_col: str) -> list[dict]:
    """Build a list-of-dicts describing every feature this module produces.

    Used by NB 05 to materialize ``reports/tables/05_feature_dictionary.csv``.
    """
    desc = {
        "mean": "arithmetic mean",
        "std": "sample standard deviation",
        "var": "sample variance",
        "min": "minimum value",
        "max": "maximum value",
        "ptp": "peak-to-peak (max - min)",
        "rms": "root mean square = sqrt(mean(x^2))",
        "skew": "Fisher skewness",
        "kurt": "Fisher kurtosis (excess)",
        "crest": "crest factor = peak / rms",
        "shape": "shape factor = rms / mean(|x|)",
        "impulse": "impulse factor = peak / mean(|x|)",
        "margin": "margin factor = peak / mean(sqrt(|x|))^2",
        "zcr": "zero-crossing rate per sample",
        "spec_centroid": "spectral centroid (mean freq weighted by power)",
        "spec_spread": "spectral spread (sqrt of weighted variance around centroid)",
        "spec_skew": "spectral skewness (3rd standardized moment)",
        "spec_kurt": "spectral kurtosis (4th standardized moment)",
        "spec_entropy": "Shannon entropy of normalized PSD",
        "dom_freq": "frequency of maximum FFT magnitude",
        "dom_mag": "magnitude at the dominant frequency",
        "band_0_500_energy": "FFT power in 0–500 Hz",
        "band_500_2000_energy": "FFT power in 500–2000 Hz",
        "band_2000_10000_energy": "FFT power in 2–10 kHz",
        "band_10000_21000_energy": "FFT power in 10–21 kHz (≤ Nyquist)",
        "env_mean": "mean of Hilbert-envelope amplitude",
        "env_std": "std of Hilbert-envelope amplitude",
        "env_kurt": "kurtosis of envelope",
        "env_dom_freq": "dominant freq of envelope spectrum (0–500 Hz)",
        "temp_mean": "mean temperature in window",
        "temp_std": "std of temperature in window",
        "temp_slope": "linear slope of temperature vs time within window",
    }
    rows = []
    for col in accel_cols + [mic_col]:
        prefix = _prefix(col, accel_cols)
        for k, d in desc.items():
            if k.startswith("temp_"):
                continue
            rows.append({"feature": f"{prefix}_{k}", "sensor": col, "description": d})
    for k in ["temp_mean", "temp_std", "temp_slope"]:
        rows.append({"feature": k, "sensor": "Temperature", "description": desc[k]})
    return rows
