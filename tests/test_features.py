"""Sanity tests for src/features.py — verify analytical values on synthetic signals."""
import numpy as np
import pytest

from src import features


FS = 42_000
N = 8_400


def _sine(freq: float, amp: float = 1.0, fs: int = FS, n: int = N) -> np.ndarray:
    t = np.arange(n) / fs
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float64)


def test_time_domain_sine_rms_matches_analytical():
    """RMS of unit sine ≈ 1/sqrt(2)."""
    x = _sine(1000.0)
    f = features.time_domain(x)
    assert f["rms"] == pytest.approx(1.0 / np.sqrt(2), rel=1e-2)
    assert f["mean"] == pytest.approx(0.0, abs=1e-3)
    # Discrete sampling rarely lands on the peak — allow a couple percent slack
    assert f["max"] == pytest.approx(1.0, abs=5e-3)
    assert f["min"] == pytest.approx(-1.0, abs=5e-3)
    assert f["ptp"] == pytest.approx(2.0, abs=1e-2)


def test_time_domain_zcr_matches_known_count():
    """A 1 kHz sine over 0.2 s @ 42 kHz crosses zero ~2 × 1000 × 0.2 = 400 times."""
    x = _sine(1000.0)
    f = features.time_domain(x)
    expected_zcr = 400.0 / N      # crossings per sample
    assert f["zcr"] == pytest.approx(expected_zcr, rel=0.05)


def test_frequency_domain_dominant_freq_recovers_input_tone():
    """Dominant frequency of a pure tone equals the tone itself."""
    target = 1000.0
    x = _sine(target)
    f = features.frequency_domain(x, fs=FS)
    bin_width = FS / N
    assert abs(f["dom_freq"] - target) <= 2 * bin_width
    # Spectral centroid for a pure tone ≈ the tone (within a couple bins)
    assert abs(f["spec_centroid"] - target) <= 5 * bin_width


def test_frequency_domain_band_energy_localized():
    """A 5 kHz tone deposits its power in the 2–10 kHz band, not the 0–500 Hz band."""
    x = _sine(5000.0)
    f = features.frequency_domain(x, fs=FS)
    e_low = f["band_0_500_energy"]
    e_mid = f["band_2000_10000_energy"]
    assert e_mid > e_low * 50


def test_envelope_features_finite_for_pure_tone():
    """Envelope of a pure sine should be a positive constant; std → 0, mean ≈ amp."""
    x = _sine(1000.0)
    f = features.envelope_features(x, fs=FS)
    assert f["env_mean"] == pytest.approx(1.0, abs=0.05)
    assert f["env_std"] == pytest.approx(0.0, abs=0.05)


def test_temperature_slope_recovers_linear_trend():
    """For a perfectly linear signal, the recovered slope should equal the input slope."""
    n = 10_000
    slope_per_sample = 0.001     # exact slope used to construct the signal
    x = np.linspace(0, slope_per_sample * (n - 1), n)
    f = features.temperature_features(x)
    assert f["temp_slope"] == pytest.approx(slope_per_sample, rel=1e-6)


def test_compute_features_for_window_returns_119_features():
    """Composite call should produce the documented 119-feature vector."""
    sigs = {
        "Accelerometer 1 (m/s^2)": _sine(800.0).astype(np.float32),
        "Accelerometer 2 (m/s^2)": _sine(900.0).astype(np.float32),
        "Accelerometer 3 (m/s^2)": _sine(1000.0).astype(np.float32),
        "Microphone (V)": _sine(1500.0).astype(np.float32),
        "Temperature (Celsius)": np.linspace(20, 22, N).astype(np.float32),
    }
    out = features.compute_features_for_window(
        sigs, fs=FS,
        accel_cols=[
            "Accelerometer 1 (m/s^2)",
            "Accelerometer 2 (m/s^2)",
            "Accelerometer 3 (m/s^2)",
        ],
        mic_col="Microphone (V)",
        temp_col="Temperature (Celsius)",
    )
    assert len(out) == 119
    # No NaNs in any feature
    assert all(not np.isnan(v) for v in out.values())
