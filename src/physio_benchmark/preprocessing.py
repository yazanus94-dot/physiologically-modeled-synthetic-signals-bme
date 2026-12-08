"""Preprocessing and signal-quality utilities."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


def bandpass(signal: np.ndarray, fs: int, low: float, high: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass."""
    nyq = 0.5 * fs
    if not (0 < low < high < nyq):
        raise ValueError(f"invalid band {low}-{high} Hz for fs={fs}")
    sos = butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal)


def notch(signal: np.ndarray, fs: int, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Zero-phase notch filter for powerline interference."""
    if not (0 < freq < 0.5 * fs):
        raise ValueError(f"invalid notch frequency {freq} Hz for fs={fs}")
    b, a = iirnotch(freq / (0.5 * fs), q)
    return filtfilt(b, a, signal)


def remove_baseline(signal: np.ndarray, fs: int, cutoff: float = 0.5) -> np.ndarray:
    """High-pass baseline removal via a zero-phase Butterworth filter."""
    nyq = 0.5 * fs
    sos = butter(4, cutoff / nyq, btype="highpass", output="sos")
    return sosfiltfilt(sos, signal)


def robust_normalize(signal: np.ndarray) -> np.ndarray:
    """Median/IQR normalisation; robust to outliers."""
    med = np.median(signal)
    iqr = np.subtract(*np.percentile(signal, [75, 25]))
    if iqr <= 0 or not np.isfinite(iqr):
        std = np.std(signal)
        return (signal - med) / std if std > 0 else signal - med
    return (signal - med) / iqr


def preprocess(signal: np.ndarray, fs: int, kind: str) -> np.ndarray:
    """Full preprocessing chain for ECG or PPG."""
    x = np.asarray(signal, dtype=float).copy()
    if x.size == 0:
        raise ValueError("empty signal")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal contains non-finite values")
    x = x - np.median(x)
    if kind == "ecg":
        x = bandpass(x, fs, 0.5, 40.0)
        x = notch(x, fs, 50.0)
    elif kind == "ppg":
        x = bandpass(x, fs, 0.5, 8.0)
    else:
        raise ValueError(f"unknown signal kind: {kind}")
    return robust_normalize(x)


def signal_quality(signal: np.ndarray, fs: int) -> dict:
    """Return deterministic quality metrics and flags."""
    x = np.asarray(signal, dtype=float)
    n = x.size
    finite = np.isfinite(x)
    finite_frac = float(np.mean(finite))
    if n == 0:
        return {"finite_fraction": 0.0, "flatline_fraction": 1.0, "clipping_fraction": 0.0, "quality_ok": False, "flags": ["empty"]}
    if not finite.any():
        return {"finite_fraction": 0.0, "flatline_fraction": 1.0, "clipping_fraction": 0.0, "quality_ok": False, "flags": ["non_finite"]}
    xf = x[finite]
    diffs = np.diff(xf)
    flatline_frac = float(np.mean(np.abs(diffs) < 1e-12)) if diffs.size else 1.0
    span = float(np.percentile(xf, 99) - np.percentile(xf, 1))
    clipping_frac = float(np.mean(np.abs(xf) >= np.max(np.abs(xf)) * 0.999)) if span > 0 else 1.0
    flags: list[str] = []
    if finite_frac < 0.99:
        flags.append("missing_samples")
    if flatline_frac > 0.5:
        flags.append("flatline")
    if clipping_frac > 0.05:
        flags.append("clipping")
    if span <= 0:
        flags.append("zero_span")
    return {
        "finite_fraction": finite_frac,
        "flatline_fraction": flatline_frac,
        "clipping_fraction": clipping_frac,
        "quality_ok": len(flags) == 0,
        "flags": flags,
    }
