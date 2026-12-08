"""Peak/beat detection and heart-rate estimation."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


def _ecg_pan_tompkins(x: np.ndarray, fs: int) -> np.ndarray:
    """Energy-based QRS detection (Pan-Tompkins style)."""
    nyq = 0.5 * fs
    sos = butter(3, [5.0 / nyq, 15.0 / nyq], btype="bandpass", output="sos")
    y = sosfiltfilt(sos, x)
    d = np.diff(y, prepend=y[0])
    squared = d * d
    window = max(1, int(0.12 * fs))
    integrated = np.convolve(squared, np.ones(window) / window, mode="same")
    peaks, _ = find_peaks(
        integrated,
        distance=max(1, int(0.30 * fs)),
        prominence=max(0.05, 0.20 * float(np.std(integrated))),
    )
    refined: list[int] = []
    radius = max(1, int(0.05 * fs))
    for p in peaks:
        lo = max(0, p - radius)
        hi = min(len(x), p + radius + 1)
        refined.append(lo + int(np.argmax(x[lo:hi])))
    return np.unique(np.asarray(refined, dtype=int))


def detect_peaks(signal: np.ndarray, fs: int, kind: str) -> np.ndarray:
    """Detect ECG R-peaks or PPG systolic peaks."""
    if signal.size == 0:
        return np.array([], dtype=int)
    x = np.asarray(signal, dtype=float)
    if kind == "ecg":
        return _ecg_pan_tompkins(x, fs)
    if kind == "ppg":
        distance = max(1, int(0.40 * fs))
        prominence = max(0.10, 0.25 * float(np.std(x)))
        peaks, _ = find_peaks(x, distance=distance, prominence=prominence)
        return peaks.astype(int)
    raise ValueError(f"unknown signal kind: {kind}")


def estimate_heart_rate(peaks: np.ndarray, fs: int) -> float:
    """Estimate heart rate in bpm from median inter-peak interval."""
    if len(peaks) < 2:
        return float("nan")
    rr = np.diff(peaks) / fs
    rr = rr[rr > 0]
    if rr.size == 0:
        return float("nan")
    return float(60.0 / np.median(rr))
