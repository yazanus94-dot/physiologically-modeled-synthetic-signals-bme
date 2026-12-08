"""Deterministic synthetic ECG/PPG signal generation for Project A.

All signals are physiologically modelled synthetic waveforms. They are not
clinical recordings and must not be presented as clinical validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FS_DEFAULT = 250


@dataclass(frozen=True)
class SignalRecord:
    """A generated signal plus its ground truth."""

    signal: np.ndarray
    fs: int
    kind: str  # "ecg" or "ppg"
    seed: int
    snr_db: float | None
    ground_truth_peaks: np.ndarray
    ground_truth_hr_bpm: float
    duration_s: float


def _gaussian(t: np.ndarray, center: float, width: float, amplitude: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((t - center) / width) ** 2)


def _ecg_template(t: np.ndarray, r_times: np.ndarray) -> np.ndarray:
    out = np.zeros_like(t)
    for r in r_times:
        out += _gaussian(t, r - 0.16, 0.025, 0.08)  # P
        out += _gaussian(t, r - 0.03, 0.010, -0.10)  # Q
        out += _gaussian(t, r, 0.012, 1.00)  # R
        out += _gaussian(t, r + 0.03, 0.012, -0.22)  # S
        out += _gaussian(t, r + 0.26, 0.045, 0.22)  # T
    return out


def _ppg_template(t: np.ndarray, pulse_times: np.ndarray) -> np.ndarray:
    out = np.zeros_like(t)
    for p in pulse_times:
        out += _gaussian(t, p, 0.075, 1.00)  # systolic peak
        out += _gaussian(t, p + 0.28, 0.060, 0.32)  # dicrotic notch/wave
    return out


def _add_baseline_wander(signal: np.ndarray, fs: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(len(signal)) / fs
    return signal + 0.08 * np.sin(2 * np.pi * 0.15 * t + rng.uniform(0, 2 * np.pi)) + 0.05 * np.sin(
        2 * np.pi * 0.33 * t + rng.uniform(0, 2 * np.pi)
    )


def _add_noise_at_snr(signal: np.ndarray, snr_db: float | None, rng: np.random.Generator) -> np.ndarray:
    if snr_db is None:
        return signal
    noise = rng.normal(0.0, 1.0, size=signal.shape)
    signal_power = float(np.mean(signal**2))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise *= np.sqrt(noise_power / float(np.mean(noise**2)))
    return signal + noise


def _add_motion_artifact(signal: np.ndarray, fs: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(len(signal)) / fs
    burst = np.zeros_like(signal)
    start = rng.uniform(0.2, 0.7) * (len(signal) / fs)
    width = 1.5
    burst = 0.8 * np.exp(-0.5 * ((t - start) / width) ** 2) * np.sin(2 * np.pi * 1.8 * t)
    return signal + burst


def _r_times(duration_s: float, hr_bpm: float, rng: np.random.Generator) -> np.ndarray:
    mean_rr = 60.0 / hr_bpm
    times = [0.6]
    while times[-1] < duration_s - 0.6:
        times.append(times[-1] + mean_rr * rng.uniform(0.97, 1.03))
    return np.asarray([x for x in times if x < duration_s - 0.3])


def _finalize(
    signal: np.ndarray,
    fs: int,
    kind: str,
    seed: int,
    snr_db: float | None,
    peaks: np.ndarray,
    duration_s: float,
) -> SignalRecord:
    hr = 60.0 / float(np.median(np.diff(peaks))) if len(peaks) > 1 else float("nan")
    return SignalRecord(
        signal=np.asarray(signal, dtype=float),
        fs=fs,
        kind=kind,
        seed=seed,
        snr_db=snr_db,
        ground_truth_peaks=np.asarray(peaks, dtype=float),
        ground_truth_hr_bpm=hr,
        duration_s=duration_s,
    )


def generate_ecg(
    duration_s: float = 60.0,
    hr_bpm: float = 72.0,
    fs: int = FS_DEFAULT,
    snr_db: float | None = None,
    seed: int = 42,
    baseline_wander: bool = True,
    motion_artifact: bool = False,
    powerline: bool = False,
) -> SignalRecord:
    """Generate a deterministic synthetic ECG with known R-peak ground truth."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * fs)) / fs
    peaks = _r_times(duration_s, hr_bpm, rng)
    signal = _ecg_template(t, peaks)
    if baseline_wander:
        signal = _add_baseline_wander(signal, fs, rng)
    if motion_artifact:
        signal = _add_motion_artifact(signal, fs, rng)
    if powerline:
        signal = signal + 0.05 * np.sin(2 * np.pi * 50.0 * t)
    signal = _add_noise_at_snr(signal, snr_db, rng)
    return _finalize(signal, fs, "ecg", seed, snr_db, peaks, duration_s)


def generate_ppg(
    duration_s: float = 60.0,
    hr_bpm: float = 72.0,
    fs: int = FS_DEFAULT,
    snr_db: float | None = None,
    seed: int = 42,
    baseline_wander: bool = True,
    motion_artifact: bool = False,
    powerline: bool = False,
) -> SignalRecord:
    """Generate a deterministic synthetic PPG with known systolic-peak ground truth."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * fs)) / fs
    peaks = _r_times(duration_s, hr_bpm, rng)
    signal = _ppg_template(t, peaks)
    if baseline_wander:
        signal = _add_baseline_wander(signal, fs, rng)
    if motion_artifact:
        signal = _add_motion_artifact(signal, fs, rng)
    if powerline:
        signal = signal + 0.05 * np.sin(2 * np.pi * 50.0 * t)
    signal = _add_noise_at_snr(signal, snr_db, rng)
    return _finalize(signal, fs, "ppg", seed, snr_db, peaks, duration_s)
