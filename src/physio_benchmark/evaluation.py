"""Metrics for ECG/PPG signal processing."""

from __future__ import annotations

import numpy as np


def match_events(true_times: np.ndarray, pred_times: np.ndarray, tolerance_s: float) -> tuple[int, int, int]:
    """One-to-one greedy matching within a time tolerance.

    Returns (true_positives, false_positives, false_negatives).
    """
    true = np.sort(np.asarray(true_times, dtype=float))
    pred = np.sort(np.asarray(pred_times, dtype=float))
    used = np.zeros(len(pred), dtype=bool)
    tp = 0
    for t in true:
        candidates = np.where((~used) & (np.abs(pred - t) <= tolerance_s))[0]
        if candidates.size:
            best = candidates[np.argmin(np.abs(pred[candidates] - t))]
            used[best] = True
            tp += 1
    fp = int(np.sum(~used))
    fn = int(len(true) - tp)
    return tp, fp, fn


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def hr_errors(true_bpm: float, pred_bpm: float) -> tuple[float, float]:
    """Return absolute error and squared error in bpm (RMSE is over the set)."""
    if not np.isfinite(true_bpm) or not np.isfinite(pred_bpm):
        return float("nan"), float("nan")
    err = pred_bpm - true_bpm
    return abs(err), err * err


def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    """SNR of an estimate relative to a clean reference, in dB."""
    clean = np.asarray(clean, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    if clean.shape != estimate.shape or clean.size == 0:
        raise ValueError("clean and estimate must be non-empty and same shape")
    signal_power = float(np.mean(clean**2))
    error_power = float(np.mean((clean - estimate) ** 2))
    if error_power <= 0:
        return float("inf")
    return 10.0 * np.log10(signal_power / error_power)
