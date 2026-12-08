"""Project A: deterministic ECG/PPG signal-processing benchmark."""

from .detection import detect_peaks, estimate_heart_rate
from .evaluation import hr_errors, match_events, precision_recall_f1, snr_db
from .pipeline import process_record, run_benchmark, summarize
from .preprocessing import (
    bandpass,
    notch,
    preprocess,
    remove_baseline,
    robust_normalize,
    signal_quality,
)
from .signal_generation import SignalRecord, generate_ecg, generate_ppg

__all__ = [
    "SignalRecord",
    "bandpass",
    "detect_peaks",
    "estimate_heart_rate",
    "generate_ecg",
    "generate_ppg",
    "hr_errors",
    "match_events",
    "notch",
    "precision_recall_f1",
    "preprocess",
    "process_record",
    "remove_baseline",
    "robust_normalize",
    "run_benchmark",
    "signal_quality",
    "snr_db",
    "summarize",
]
