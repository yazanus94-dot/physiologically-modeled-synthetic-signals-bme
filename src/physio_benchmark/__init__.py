"""Project A: deterministic ECG/PPG signal-processing benchmark."""

from .detection import detect_peaks, estimate_heart_rate
from .evaluation import hr_errors, match_events, precision_recall_f1, snr_db
from .pipeline import process_record, run_benchmark, summarize
from .preprocessing import bandpass, notch, preprocess, remove_baseline, robust_normalize, signal_quality
from .signal_generation import SignalRecord, generate_ecg, generate_ppg

__all__ = [
    "SignalRecord",
    "generate_ecg",
    "generate_ppg",
    "bandpass",
    "notch",
    "remove_baseline",
    "robust_normalize",
    "preprocess",
    "signal_quality",
    "detect_peaks",
    "estimate_heart_rate",
    "match_events",
    "precision_recall_f1",
    "hr_errors",
    "snr_db",
    "process_record",
    "run_benchmark",
    "summarize",
]
