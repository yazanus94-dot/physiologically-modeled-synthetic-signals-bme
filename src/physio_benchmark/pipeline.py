"""Deterministic ECG/PPG benchmark pipeline."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .detection import detect_peaks, estimate_heart_rate
from .evaluation import hr_errors, match_events, precision_recall_f1
from .preprocessing import preprocess, signal_quality
from .signal_generation import SignalRecord, generate_ecg, generate_ppg


def process_record(record: SignalRecord) -> dict[str, Any]:
    """Run preprocessing, detection, HR estimation, quality checks and scoring."""
    started = time.perf_counter()
    quality = signal_quality(record.signal, record.fs)
    filtered = preprocess(record.signal, record.fs, record.kind)
    pred_peaks = detect_peaks(filtered, record.fs, record.kind)
    pred_hr = estimate_heart_rate(pred_peaks, record.fs)
    tolerance = 0.15
    tp, fp, fn = match_events(
        record.ground_truth_peaks,
        pred_peaks / record.fs,
        tolerance_s=tolerance,
    )
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    abs_err, sq_err = hr_errors(record.ground_truth_hr_bpm, pred_hr)
    return {
        "kind": record.kind,
        "snr_db": record.snr_db,
        "seed": record.seed,
        "true_hr_bpm": record.ground_truth_hr_bpm,
        "pred_hr_bpm": pred_hr,
        "hr_abs_error_bpm": abs_err,
        "hr_sq_error_bpm2": sq_err,
        "n_true_beats": int(len(record.ground_truth_peaks)),
        "n_pred_beats": int(len(pred_peaks)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "quality_ok": quality["quality_ok"],
        "quality_flags": quality["flags"],
        "runtime_s": time.perf_counter() - started,
    }


def _one(kind: str, snr_db: float | None, seed: int, duration_s: float, hr_bpm: float) -> dict[str, Any]:
    generator = generate_ecg if kind == "ecg" else generate_ppg
    record = generator(
        duration_s=duration_s,
        hr_bpm=hr_bpm,
        snr_db=snr_db,
        seed=seed,
        baseline_wander=True,
        motion_artifact=False,
        powerline=False,
    )
    return process_record(record)


def run_benchmark(
    seed: int = 42,
    duration_s: float = 60.0,
    hr_bpm: float = 72.0,
    snr_levels: tuple[float | None, ...] = (None, 20.0, 10.0, 0.0),
    n_seeds: int = 5,
) -> dict[str, Any]:
    """Run the deterministic benchmark on synthetic ECG and PPG signals.

    ``n_seeds`` independent deterministic signals are generated per
    signal-kind/SNR condition so the reported MAE/RMSE/F1 are means over
    more than a single realisation.
    """
    rows: list[dict[str, Any]] = []
    for kind_index, kind in enumerate(("ecg", "ppg")):
        for snr_index, snr in enumerate(snr_levels):
            for seed_offset in range(n_seeds):
                rows.append(
                    _one(
                        kind,
                        snr,
                        seed + 1000 * kind_index + 100 * snr_index + seed_offset,
                        duration_s,
                        hr_bpm,
                    )
                )
    return {"rows": rows, "summary": summarize(rows)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate rows into per-kind/per-SNR metrics."""
    summary: dict[str, Any] = {}
    for kind in ("ecg", "ppg"):
        kind_rows = [r for r in rows if r["kind"] == kind]
        per_snr = []
        for snr in (None, 20.0, 10.0, 0.0):
            subset = [r for r in kind_rows if r["snr_db"] == snr]
            if not subset:
                continue
            abs_errors = np.asarray([r["hr_abs_error_bpm"] for r in subset], dtype=float)
            sq_errors = np.asarray([r["hr_sq_error_bpm2"] for r in subset], dtype=float)
            f1s = np.asarray([r["f1"] for r in subset], dtype=float)
            precisions = np.asarray([r["precision"] for r in subset], dtype=float)
            recalls = np.asarray([r["recall"] for r in subset], dtype=float)
            per_snr.append(
                {
                    "snr_db": snr,
                    "n_signals": len(subset),
                    "hr_mae_bpm": float(np.nanmean(abs_errors)),
                    "hr_rmse_bpm": float(np.sqrt(np.nanmean(sq_errors))),
                    "precision": float(np.nanmean(precisions)),
                    "recall": float(np.nanmean(recalls)),
                    "f1": float(np.nanmean(f1s)),
                    "runtime_s": float(np.sum([r["runtime_s"] for r in subset])),
                }
            )
        summary[kind] = per_snr
    return summary
