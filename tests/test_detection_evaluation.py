import numpy as np
import pytest

from physio_benchmark.detection import detect_peaks, estimate_heart_rate
from physio_benchmark.evaluation import (
    hr_errors,
    match_events,
    precision_recall_f1,
    snr_db,
)
from physio_benchmark.preprocessing import preprocess
from physio_benchmark.signal_generation import generate_ecg, generate_ppg


def _f1(record):
    filtered = preprocess(record.signal, record.fs, record.kind)
    pred = detect_peaks(filtered, record.fs, record.kind) / record.fs
    tp, fp, fn = match_events(record.ground_truth_peaks, pred, 0.15)
    return precision_recall_f1(tp, fp, fn)[2]


def test_clean_ecg_detection_f1():
    assert _f1(generate_ecg(seed=10, duration_s=30, hr_bpm=72)) >= 0.95


def test_clean_ppg_detection_f1():
    assert _f1(generate_ppg(seed=10, duration_s=30, hr_bpm=72)) >= 0.95


def test_hr_estimate_close():
    record = generate_ecg(seed=12, duration_s=30, hr_bpm=80)
    filtered = preprocess(record.signal, record.fs, record.kind)
    peaks = detect_peaks(filtered, record.fs, record.kind)
    assert abs(estimate_heart_rate(peaks, record.fs) - record.ground_truth_hr_bpm) < 3


def test_empty_and_short_signals():
    assert detect_peaks(np.array([]), 250, "ecg").size == 0
    assert np.isnan(estimate_heart_rate(np.array([1]), 250))


def test_match_events_one_to_one():
    tp, fp, fn = match_events(np.array([1.0, 2.0]), np.array([1.01, 1.02, 3.0]), 0.1)
    assert (tp, fp, fn) == (1, 2, 1)


def test_precision_recall_f1_math():
    precision, recall, f1 = precision_recall_f1(8, 2, 2)
    assert precision == pytest.approx(0.8)
    assert recall == pytest.approx(0.8)
    assert f1 == pytest.approx(0.8)
    assert precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)


def test_hr_errors():
    assert hr_errors(70, 72) == (2.0, 4.0)
    assert np.isnan(hr_errors(70, float("nan"))[0])


def test_snr_db():
    x = np.sin(np.linspace(0, 10, 1000))
    assert snr_db(x, x) == float("inf")
    assert snr_db(x, x + 0.1) > 0
