import numpy as np
import pytest

from physio_benchmark.preprocessing import bandpass, preprocess, signal_quality
from physio_benchmark.signal_generation import generate_ecg


def test_short_recording():
    record = generate_ecg(seed=1, duration_s=2, hr_bpm=72)
    assert record.ground_truth_peaks.size >= 1
    out = preprocess(record.signal, record.fs, record.kind)
    assert np.all(np.isfinite(out))


def test_missing_samples_quality():
    q = signal_quality(np.array([0.0, np.nan, np.nan, 1.0]), 250)
    assert not q["quality_ok"]
    assert "missing_samples" in q["flags"]


def test_invalid_band():
    with pytest.raises(ValueError):
        bandpass(np.ones(100), 250, 40.0, 0.5)


def test_unknown_kind():
    with pytest.raises(ValueError):
        preprocess(np.ones(100), 250, "eeg")
