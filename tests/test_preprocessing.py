import numpy as np
import pytest

from physio_benchmark.preprocessing import (
    bandpass,
    notch,
    preprocess,
    remove_baseline,
    robust_normalize,
    signal_quality,
)
from physio_benchmark.signal_generation import generate_ecg, generate_ppg


def test_bandpass_shape_and_finite():
    record = generate_ecg(seed=1, duration_s=5, snr_db=10)
    out = bandpass(record.signal, record.fs, 0.5, 40.0)
    assert out.shape == record.signal.shape
    assert np.all(np.isfinite(out))


def test_notch_shape_and_finite():
    record = generate_ppg(seed=2, duration_s=5, powerline=True)
    out = notch(record.signal, record.fs, 50.0)
    assert out.shape == record.signal.shape
    assert np.all(np.isfinite(out))


def test_baseline_removal_shape():
    record = generate_ecg(seed=3, duration_s=5, baseline_wander=True)
    out = remove_baseline(record.signal, record.fs)
    assert out.shape == record.signal.shape


def test_robust_normalize_zero_iqr():
    out = robust_normalize(np.ones(100))
    assert np.all(np.isfinite(out))
    assert np.allclose(out, 0.0)


def test_preprocess_ecg_and_ppg():
    for record in (generate_ecg(seed=4, duration_s=5), generate_ppg(seed=4, duration_s=5)):
        out = preprocess(record.signal, record.fs, record.kind)
        assert out.shape == record.signal.shape
        assert np.all(np.isfinite(out))


def test_preprocess_invalid():
    with pytest.raises(ValueError):
        preprocess(np.array([]), 250, "ecg")
    with pytest.raises(ValueError):
        preprocess(np.array([1.0, np.nan, 2.0]), 250, "ecg")
    with pytest.raises(ValueError):
        preprocess(np.ones(100), 250, "emg")


def test_signal_quality_flags():
    q = signal_quality(np.ones(100), 250)
    assert q["quality_ok"] is False
    assert "flatline" in q["flags"]
    q2 = signal_quality(np.array([0.0, np.nan, 1.0]), 250)
    assert q2["quality_ok"] is False
    assert "missing_samples" in q2["flags"]
