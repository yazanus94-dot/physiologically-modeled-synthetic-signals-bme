import numpy as np
import pytest

from physio_benchmark.signal_generation import generate_ecg, generate_ppg


@pytest.mark.parametrize("generator,kind", [(generate_ecg, "ecg"), (generate_ppg, "ppg")])
def test_deterministic_generation(generator, kind):
    a = generator(seed=7, duration_s=10, snr_db=10)
    b = generator(seed=7, duration_s=10, snr_db=10)
    assert a.kind == kind
    assert np.array_equal(a.signal, b.signal)
    assert np.array_equal(a.ground_truth_peaks, b.ground_truth_peaks)


@pytest.mark.parametrize("generator", [generate_ecg, generate_ppg])
def test_ground_truth_and_metadata(generator):
    record = generator(seed=3, duration_s=30, hr_bpm=72)
    assert record.fs == 250
    assert record.duration_s == 30
    assert record.ground_truth_peaks.size >= 30
    assert 60 < record.ground_truth_hr_bpm < 90
    assert np.all(np.isfinite(record.signal))


@pytest.mark.parametrize("snr", [20.0, 10.0, 0.0])
def test_snr_levels(snr):
    record = generate_ecg(seed=5, duration_s=10, snr_db=snr)
    assert record.snr_db == snr
    assert np.all(np.isfinite(record.signal))


def test_artifacts_and_powerline_stay_finite():
    record = generate_ppg(seed=11, duration_s=10, motion_artifact=True, powerline=True)
    assert np.all(np.isfinite(record.signal))
