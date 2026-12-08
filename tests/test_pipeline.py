import numpy as np

from physio_benchmark.pipeline import run_benchmark
from physio_benchmark.signal_generation import generate_ecg, generate_ppg


def test_run_benchmark_structure():
    result = run_benchmark(seed=42, duration_s=20, n_seeds=2)
    assert set(result) == {"rows", "summary"}
    assert len(result["rows"]) == 16
    for kind in ("ecg", "ppg"):
        rows = result["summary"][kind]
        assert [r["snr_db"] for r in rows] == [None, 20.0, 10.0, 0.0]
        for row in rows:
            assert row["n_signals"] == 2
            assert np.isfinite(row["hr_mae_bpm"])
            assert np.isfinite(row["f1"])


def test_benchmark_is_deterministic():
    a = run_benchmark(seed=99, duration_s=10)
    b = run_benchmark(seed=99, duration_s=10)
    for ra, rb in zip(a["rows"], b["rows"], strict=True):
        assert ra["true_hr_bpm"] == rb["true_hr_bpm"]
        assert ra["n_pred_beats"] == rb["n_pred_beats"]
        assert ra["f1"] == rb["f1"]


def test_clean_reference_performance():
    result = run_benchmark(seed=42, duration_s=20)
    for kind in ("ecg", "ppg"):
        clean = result["summary"][kind][0]
        assert clean["hr_mae_bpm"] <= 5.0
        assert clean["f1"] >= 0.90
