"""Reference solution for the ECG/PPG benchmark (Project A)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from physio_benchmark import (  # noqa: E402
    detect_peaks,
    estimate_heart_rate,
    preprocess,
    process_record,
    run_benchmark,
    signal_quality,
)

__all__ = [
    "preprocess",
    "detect_peaks",
    "estimate_heart_rate",
    "signal_quality",
    "process_record",
    "run_benchmark",
]
