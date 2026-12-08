"""Deterministic evaluator for the ECG/PPG signal-processing benchmark.

Exit status 0 means every required threshold passed; 1 means failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from physio_benchmark import run_benchmark  # noqa: E402

THRESHOLDS = {
    None: {"hr_mae_bpm": 5.0, "f1": 0.90},
    20.0: {"hr_mae_bpm": 5.0, "f1": 0.90},
    10.0: {"hr_mae_bpm": 8.0, "f1": 0.85},
    0.0: {"hr_mae_bpm": 15.0, "f1": 0.70},
}


def main() -> int:
    result = run_benchmark()
    failures: list[str] = []
    lines: list[str] = []
    lines.append("| Signal | SNR (dB) | N | HR MAE (bpm) | HR RMSE (bpm) | Precision | Recall | F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for kind in ("ecg", "ppg"):
        for row in result["summary"][kind]:
            snr = row["snr_db"]
            label = "clean" if snr is None else f"{snr:g}"
            lines.append(
                f"| {kind.upper()} | {label} | {row['n_signals']} | {row['hr_mae_bpm']:.3f} | "
                f"{row['hr_rmse_bpm']:.3f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
            )
            threshold = THRESHOLDS[snr]
            if row["hr_mae_bpm"] > threshold["hr_mae_bpm"]:
                failures.append(f"{kind} at {label} dB: HR MAE {row['hr_mae_bpm']:.3f} > {threshold['hr_mae_bpm']}")
            if row["f1"] < threshold["f1"]:
                failures.append(f"{kind} at {label} dB: F1 {row['f1']:.4f} < {threshold['f1']}")
    print("\n".join(lines))
    total_runtime = sum(r["runtime_s"] for r in result["rows"])
    print(f"\nTotal runtime: {total_runtime:.3f} s")
    report = {
        "thresholds": {("clean" if k is None else str(k)): v for k, v in THRESHOLDS.items()},
        "summary": result["summary"],
        "total_runtime_s": total_runtime,
        "failures": failures,
        "passed": len(failures) == 0,
    }
    out = _REPO_ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = ["# ECG/PPG Benchmark Results", "", *lines, f"", f"Total runtime: {total_runtime:.3f} s", ""]
    (out / "evaluation.md").write_text("\n".join(md), encoding="utf-8")
    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("\nAll required thresholds passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
