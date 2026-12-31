"""Select the G2 threshold from region-level source counts."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from .utils import read_json, require

GRID = np.arange(1, 100, dtype=np.float64) / 100
REFERENCE = Path(__file__).with_name("reference")


def _region_curves(rows: list[dict]) -> tuple:
    rows = sorted(rows, key=lambda r: float(r["threshold"]))
    levels = [float(r["threshold"]) for r in rows]
    require(
        np.array_equal(levels, GRID), "Each region needs one row per threshold from 0.01 to 0.99."
    )
    fields = ("tp", "fp", "fn", "background_fp", "augmented_fp", "negative_pixels")
    data = np.array([[int(r[k]) for r in rows] for k in fields], dtype=np.int64)
    tp, fp, fn, background, augmented, negative = data
    positive = tp + fn
    errors = fp + background + augmented
    require(np.all(data >= 0) and positive[0] > 0 and negative[0] > 0, "Invalid pixel counts.")
    require(np.ptp(positive) == np.ptp(negative) == 0, "Class totals changed across thresholds.")
    require(np.all(errors <= negative), "False positives exceed negative pixels.")
    return tp / (positive + fp), tp / (positive + errors), errors / negative


def select_threshold(rows: list[dict]) -> float:
    """Apply the dual one-standard-error rule with equal weight per region."""
    by_region = {}
    for row in rows:
        by_region.setdefault(row["region"], []).append(row)
    require(len(by_region) >= 2, "At least two source regions are required.")
    curves = [_region_curves(by_region[name]) for name in sorted(by_region)]
    natural, augmented, fpr = np.stack(curves, axis=1)
    means = {}
    allowed = {}
    for label, values in (("natural", natural), ("augmented", augmented)):
        mean = means[label] = values.mean(axis=0)
        require(np.ptp(mean) > 0, f"Flat {label} IoU curve. Check the source predictions.")
        peak = int(np.argmax(mean))
        se = values[:, peak].std(ddof=1) / np.sqrt(len(curves))
        floor = mean[peak] - se
        allowed[label] = mean >= floor - 1e-12

    keep = allowed["natural"] & allowed["augmented"]
    if not keep.any():
        best = means["augmented"][allowed["natural"]].max()
        keep = allowed["natural"] & (means["augmented"] == best)

    worst, average = fpr.max(axis=0), fpr.mean(axis=0)
    index = min(
        np.flatnonzero(keep),
        key=lambda k: (worst[k], average[k], -means["augmented"][k], -means["natural"][k], k),
    )
    return float(GRID[index])


def load_calibration(folder: Path) -> dict:
    """Check that the G2 threshold still matches the source counts."""
    frozen = read_json(folder / "frozen.json")
    content = (folder / "source_counts.csv").read_bytes()
    require(
        hashlib.sha256(content).hexdigest() == frozen["source_counts_sha256"],
        "Source counts have changed. Repeat calibration.",
    )
    rows = list(csv.DictReader(content.decode("utf-8").splitlines()))
    require(
        select_threshold(rows) == frozen.get("threshold"),
        "The frozen threshold disagrees with the source counts. Repeat calibration.",
    )
    return frozen


def reference_calibration() -> dict:
    """Rebuild the archived decision without accessing any scene measurements."""
    reference = read_json(REFERENCE / "reference.json")
    counts = (REFERENCE / "source_counts.csv").read_text(encoding="utf-8")
    digest = hashlib.sha256(counts.encode()).hexdigest()
    require(digest == reference["source_counts_sha256"], "Reference source counts have changed.")
    rows = list(csv.DictReader(counts.splitlines()))
    return {**reference, "threshold": select_threshold(rows)}
