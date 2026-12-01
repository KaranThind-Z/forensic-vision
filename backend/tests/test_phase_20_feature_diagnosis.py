"""
Tests for Phase 20 Feature Diagnosis: Report Presence, Correlation Bounds, and Sanity.
"""

import csv
import json
import os
import pytest
import numpy as np
from scipy.stats import pearsonr


def get_path(rel_path: str) -> str:
    p1 = os.path.join("backend", rel_path)
    return p1 if os.path.exists(p1) else rel_path


def test_feature_diagnosis_report_exists():
    path = get_path(os.path.join("evaluation", "reports", "phase_20_feature_diagnosis.md"))
    assert os.path.exists(path), f"Missing diagnosis report: {path}"


def test_feature_correlation_bounds_train():
    csv_path = get_path(os.path.join("evaluation", "results", "phase_19_features_train.csv"))
    assert os.path.exists(csv_path)

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    g = [float(r["cal_gend"]) for r in rows]
    t = [float(r["cal_trufor"]) for r in rows]

    r, p = pearsonr(g, t)
    # Calibrated GenD and TruFor should be weakly positive correlated (0.0 < r < 0.50)
    assert 0.0 < r < 0.50, f"Unexpected correlation between cal_gend and cal_trufor: {r}"
