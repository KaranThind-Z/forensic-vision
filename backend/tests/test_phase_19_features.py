"""
Test suite for Phase 19 Feature Extraction: Schema, Shapes, Determinism, and Non-Degeneracy.
"""

import csv
import os
import pytest
import numpy as np

# 2-detector feature set: FTCN (arch mismatch) and NPR/UnivFD (near-zero test variance) excluded.
REQUIRED_COLS = ["video_id", "actor_id", "label", "cal_gend", "cal_trufor", "is_authentic"]
FEATURE_COLS = ["cal_gend", "cal_trufor"]


def get_results_path(filename: str) -> str:
    p1 = os.path.join("backend", "evaluation", "results", filename)
    p2 = os.path.join("evaluation", "results", filename)
    return p1 if os.path.exists(p1) else p2


@pytest.mark.parametrize("split,min_rows", [
    ("val", 200),
    ("test", 200),
    ("train", 1000)
])
def test_feature_csv_schema_and_integrity(split, min_rows):
    csv_file = f"phase_19_features_{split}.csv"
    csv_path = get_results_path(csv_file)
    if not os.path.exists(csv_path):
        pytest.skip(f"{csv_file} not generated yet.")

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) >= min_rows, f"Expected at least {min_rows} rows in {csv_file}, got {len(rows)}"

    for col in REQUIRED_COLS:
        assert col in reader.fieldnames, f"Missing required column '{col}' in {csv_file}"

    for r in rows:
        for f_col in FEATURE_COLS:
            val = float(r[f_col])
            assert not np.isnan(val), f"NaN found in {csv_file} column {f_col}"
            assert not np.isinf(val), f"Inf found in {csv_file} column {f_col}"
            assert 0.0 <= val <= 1.0, f"Value {val} outside [0, 1] in {csv_file} column {f_col}"


@pytest.mark.parametrize("split", ["val", "test", "train"])
def test_feature_column_non_degeneracy(split):
    csv_file = f"phase_19_features_{split}.csv"
    csv_path = get_results_path(csv_file)
    if not os.path.exists(csv_path):
        pytest.skip(f"{csv_file} not generated yet.")

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for col in FEATURE_COLS:
        vals = np.array([float(r[col]) for r in rows], dtype=float)
        std_val = float(np.std(vals))
        assert std_val > 0.01, f"Feature column '{col}' in {csv_file} has collapsed (std={std_val:.6f} <= 0.01)"
