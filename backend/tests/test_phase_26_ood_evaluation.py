"""
Test suite for Phase 26: Out-of-Distribution (OOD) Deepfake Generalization Audit.
Verifies artifact schemas, zero NaNs, guardrails, and drift validation.
"""

import csv
import json
from pathlib import Path
import pytest
import numpy as np

backend_dir = Path(__file__).resolve().parent.parent


def test_phase_26_summary_schema_and_integrity():
    summary_path = backend_dir / "evaluation" / "results" / "phase_26_summary.json"
    assert summary_path.exists(), f"Summary JSON missing: {summary_path}"

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Required deliverable keys
    required_keys = [
        "ood_datasets_available",
        "per_family_auc",
        "per_family_recall_at_threshold",
        "per_detector_auc",
        "drift_psi",
        "drift_ks_d",
        "catastrophic_failures",
        "phase_27_recommendation"
    ]
    for k in required_keys:
        assert k in data, f"Key '{k}' missing from phase_26_summary.json"

    assert isinstance(data["ood_datasets_available"], list)
    assert len(data["ood_datasets_available"]) > 0
    assert "StyleGAN_StyleGAN2" in data["per_family_auc"]
    assert isinstance(data["drift_psi"], (int, float))
    assert isinstance(data["drift_ks_d"], (int, float))
    assert isinstance(data["phase_27_recommendation"], str)


def test_phase_26_ood_scores_integrity():
    scores_path = backend_dir / "evaluation" / "results" / "phase_26_ood_scores.csv"
    assert scores_path.exists(), f"Scores CSV missing: {scores_path}"

    with open(scores_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 40, f"Expected 40 OOD samples, found {len(reader)}"

    for row in reader:
        for col in ["cal_xception_score", "cal_gend", "cal_trufor", "fused_score"]:
            val = float(row[col])
            assert not np.isnan(val), f"NaN detected in row {row['sample_id']}, col {col}"
            assert 0.0 <= val <= 1.0, f"Value out of bounds [0, 1]: {val}"


def test_phase_26_drift_detection_validation():
    summary_path = backend_dir / "evaluation" / "results" / "phase_26_summary.json"
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    psi = data["drift_psi"]
    # StyleGAN distribution shift is substantial compared to FF++ C23
    assert psi > 0.25, f"Expected significant drift (PSI > 0.25), got {psi}"


def test_phase_26_reports_exist():
    gap_report = backend_dir / "evaluation" / "reports" / "phase_26_data_gap.md"
    cov_report = backend_dir / "evaluation" / "reports" / "phase_26_ood_coverage.md"

    assert gap_report.exists(), f"Data gap report missing: {gap_report}"
    assert cov_report.exists(), f"OOD coverage report missing: {cov_report}"
    assert gap_report.stat().st_size > 500
    assert cov_report.stat().st_size > 1000
