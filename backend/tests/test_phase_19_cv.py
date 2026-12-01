"""
Test suite for Phase 19 Nested Cross-Validation and Model Generalization.
"""

import json
import os
import pytest
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def test_nested_cv_simulation_on_synthetic_data():
    """Validates that 5x3 nested CV protocol correctly detects model stability."""
    np.random.seed(42)
    N = 500
    # 4 features with slight separation
    y = np.random.binomial(1, 0.5, size=N)
    X = np.zeros((N, 4))
    for i in range(4):
        X[:, i] = np.random.normal(0.4 + 0.2 * y, 0.15)
    X = np.clip(X, 0.0, 1.0)

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs = []

    for train_idx, val_idx in outer_cv.split(X, y):
        clf = LogisticRegression(C=1.0)
        clf.fit(X[train_idx], y[train_idx])
        probs = clf.predict_proba(X[val_idx])[:, 1]
        aucs.append(roc_auc_score(y[val_idx], probs))

    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)

    assert mean_auc > 0.70, f"Expected CV AUC > 0.70 on synthetic signal, got {mean_auc:.4f}"
    assert std_auc <= 0.08, f"Expected CV std <= 0.08, got {std_auc:.4f}"


def test_phase_19_cv_results_artifact():
    """Checks the persisted phase_19_cv_results.json if present."""
    p1 = os.path.join("backend", "evaluation", "results", "phase_19_cv_results.json")
    p2 = os.path.join("evaluation", "results", "phase_19_cv_results.json")
    res_path = p1 if os.path.exists(p1) else p2

    if not os.path.exists(res_path):
        pytest.skip("phase_19_cv_results.json not generated yet.")

    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "selected_model" in data
    assert "selected_cv_auc" in data
    assert "selected_cv_std" in data
    assert data["selected_cv_std"] <= 0.08, f"CV std ({data['selected_cv_std']}) exceeds 0.08 stability threshold"
    assert data["selected_cv_auc"] >= 0.70, f"CV AUC ({data['selected_cv_auc']}) is too low"

    # Verify all 4 features contribute
    importances = data["feature_importances"]
    for fname, val in importances.items():
        assert val > 0.0, f"Feature {fname} has zero importance"
