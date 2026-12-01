"""
Test suite for Automated Leakage Guardrails and Statistical Plausibility Validator.
"""

import numpy as np
import pytest
from evaluation.leakage_guards import (
    MetricSuspiciousError,
    assert_metric_realistic,
    run_null_hypothesis_control,
    assert_model_deterministic
)


def test_assert_metric_realistic_raises_on_auc_above_95():
    with pytest.raises(MetricSuspiciousError, match="exceeds the 0.9500 plausibility ceiling"):
        assert_metric_realistic(auc=0.9998, dataset="ffpp_c23", n_samples=200, ci_low=0.997, ci_high=1.0)

    with pytest.raises(MetricSuspiciousError, match="exceeds the 0.9500 plausibility ceiling"):
        assert_metric_realistic(auc=0.9712, dataset="celebdf_v2", n_samples=200, ci_low=0.95, ci_high=0.99)


def test_assert_metric_realistic_raises_on_impossible_one():
    with pytest.raises(MetricSuspiciousError, match="statistically impossible"):
        assert_metric_realistic(auc=1.0000, dataset="ffpp_c23", n_samples=200)


def test_assert_metric_realistic_raises_on_tight_ci():
    with pytest.raises(MetricSuspiciousError, match="suspiciously tight"):
        assert_metric_realistic(auc=0.8200, dataset="ffpp_c23", n_samples=100, ci_low=0.815, ci_high=0.825)


def test_assert_metric_realistic_passes_on_valid_metrics():
    # Honest Phase 11 baseline metric passes
    assert assert_metric_realistic(auc=0.7510, dataset="ffpp_c23", n_samples=200, ci_low=0.6836, ci_high=0.8184) is True
    assert assert_metric_realistic(auc=0.8640, dataset="celebdf_v2", n_samples=200, ci_low=0.8120, ci_high=0.9160) is True


def test_null_hypothesis_control_valid_range():
    np.random.seed(42)
    y_true = np.array([0]*50 + [1]*50, dtype=int)
    # Truly independent scores
    y_scores = np.random.uniform(0.0, 1.0, size=100)

    mean_auc, runs = run_null_hypothesis_control(y_true, y_scores, n_runs=3, random_state=42)
    assert 0.35 <= mean_auc <= 0.65
    assert len(runs) == 3


def test_null_hypothesis_control_raises_on_leakage(monkeypatch):
    import evaluation.leakage_guards as lg
    # Force roc_auc_score to return 0.75 in control run
    monkeypatch.setattr(lg, "roc_auc_score", lambda y_shuf, y_sc: 0.75)

    y_true = np.array([0]*50 + [1]*50, dtype=int)
    y_scores = np.random.uniform(0.0, 1.0, size=100)

    with pytest.raises(MetricSuspiciousError, match="Null-hypothesis control run #1 yielded AUC = 0.7500 > 0.6500"):
        lg.run_null_hypothesis_control(y_true, y_scores, n_runs=3)

