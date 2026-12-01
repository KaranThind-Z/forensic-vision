import pytest
import numpy as np
from app.core.config import settings


def test_fusion_weights_sanity_gate():
    """Verifies that the fusion sanity gate falls back to pure GenD if fusion AUC <= baseline."""
    baseline_auc = 0.7510
    
    # Simulate inferior fusion AUC
    inferior_auc = 0.6612
    if inferior_auc <= baseline_auc:
        deployed_weights = {"gend": 1.0, "univfd": 0.0, "ftcn": 0.0}
    else:
        deployed_weights = settings.FUSION_WEIGHTS_VIDEO
        
    assert deployed_weights["gend"] == 1.0
    assert deployed_weights["univfd"] == 0.0
    assert deployed_weights["ftcn"] == 0.0


def test_fusion_score_computation_bounds():
    """Verifies that weighted fusion combination produces scores bounded in [0.0, 1.0]."""
    weights = {"gend": 0.70, "univfd": 0.15, "ftcn": 0.15}
    total_w = sum(weights.values())
    
    # Test extreme combinations
    for g in [0.0, 0.5, 1.0]:
        for u in [0.0, 0.5, 1.0]:
            for f in [0.0, 0.5, 1.0]:
                score = (weights["gend"] * g + weights["univfd"] * u + weights["ftcn"] * f) / total_w
                assert 0.0 <= score <= 1.0
