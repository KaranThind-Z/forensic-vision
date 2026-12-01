"""
Test suite for Phase 18 Promotion Gate verification and honest baseline preservation.
"""

import json
import os
import pytest
from app.core.config import settings


def test_phase_18_promotion_gate_rejected_due_to_weak_signal():
    summary_path = os.path.join("backend", "evaluation", "results", "phase_18_warp_eval_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            data = json.load(f)
        assert data["promoted"] is False, "Warping detector should NOT be promoted when separation < 0.05"
        assert data["warp_standalone_auc_heldout"] < 0.60
        assert "STOP GATE 3.1" in data["reason_if_rejected"]


def test_production_state_retains_clean_baseline():
    # Production configuration remains on clean heuristic fallback
    assert getattr(settings, "WARP_DETECTOR_ENABLED", False) is False
