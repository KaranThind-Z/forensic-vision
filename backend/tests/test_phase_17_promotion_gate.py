"""
Test suite for Phase 17 Promotion Gate verification and honest baseline preservation.
"""

import json
import os
import pytest
from app.core.config import settings


def test_phase_17_promotion_gate_rejected_due_to_weak_signal():
    summary_path = os.path.join("backend", "evaluation", "results", "phase_17_behavior_eval_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            data = json.load(f)
        assert data["promoted"] is False, "Behavioral detector should NOT be promoted when separation < 0.05"
        assert data["behavior_standalone_auc_heldout"] < 0.65
        assert "STOP GATE 3.2" in data["reason_if_rejected"]


def test_production_state_retains_honest_phase_16_baseline():
    # Production configuration remains on clean heuristic fallback
    assert getattr(settings, "BEHAVIOR_DETECTOR_ENABLED", False) is False
