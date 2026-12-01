"""
Test suite for Phase 20 Promotion Gate and Production Integration Verification.
"""

import json
import os
import pytest


def test_phase_20_promotion_gate_decision_integrity():
    p1 = os.path.join("backend", "evaluation", "results", "phase_20_benchmark_summary.json")
    p2 = os.path.join("evaluation", "results", "phase_20_benchmark_summary.json")
    summary_path = p1 if os.path.exists(p1) else p2

    if not os.path.exists(summary_path):
        pytest.skip("phase_20_benchmark_summary.json not generated yet.")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    ffpp_auc = summary["test_auc_ffpp"]
    ffpp_ci_l = summary["test_ci_ffpp"][0]
    celeb_auc = summary["test_auc_celebdf"]
    promoted = summary["promoted"]

    if promoted:
        assert ffpp_auc >= 0.7800, f"Promoted model has FF++ AUC {ffpp_auc:.4f} < 0.7800"
        assert ffpp_ci_l >= 0.7500, f"Promoted model has FF++ CI lower bound {ffpp_ci_l:.4f} < 0.7500"
        assert celeb_auc >= 0.7900, f"Promoted model has Celeb-DF AUC {celeb_auc:.4f} < 0.7900"
        for fam, diff in summary.get("per_family_diff_vs_phase19", {}).items():
            assert diff >= -5.0, f"Family {fam} has regression {diff}% > 5.0% vs Phase 19"
    else:
        assert (ffpp_auc < 0.7800) or (ffpp_ci_l < 0.7500) or (celeb_auc < 0.7900) or any(
            diff < -5.0 for diff in summary.get("per_family_diff_vs_phase19", {}).values()
        ), "Rejected model should have a failing gate"
        assert summary["reason_if_rejected"] is not None


def test_phase_20_leakage_guardrails_passed():
    p1 = os.path.join("backend", "evaluation", "results", "phase_20_benchmark_summary.json")
    p2 = os.path.join("evaluation", "results", "phase_20_benchmark_summary.json")
    summary_path = p1 if os.path.exists(p1) else p2

    if not os.path.exists(summary_path):
        pytest.skip("phase_20_benchmark_summary.json not generated yet.")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    null_auc_ffpp = summary["null_control_auc_ffpp"]
    null_auc_celeb = summary["null_control_auc_celebdf"]

    assert 0.40 <= null_auc_ffpp <= 0.60, f"Null control FF++ ({null_auc_ffpp}) violated [0.40, 0.60]"
    assert 0.40 <= null_auc_celeb <= 0.60, f"Null control Celeb-DF ({null_auc_celeb}) violated [0.40, 0.60]"
    assert summary["determinism"] == "PASS"
