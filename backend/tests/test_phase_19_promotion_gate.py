"""
Test suite for Phase 19 Promotion Gate and Production Integration Verification.
"""

import json
import os
import pytest


def test_phase_19_promotion_gate_decision_integrity():
    p1 = os.path.join("backend", "evaluation", "results", "phase_19_benchmark_summary.json")
    p2 = os.path.join("evaluation", "results", "phase_19_benchmark_summary.json")
    summary_path = p1 if os.path.exists(p1) else p2

    if not os.path.exists(summary_path):
        pytest.skip("phase_19_benchmark_summary.json not generated yet.")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    ffpp_auc = summary["test_auc_ffpp"]
    celeb_auc = summary["test_auc_celebdf"]
    promoted = summary["promoted"]

    if promoted:
        assert ffpp_auc >= 0.7800, f"Promoted model has FF++ AUC {ffpp_auc:.4f} < 0.7800"
        assert celeb_auc >= 0.7900, f"Promoted model has Celeb-DF AUC {celeb_auc:.4f} < 0.7900"
        for fam, diff in summary.get("per_family_diff_vs_baseline", {}).items():
            assert diff >= -5.0, f"Family {fam} has regression {diff}% > 5.0%"
    else:
        assert (ffpp_auc < 0.7800) or (celeb_auc < 0.7900) or any(
            diff < -5.0 for diff in summary.get("per_family_diff_vs_baseline", {}).values()
        ), "Rejected model should have a failing gate"
        assert summary["reason_if_rejected"] is not None


def test_leakage_guardrails_passed_in_benchmarks():
    p1 = os.path.join("backend", "evaluation", "results", "phase_19_benchmark_summary.json")
    p2 = os.path.join("evaluation", "results", "phase_19_benchmark_summary.json")
    summary_path = p1 if os.path.exists(p1) else p2

    if not os.path.exists(summary_path):
        pytest.skip("phase_19_benchmark_summary.json not generated yet.")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    null_auc = summary["null_control_auc"]
    assert 0.35 <= null_auc <= 0.65, f"Null control AUC ({null_auc}) violated expected [0.35, 0.65] bound"
    assert summary["determinism"] == "PASS"
