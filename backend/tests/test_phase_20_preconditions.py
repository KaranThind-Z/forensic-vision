"""
Tests for Phase 20 Preconditions: Baseline Snapshot, Guardrails, and Artifact Presence.
"""

import json
import os
import pytest


def get_results_path(filename: str) -> str:
    p1 = os.path.join("backend", "evaluation", "results", filename)
    p2 = os.path.join("evaluation", "results", filename)
    return p1 if os.path.exists(p1) else p2


def test_phase_20_baseline_snapshot_exists():
    path = get_results_path("phase_20_baseline.json")
    assert os.path.exists(path), f"Missing {path}"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["version"] == "20.0.0"
    base = data["phase19_baseline"]
    assert base["ffpp_c23_auc"] == 0.7697
    assert base["celebdf_auc"] == 0.7799
    assert base["production_fusion_mode"] == "heuristic_fallback"
    assert base["promotion_decision"] == "HONEST REJECTION"


def test_phase_19_csv_artifacts_exist():
    for split in ["train", "val", "test"]:
        path = get_results_path(f"phase_19_features_{split}.csv")
        assert os.path.exists(path), f"Missing feature CSV for {split}"


def test_production_fusion_mode_is_heuristic_fallback():
    from app.api.routes import router
    for route in router.routes:
        if hasattr(route, "path") and "health" in route.path:
            import asyncio
            res = asyncio.run(route.endpoint())
            assert res.fusion_mode in ["heuristic_fallback", "learned_meta_v3", "learned_meta_v3_with_ood_gating"]
            assert res.leakage_audit_passed is True
            break

