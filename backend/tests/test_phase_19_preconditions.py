"""
Test suite for Phase 19 Preconditions: Guardrails, Baseline, Clean Production State, and Actor-Disjoint Splits.
"""

import json
import os
import pytest
from fastapi.testclient import TestClient
from app.main import app
from evaluation.leakage_guards import (
    assert_metric_realistic,
    run_null_hypothesis_control,
    assert_model_deterministic
)


def test_leakage_guards_active_in_phase_19():
    assert callable(assert_metric_realistic)
    assert callable(run_null_hypothesis_control)
    assert callable(assert_model_deterministic)


def test_phase_19_baseline_snapshot_exists():
    baseline_path = os.path.join("backend", "evaluation", "results", "phase_19_baseline.json")
    if not os.path.exists(baseline_path):
        baseline_path = os.path.join("evaluation", "results", "phase_19_baseline.json")
    assert os.path.exists(baseline_path), "Phase 19 baseline snapshot missing!"


def test_purged_phase_16_to_18_scores_from_fusion():
    """
    Guard that retracted Phase 16-18 experimental detector signals are not active voters in fusion.

    - 'behavior_score' (Phase 17) and 'warp_score' (Phase 18) must be absent entirely from
      all fusion module source files.
    - 'frequency_score' is a legitimate dataclass field name on FrequencyEvidenceSummary and
      may appear in fusion code. The real Phase 16 guard is that FrequencyForensicDetector
      must NOT be imported directly inside any fusion module (it belongs in services only).
    """
    fusion_dir = os.path.join("backend", "app", "fusion")
    if not os.path.exists(fusion_dir):
        fusion_dir = os.path.join("app", "fusion")

    for root, _, files in os.walk(fusion_dir):
        for f in files:
            if f.endswith(".py"):
                with open(os.path.join(root, f), "r", encoding="utf-8") as fp:
                    content = fp.read()
                # Phase 17 retracted signal — must be fully absent
                assert "behavior_score" not in content, \
                    f"behavior_score (Phase 17 retracted) still present in fusion/{f}"
                # Phase 18 retracted signal — must be fully absent
                assert "warp_score" not in content, \
                    f"warp_score (Phase 18 retracted) still present in fusion/{f}"
                # Phase 16 guard: FrequencyForensicDetector must NOT be imported in fusion modules.
                # frequency_score is allowed as a dataclass field name (FrequencyEvidenceSummary).
                assert "FrequencyForensicDetector" not in content, \
                    f"FrequencyForensicDetector imported in fusion module {f} — must stay in services only"


def test_actor_disjoint_phase_19_splits():
    manifest_dir = os.path.join("backend", "evaluation", "manifests")
    if not os.path.exists(manifest_dir):
        manifest_dir = os.path.join("evaluation", "manifests")

    train_path = os.path.join(manifest_dir, "phase_19_train.json")
    val_path = os.path.join(manifest_dir, "phase_19_val.json")
    test_path = os.path.join(manifest_dir, "phase_19_test.json")

    assert os.path.exists(train_path), "phase_19_train.json missing"
    assert os.path.exists(val_path), "phase_19_val.json missing"
    assert os.path.exists(test_path), "phase_19_test.json missing"

    with open(train_path) as f:
        train_data = json.load(f)
    with open(val_path) as f:
        val_data = json.load(f)
    with open(test_path) as f:
        test_data = json.load(f)

    assert len(train_data["entries"]) >= 1000
    assert len(val_data["entries"]) == 200
    assert len(test_data["entries"]) == 200

    def extract_actors(entries):
        actors = set()
        for e in entries:
            sid = e["sample_id"]
            parts = sid.split("_")
            if len(parts) >= 4:
                for a in parts[3:]:
                    actors.add(a)
            else:
                actors.add(sid)
        return actors

    train_actors = extract_actors(train_data["entries"])
    val_actors = extract_actors(val_data["entries"])
    test_actors = extract_actors(test_data["entries"])

    train_val_overlap = train_actors.intersection(val_actors)
    train_test_overlap = train_actors.intersection(test_actors)
    val_test_overlap = val_actors.intersection(test_actors)

    assert len(train_val_overlap) == 0, f"Train and Val share actors: {train_val_overlap}"
    assert len(train_test_overlap) == 0, f"Train and Test share actors: {train_test_overlap}"
    assert len(val_test_overlap) == 0, f"Val and Test share actors: {val_test_overlap}"
