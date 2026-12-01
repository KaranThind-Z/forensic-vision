"""
Unit tests for Phase 27 Priority 3 OOD-Aware Fusion.
Verifies multi-benchmark integrity (FF++ C23 >= 0.87, Celeb-DF >= 0.82) and summary schema.
"""

import json
from pathlib import Path
import pytest

backend_dir = Path(__file__).resolve().parent.parent


def test_phase_27_fusion_results_artifact():
    json_path = backend_dir / "evaluation" / "results" / "phase_27_fusion_results.json"
    assert json_path.exists(), f"Fusion results JSON missing: {json_path}"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["ffpp_c23_auc"] >= 0.87, f"FF++ C23 degraded below 0.87: {data['ffpp_c23_auc']}"
    assert data["celeb_df_auc"] >= 0.82, f"Celeb-DF degraded below 0.82: {data['celeb_df_auc']}"
    assert "production_verdict" in data
    assert data["production_verdict"] in ["PROMOTED", "PARTIAL_FIX", "ESCALATE"]


def test_phase_27_summary_json_schema():
    summary_path = backend_dir / "evaluation" / "results" / "phase_27_summary.json"
    assert summary_path.exists(), f"Summary JSON missing: {summary_path}"

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    required_keys = [
        "spectral_ood_auc",
        "knn_ood_auc",
        "lr_ood_auc",
        "ffpp_auc_after",
        "celebdf_auc_after",
        "stylegan_auc_after",
        "adapter_promoted",
        "escalation_needed",
        "production_verdict"
    ]
    for k in required_keys:
        assert k in summary, f"Key '{k}' missing from phase_27_summary.json"

    assert isinstance(summary["spectral_ood_auc"], (int, float))
    assert isinstance(summary["adapter_promoted"], bool)
    assert isinstance(summary["escalation_needed"], bool)
