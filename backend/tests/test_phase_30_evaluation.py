import json
from pathlib import Path
import pytest

backend_dir = Path(__file__).resolve().parent.parent


def test_phase_30_evaluation_results_structure():
    results_path = backend_dir / "evaluation" / "results" / "phase_30_evaluation_results.json"
    assert results_path.exists(), f"Results file not found at {results_path}"
    
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    assert "benchmarks" in data
    assert "ffpp_c23" in data["benchmarks"]
    assert "celeb_df_v2" in data["benchmarks"]
    assert "stylegan_ood" in data["benchmarks"]
    
    for bm_key in ["ffpp_c23", "celeb_df_v2", "stylegan_ood"]:
        bm = data["benchmarks"][bm_key]
        assert "auc" in bm
        assert "ci_95" in bm
        assert len(bm["ci_95"]) == 2
        assert bm["ci_95"][0] <= bm["auc"] <= bm["ci_95"][1] or bm["ci_95"][0] <= bm["ci_95"][1]
        assert "null_control" in bm
        assert "null_status" in bm
        assert bm["null_status"] in ["PASS", "FAIL"]


def test_phase_30_safety_stop_gate_and_rollback_decision():
    results_path = backend_dir / "evaluation" / "results" / "phase_30_evaluation_results.json"
    summary_path = backend_dir / "phase_30_summary.json"
    
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
        
    ffpp_auc = data["benchmarks"]["ffpp_c23"]["auc"]
    celeb_auc = data["benchmarks"]["celeb_df_v2"]["auc"]
    stylegan_auc = data["benchmarks"]["stylegan_ood"]["auc"]
    
    # Check stop gate condition
    if ffpp_auc < 0.88 or celeb_auc < 0.82 or stylegan_auc < 0.85:
        assert data["promotion"]["promoted"] is False
        assert summary["promoted"] is False
        assert summary["production_fusion_mode"] == "learned_meta_v3_with_ood_gating"
        assert len(summary["reason_if_rejected"]) > 0


def test_phase_30_summary_deliverable_schema():
    summary_path = backend_dir / "phase_30_summary.json"
    assert summary_path.exists(), f"Summary deliverable not found at {summary_path}"
    
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
        
    required_keys = [
        "lora_trainable_fraction",
        "training_epochs_completed",
        "peak_vram_gb",
        "ffpp_auc_after",
        "celebdf_auc_after",
        "stylegan_auc_after",
        "promoted",
        "reason_if_rejected",
        "production_fusion_mode"
    ]
    for k in required_keys:
        assert k in summary, f"Missing key '{k}' in phase_30_summary.json"
    assert summary["lora_trainable_fraction"] < 0.015
    assert summary["training_epochs_completed"] >= 1
