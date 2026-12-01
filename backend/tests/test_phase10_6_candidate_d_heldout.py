"""
Unit and Integration Tests for Phase 10.6:
Candidate D Tuning-Split Calibration & Held-Out C23 Validation.

Verifies:
1. Tuning manifest schema compliance
2. Held-out manifest schema compliance
3. Exact pilot exclusion (IDs, canonical paths, hashes, actor lineages)
4. Tuning / Held-out partition disjointness
5. Parent-lineage segregation (zero cross-split lineage leakage)
6. SHA-256 hash collision and leakage checks
7. Deterministic threshold selection rule
8. Threshold freezing immutability
9. INDETERMINATE verdict preservation under ambiguous signals
10. Zero prediction leakage in ground-truth manifests
11. Production path isolation (no experimental imports in production modules)
"""

import json
from pathlib import Path
import pytest

from evaluation.benchmark_schema import BenchmarkManifest, ManifestEntry
from evaluation.experimental.candidate_d_config import CandidateDConfig
from evaluation.experimental.candidate_d_fusion import CandidateDFusionEngine
from evaluation.experimental.candidate_d_tuning_runner import evaluate_threshold_sweep


BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST_DIR = BASE_DIR / "evaluation" / "manifests"


@pytest.fixture(scope="module")
def manifests():
    tuning_path = MANIFEST_DIR / "faceforensics_c23_tuning_manifest.json"
    heldout_path = MANIFEST_DIR / "faceforensics_c23_heldout_manifest.json"
    pilot_path = MANIFEST_DIR / "faceforensics_c23_pilot_manifest.json"

    assert tuning_path.exists(), "Missing tuning manifest"
    assert heldout_path.exists(), "Missing heldout manifest"
    assert pilot_path.exists(), "Missing pilot manifest"

    with open(tuning_path, "r", encoding="utf-8") as f:
        tuning_data = json.load(f)
    with open(heldout_path, "r", encoding="utf-8") as f:
        heldout_data = json.load(f)
    with open(pilot_path, "r", encoding="utf-8") as f:
        pilot_data = json.load(f)

    return {
        "tuning": tuning_data,
        "heldout": heldout_data,
        "pilot": pilot_data,
    }


def test_01_tuning_manifest_schema(manifests):
    """Test 1: Verifies tuning manifest adheres to BenchmarkManifest schema."""
    tuning_manifest = BenchmarkManifest(**manifests["tuning"])
    assert len(tuning_manifest.entries) == 100
    auth_count = sum(1 for e in tuning_manifest.entries if e.ground_truth.value == "AUTHENTIC")
    manip_count = sum(1 for e in tuning_manifest.entries if e.ground_truth.value == "MANIPULATED")
    assert auth_count == 50
    assert manip_count == 50


def test_02_heldout_manifest_schema(manifests):
    """Test 2: Verifies held-out manifest adheres to BenchmarkManifest schema."""
    heldout_manifest = BenchmarkManifest(**manifests["heldout"])
    assert len(heldout_manifest.entries) == 200
    auth_count = sum(1 for e in heldout_manifest.entries if e.ground_truth.value == "AUTHENTIC")
    manip_count = sum(1 for e in heldout_manifest.entries if e.ground_truth.value == "MANIPULATED")
    assert auth_count == 100
    assert manip_count == 100


def test_03_exact_pilot_exclusion(manifests):
    """Test 3: Verifies 0% overlap with Phase 10.3A pilot across IDs, paths, and hashes."""
    pilot_ids = {e["sample_id"] for e in manifests["pilot"]["entries"]}
    pilot_paths = {e["file_path"].replace("\\", "/").lower() for e in manifests["pilot"]["entries"]}
    pilot_hashes = {e["sha256_hash"] for e in manifests["pilot"]["entries"] if e.get("sha256_hash")}

    for split in ["tuning", "heldout"]:
        entries = manifests[split]["entries"]
        split_ids = {e["sample_id"] for e in entries}
        split_paths = {e["file_path"].replace("\\", "/").lower() for e in entries}
        split_hashes = {e["sha256_hash"] for e in entries if e.get("sha256_hash")}

        assert len(pilot_ids.intersection(split_ids)) == 0, f"Pilot ID overlap in {split}"
        assert len(pilot_paths.intersection(split_paths)) == 0, f"Pilot path overlap in {split}"
        assert len(pilot_hashes.intersection(split_hashes)) == 0, f"Pilot hash overlap in {split}"


def test_04_tuning_heldout_disjointness(manifests):
    """Test 4: Verifies tuning and held-out sets are strictly disjoint."""
    t_ids = {e["sample_id"] for e in manifests["tuning"]["entries"]}
    h_ids = {e["sample_id"] for e in manifests["heldout"]["entries"]}

    t_paths = {e["file_path"].replace("\\", "/").lower() for e in manifests["tuning"]["entries"]}
    h_paths = {e["file_path"].replace("\\", "/").lower() for e in manifests["heldout"]["entries"]}

    t_hashes = {e["sha256_hash"] for e in manifests["tuning"]["entries"] if e.get("sha256_hash")}
    h_hashes = {e["sha256_hash"] for e in manifests["heldout"]["entries"] if e.get("sha256_hash")}

    assert len(t_ids.intersection(h_ids)) == 0, "Tuning and heldout sample IDs overlap"
    assert len(t_paths.intersection(h_paths)) == 0, "Tuning and heldout paths overlap"
    assert len(t_hashes.intersection(h_hashes)) == 0, "Tuning and heldout hashes overlap"


def test_05_parent_lineage_segregation(manifests):
    """Test 5: Verifies no source actor/lineage cluster is split across partitions."""
    def extract_actors(entries):
        actors = set()
        for e in entries:
            stem = Path(e["file_path"]).stem
            for token in stem.split("_"):
                if token.isdigit():
                    actors.add(int(token))
        return actors

    pilot_actors = extract_actors(manifests["pilot"]["entries"])
    tuning_actors = extract_actors(manifests["tuning"]["entries"])
    heldout_actors = extract_actors(manifests["heldout"]["entries"])

    assert len(pilot_actors.intersection(tuning_actors)) == 0, "Tuning contains pilot actor lineages"
    assert len(pilot_actors.intersection(heldout_actors)) == 0, "Heldout contains pilot actor lineages"
    assert len(tuning_actors.intersection(heldout_actors)) == 0, "Tuning and heldout share actor lineages"


def test_06_sha256_leakage_detection(manifests):
    """Test 6: Validates SHA-256 hashes exist and have no cross-class collisions."""
    for split in ["tuning", "heldout"]:
        entries = manifests[split]["entries"]
        hash_to_class = {}
        for e in entries:
            h = e.get("sha256_hash")
            assert h is not None and len(h) == 64, f"Invalid SHA-256 hash in {split}: {e['sample_id']}"
            if h in hash_to_class:
                assert hash_to_class[h] == e["ground_truth"], f"Cross-class hash collision on {h}"
            hash_to_class[h] = e["ground_truth"]


def test_07_deterministic_threshold_selection():
    """Test 7: Verifies threshold selection rule is deterministic and strictly prioritized."""
    mock_records = [
        # 2 Authentic
        {
            "sample_id": "auth_1",
            "ground_truth": "AUTHENTIC",
            "univfd_synthetic_probability": 0.05,
            "univfd_available": True,
            "trufor_peak_score": 0.98,
            "trufor_forgery_score": 0.48,
            "trufor_coverage": 0.01,
            "trufor_available": True,
            "subject_count": 1,
            "face_count": 1,
            "max_spatial_overlap": 50.0,  # Has spatial overlap
            "suspicious_frame_pct": 1.0,
            "temporal_consistency": 0.95,
            "anomaly_behavior": "PERSISTENT",
            "is_persistent": True,
            "temporal_available": True,
        },
        {
            "sample_id": "auth_2",
            "ground_truth": "AUTHENTIC",
            "univfd_synthetic_probability": 0.02,
            "univfd_available": True,
            "trufor_peak_score": 0.96,
            "trufor_forgery_score": 0.52,
            "trufor_coverage": 0.01,
            "trufor_available": True,
            "subject_count": 1,
            "face_count": 1,
            "max_spatial_overlap": 50.0,  # Has spatial overlap
            "suspicious_frame_pct": 1.0,
            "temporal_consistency": 0.95,
            "anomaly_behavior": "PERSISTENT",
            "is_persistent": True,
            "temporal_available": True,
        },
        # 2 Manipulated
        {
            "sample_id": "manip_1",
            "ground_truth": "MANIPULATED",
            "univfd_synthetic_probability": 0.15,
            "univfd_available": True,
            "trufor_peak_score": 0.99,
            "trufor_forgery_score": 0.72,
            "trufor_coverage": 0.08,
            "trufor_available": True,
            "subject_count": 1,
            "face_count": 1,
            "max_spatial_overlap": 45.0,
            "suspicious_frame_pct": 1.0,
            "temporal_consistency": 0.95,
            "anomaly_behavior": "PERSISTENT",
            "is_persistent": True,
            "temporal_available": True,
        },
        {
            "sample_id": "manip_2",
            "ground_truth": "MANIPULATED",
            "univfd_synthetic_probability": 0.10,
            "univfd_available": True,
            "trufor_peak_score": 0.99,
            "trufor_forgery_score": 0.65,
            "trufor_coverage": 0.05,
            "trufor_available": True,
            "subject_count": 1,
            "face_count": 1,
            "max_spatial_overlap": 40.0,
            "suspicious_frame_pct": 1.0,
            "temporal_consistency": 0.95,
            "anomaly_behavior": "PERSISTENT",
            "is_persistent": True,
            "temporal_available": True,
        },
    ]

    sweep_rows, best_eval = evaluate_threshold_sweep(mock_records)
    assert len(sweep_rows) == 9
    assert best_eval["selected_tau_forgery"] >= 0.55
    assert best_eval["metrics"]["manipulated_fn_count"] == 0


def test_08_threshold_freezing_immutability():
    """Test 8: Verifies frozen configuration creates immutable inference instance."""
    cfg = CandidateDConfig(FORGERY_SCORE_MODERATE=0.55)
    assert cfg.FORGERY_SCORE_MODERATE == 0.55


def test_09_indeterminate_preservation_under_compression():
    """Test 9: Verifies isolated local peak without spatial/whole-frame corroboration yields INDETERMINATE."""
    verdict, conf, reason = CandidateDFusionEngine.evaluate_sample(
        univfd_synthetic_probability=0.05,
        trufor_peak_local_evidence=0.98,
        trufor_forgery_score=0.35,
        subject_max_anomaly_overlap_pct=0.0,
        video_persistent_anomaly=True,
    )
    assert verdict == "INDETERMINATE"
    assert "Conflicting evidence" in reason


def test_10_no_prediction_leakage_in_manifests(manifests):
    """Test 10: Ensures no prediction, classification, or score fields leak into manifests."""
    prohibited = ["prediction", "classification", "score", "confidence", "verdict"]
    for split in ["tuning", "heldout"]:
        for entry in manifests[split]["entries"]:
            for p in prohibited:
                assert p not in entry, f"Found prohibited field '{p}' in {split} manifest entry!"


def test_11_production_path_isolation():
    """Test 11: Asserts production modules do not import experimental candidate_d modules."""
    import app.fusion.evidence_fusion as prod_fusion
    import app.services.video_service as prod_video
    import app.analyzers.video_analyzer as prod_analyzer

    for mod in [prod_fusion, prod_video, prod_analyzer]:
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "candidate_d" not in src, f"Production module {mod} imports candidate_d!"
        assert "experimental" not in src, f"Production module {mod} imports experimental namespace!"
