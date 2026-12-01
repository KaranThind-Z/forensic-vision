import json
import csv
import pytest
from pathlib import Path

from evaluation.benchmark_schema import (
    BenchmarkManifest,
    GroundTruthClass,
    ManifestEntry,
    ManipulationType,
    PROHIBITED_PREDICTION_FIELDS,
)
from evaluation.benchmark_runner import BenchmarkRunner


# =========================================================================
# 1. MANIFEST SCHEMA & ALIAS TESTS
# =========================================================================

def test_ground_truth_normalization_and_aliases(tmp_path):
    """Ground truth values must accept standard aliases (REAL -> AUTHENTIC, FAKE -> MANIPULATED)."""
    dummy = tmp_path / "img.jpg"
    dummy.write_bytes(b"image")

    e1 = ManifestEntry(
        sample_id="S1",
        file_path=str(dummy),
        media_type="image",
        ground_truth="REAL",
    )
    assert e1.ground_truth == GroundTruthClass.AUTHENTIC

    e2 = ManifestEntry(
        sample_id="S2",
        file_path=str(dummy),
        media_type="image",
        ground_truth="fake",
    )
    assert e2.ground_truth == GroundTruthClass.MANIPULATED

    e3 = ManifestEntry(
        sample_id="S3",
        file_path=str(dummy),
        media_type="image",
        ground_truth="synthetic",
    )
    assert e3.ground_truth == GroundTruthClass.AI_GENERATED


def test_media_type_normalization(tmp_path):
    """Media type must accept aliases (photo/img -> image, vid/mp4 -> video) and normalize casing."""
    dummy = tmp_path / "media.mp4"
    dummy.write_bytes(b"video")

    e1 = ManifestEntry(
        sample_id="S1",
        file_path=str(dummy),
        media_type="PHOTO",
        ground_truth="AUTHENTIC",
    )
    assert e1.media_type == "image"

    e2 = ManifestEntry(
        sample_id="S2",
        file_path=str(dummy),
        media_type="VID",
        ground_truth="AUTHENTIC",
    )
    assert e2.media_type == "video"


def test_invalid_ground_truth_rejected(tmp_path):
    """Unknown or ambiguous ground truth labels must be rejected."""
    dummy = tmp_path / "img.jpg"
    dummy.write_bytes(b"image")

    with pytest.raises(Exception):
        ManifestEntry(
            sample_id="S1",
            file_path=str(dummy),
            media_type="image",
            ground_truth="UNKNOWN_LABEL",
        )


# =========================================================================
# 2. PROHIBITED PREDICTION FIELDS DETECTION
# =========================================================================

def test_prohibited_prediction_fields_rejected(tmp_path):
    """Manifests attempting to embed predictions or metrics must be flagged during validation."""
    dummy = tmp_path / "img.jpg"
    dummy.write_bytes(b"image")

    manifest = BenchmarkManifest(
        manifest_name="Prohibited Fields Test",
        entries=[
            ManifestEntry(
                sample_id="S_PROHIBITED",
                file_path=str(dummy),
                media_type="image",
                ground_truth="AUTHENTIC",
                metadata={"final_verdict": "LIKELY_AUTHENTIC", "accuracy": 0.95},
            )
        ],
    )

    report = BenchmarkRunner.validate_manifest(manifest, base_dir=tmp_path)
    assert report.is_valid is False
    assert len(report.prohibited_fields_detected) >= 1
    assert any("prohibited" in err.lower() for err in report.errors)


# =========================================================================
# 3. CSV MANIFEST LOADING & VALIDATION
# =========================================================================

def test_csv_manifest_loading_and_validation(tmp_path):
    """CSV manifests must load cleanly and validate all fields."""
    file1 = tmp_path / "real.jpg"
    file2 = tmp_path / "fake.jpg"
    file1.write_bytes(b"real content")
    file2.write_bytes(b"fake content")

    csv_path = tmp_path / "test_manifest.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "file_path", "media_type", "ground_truth", "dataset_source"])
        writer.writerow(["CSV_01", str(file1), "image", "REAL", "DatasetA"])
        writer.writerow(["CSV_02", str(file2), "image", "FAKE", "DatasetA"])

    manifest = BenchmarkRunner.load_manifest(csv_path)
    assert len(manifest.entries) == 2
    assert manifest.entries[0].ground_truth == GroundTruthClass.AUTHENTIC
    assert manifest.entries[1].ground_truth == GroundTruthClass.MANIPULATED

    report = BenchmarkRunner.validate_manifest(manifest, base_dir=tmp_path)
    assert report.is_valid is True
    assert report.total_entries == 2
    assert report.ground_truth_breakdown["AUTHENTIC"] == 1
    assert report.ground_truth_breakdown["MANIPULATED"] == 1


# =========================================================================
# 4. EMPTY MANIFEST SAFETY & STATUS
# =========================================================================

def test_empty_manifest_status_flag(tmp_path):
    """Empty manifest must return is_valid=True with empty_manifest_status set."""
    manifest = BenchmarkManifest(
        manifest_name="Empty External Manifest",
        entries=[],
    )

    report = BenchmarkRunner.validate_manifest(manifest, base_dir=tmp_path)
    assert report.is_valid is True
    assert report.total_entries == 0
    assert report.empty_manifest_status == "NO REAL BENCHMARK DATASET LOADED"
    assert any("NO REAL BENCHMARK DATASET LOADED" in w for w in report.warnings)


def test_dry_run_validate_only_mode(tmp_path):
    """Validate-only mode must generate validation reports without running inference."""
    file1 = tmp_path / "test.jpg"
    file1.write_bytes(b"test image")

    manifest_file = tmp_path / "manifest.json"
    manifest_data = {
        "manifest_name": "Validation Test",
        "manifest_version": "1.0.0",
        "entries": [
            {
                "sample_id": "V_01",
                "file_path": str(file1),
                "media_type": "image",
                "ground_truth": "AUTHENTIC",
            }
        ],
    }
    manifest_file.write_text(json.dumps(manifest_data))

    out_dir = tmp_path / "results"
    res = BenchmarkRunner.run_benchmark(manifest_file, output_dir=out_dir, validate_only=True)

    assert res["status"] == "VALIDATED_ONLY"
    assert res["total_samples"] == 1
    assert res["has_valid_data"] is False
    assert (out_dir).exists()
    assert len(list(out_dir.glob("validation_report_*.json"))) == 1
    assert len(list(out_dir.glob("validation_report_*.md"))) == 1


# =========================================================================
# 5. REAL FACEFORENSICS++ C23 MANIFEST VALIDATION
# =========================================================================

def test_faceforensics_c23_manifest_validation():
    """Verify that the generated FaceForensics++ C23 manifest is valid, non-empty, and free of leakage."""
    manifest_path = Path(__file__).resolve().parent.parent / "evaluation" / "manifests" / "faceforensics_c23_manifest.json"
    if not manifest_path.exists():
        pytest.skip("FaceForensics++ manifest not found on disk")

    manifest = BenchmarkRunner.load_manifest(manifest_path)
    assert len(manifest.entries) == 7000
    assert manifest.dataset_source == "FaceForensics++"
    assert manifest.dataset_version == "C23"

    report = BenchmarkRunner.validate_manifest(manifest)
    assert report.is_valid is True
    assert report.total_entries == 7000
    assert len(report.errors) == 0
    assert len(report.missing_files) == 0
    assert len(report.duplicate_sample_ids) == 0
    assert len(report.duplicate_file_paths) == 0
    assert len(report.hash_collisions) == 0
    assert len(report.prohibited_fields_detected) == 0
    assert report.ground_truth_breakdown["AUTHENTIC"] == 1000
    assert report.ground_truth_breakdown["MANIPULATED"] == 6000
    assert report.media_type_breakdown["video"] == 7000

