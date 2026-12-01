import json
import pytest
import numpy as np
from pathlib import Path

from evaluation.benchmark_schema import (
    BenchmarkManifest,
    EvaluationRawRecord,
    FailureMechanism,
    GroundTruthClass,
    ManifestEntry,
    ManipulationType,
)
from evaluation.benchmark_runner import BenchmarkRunner
from evaluation.metrics import (
    calculate_binary_metrics,
    calculate_multiclass_metrics,
    calculate_pr_curve,
    calculate_roc_curve,
    calculate_threshold_sweep,
)
from evaluation.confusion_matrix import (
    build_binary_confusion_matrix,
    build_confusion_matrix,
    format_confusion_matrix_markdown,
)
from evaluation.failure_analysis import (
    classify_failure_mechanism,
    extract_failure_cases,
    summarize_failure_mechanisms,
)
from evaluation.report_generator import (
    generate_csv_raw_records,
    generate_json_report,
    generate_markdown_report,
)


# =========================================================================
# 1. MANIFEST VALIDATION & LEAKAGE PROTECTION TESTS
# =========================================================================

def test_manifest_validation_success(tmp_path):
    """Valid manifest with existing dummy files must pass validation."""
    dummy_file = tmp_path / "sample1.jpg"
    dummy_file.write_bytes(b"dummy image data")

    manifest = BenchmarkManifest(
        manifest_name="Test Manifest",
        entries=[
            ManifestEntry(
                sample_id="SMP_001",
                file_path=str(dummy_file),
                media_type="image",
                ground_truth=GroundTruthClass.AUTHENTIC,
                manipulation_type=ManipulationType.NONE,
            )
        ],
    )

    report = BenchmarkRunner.validate_manifest(manifest, base_dir=tmp_path)
    assert report.is_valid is True
    assert len(report.errors) == 0
    assert report.total_entries == 1


def test_manifest_validation_missing_files(tmp_path):
    """Manifest pointing to non-existent file must flag missing files error."""
    manifest = BenchmarkManifest(
        manifest_name="Missing File Test",
        entries=[
            ManifestEntry(
                sample_id="SMP_MISSING",
                file_path=str(tmp_path / "does_not_exist.jpg"),
                media_type="image",
                ground_truth=GroundTruthClass.AUTHENTIC,
            )
        ],
    )

    report = BenchmarkRunner.validate_manifest(manifest, base_dir=tmp_path)
    assert report.is_valid is False
    assert len(report.missing_files) == 1
    assert any("missing" in err.lower() for err in report.errors)


def test_manifest_validation_duplicate_sample_ids(tmp_path):
    """Duplicate sample IDs must fail validation."""
    dummy_file = tmp_path / "sample.jpg"
    dummy_file.write_bytes(b"data")

    manifest = BenchmarkManifest(
        entries=[
            ManifestEntry(
                sample_id="DUP_001",
                file_path=str(dummy_file),
                media_type="image",
                ground_truth=GroundTruthClass.AUTHENTIC,
            ),
            ManifestEntry(
                sample_id="DUP_001",
                file_path=str(dummy_file),
                media_type="image",
                ground_truth=GroundTruthClass.MANIPULATED,
            ),
        ]
    )

    report = BenchmarkRunner.validate_manifest(manifest, base_dir=tmp_path)
    assert report.is_valid is False
    assert "DUP_001" in report.duplicate_sample_ids


def test_manifest_validation_hash_collision_leakage(tmp_path):
    """Identical media files labeled as conflicting ground truths must trigger leakage warning/error."""
    file1 = tmp_path / "real.jpg"
    file2 = tmp_path / "fake.jpg"
    data = b"identical pixel content"
    file1.write_bytes(data)
    file2.write_bytes(data)

    manifest = BenchmarkManifest(
        entries=[
            ManifestEntry(
                sample_id="LEAK_REAL",
                file_path=str(file1),
                media_type="image",
                ground_truth=GroundTruthClass.AUTHENTIC,
            ),
            ManifestEntry(
                sample_id="LEAK_FAKE",
                file_path=str(file2),
                media_type="image",
                ground_truth=GroundTruthClass.MANIPULATED,
            ),
        ]
    )

    report = BenchmarkRunner.validate_manifest(manifest, base_dir=tmp_path)
    assert len(report.hash_collisions) == 1
    assert any("leakage" in err.lower() for err in report.errors)


def test_manifest_validation_unsupported_media_type(tmp_path):
    """Unsupported media_type (e.g. audio/pdf) must be flagged as validation error."""
    file1 = tmp_path / "audio.mp3"
    file1.write_bytes(b"audio data")

    manifest = BenchmarkManifest(
        entries=[
            ManifestEntry(
                sample_id="UNSUPP_01",
                file_path=str(file1),
                media_type="audio",
                ground_truth=GroundTruthClass.AUTHENTIC,
            )
        ]
    )

    report = BenchmarkRunner.validate_manifest(manifest, base_dir=tmp_path)
    assert report.is_valid is False
    assert any("unsupported media_type" in err.lower() for err in report.errors)


# =========================================================================
# 2. STATISTICAL METRICS CALCULATION TESTS
# =========================================================================

def test_binary_metrics_exact_values():
    """Binary statistical metrics must match exact mathematical definitions."""
    # TP: 2, FP: 1, TN: 2, FN: 1
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0]

    metrics = calculate_binary_metrics(y_true, y_pred, task_name="Test Binary")

    assert metrics.total_samples == 6
    assert metrics.tp == 2
    assert metrics.fp == 1
    assert metrics.tn == 2
    assert metrics.fn == 1
    assert metrics.accuracy == round(4 / 6, 4)
    assert metrics.precision == round(2 / 3, 4)
    assert metrics.recall == round(2 / 3, 4)
    assert metrics.specificity == round(2 / 3, 4)
    assert metrics.f1_score == round(2 / 3, 4)
    assert metrics.false_positive_rate == round(1 / 3, 4)
    assert metrics.false_negative_rate == round(1 / 3, 4)


def test_roc_auc_and_pr_auc_calculation():
    """ROC-AUC and PR-AUC must calculate correct area under curves."""
    y_true = [1, 1, 0, 0]
    y_scores = [0.9, 0.8, 0.3, 0.1]

    fprs, tprs, auc = calculate_roc_curve(y_true, y_scores)
    assert auc == 1.0  # Perfect separation

    precs, recs, pr_auc = calculate_pr_curve(y_true, y_scores)
    assert pr_auc > 0.90


def test_threshold_sweep():
    """Threshold sweep must generate evaluation points across 0.0 to 1.0."""
    y_true = [1, 0]
    y_scores = [0.8, 0.2]

    points = calculate_threshold_sweep(y_true, y_scores, steps=11)
    assert len(points) == 11
    # At threshold 0.0, everything is positive -> TPR=1.0, FPR=1.0
    assert points[0].threshold == 0.0
    assert points[0].tpr == 1.0
    assert points[0].fpr == 1.0


# =========================================================================
# 3. MULTI-CLASS & CONFUSION MATRIX TESTS
# =========================================================================

def test_multiclass_metrics_with_indeterminate():
    """Multi-class metrics must handle INDETERMINATE without converting to real or fake."""
    y_true = ["AUTHENTIC", "MANIPULATED", "AI_GENERATED", "MANIPULATED"]
    y_pred = ["AUTHENTIC", "MANIPULATED", "INDETERMINATE", "AUTHENTIC"]

    metrics = calculate_multiclass_metrics(y_true, y_pred)
    assert metrics.total_samples == 4
    assert metrics.overall_accuracy == 0.50  # 2 correct out of 4
    assert metrics.indeterminate_count == 1
    assert metrics.unscannable_count == 0
    assert "AUTHENTIC" in metrics.per_class_metrics
    assert "MANIPULATED" in metrics.per_class_metrics
    assert "AI_GENERATED" in metrics.per_class_metrics


def test_confusion_matrix_structure_and_markdown():
    """Confusion matrix must render clean Markdown with explicit columns."""
    y_true = ["AUTHENTIC", "MANIPULATED"]
    y_pred = ["AUTHENTIC", "INDETERMINATE"]

    cm = build_confusion_matrix(y_true, y_pred)
    assert cm.matrix["AUTHENTIC"]["AUTHENTIC"] == 1
    assert cm.matrix["MANIPULATED"]["INDETERMINATE"] == 1

    md_str = format_confusion_matrix_markdown(cm)
    assert "| Ground Truth \\ Predicted |" in md_str
    assert "**AUTHENTIC**" in md_str
    assert "**MANIPULATED**" in md_str


# =========================================================================
# 4. FAILURE ANALYSIS & TAXONOMY TESTS
# =========================================================================

def test_failure_analysis_extraction_and_mechanisms():
    """Failure analyzer must extract false positives/negatives and classify mechanisms."""
    records = [
        # Correct prediction
        EvaluationRawRecord(
            sample_id="OK_01",
            ground_truth="AUTHENTIC",
            media_type="image",
            manipulation_type="none",
            final_verdict="LIKELY_AUTHENTIC",
        ),
        # False Positive due to edge texture
        EvaluationRawRecord(
            sample_id="FP_01",
            ground_truth="AUTHENTIC",
            media_type="image",
            manipulation_type="none",
            final_verdict="LIKELY_MANIPULATED",
            trufor_peak_local_evidence=0.88,
            univfd_synthetic_probability=0.20,
        ),
        # False Negative due to face detection miss
        EvaluationRawRecord(
            sample_id="FN_01",
            ground_truth="MANIPULATED",
            media_type="image",
            manipulation_type="face_swap",
            final_verdict="LIKELY_AUTHENTIC",
            subject_face_count=0,
        ),
    ]

    failures = extract_failure_cases(records)
    assert len(failures) == 2

    summary = summarize_failure_mechanisms(failures)
    assert FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM.value in summary
    assert FailureMechanism.MECH_FACE_DETECTION_MISS.value in summary


# =========================================================================
# 5. EMPTY BENCHMARK & REPORT GENERATION TESTS
# =========================================================================

def test_empty_benchmark_handling(tmp_path):
    """Empty benchmark must produce clean report stating insufficient data without crashing."""
    manifest_file = tmp_path / "empty_manifest.json"
    manifest_file.write_text(json.dumps({"manifest_name": "Empty", "entries": []}))

    res = BenchmarkRunner.run_benchmark(manifest_file, output_dir=tmp_path)
    assert res["status"] == "INSUFFICIENT_DATA"
    assert res["has_valid_data"] is False
    assert "Insufficient labelled benchmark data" in res["message"]


def test_report_generation_files(tmp_path):
    """Report generator must write valid JSON, CSV, and Markdown files."""
    report_dict = {
        "timestamp": "2026-09-13T10:00:00",
        "manifest_info": {"name": "Test Run", "version": "1.0"},
        "validation_report": {"is_valid": True, "total_entries": 0},
        "total_samples": 0,
        "has_valid_data": False,
    }

    json_path = tmp_path / "report.json"
    csv_path = tmp_path / "records.csv"
    md_path = tmp_path / "report.md"

    generate_json_report(report_dict, json_path)
    generate_csv_raw_records([], csv_path)
    generate_markdown_report(report_dict, md_path)

    assert json_path.exists()
    assert csv_path.exists()
    assert md_path.exists()

    md_content = md_path.read_text(encoding="utf-8")
    assert "FORENSIC VISION — PHASE 9 BENCHMARK EVALUATION REPORT" in md_content
