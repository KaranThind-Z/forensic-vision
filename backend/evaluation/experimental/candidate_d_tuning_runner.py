"""
Candidate D Tuning-Split Calibration Runner (Phase 10.6).

Executes real video feature extraction across the N=100 tuning manifest.
Sweeps the whole-frame TruFor forgery threshold tau_forgery across [0.40, 0.80].
Applies deterministic multi-objective selection rule and freezes the calibrated threshold.
ISOLATED EVALUATION SCRIPT ONLY.
"""

import asyncio
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.services.video_service import VideoService
from evaluation.benchmark_schema import BenchmarkManifest, ManifestEntry
from evaluation.confusion_matrix import build_confusion_matrix
from evaluation.experimental.candidate_d_config import CandidateDConfig
from evaluation.experimental.candidate_d_fusion import CandidateDFusionEngine
from evaluation.metrics import calculate_binary_metrics, calculate_multiclass_metrics

MANIFEST_PATH = BASE_DIR / "evaluation" / "manifests" / "faceforensics_c23_tuning_manifest.json"
RESULTS_DIR = BASE_DIR / "evaluation" / "results"
CHECKPOINT_PATH = RESULTS_DIR / "tuning_raw_features_checkpoint.json"


async def extract_features_for_sample(entry: ManifestEntry) -> Dict[str, Any]:
    file_path = Path(entry.file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Video file missing: {file_path}")

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    t0 = time.perf_counter()
    response = await VideoService.process_video_upload(file_bytes, file_path.name)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Extract raw evidence
    univfd_synth = response.forensics.synthetic_probability if response.forensics and response.forensics.available else 0.0
    univfd_raw = response.forensics.raw_score if response.forensics and response.forensics.available else 0.0
    univfd_avail = bool(response.forensics and response.forensics.available)

    trufor_forg = 0.0
    trufor_peak = 0.0
    trufor_mean = 0.0
    trufor_cov = 0.0
    trufor_avail = False
    if response.local_forensics and response.local_forensics.available and response.local_forensics.status == "SUCCESS":
        trufor_avail = True
        trufor_forg = response.local_forensics.forgery_detection_score or response.local_forensics.integrity_score or 0.0
        trufor_peak = response.local_forensics.max_manipulation_score or 0.0
        trufor_mean = response.local_forensics.mean_manipulation_score or 0.0
        if response.assessment and response.assessment.local_evidence:
            trufor_cov = response.assessment.local_evidence.suspicious_pixel_coverage or 0.0

    subject_count = sum(1 for d in response.detections if d.category == "person")
    face_count = len(response.faces)
    max_overlap = 0.0
    if response.local_forensics and response.local_forensics.subject_associations:
        overlaps = [a.overlap_percentage for a in response.local_forensics.subject_associations]
        max_overlap = max(overlaps) if overlaps else 0.0

    suspicious_frame_pct = 0.0
    temporal_consistency = 0.0
    anomaly_behavior = "NONE"
    temporal_avail = False
    is_persistent = False
    if response.temporal_forensics and response.temporal_forensics.available:
        temporal_avail = True
        suspicious_frame_pct = response.temporal_forensics.local_suspicious_frame_pct or 0.0
        temporal_consistency = response.temporal_forensics.temporal_consistency or 0.0
        anomaly_behavior = response.temporal_forensics.anomaly_behavior or "NONE"
        is_persistent = (anomaly_behavior == "PERSISTENT")

    baseline_verdict = response.classification.value if hasattr(response.classification, "value") else str(response.classification)

    return {
        "sample_id": entry.sample_id,
        "file_path": str(entry.file_path),
        "ground_truth": entry.ground_truth.value if hasattr(entry.ground_truth, "value") else str(entry.ground_truth),
        "manipulation_type": entry.manipulation_type.value if hasattr(entry.manipulation_type, "value") else str(entry.manipulation_type),
        "generator_family": entry.generator_family,
        "category": entry.metadata.get("category", "unknown") if entry.metadata else "unknown",
        "elapsed_ms": elapsed_ms,
        "univfd_synthetic_probability": univfd_synth,
        "univfd_raw_score": univfd_raw,
        "univfd_available": univfd_avail,
        "trufor_forgery_score": trufor_forg,
        "trufor_peak_score": trufor_peak,
        "trufor_mean_score": trufor_mean,
        "trufor_coverage": trufor_cov,
        "trufor_available": trufor_avail,
        "subject_count": subject_count,
        "face_count": face_count,
        "max_spatial_overlap": max_overlap,
        "suspicious_frame_pct": suspicious_frame_pct,
        "temporal_consistency": temporal_consistency,
        "anomaly_behavior": anomaly_behavior,
        "is_persistent": is_persistent,
        "temporal_available": temporal_avail,
        "baseline_verdict": baseline_verdict,
    }


async def run_feature_extraction(entries: List[ManifestEntry]) -> List[Dict[str, Any]]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_data: Dict[str, Dict[str, Any]] = {}

    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            checkpoint_data = json.load(f)
        print(f"Loaded {len(checkpoint_data)} existing feature records from checkpoint.")

    records = []
    total = len(entries)
    for idx, entry in enumerate(entries):
        if entry.sample_id in checkpoint_data:
            records.append(checkpoint_data[entry.sample_id])
            continue

        print(f"[{idx+1}/{total}] Extracting features for {entry.sample_id} ({entry.file_path})...")
        rec = await extract_features_for_sample(entry)
        checkpoint_data[entry.sample_id] = rec
        records.append(rec)

        # Save checkpoint incrementally
        with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, indent=2)

    return records


def evaluate_threshold_sweep(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    threshold_grid = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    sweep_rows = []

    y_true_raw = [r["ground_truth"].upper() for r in records]
    y_true_binary = [0 if yt == "AUTHENTIC" else 1 for yt in y_true_raw]

    best_tau = None
    best_eval = None
    best_key = None

    for tau in threshold_grid:
        cfg = CandidateDConfig(FORGERY_SCORE_MODERATE=tau)

        preds = []
        for r in records:
            verdict, conf, reason = CandidateDFusionEngine.evaluate_sample(
                univfd_synthetic_probability=r["univfd_synthetic_probability"],
                trufor_peak_local_evidence=r["trufor_peak_score"],
                trufor_forgery_score=r["trufor_forgery_score"],
                subject_max_anomaly_overlap_pct=r["max_spatial_overlap"],
                video_persistent_anomaly=r.get("is_persistent", False),
                video_suspicious_frame_pct=r["suspicious_frame_pct"],
                config=cfg,
            )
            preds.append(verdict)

        # Normalize predictions
        y_pred_norm = []
        for p in preds:
            p_up = (p or "").upper()
            if "AUTHENTIC" in p_up:
                y_pred_norm.append("AUTHENTIC")
            elif "MANIPULATED" in p_up:
                y_pred_norm.append("MANIPULATED")
            elif "AI_GENERATED" in p_up:
                y_pred_norm.append("AI_GENERATED")
            else:
                y_pred_norm.append("INDETERMINATE")

        mc = calculate_multiclass_metrics(y_true_raw, y_pred_norm)
        y_pred_bin = [0 if yp == "AUTHENTIC" else 1 for yp in y_pred_norm]
        bm = calculate_binary_metrics(y_true_binary, y_pred_bin, task_name=f"tau_{tau:.2f}")
        cm = build_confusion_matrix(y_true_raw, y_pred_norm)

        # Sub-counts
        auth_to_indet = sum(1 for yt, yp in zip(y_true_raw, y_pred_norm) if yt == "AUTHENTIC" and yp == "INDETERMINATE")
        manip_to_indet = sum(1 for yt, yp in zip(y_true_raw, y_pred_norm) if yt == "MANIPULATED" and yp == "INDETERMINATE")
        auth_fp = sum(1 for yt, yp in zip(y_true_raw, y_pred_norm) if yt == "AUTHENTIC" and yp == "MANIPULATED")
        manip_fn = sum(1 for yt, yp in zip(y_true_raw, y_pred_norm) if yt == "MANIPULATED" and yp == "AUTHENTIC")

        row = {
            "tau_forgery": tau,
            "accuracy": mc.overall_accuracy,
            "precision": bm.precision,
            "recall": bm.recall,
            "specificity": bm.specificity,
            "fpr": bm.false_positive_rate,
            "fnr": bm.false_negative_rate,
            "tp": bm.tp,
            "tn": bm.tn,
            "fp": bm.fp,
            "fn": bm.fn,
            "indeterminate_count": mc.indeterminate_count,
            "authentic_to_indeterminate": auth_to_indet,
            "manipulated_to_indeterminate": manip_to_indet,
            "authentic_fp_count": auth_fp,
            "manipulated_fn_count": manip_fn,
        }
        sweep_rows.append(row)

        # Selection Ordering:
        # 1. Primary: minimize authentic false positives (auth_fp)
        # 2. Hard constraint: FN == 0 (no manipulated mistaken for authentic)
        # 3. Secondary: minimize indeterminate count
        # 4. Tertiary: maximize strict accuracy
        is_fn_valid = (manip_fn == 0)
        sort_key = (0 if is_fn_valid else 1, auth_fp, mc.indeterminate_count, -mc.overall_accuracy)

        if best_key is None or sort_key < best_key:
            best_key = sort_key
            best_tau = tau
            best_eval = {
                "selected_tau_forgery": tau,
                "metrics": row,
                "confusion_matrix": cm.model_dump(),
                "selection_reason": (
                    f"Selected tau_forgery={tau:.2f} via deterministic multi-objective rule: "
                    f"1) Min Authentic FP ({auth_fp}), 2) Hard Constraint FN=0 ({manip_fn}), "
                    f"3) Min Indeterminate ({mc.indeterminate_count}), 4) Max Strict Accuracy ({mc.overall_accuracy*100:.1f}%)."
                ),
            }

    return sweep_rows, best_eval


async def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)
    entries = [ManifestEntry(**e) for e in manifest_data["entries"]]
    print(f"Loaded {len(entries)} tuning entries from {MANIFEST_PATH}.")

    records = await run_feature_extraction(entries)
    print(f"Extracted features for all {len(records)} tuning samples.")

    sweep_rows, best_eval = evaluate_threshold_sweep(records)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"candidate_d_tuning_threshold_sweep_{timestamp}.csv"
    summary_path = RESULTS_DIR / f"candidate_d_tuning_summary_{timestamp}.json"
    frozen_config_path = RESULTS_DIR / "candidate_d_frozen_calibrated_config.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    print(f"Saved threshold sweep CSV: {csv_path}")

    tuning_summary = {
        "timestamp": timestamp,
        "sample_count": len(records),
        "dataset_split": "FaceForensics++ C23 Tuning (N=100)",
        "selected_configuration": best_eval,
        "sweep_results": sweep_rows,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(tuning_summary, f, indent=2)
    print(f"Saved tuning summary JSON: {summary_path}")

    frozen_cfg = {
        "FORGERY_SCORE_MODERATE": best_eval["selected_tau_forgery"],
        "GLOBAL_SYNTHETIC_HIGH": 0.65,
        "GLOBAL_AUTHENTIC_LOW": 0.35,
        "LOCAL_PEAK_HIGH_EVIDENCE": 0.70,
        "LOCAL_PEAK_MODERATE_EVIDENCE": 0.65,
        "FORGERY_SCORE_HIGH": 0.70,
        "FORGERY_SCORE_LOW": 0.45,
        "SPATIAL_OVERLAP_STRONG": 0.30,
        "SPATIAL_OVERLAP_MINIMAL": 0.15,
        "TEMPORAL_SUSPICIOUS_RATIO_MIN": 0.30,
        "frozen_at": timestamp,
        "status": "FROZEN_CALIBRATED_FOR_HELDOUT",
    }
    with open(frozen_config_path, "w", encoding="utf-8") as f:
        json.dump(frozen_cfg, f, indent=2)
    print(f"Saved frozen calibrated config: {frozen_config_path}")

    print("\n================ TUNING CALIBRATION RESULT ================")
    print(f"Selected tau_forgery = {best_eval['selected_tau_forgery']}")
    print(f"Selection Reason: {best_eval['selection_reason']}")
    print(f"Tuning Authentic FP Count: {best_eval['metrics']['authentic_fp_count']} / 50 ({best_eval['metrics']['fpr']*100:.1f}%)")
    print(f"Tuning Manipulated FN Count: {best_eval['metrics']['manipulated_fn_count']} / 50")
    print(f"Tuning Indeterminate Count: {best_eval['metrics']['indeterminate_count']} / 100")
    print("===========================================================\n")


if __name__ == "__main__":
    asyncio.run(main())
