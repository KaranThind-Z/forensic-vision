"""
Candidate D Held-Out Validation Runner (Phase 10.6).

Executes blind validation across the independent N=200 held-out manifest
using the FROZEN calibrated Candidate D configuration from the tuning phase.

Compares:
1. Frozen Production Baseline Verdict
2. Calibrated Candidate D Verdict

Computes multi-class metrics, binary metrics, confidence intervals,
confusion matrices, and subgroup breakdown across manipulation families.
ISOLATED EVALUATION SCRIPT ONLY.
"""

import asyncio
import csv
import json
import math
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

MANIFEST_PATH = BASE_DIR / "evaluation" / "manifests" / "faceforensics_c23_heldout_manifest.json"
RESULTS_DIR = BASE_DIR / "evaluation" / "results"
CHECKPOINT_PATH = RESULTS_DIR / "heldout_raw_features_checkpoint.json"
FROZEN_CONFIG_PATH = RESULTS_DIR / "candidate_d_frozen_calibrated_config.json"


async def extract_features_for_sample(entry: ManifestEntry) -> Dict[str, Any]:
    file_path = Path(entry.file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Video file missing: {file_path}")

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    t0 = time.perf_counter()
    response = await VideoService.process_video_upload(file_bytes, file_path.name)
    elapsed_ms = (time.perf_counter() - t0) * 1000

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


def compute_wilson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.95996  # 95% CI
    p_hat = k / n
    denom = 1 + (z**2) / n
    center = (p_hat + (z**2) / (2 * n)) / denom
    margin = (z * math.sqrt((p_hat * (1 - p_hat) / n) + (z**2) / (4 * (n**2)))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def evaluate_heldout(records: List[Dict[str, Any]], frozen_cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cfg = CandidateDConfig(
        FORGERY_SCORE_MODERATE=frozen_cfg.get("FORGERY_SCORE_MODERATE", 0.60),
        GLOBAL_SYNTHETIC_HIGH=frozen_cfg.get("GLOBAL_SYNTHETIC_HIGH", 0.65),
        GLOBAL_AUTHENTIC_LOW=frozen_cfg.get("GLOBAL_AUTHENTIC_LOW", 0.35),
        LOCAL_PEAK_HIGH_EVIDENCE=frozen_cfg.get("LOCAL_PEAK_HIGH_EVIDENCE", 0.70),
        LOCAL_PEAK_MODERATE_EVIDENCE=frozen_cfg.get("LOCAL_PEAK_MODERATE_EVIDENCE", 0.65),
        FORGERY_SCORE_HIGH=frozen_cfg.get("FORGERY_SCORE_HIGH", 0.70),
        FORGERY_SCORE_LOW=frozen_cfg.get("FORGERY_SCORE_LOW", 0.45),
        SPATIAL_OVERLAP_STRONG=frozen_cfg.get("SPATIAL_OVERLAP_STRONG", 0.30),
        SPATIAL_OVERLAP_MINIMAL=frozen_cfg.get("SPATIAL_OVERLAP_MINIMAL", 0.15),
        TEMPORAL_SUSPICIOUS_RATIO_MIN=frozen_cfg.get("TEMPORAL_SUSPICIOUS_RATIO_MIN", 0.30),
    )

    raw_comparison_rows = []
    y_true_raw = [r["ground_truth"].upper() for r in records]
    y_true_bin = [0 if yt == "AUTHENTIC" else 1 for yt in y_true_raw]

    baseline_preds = [r["baseline_verdict"] for r in records]
    candidate_d_preds = []
    candidate_d_reasons = []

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
        candidate_d_preds.append(verdict)
        candidate_d_reasons.append(reason)

        row = dict(r)
        row["candidate_d_verdict"] = verdict
        row["candidate_d_confidence"] = conf
        row["candidate_d_decision_reasons"] = reason
        raw_comparison_rows.append(row)

    def normalize_preds(preds: List[str]) -> List[str]:
        norm = []
        for p in preds:
            p_up = (p or "").upper()
            if "AUTHENTIC" in p_up:
                norm.append("AUTHENTIC")
            elif "MANIPULATED" in p_up:
                norm.append("MANIPULATED")
            elif "AI_GENERATED" in p_up:
                norm.append("AI_GENERATED")
            else:
                norm.append("INDETERMINATE")
        return norm

    base_norm = normalize_preds(baseline_preds)
    cand_norm = normalize_preds(candidate_d_preds)

    base_mc = calculate_multiclass_metrics(y_true_raw, base_norm)
    cand_mc = calculate_multiclass_metrics(y_true_raw, cand_norm)

    base_bin_pred = [0 if yp == "AUTHENTIC" else 1 for yp in base_norm]
    cand_bin_pred = [0 if yp == "AUTHENTIC" else 1 for yp in cand_norm]

    base_bm = calculate_binary_metrics(y_true_bin, base_bin_pred, task_name="baseline_heldout")
    cand_bm = calculate_binary_metrics(y_true_bin, cand_bin_pred, task_name="candidate_d_heldout")

    base_cm = build_confusion_matrix(y_true_raw, base_norm)
    cand_cm = build_confusion_matrix(y_true_raw, cand_norm)

    # Compute 95% Wilson Confidence Intervals
    n_auth = sum(1 for yt in y_true_raw if yt == "AUTHENTIC")
    n_manip = sum(1 for yt in y_true_raw if yt == "MANIPULATED")

    cand_auth_fp = sum(1 for yt, yp in zip(y_true_raw, cand_norm) if yt == "AUTHENTIC" and yp == "MANIPULATED")
    cand_fpr_ci = compute_wilson_ci(cand_auth_fp, n_auth)

    cand_manip_tp = sum(1 for yt, yp in zip(y_true_raw, cand_norm) if yt == "MANIPULATED" and yp == "MANIPULATED")
    cand_recall_ci = compute_wilson_ci(cand_manip_tp, n_manip)

    # Subgroup breakdown across manipulation families
    family_breakdown = {}
    categories = sorted(list({r["category"] for r in records}))
    for cat in categories:
        cat_records = [r for r in raw_comparison_rows if r["category"] == cat]
        c_yt = [r["ground_truth"].upper() for r in cat_records]
        c_yp = normalize_preds([r["candidate_d_verdict"] for r in cat_records])
        c_base = normalize_preds([r["baseline_verdict"] for r in cat_records])

        total_cat = len(cat_records)
        c_tp = sum(1 for yt, yp in zip(c_yt, c_yp) if yt == "MANIPULATED" and yp == "MANIPULATED")
        c_fp = sum(1 for yt, yp in zip(c_yt, c_yp) if yt == "AUTHENTIC" and yp == "MANIPULATED")
        c_indet = sum(1 for yp in c_yp if yp == "INDETERMINATE")
        c_fn = sum(1 for yt, yp in zip(c_yt, c_yp) if yt == "MANIPULATED" and yp == "AUTHENTIC")
        c_tn = sum(1 for yt, yp in zip(c_yt, c_yp) if yt == "AUTHENTIC" and yp == "AUTHENTIC")

        family_breakdown[cat] = {
            "sample_count": total_cat,
            "ground_truth": c_yt[0] if c_yt else "UNKNOWN",
            "candidate_d_tp": c_tp,
            "candidate_d_tn": c_tn,
            "candidate_d_fp": c_fp,
            "candidate_d_fn": c_fn,
            "candidate_d_indeterminate": c_indet,
            "detection_rate": (c_tp / total_cat) if total_cat and c_yt[0] == "MANIPULATED" else None,
            "false_alarm_rate": (c_fp / total_cat) if total_cat and c_yt[0] == "AUTHENTIC" else None,
        }

    summary = {
        "dataset_split": "FaceForensics++ C23 Held-Out Validation (N=200)",
        "sample_count": len(records),
        "frozen_configuration": frozen_cfg,
        "baseline_metrics": {
            "multiclass": base_mc.model_dump(),
            "binary": base_bm.model_dump(),
            "confusion_matrix": base_cm.model_dump(),
        },
        "candidate_d_metrics": {
            "multiclass": cand_mc.model_dump(),
            "binary": cand_bm.model_dump(),
            "confusion_matrix": cand_cm.model_dump(),
            "authentic_fpr_95ci": cand_fpr_ci,
            "manipulated_recall_95ci": cand_recall_ci,
            "authentic_to_indeterminate_count": sum(1 for yt, yp in zip(y_true_raw, cand_norm) if yt == "AUTHENTIC" and yp == "INDETERMINATE"),
            "manipulated_to_indeterminate_count": sum(1 for yt, yp in zip(y_true_raw, cand_norm) if yt == "MANIPULATED" and yp == "INDETERMINATE"),
            "manipulated_to_authentic_errors (FN)": sum(1 for yt, yp in zip(y_true_raw, cand_norm) if yt == "MANIPULATED" and yp == "AUTHENTIC"),
        },
        "family_breakdown": family_breakdown,
    }

    return raw_comparison_rows, summary


async def main():
    if not FROZEN_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing frozen calibrated config: {FROZEN_CONFIG_PATH}. Run tuning first!")

    with open(FROZEN_CONFIG_PATH, "r", encoding="utf-8") as f:
        frozen_cfg = json.load(f)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)
    entries = [ManifestEntry(**e) for e in manifest_data["entries"]]
    print(f"Loaded {len(entries)} held-out entries from {MANIFEST_PATH}.")

    records = await run_feature_extraction(entries)
    print(f"Extracted features for all {len(records)} held-out samples.")

    raw_rows, summary = evaluate_heldout(records, frozen_cfg)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"candidate_d_heldout_raw_{timestamp}.csv"
    summary_path = RESULTS_DIR / f"candidate_d_heldout_summary_{timestamp}.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)
    print(f"Saved held-out raw evaluation CSV: {csv_path}")

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved held-out summary JSON: {summary_path}")

    print("\n================ HELD-OUT VALIDATION RESULT ================")
    base_fpr = summary['baseline_metrics']['binary'].get('false_positive_rate', summary['baseline_metrics']['binary'].get('fpr', 0.0))
    cand_fpr = summary['candidate_d_metrics']['binary'].get('false_positive_rate', summary['candidate_d_metrics']['binary'].get('fpr', 0.0))
    print(f"Baseline Accuracy: {summary['baseline_metrics']['multiclass']['overall_accuracy']*100:.1f}% | FPR: {base_fpr*100:.1f}%")
    print(f"Candidate D Strict Accuracy: {summary['candidate_d_metrics']['multiclass']['overall_accuracy']*100:.1f}%")
    print(f"Candidate D Authentic FP Count: {summary['candidate_d_metrics']['binary']['fp']} / 100 ({cand_fpr*100:.1f}%)")
    print(f"Candidate D Manipulated FN Count: {summary['candidate_d_metrics']['binary']['fn']} / 100")
    print(f"Candidate D Indeterminate Count: {summary['candidate_d_metrics']['multiclass']['indeterminate_count']} / 200")
    print("============================================================\n")


if __name__ == "__main__":
    asyncio.run(main())
