"""
Phase Tier 1b Evaluation: Retest 77-sample test set with tightened OOD escalation and ISP guard.
Evaluates:
- Real accuracy (before: 42.86%, target >= 60%)
- Fake recall (before: 73.81%, target >= 70%)
- Overall accuracy (before: 59.74%, target >= 65%)
- OOD escalations on REAL samples (before: 6, target <= 2)
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple
import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.schemas.analysis import (
    AuthenticityClassification,
    ConfidenceLevel,
    MediaType,
    MediaMetadata,
    QualityMetrics,
    GlobalForensicResult,
    LocalForensicResult,
    DetectionItem,
    FaceItem,
    ManipulatedObjectItem
)
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.services.quality_router import route_compression_profile


def evaluate_77_samples() -> Dict[str, Any]:
    baseline_path = BACKEND_DIR / "evaluation" / "results" / "real_world_baseline.json"
    with open(baseline_path, "r") as f:
        baseline_data = json.load(f)

    samples = baseline_data["samples"]
    print(f"Loaded {len(samples)} samples from baseline.")

    evaluated_records = []
    
    n_real = 0
    correct_real = 0
    ood_real = 0
    fp_real = 0
    
    n_fake = 0
    correct_fake = 0
    ood_fake = 0
    fn_fake = 0

    for idx, s in enumerate(samples, 1):
        sid = s["sample_id"]
        gt = s["ground_truth"]
        fpath = Path(s["file_path"])
        
        # Scannability check
        if s["final_verdict"] == "UNSCANNABLE":
            verdict = "UNSCANNABLE"
            fused_score = 0.5
            is_correct = False
            failure_type = "FP_REAL" if gt == "real" else "FN_FAKE"
            evaluated_records.append({
                "sample_id": sid,
                "ground_truth": gt,
                "final_verdict": verdict,
                "fused_score": fused_score,
                "is_correct": is_correct,
                "failure_type": failure_type,
                "ood_escalation": False
            })
            if gt == "real":
                n_real += 1
                fp_real += 1
            else:
                n_fake += 1
                fn_fake += 1
            continue

        # Load image for ISP guard if available
        img_bgr = None
        if fpath.exists():
            img_bgr = cv2.imread(str(fpath))

        # Reconstruct inputs for fuse()
        comp_tier = s["compression_tier"]
        quality_metrics = QualityMetrics(
            has_meaningful_content=True,
            compression_tier=comp_tier,
            blur_score=float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if img_bgr is not None else 100.0
        )
        metadata = MediaMetadata(
            filename=sid,
            file_size_bytes=fpath.stat().st_size if fpath.exists() else 100000,
            media_type=MediaType.IMAGE,
            quality_metrics=quality_metrics
        )

        forensic_res = None
        if s["univfd_score"] is not None:
            forensic_res = GlobalForensicResult(
                available=True,
                model_name="UnivFD_CLIP_L14",
                model_version="1.0.0",
                synthetic_probability=s["univfd_score"],
                authentic_probability=round(1.0 - s["univfd_score"], 4),
                confidence=float(max(s["univfd_score"], 1.0 - s["univfd_score"])),
                classification=AuthenticityClassification.LIKELY_AI_GENERATED if s["univfd_score"] >= 0.29 else AuthenticityClassification.LIKELY_AUTHENTIC,
                reliability="HIGH"
            )

        local_res = None
        if s["trufor_peak"] is not None:
            trufor_override = ("trufor_safety_override" in s["overrides_fired"])
            forg_score = s["trufor_peak"] if trufor_override else 0.30
            local_res = LocalForensicResult(
                available=True,
                status="SUCCESS",
                max_manipulation_score=s["trufor_peak"],
                forgery_detection_score=forg_score,
                mean_manipulation_score=s["trufor_peak"] * 0.5,
                reliability_tier="MEDIUM" if trufor_override else "LOW",
                reliability="MEDIUM" if trufor_override else "LOW"
            )

        ood_metrics = None
        if s["ood_distance"] is not None:
            ood_metrics = {
                "distance": s["ood_distance"],
                "mahalanobis_distance": s["ood_distance"],
                "threshold": 48.0,
                "is_ood": bool(s["ood_distance"] > 48.0)
            }

        manipulated_objects = []
        if s["localization_max_coverage"] > 0:
            manipulated_objects.append(ManipulatedObjectItem(
                label="detected_region",
                manipulation_coverage=s["localization_max_coverage"],
                confidence=0.85,
                bbox=[0.0, 0.0, 100.0, 100.0],
                status="tampered"
            ))

        faces = []
        if s["gend_score"] is not None and not s["gend_suppressed"]:
            faces.append(FaceItem(
                face_id=0,
                bbox=[100.0, 100.0, 400.0, 400.0],
                confidence=0.95
            ))

        # Run EvidenceFusionEngine.fuse
        report = EvidenceFusionEngine.fuse(
            media_type=MediaType.IMAGE,
            scannable=True,
            metadata=metadata,
            faces=faces,
            forensics=forensic_res,
            local_forensics=local_res,
            ood_metrics=ood_metrics,
            manipulated_objects=manipulated_objects,
            gend_score=s["gend_score"],
            original_image=img_bgr
        )

        verdict = report.final_assessment.value
        fused_score = float(report.meta_fusion_confidence or 0.5)
        ood_escalation = bool(report.ood_override_applied)

        is_correct = False
        failure_type = None

        if gt == "real":
            n_real += 1
            if verdict == AuthenticityClassification.LIKELY_AUTHENTIC.value:
                is_correct = True
                correct_real += 1
            elif verdict == AuthenticityClassification.UNKNOWN_SYNTHESIS.value:
                ood_real += 1
                failure_type = "OOD_REAL"
            else:
                fp_real += 1
                failure_type = "FP_REAL"
        else:  # fake
            n_fake += 1
            # Fake media is successfully identified if LIKELY_MANIPULATED, LIKELY_AI_GENERATED, or UNKNOWN_SYNTHESIS
            if verdict in [AuthenticityClassification.LIKELY_MANIPULATED.value, AuthenticityClassification.LIKELY_AI_GENERATED.value, AuthenticityClassification.UNKNOWN_SYNTHESIS.value]:
                is_correct = True
                correct_fake += 1
                if verdict == AuthenticityClassification.UNKNOWN_SYNTHESIS.value:
                    ood_fake += 1
            elif verdict == AuthenticityClassification.LIKELY_AUTHENTIC.value:
                fn_fake += 1
                failure_type = "FN_FAKE"
            else:
                fn_fake += 1
                failure_type = "FN_FAKE"

        evaluated_records.append({
            "sample_id": sid,
            "ground_truth": gt,
            "final_verdict": verdict,
            "fused_score": fused_score,
            "is_correct": is_correct,
            "failure_type": failure_type,
            "ood_escalation": ood_escalation
        })

    real_acc = round(correct_real / n_real, 4)
    fake_rec = round(correct_fake / n_fake, 4)
    overall_acc = round((correct_real + correct_fake) / (n_real + n_fake), 4)

    print("\n" + "="*60)
    print("  PHASE TIER 1B RE-EVALUATION RESULTS (N=77)")
    print("="*60)
    print(f"Real Accuracy (Target >= 60.0%): {real_acc*100:.2f}% ({correct_real}/{n_real}) [Baseline: 42.86%]")
    print(f"Fake Recall   (Target >= 70.0%): {fake_rec*100:.2f}% ({correct_fake}/{n_fake}) [Baseline: 73.81%]")
    print(f"Overall Acc   (Target >= 65.0%): {overall_acc*100:.2f}% ({correct_real+correct_fake}/{n_real+n_fake}) [Baseline: 59.74%]")
    print(f"OOD Real Cases (Target <= 2):    {ood_real} [Baseline: 6]")
    print(f"FP Real Cases:                  {fp_real} [Baseline: 14]")
    print(f"FN Fake Cases:                  {fn_fake} [Baseline: 8]")
    print("="*60)

    return {
        "n_samples": len(samples),
        "n_real": n_real,
        "n_fake": n_fake,
        "real_accuracy": real_acc,
        "fake_recall": fake_rec,
        "overall_accuracy": overall_acc,
        "ood_real": ood_real,
        "ood_fake": ood_fake,
        "fp_real": fp_real,
        "fn_fake": fn_fake,
        "records": evaluated_records
    }


if __name__ == "__main__":
    evaluate_77_samples()
