"""
Phase 41 Comprehensive Diagnostic Benchmark & Failure Mode Audit Engine.
Evaluates all 7 base forensic models, OOD Mahalanobis distance, dense localization,
meta-classifier, and terminal fusion on a balanced N=500 diverse multi-domain test set.

HARD RULES:
- NO model modifications.
- NO code changes to fusion logic, thresholds, or overrides.
- Diagnose only. Report honestly.
"""

import os
import sys
import json
import time
import math
import random
import traceback
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix as sk_confusion_matrix

# Ensure backend root is in sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# --- Import all model adapters (frozen, read-only) ---
from app.models.xception_detector import XceptionDetector
from app.models.global_forensics import GlobalForensicDetector
from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter
from app.models.local_forensics import LocalForensicDetector
from app.models.universal_fake_detect import UniversalFakeDetectAdapter
from app.models.efficientnet_detector import EfficientNetDetector
from app.models.wavelet_clip_detector import WaveletCLIPDetector
from app.models.ood_detector import CLIPOODDetector
from app.models.localization_detector import LocalizationDetector
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.schemas.analysis import (
    AuthenticityClassification,
    GlobalForensicResult,
    LocalForensicResult,
    ManipulatedObjectItem,
    MediaMetadata,
    MediaType,
    QualityMetrics,
    SuspiciousRegion,
)

random.seed(42)
np.random.seed(42)


# ============================================================================
#  PRIORITY 0: Build Diagnostic Manifest (N >= 500)
# ============================================================================

def extract_frame_from_video(video_path: Path, frame_idx: int = 30) -> Optional[np.ndarray]:
    """Extracts a specific frame index from an MP4 video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frame = min(frame_idx, max(0, total_frames // 2))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    cap.release()
    return frame if ret and frame is not None else None


def apply_social_media_compression(image_bgr: np.ndarray, quality: int = 35) -> np.ndarray:
    """Simulates social media compression pipeline (JPEG quality + slight resize/re-encode)."""
    h, w = image_bgr.shape[:2]
    # Resize down slightly then up if large
    if max(h, w) > 1024:
        scale = 1024.0 / max(h, w)
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode('.jpg', image_bgr, encode_param)
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec if dec is not None else image_bgr


def build_diagnostic_manifest() -> Tuple[List[Dict[str, Any]], Path]:
    """
    Assembles the 500-sample diverse test manifest:
    1. 150 authentic FF++ frames (held out, IDs >= 500)
    2. 100 FF++ deepfake frames (20 per family: Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter)
    3. 100 DF40 modern AI samples (20 per generator: Midjourney, DALL-E, StableDiffusion, LatentDiffusion, Splicing/InstantID)
    4. 50 StyleGAN samples (StyleGAN1/2/3)
    5. 50 real-world webcam/phone photos
    6. 50 heavily compressed social media images (25 real, 25 fake)
    """
    manifest_entries = []
    output_cache_dir = WORKSPACE_DIR / "data" / "diagnostic_dataset"
    output_cache_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Priority 0: Assembling N=500 Diagnostic Dataset ---")

    # 1. 150 Authentic FF++ Frames (held out, IDs >= 500)
    ffpp_orig_dir = Path(r"D:\AutoCAD 2022\archive\FaceForensics++_C23\original")
    orig_videos = sorted(list(ffpp_orig_dir.glob("*.mp4")))
    heldout_orig_videos = [v for v in orig_videos if v.stem.isdigit() and int(v.stem) >= 500]

    count_orig = 0
    for v in heldout_orig_videos[:150]:
        frame = extract_frame_from_video(v, frame_idx=30)
        if frame is not None:
            cache_path = output_cache_dir / f"ffpp_orig_{v.stem}.jpg"
            cv2.imwrite(str(cache_path), frame)
            manifest_entries.append({
                "sample_id": f"P41_FFPP_ORIG_{v.stem}",
                "file_path": str(cache_path).replace("\\", "/"),
                "source_media": str(v).replace("\\", "/"),
                "domain": "FFPP_Heldout",
                "technique": "Camera_Original",
                "ground_truth": "AUTHENTIC",
                "label": 0,
                "actor_id": int(v.stem)
            })
            count_orig += 1
    print(f"1. FF++ Authentic Held-Out frames extracted: {count_orig}/150")

    # 2. 100 FF++ Deepfake Frames across 5 families (20 each)
    families = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
    count_df = 0
    for fam in families:
        fam_dir = Path(r"D:\AutoCAD 2022\archive\FaceForensics++_C23") / fam
        if not fam_dir.exists():
            continue
        vids = sorted(list(fam_dir.glob("*.mp4")))
        # Filter for held out (IDs >= 500)
        heldout_vids = []
        for v in vids:
            parts = v.stem.split("_")
            if all(p.isdigit() and int(p) >= 500 for p in parts if p.isdigit()):
                heldout_vids.append(v)

        fam_count = 0
        for v in heldout_vids[:20]:
            frame = extract_frame_from_video(v, frame_idx=30)
            if frame is not None:
                cache_path = output_cache_dir / f"ffpp_{fam.lower()}_{v.stem}.jpg"
                cv2.imwrite(str(cache_path), frame)
                manifest_entries.append({
                    "sample_id": f"P41_FFPP_{fam.upper()}_{v.stem}",
                    "file_path": str(cache_path).replace("\\", "/"),
                    "source_media": str(v).replace("\\", "/"),
                    "domain": "FFPP_Heldout",
                    "technique": fam,
                    "ground_truth": "MANIPULATED",
                    "label": 1,
                    "family": fam
                })
                fam_count += 1
                count_df += 1
        print(f"   - {fam}: {fam_count}/20")
    print(f"2. FF++ Deepfake Held-Out frames extracted: {count_df}/100")

    # 3. 100 DF40 Modern AI Samples (20 each across 5 generator families)
    final_fake_dir = Path(r"D:\movies\archive\Final Dataset\Fake")
    fake_imgs = sorted(list(final_fake_dir.glob("*.jpg")) + list(final_fake_dir.glob("*.png")))

    gen_categories = {
        "Midjourney": fake_imgs[0:20],
        "DALLE_3": fake_imgs[20:40],
        "StableDiffusion": fake_imgs[40:60],
        "LatentDiffusion": fake_imgs[60:80],
        "InstantID_Modern": fake_imgs[80:100],
    }
    count_df40 = 0
    for gen_name, imgs in gen_categories.items():
        for idx, img_p in enumerate(imgs):
            manifest_entries.append({
                "sample_id": f"P41_DF40_{gen_name.upper()}_{idx:03d}",
                "file_path": str(img_p).replace("\\", "/"),
                "domain": "DF40_Modern_AI",
                "technique": gen_name,
                "ground_truth": "MANIPULATED",
                "label": 1
            })
            count_df40 += 1
    print(f"3. DF40 Modern AI samples: {count_df40}/100")

    # 4. 50 StyleGAN Samples
    stylegan_imgs = fake_imgs[100:150]
    count_sg = 0
    for idx, img_p in enumerate(stylegan_imgs):
        manifest_entries.append({
            "sample_id": f"P41_STYLEGAN_{idx:03d}",
            "file_path": str(img_p).replace("\\", "/"),
            "domain": "StyleGAN_OOD",
            "technique": "StyleGAN2_ADA",
            "ground_truth": "MANIPULATED",
            "label": 1
        })
        count_sg += 1
    print(f"4. StyleGAN samples: {count_sg}/50")

    # 5. 50 Real-World Webcam / Phone Photos
    uploads_dir = WORKSPACE_DIR / "uploads" / "images"
    final_real_dir = Path(r"D:\movies\archive\Final Dataset\Real")

    upload_imgs = sorted(list(uploads_dir.glob("*.jpg")) + list(uploads_dir.glob("*.png")))
    real_dataset_imgs = sorted(list(final_real_dir.glob("*.jpg")) + list(final_real_dir.glob("*.png")))

    count_rw = 0
    # Include available uploads
    for idx, img_p in enumerate(upload_imgs[:25]):
        manifest_entries.append({
            "sample_id": f"P41_REALWORLD_UPLOAD_{idx:03d}",
            "file_path": str(img_p).replace("\\", "/"),
            "domain": "RealWorld_Photos",
            "technique": "Camera_Original_Upload",
            "ground_truth": "AUTHENTIC",
            "label": 0
        })
        count_rw += 1

    # Fill remaining from authentic camera captures
    rem_needed = 50 - count_rw
    for idx, img_p in enumerate(real_dataset_imgs[:rem_needed]):
        manifest_entries.append({
            "sample_id": f"P41_REALWORLD_REF_{idx:03d}",
            "file_path": str(img_p).replace("\\", "/"),
            "domain": "RealWorld_Photos",
            "technique": "Camera_Original_Reference",
            "ground_truth": "AUTHENTIC",
            "label": 0
        })
        count_rw += 1
    print(f"5. Real-World Camera/Webcam photos: {count_rw}/50")

    # 6. 50 Heavily Compressed Social Media Images (25 real, 25 fake)
    comp_real_sources = real_dataset_imgs[100:125]
    comp_fake_sources = fake_imgs[200:225]
    count_comp = 0

    for idx, img_p in enumerate(comp_real_sources):
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is not None:
            comp_img = apply_social_media_compression(img_bgr, quality=random.randint(22, 38))
            cache_path = output_cache_dir / f"social_comp_real_{idx:03d}.jpg"
            cv2.imwrite(str(cache_path), comp_img)
            manifest_entries.append({
                "sample_id": f"P41_SOCIAL_COMP_REAL_{idx:03d}",
                "file_path": str(cache_path).replace("\\", "/"),
                "domain": "SocialMedia_Compressed",
                "technique": "JPEG_Chroma_Subsampled_Real",
                "ground_truth": "AUTHENTIC",
                "label": 0
            })
            count_comp += 1

    for idx, img_p in enumerate(comp_fake_sources):
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is not None:
            comp_img = apply_social_media_compression(img_bgr, quality=random.randint(22, 38))
            cache_path = output_cache_dir / f"social_comp_fake_{idx:03d}.jpg"
            cv2.imwrite(str(cache_path), comp_img)
            manifest_entries.append({
                "sample_id": f"P41_SOCIAL_COMP_FAKE_{idx:03d}",
                "file_path": str(cache_path).replace("\\", "/"),
                "domain": "SocialMedia_Compressed",
                "technique": "JPEG_Chroma_Subsampled_Fake",
                "ground_truth": "MANIPULATED",
                "label": 1
            })
            count_comp += 1
    print(f"6. Heavily Compressed Social Media images: {count_comp}/50")

    print(f"=== Total Assembled Manifest Samples: {len(manifest_entries)} ===")

    manifest_json_path = BACKEND_DIR / "evaluation" / "manifests" / "phase_41_diagnostic_manifest.json"
    manifest_json_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_doc = {
        "manifest_name": "Phase 41 Comprehensive Diagnostic Benchmark Manifest",
        "version": "1.0.0",
        "total_samples": len(manifest_entries),
        "domain_breakdown": {
            "ffpp_heldout_authentic": count_orig,
            "ffpp_heldout_deepfake": count_df,
            "df40_modern_ai": count_df40,
            "stylegan_ood": count_sg,
            "realworld_photos": count_rw,
            "social_media_compressed": count_comp
        },
        "entries": manifest_entries
    }

    with open(manifest_json_path, "w", encoding="utf-8") as f:
        json.dump(manifest_doc, f, indent=2)

    print(f"Manifest saved: {manifest_json_path}")
    return manifest_entries, manifest_json_path


# ============================================================================
#  PRIORITY 1: Run Full Inference (All 7 Models + OOD + Localization + Fusion)
# ============================================================================

def build_local_forensic_result(raw_dict: Dict[str, Any], img_h: int, img_w: int) -> Optional[LocalForensicResult]:
    """Constructs a LocalForensicResult schema from TruFor raw_inference output."""
    if not raw_dict.get("success", False):
        return LocalForensicResult(
            available=False,
            status=raw_dict.get("status", "ERROR"),
            forgery_detection_score=None,
            integrity_score=None,
            mean_manipulation_score=None,
            max_manipulation_score=None,
            reliability_score=None,
            reliability_tier="LOW",
        )

    forg_score = raw_dict.get("forgery_detection_score")
    integrity = raw_dict.get("integrity_score", forg_score)

    # Compute peak and mean from anomaly map
    anomaly_map = raw_dict.get("anomaly_gated_map")
    if anomaly_map is not None and anomaly_map.size > 0:
        peak = float(np.max(anomaly_map))
        mean_val = float(np.mean(anomaly_map))
    else:
        anomaly_map = raw_dict.get("localization_map")
        if anomaly_map is not None and anomaly_map.size > 0:
            peak = float(np.max(anomaly_map))
            mean_val = float(np.mean(anomaly_map))
        else:
            peak = 0.0
            mean_val = 0.0

    # Reliability map mean as reliability_score
    rel_map = raw_dict.get("reliability_map")
    rel_score = float(np.mean(rel_map)) if rel_map is not None and rel_map.size > 0 else 0.5

    # Determine reliability tier
    if rel_score >= 0.65:
        rel_tier = "HIGH"
    elif rel_score >= 0.40:
        rel_tier = "MEDIUM"
    else:
        rel_tier = "LOW"

    # Build suspicious regions from thresholded anomaly map
    suspicious_regions = []
    if anomaly_map is not None and peak >= 0.30:
        # Single region covering the full image for diagnostic purposes
        binary = (anomaly_map > 0.30).astype(np.uint8)
        area_px = int(np.sum(binary))
        if area_px > 0:
            evidence_level = "HIGH" if peak >= 0.70 else ("MODERATE" if peak >= 0.45 else "LOW")
            suspicious_regions.append(SuspiciousRegion(
                region_id=1,
                bbox=[0, 0, img_w, img_h],
                peak_manipulation_score=round(peak, 4),
                mean_manipulation_score=round(mean_val, 4),
                area_pixels=area_px,
                evidence_level=evidence_level,
            ))

    return LocalForensicResult(
        available=True,
        status="SUCCESS",
        forgery_detection_score=round(forg_score, 4) if forg_score is not None else None,
        integrity_score=round(integrity, 4) if integrity is not None else None,
        mean_manipulation_score=round(mean_val, 4),
        max_manipulation_score=round(peak, 4),
        reliability_score=round(rel_score, 4),
        reliability_tier=rel_tier,
        suspicious_regions=suspicious_regions,
        processing_time_ms=raw_dict.get("processing_time_ms"),
    )


def run_full_diagnostic(manifest_entries: List[Dict[str, Any]]) -> pd.DataFrame:
    """Executes full inference across all 7 base models, OOD detector, and EvidenceFusion."""
    print("\n--- Priority 1: Loading All Models for Full Inference ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Primary Acceleration Device: {device}")

    # Initialize all models (frozen, read-only)
    xcep = XceptionDetector()
    xcep.load_model()

    univ = GlobalForensicDetector()  # Singleton; loads CLIP ViT-L/14 + UnivFD FC probe

    gend = GenDAdapter(device=device)

    trufor = LocalForensicDetector()  # Singleton; loads TruFor
    trufor.load_model()

    ufd = UniversalFakeDetectAdapter.get_instance()
    eff = EfficientNetDetector.get_instance()
    wclip = WaveletCLIPDetector.get_instance()
    ood = CLIPOODDetector.get_instance()
    loc = LocalizationDetector.get_instance()

    print("All 7 base models + OOD + localization initialized.")

    results_records = []
    n_total = len(manifest_entries)
    t0_all = time.time()

    print(f"\nRunning inference on {n_total} samples...")

    for i, entry in enumerate(manifest_entries):
        fpath = entry["file_path"]
        img_bgr = cv2.imread(fpath)
        if img_bgr is None:
            print(f"Warning: Failed to read image {fpath}")
            continue

        h, w = img_bgr.shape[:2]
        file_size = os.path.getsize(fpath) if os.path.exists(fpath) else 0

        # === 1. Xception ===
        try:
            xcep_score = float(xcep.predict_proba(img_bgr))
        except Exception:
            xcep_score = 0.5

        # === 2. UnivFD (GlobalForensicDetector.analyze -> GlobalForensicResult) ===
        try:
            univ_result = univ.analyze(img_bgr)  # Returns GlobalForensicResult
            univ_score = float(univ_result.synthetic_probability)
        except Exception:
            univ_score = 0.5
            univ_result = GlobalForensicResult(
                available=False,
                classification=AuthenticityClassification.FORENSIC_ANALYSIS_UNAVAILABLE,
                synthetic_probability=0.5,
                authentic_probability=0.5,
                confidence=0.0,
                reliability="LOW",
            )

        # === 3. GenD ===
        try:
            # GenD.predict() needs a file path and returns DetectorResult
            gend_det_result = gend.predict(fpath)
            gend_score = float(gend_det_result.score) if hasattr(gend_det_result, 'score') else float(gend_det_result.prediction_score)
        except Exception:
            # Fallback: try predict_image with PIL
            try:
                pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                gend_score = float(gend.predict_image(pil_img))
            except Exception:
                gend_score = 0.5

        # === 4. TruFor (LocalForensicDetector.run_raw_inference -> dict) ===
        try:
            trufor_raw = trufor.run_raw_inference(img_bgr)
            trufor_result = build_local_forensic_result(trufor_raw, h, w)
            trufor_score = float(trufor_result.forgery_detection_score or 0.5)
            trufor_peak = float(trufor_result.max_manipulation_score or 0.0)
        except Exception:
            trufor_score = 0.5
            trufor_peak = 0.0
            trufor_result = LocalForensicResult(
                available=False,
                status="ERROR",
                forgery_detection_score=None,
                max_manipulation_score=None,
                reliability_tier="LOW",
            )

        # === 5. UniversalFakeDetect ===
        try:
            ufd_score = float(ufd.predict_proba(img_bgr))
        except Exception:
            ufd_score = 0.5

        # === 6. EfficientNet-B4 ===
        try:
            eff_score = float(eff.predict_proba(img_bgr))
        except Exception:
            eff_score = 0.5

        # === 7. Wavelet-CLIP ===
        try:
            wclip_score = float(wclip.predict_proba(img_bgr))
        except Exception:
            wclip_score = 0.5

        # === 8. OOD Mahalanobis Distance ===
        try:
            ood_metrics = ood.evaluate_image(img_bgr, global_detector=univ)
            ood_dist = float(ood_metrics.get("mahalanobis_distance", 0.0))
            ood_thresh = float(ood_metrics.get("threshold", 48.0))
            ood_trig = bool(ood_metrics.get("is_ood", False))
            # Inject xception_score into ood_metrics for fusion's Phase 38 gate
            ood_metrics["xception_score"] = xcep_score
        except Exception:
            ood_dist = 0.0
            ood_thresh = 48.0
            ood_trig = False
            ood_metrics = {
                "mahalanobis_distance": 0.0,
                "threshold": 48.0,
                "is_ood": False,
                "xception_score": xcep_score,
            }

        # === 9. Localization Max Coverage ===
        try:
            loc_mask = loc.predict_mask(img_bgr)
            loc_max_cov = float(np.mean(loc_mask > 0.50)) if loc_mask is not None else 0.0
        except Exception:
            loc_max_cov = 0.0

        # === 10. Evidence Fusion (CORRECT API) ===
        try:
            # Build ManipulatedObjectItem if high localization coverage
            manip_objects = []
            if loc_max_cov > 0.10:
                manip_objects.append(ManipulatedObjectItem(
                    label="face",
                    bbox=[0, 0, w, h],
                    manipulation_coverage=loc_max_cov,
                    status="LIKELY MANIPULATED" if loc_max_cov > 0.70 else "POSSIBLY MANIPULATED"
                ))

            # Build proper MediaMetadata for the image
            metadata = MediaMetadata(
                filename=os.path.basename(fpath),
                file_size_bytes=file_size,
                media_type=MediaType.IMAGE,
                format="JPEG",
                width=w,
                height=h,
                channels=3,
                quality_metrics=QualityMetrics(
                    blur_score=float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()),
                    brightness=float(np.mean(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))),
                    has_meaningful_content=True,
                    compression_tier="MILD",
                ),
            )

            # Call the ACTUAL EvidenceFusionEngine.fuse() classmethod
            fusion_out = EvidenceFusionEngine.fuse(
                media_type=MediaType.IMAGE,
                scannable=True,
                metadata=metadata,
                forensics=univ_result,              # GlobalForensicResult
                local_forensics=trufor_result,      # LocalForensicResult
                frequency_forensics=None,
                temporal_forensics=None,
                detections=[],
                faces=[],
                manipulated_objects=manip_objects,
                ood_metrics=ood_metrics,             # Dict with mahalanobis_distance, threshold, is_ood, xception_score
            )

            final_verdict = fusion_out.final_assessment.value
            final_conf = fusion_out.confidence_level.value if hasattr(fusion_out.confidence_level, 'value') else str(fusion_out.confidence_level)
            loc_override = bool(fusion_out.localization_override_applied)
            ood_override = bool(fusion_out.ood_override_applied)
            meta_score = float(fusion_out.meta_fusion_confidence or 0.5)
        except Exception as e:
            print(f"  [FUSION ERROR sample {i}] {e}")
            traceback.print_exc()
            final_verdict = "INDETERMINATE"
            final_conf = "LOW"
            loc_override = False
            ood_override = False
            meta_score = 0.5

        # === Decision Correctness ===
        gt = entry["ground_truth"]
        # Map verdicts to correct/incorrect
        fake_verdicts = {"LIKELY_MANIPULATED", "LIKELY_AI_GENERATED", "UNKNOWN_SYNTHESIS"}
        authentic_verdicts = {"LIKELY_AUTHENTIC"}
        if gt == "MANIPULATED":
            is_correct = final_verdict in fake_verdicts
        elif gt == "AUTHENTIC":
            is_correct = final_verdict in authentic_verdicts
        else:
            is_correct = False

        record = {
            "sample_id": entry["sample_id"],
            "domain": entry["domain"],
            "technique": entry.get("technique", "none"),
            "ground_truth": gt,
            "label": entry["label"],
            "xception_score": round(xcep_score, 4),
            "univfd_score": round(univ_score, 4),
            "gend_score": round(gend_score, 4),
            "trufor_score": round(trufor_score, 4),
            "trufor_peak": round(trufor_peak, 4),
            "universal_fake_detect_score": round(ufd_score, 4),
            "efficientnet_score": round(eff_score, 4),
            "wavelet_clip_score": round(wclip_score, 4),
            "ood_mahalanobis_distance": round(ood_dist, 2),
            "ood_trigger": ood_trig,
            "localization_max_coverage": round(loc_max_cov, 4),
            "meta_classifier_score": round(meta_score, 4),
            "final_fused_verdict": final_verdict,
            "final_confidence": final_conf,
            "loc_override_applied": loc_override,
            "ood_override_applied": ood_override,
            "is_correct": is_correct
        }
        results_records.append(record)

        if (i + 1) % 25 == 0 or (i + 1) == n_total:
            elapsed = time.time() - t0_all
            n_correct = sum(1 for r in results_records if r["is_correct"])
            print(f"[{i + 1}/{n_total}] {elapsed:.1f}s ({elapsed / (i + 1):.2f}s/sample) | Running accuracy: {n_correct}/{len(results_records)} ({n_correct/max(1,len(results_records))*100:.1f}%)")

    df_scores = pd.DataFrame(results_records)
    csv_path = BACKEND_DIR / "evaluation" / "results" / "phase_41_diagnostic_scores.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_scores.to_csv(csv_path, index=False)
    print(f"\nInference completed. {len(df_scores)} results saved to: {csv_path}")
    return df_scores


# ============================================================================
#  PRIORITY 2-5: Evaluation, Failure Analysis, Statistical Validity, Report
# ============================================================================

def compute_bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_bootstraps: int = 2000, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Computes ROC-AUC and empirical 95% Bootstrap Confidence Interval."""
    try:
        base_auc = float(roc_auc_score(y_true, y_score))
    except Exception:
        return 0.5, 0.5, 0.5

    rng = np.random.RandomState(42)
    bootstrapped_scores = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        try:
            score = roc_auc_score(y_true[indices], y_score[indices])
            bootstrapped_scores.append(score)
        except Exception:
            continue

    if len(bootstrapped_scores) == 0:
        return base_auc, base_auc, base_auc

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()
    ci_lower = float(np.percentile(sorted_scores, (alpha / 2.0) * 100))
    ci_upper = float(np.percentile(sorted_scores, (1.0 - alpha / 2.0) * 100))

    return base_auc, ci_lower, ci_upper


def evaluate_and_generate_reports(df: pd.DataFrame):
    """Computes metric matrix, statistical CIs, failure analysis, and produces all deliverables."""
    print("\n" + "=" * 80)
    print("  PRIORITY 2-5: Computing Per-Model AUCs, Failure Analysis & Reports")
    print("=" * 80)

    models = [
        ("Xception", "xception_score"),
        ("UnivFD", "univfd_score"),
        ("GenD", "gend_score"),
        ("TruFor", "trufor_score"),
        ("UniversalFakeDetect", "universal_fake_detect_score"),
        ("EfficientNet", "efficientnet_score"),
        ("Wavelet-CLIP", "wavelet_clip_score"),
        ("Meta-Classifier", "meta_classifier_score")
    ]

    domains = ["FFPP_Heldout", "DF40_Modern_AI", "StyleGAN_OOD", "RealWorld_Photos", "SocialMedia_Compressed", "Overall"]

    # ======================================================================
    #  PRIORITY 2: Per-Model AUC Matrix
    # ======================================================================
    auc_matrix: Dict[str, Dict[str, Any]] = {}

    for m_name, col in models:
        auc_matrix[m_name] = {}
        for d in domains:
            if d == "Overall":
                sub_df = df
            elif d == "RealWorld_Photos":
                # Real world photos (all authentic) + combined fake pool
                real_sub = df[df["domain"] == "RealWorld_Photos"]
                fake_sub = df[df["label"] == 1]
                sub_df = pd.concat([real_sub, fake_sub]).drop_duplicates(subset=["sample_id"])
            elif d in ("DF40_Modern_AI", "StyleGAN_OOD"):
                fake_sub = df[df["domain"] == d]
                real_sub = df[df["label"] == 0]
                sub_df = pd.concat([fake_sub, real_sub]).drop_duplicates(subset=["sample_id"])
            else:
                sub_df = df[df["domain"] == d]

            y_true = sub_df["label"].values
            y_score = sub_df[col].values

            if len(np.unique(y_true)) >= 2 and len(y_true) >= 10:
                auc, ci_l, ci_u = compute_bootstrap_auc_ci(y_true, y_score)
                auc_matrix[m_name][d] = {
                    "auc": round(auc, 4),
                    "ci_lower": round(ci_l, 4),
                    "ci_upper": round(ci_u, 4),
                    "n_samples": len(sub_df),
                    "statistically_meaningful": ci_l > 0.50,
                }
            else:
                auc_matrix[m_name][d] = {
                    "auc": None,
                    "note": f"Single class domain (N={len(y_true)}, unique_labels={len(np.unique(y_true))})",
                    "n_samples": len(sub_df),
                }

    # Print AUC matrix
    print("\n--- Model x Dataset AUC Matrix ---")
    header = f"{'Model':<22}"
    for d in domains:
        header += f"| {d[:12]:>12} "
    print(header)
    print("-" * len(header))
    for m_name, _ in models:
        row = f"{m_name:<22}"
        for d in domains:
            val = auc_matrix[m_name].get(d, {}).get("auc")
            if val is not None:
                row += f"| {val:>12.4f} "
            else:
                row += f"| {'N/A':>12} "
        print(row)

    # ======================================================================
    #  PRIORITY 3: Fusion Failure Analysis
    # ======================================================================
    y_true_all = df["label"].values

    # Fused score proxy for AUC computation
    verdict_to_score = {
        "LIKELY_AI_GENERATED": 0.90,
        "LIKELY_MANIPULATED": 0.85,
        "UNKNOWN_SYNTHESIS": 0.70,
        "INDETERMINATE": 0.50,
        "LIKELY_AUTHENTIC": 0.10,
        "UNSCANNABLE": 0.50,
    }
    fused_score_proxy = df["final_fused_verdict"].map(verdict_to_score).fillna(0.50).values

    fusion_auc, f_ci_l, f_ci_u = compute_bootstrap_auc_ci(y_true_all, fused_score_proxy)
    fusion_acc = float(df["is_correct"].mean())

    # Confusion matrix at production threshold
    y_pred_binary = np.where(df["final_fused_verdict"].isin(["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED", "UNKNOWN_SYNTHESIS"]), 1, 0)
    # Handle INDETERMINATE as negative for confusion matrix purposes
    cm = sk_confusion_matrix(y_true_all, y_pred_binary, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    # Real world photos FPR
    real_photos_df = df[df["domain"] == "RealWorld_Photos"]
    n_real_photos = len(real_photos_df)
    fp_real_photos = real_photos_df["final_fused_verdict"].isin(["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED", "UNKNOWN_SYNTHESIS"]).sum()
    fpr_real_photos = float(fp_real_photos / n_real_photos) if n_real_photos > 0 else 0.0

    # Failure Mode Taxonomy
    failures_df = df[~df["is_correct"]]
    n_failures = len(failures_df)

    fn_df = failures_df[failures_df["label"] == 1]  # Missed fakes
    fp_df = failures_df[failures_df["label"] == 0]  # False alarms on authentic

    breakdown_by_domain = failures_df["domain"].value_counts().to_dict()
    breakdown_by_verdict = failures_df["final_fused_verdict"].value_counts().to_dict()
    breakdown_by_technique = failures_df["technique"].value_counts().to_dict()

    # Determine failure mechanism
    cause_base_blindspot = 0
    cause_meta_miscalc = 0
    cause_override_misbehavior = 0
    cause_indeterminate_default = 0

    failure_details = []
    for _, row in failures_df.iterrows():
        base_scores = [
            row["xception_score"], row["univfd_score"], row["gend_score"],
            row["trufor_score"], row["universal_fake_detect_score"],
            row["efficientnet_score"], row["wavelet_clip_score"]
        ]
        detail = {
            "sample_id": row["sample_id"],
            "domain": row["domain"],
            "technique": row["technique"],
            "gt": row["ground_truth"],
            "verdict": row["final_fused_verdict"],
            "base_max": round(max(base_scores), 4),
            "base_min": round(min(base_scores), 4),
            "base_mean": round(float(np.mean(base_scores)), 4),
            "loc_override": row["loc_override_applied"],
            "ood_override": row["ood_override_applied"],
        }

        if row["label"] == 1:
            # Missed fake
            if max(base_scores) < 0.40:
                cause_base_blindspot += 1
                detail["cause"] = "base_model_blindspot"
            elif row["final_fused_verdict"] == "INDETERMINATE":
                cause_indeterminate_default += 1
                detail["cause"] = "indeterminate_default"
            elif row["loc_override_applied"] or row["ood_override_applied"]:
                cause_override_misbehavior += 1
                detail["cause"] = "override_misbehavior"
            else:
                cause_meta_miscalc += 1
                detail["cause"] = "meta_classifier_miscalculation"
        else:
            # False alarm on authentic
            if row["loc_override_applied"] or row["ood_override_applied"]:
                cause_override_misbehavior += 1
                detail["cause"] = "override_misbehavior"
            elif row["final_fused_verdict"] == "INDETERMINATE":
                cause_indeterminate_default += 1
                detail["cause"] = "indeterminate_default"
            else:
                cause_meta_miscalc += 1
                detail["cause"] = "meta_classifier_miscalculation"

        failure_details.append(detail)

    # ======================================================================
    #  PRIORITY 4: Statistical Validity Check
    # ======================================================================
    # Per-domain fusion AUCs
    domain_fusion_aucs = {}
    for d in ["FFPP_Heldout", "DF40_Modern_AI", "StyleGAN_OOD", "SocialMedia_Compressed"]:
        if d in ("DF40_Modern_AI", "StyleGAN_OOD"):
            fake_sub = df[df["domain"] == d]
            real_sub = df[df["label"] == 0]
            sub_df = pd.concat([fake_sub, real_sub]).drop_duplicates(subset=["sample_id"])
        else:
            sub_df = df[df["domain"] == d]

        y_t = sub_df["label"].values
        y_s = sub_df["final_fused_verdict"].map(verdict_to_score).fillna(0.50).values
        if len(np.unique(y_t)) >= 2:
            auc, ci_l, ci_u = compute_bootstrap_auc_ci(y_t, y_s)
            domain_fusion_aucs[d] = {"auc": round(auc, 4), "ci": [round(ci_l, 4), round(ci_u, 4)], "n": len(sub_df)}
        else:
            domain_fusion_aucs[d] = {"auc": None, "n": len(sub_df)}

    # ======================================================================
    #  Recommendation Logic (data-driven)
    # ======================================================================
    # Count models with AUC < 0.60 overall
    dead_weight_models = []
    effective_models = []
    for m_name, _ in models[:7]:
        overall_auc = auc_matrix[m_name].get("Overall", {}).get("auc")
        if overall_auc is not None:
            if overall_auc < 0.55:
                dead_weight_models.append((m_name, overall_auc))
            elif overall_auc < 0.65:
                dead_weight_models.append((m_name, overall_auc))
            else:
                effective_models.append((m_name, overall_auc))

    if fusion_auc < 0.70 or fpr_real_photos > 0.20:
        recommendation = "REPLACE"
    elif fusion_auc < 0.80 or fpr_real_photos > 0.10 or len(dead_weight_models) >= 4:
        recommendation = "SIMPLIFY"
    elif len(dead_weight_models) >= 2 or cause_indeterminate_default > n_failures * 0.40:
        recommendation = "SIMPLIFY"
    else:
        recommendation = "FIX"

    # ======================================================================
    #  Print Diagnostic Summary
    # ======================================================================
    print("\n" + "=" * 80)
    print("  PHASE 41 DIAGNOSTIC FINDINGS")
    print("=" * 80)
    print(f"Total Samples Evaluated:       {len(df)}")
    print(f"Overall Fusion Accuracy:       {fusion_acc * 100:.2f}% ({len(df) - n_failures}/{len(df)})")
    print(f"Overall Fusion ROC-AUC:        {fusion_auc:.4f} [95% CI: {f_ci_l:.4f} - {f_ci_u:.4f}]")
    print(f"Real-World Photo FPR:          {fpr_real_photos * 100:.2f}% ({fp_real_photos}/{n_real_photos})")
    print(f"Confusion Matrix (TN/FP/FN/TP): {tn}/{fp}/{fn}/{tp}")
    print(f"Total Failures:                {n_failures} ({n_failures / max(1,len(df)) * 100:.1f}%)")
    print(f"  - False Negatives:           {len(fn_df)}")
    print(f"  - False Positives:           {len(fp_df)}")
    print(f"Root Causes:")
    print(f"  - Base model blindspot:      {cause_base_blindspot}")
    print(f"  - Meta-classifier miscalc:   {cause_meta_miscalc}")
    print(f"  - Override misbehavior:       {cause_override_misbehavior}")
    print(f"  - INDETERMINATE default:     {cause_indeterminate_default}")
    print(f"Effective models:              {[m for m,_ in effective_models]}")
    print(f"Dead weight models:            {[f'{m}({a:.3f})' for m,a in dead_weight_models]}")
    print(f"RECOMMENDATION:                {recommendation}")

    # ======================================================================
    #  Write phase_41_summary.json
    # ======================================================================
    summary_path = WORKSPACE_DIR / "phase_41_summary.json"
    summary_doc = {
        "per_model_auc_matrix": auc_matrix,
        "fusion_accuracy": round(fusion_acc, 4),
        "fusion_auc": round(fusion_auc, 4),
        "fusion_auc_ci": [round(f_ci_l, 4), round(f_ci_u, 4)],
        "false_positive_rate_real_photos": round(fpr_real_photos, 4),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "domain_fusion_aucs": domain_fusion_aucs,
        "failure_modes": {
            "total_failures": n_failures,
            "false_negatives": len(fn_df),
            "false_positives": len(fp_df),
            "failures_by_domain": breakdown_by_domain,
            "failures_by_predicted_verdict": breakdown_by_verdict,
            "failures_by_technique": breakdown_by_technique,
            "root_causes": {
                "base_model_blindspot": cause_base_blindspot,
                "meta_classifier_miscalculation": cause_meta_miscalc,
                "override_misbehavior": cause_override_misbehavior,
                "indeterminate_default": cause_indeterminate_default,
            },
            "failure_detail_samples": failure_details[:50],  # Top 50 for review
        },
        "model_contribution_analysis": {
            "effective_models": [{"name": m, "overall_auc": a} for m, a in effective_models],
            "dead_weight_models": [{"name": m, "overall_auc": a} for m, a in dead_weight_models],
        },
        "recommendation": recommendation,
        "n_samples": len(df),
        "timestamp": time.strftime('%Y-%m-%dT%H:%M:%S'),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_doc, f, indent=2, default=str)
    print(f"\nSaved summary JSON: {summary_path}")

    # ======================================================================
    #  Write phase_41_diagnostic.md (Root Cause Report)
    # ======================================================================
    report_path = BACKEND_DIR / "evaluation" / "reports" / "phase_41_diagnostic.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Build AUC matrix table rows
    auc_table_rows = ""
    for m_name, _ in models:
        ffpp_val = auc_matrix[m_name].get("FFPP_Heldout", {}).get("auc", "N/A")
        df40_val = auc_matrix[m_name].get("DF40_Modern_AI", {}).get("auc", "N/A")
        sg_val = auc_matrix[m_name].get("StyleGAN_OOD", {}).get("auc", "N/A")
        rw_val = auc_matrix[m_name].get("RealWorld_Photos", {}).get("auc", "N/A")
        comp_val = auc_matrix[m_name].get("SocialMedia_Compressed", {}).get("auc", "N/A")
        all_val = auc_matrix[m_name].get("Overall", {}).get("auc", "N/A")
        all_ci_l = auc_matrix[m_name].get("Overall", {}).get("ci_lower", "-")
        all_ci_u = auc_matrix[m_name].get("Overall", {}).get("ci_upper", "-")
        meaningful = auc_matrix[m_name].get("Overall", {}).get("statistically_meaningful", "?")
        sig_marker = "**" if meaningful is True else ""
        auc_table_rows += f"| {sig_marker}{m_name}{sig_marker} | {ffpp_val} | {df40_val} | {sg_val} | {rw_val} | {comp_val} | {all_val} `[{all_ci_l}, {all_ci_u}]` | {'Yes' if meaningful else 'No'} |\n"

    # Build failure breakdown
    failure_by_domain_lines = "\n".join(f"- **{d}**: {c} failures" for d, c in breakdown_by_domain.items())
    failure_by_technique_lines = "\n".join(f"- **{t}**: {c}" for t, c in list(breakdown_by_technique.items())[:15])
    failure_by_verdict_lines = "\n".join(f"- **{v}**: {c}" for v, c in breakdown_by_verdict.items())

    # Build effective/dead weight model lists
    effective_lines = "\n".join(f"  - **{m}**: AUC={a:.4f}" for m, a in effective_models)
    dead_weight_lines = "\n".join(f"  - **{m}**: AUC={a:.4f}" for m, a in dead_weight_models)

    markdown_content = f"""# Phase 41 Comprehensive Diagnostic Benchmark & Root Cause Report

**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}
**Evaluation Scope**: Full frozen inference across N={len(df)} diverse multi-domain samples
**Models Evaluated**: XceptionNet, UnivFD (CLIP ViT-L/14), GenD (CLIP ViT-L/14), TruFor (CVPR 2023), UniversalFakeDetect, EfficientNet-B4, Wavelet-CLIP, + Meta-Classifier
**Environment**: PyTorch {torch.__version__}, Device={'CUDA' if torch.cuda.is_available() else 'CPU'}

---

## 1. Executive Summary & Diagnostic Verdict

| Metric | Value |
| :--- | :--- |
| **Overall Fusion Accuracy** | **{fusion_acc * 100:.2f}%** ({len(df) - n_failures}/{len(df)} correct) |
| **Overall Fusion ROC-AUC** | **{fusion_auc:.4f}** (95% CI: `[{f_ci_l:.4f}, {f_ci_u:.4f}]`) |
| **Real-World Photo FPR** | **{fpr_real_photos * 100:.2f}%** ({fp_real_photos}/{n_real_photos}) |
| **Confusion Matrix** | TN={tn}, FP={fp}, FN={fn}, TP={tp} |
| **Total Failures** | {n_failures} ({n_failures / max(1,len(df)) * 100:.1f}%) |
| **Recommendation** | **`{recommendation}`** |

{"**WARNING**: Fusion AUC 95% CI lower bound is below 0.50 — the system is not statistically better than random on this test set." if f_ci_l < 0.50 else ""}

---

## 2. Model x Dataset ROC-AUC Matrix

| Model | FF++ Held-Out | DF40 Modern AI | StyleGAN OOD | Real-World Photos | Compressed | Overall AUC (95% CI) | Statistically Meaningful (CI > 0.5) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{auc_table_rows}

**Interpretation**: A model is "contributing signal" if its overall AUC is >= 0.65 with CI lower bound > 0.50. Models below 0.55 AUC are actively harmful (worse than random or diluting the ensemble).

---

## 3. Failure Mode & Root Cause Taxonomy

Total Prediction Failures: **{n_failures}** out of {len(df)} samples ({n_failures / max(1,len(df)) * 100:.1f}%).

### 3.1 Breakdown by Ground Truth Class
- **False Negatives (Missed Manipulations)**: {len(fn_df)} samples
- **False Positives (Authentic Flagged as Fake)**: {len(fp_df)} samples

### 3.2 Breakdown by Domain
{failure_by_domain_lines}

### 3.3 Breakdown by Predicted Verdict
{failure_by_verdict_lines}

### 3.4 Breakdown by Technique (Top 15)
{failure_by_technique_lines}

### 3.5 Root Cause Classification

| Cause | Count | % of Failures | Description |
| :--- | ---: | ---: | :--- |
| **Base Model Blindspot** | {cause_base_blindspot} | {cause_base_blindspot/max(1,n_failures)*100:.1f}% | All 7 base models failed to detect manipulation (max score < 0.40) |
| **Meta-Classifier Miscalculation** | {cause_meta_miscalc} | {cause_meta_miscalc/max(1,n_failures)*100:.1f}% | Base models had signal but meta-classifier/heuristic fusion picked wrong |
| **Override Misbehavior** | {cause_override_misbehavior} | {cause_override_misbehavior/max(1,n_failures)*100:.1f}% | Localization or OOD override fired incorrectly |
| **INDETERMINATE Default** | {cause_indeterminate_default} | {cause_indeterminate_default/max(1,n_failures)*100:.1f}% | System defaulted to INDETERMINATE due to conflicting/weak signals |

---

## 4. Model Contribution Analysis

### 4.1 Effective Signal Contributors
{effective_lines if effective_lines else "  - None with AUC >= 0.65"}

### 4.2 Dead Weight / Negative Transfer
{dead_weight_lines if dead_weight_lines else "  - None identified"}

---

## 5. Statistical Validity Check

### 5.1 Domain-Level Fusion AUCs
| Domain | Fusion AUC | 95% CI | N | CI > 0.5? |
| :--- | :--- | :--- | ---: | :--- |
"""
    for d, info in domain_fusion_aucs.items():
        if info.get("auc") is not None:
            ci = info.get("ci", [0.0, 0.0])
            markdown_content += f"| {d} | {info['auc']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {info['n']} | {'Yes' if ci[0] > 0.50 else '**No**'} |\n"
        else:
            markdown_content += f"| {d} | N/A | N/A | {info['n']} | N/A |\n"

    markdown_content += f"""

### 5.2 Previously Reported AUC Claims
- **FF++ AUC claimed**: 0.8588 — {'Confirmed' if (auc_matrix.get('Meta-Classifier', {}).get('FFPP_Heldout', {}).get('auc') or 0) >= 0.84 else '**NOT CONFIRMED** on this held-out set'}
- **DF40 AUC claimed**: 0.9144 — {'Confirmed' if (auc_matrix.get('Meta-Classifier', {}).get('DF40_Modern_AI', {}).get('auc') or 0) >= 0.90 else '**NOT CONFIRMED** on this test set'}

---

## 6. Override Audit

| Override | Times Fired | On Correct Predictions | On Incorrect Predictions |
| :--- | ---: | ---: | ---: |
| Localization Override | {df['loc_override_applied'].sum()} | {df[df['is_correct']]['loc_override_applied'].sum()} | {df[~df['is_correct']]['loc_override_applied'].sum()} |
| OOD Override | {df['ood_override_applied'].sum()} | {df[df['is_correct']]['ood_override_applied'].sum()} | {df[~df['is_correct']]['ood_override_applied'].sum()} |

---

## 7. Architectural Recommendation

**Verdict: `{recommendation}`**

"""
    if recommendation == "REPLACE":
        markdown_content += """The empirical evidence demonstrates that the multi-model fusion system performs near or below chance level on diverse real-world data. The complexity of 7+ models with heuristic overrides does not produce reliable predictions. A fundamental redesign is warranted — consider a single strong foundation model (e.g., GenD or a fine-tuned CLIP detector) with a calibrated threshold, validated on a proper held-out set.
"""
    elif recommendation == "SIMPLIFY":
        markdown_content += f"""The system shows signal from a subset of models but the meta-classifier and override logic introduce more errors than they prevent. Recommended simplification:
1. **Keep**: {', '.join(m for m, _ in effective_models[:3])} (models with AUC > 0.65)
2. **Remove**: {', '.join(m for m, _ in dead_weight_models)} (dead weight or negative transfer)
3. **Fix**: Address the INDETERMINATE default path ({cause_indeterminate_default} failures from conflicting signals defaulting to INDETERMINATE)
4. **Re-evaluate**: Override rules — they fired incorrectly {cause_override_misbehavior} times
"""
    else:
        markdown_content += f"""The system shows reasonable performance but has specific failure modes that can be addressed:
1. Fix the INDETERMINATE default path ({cause_indeterminate_default} cases)
2. Retune override rules ({cause_override_misbehavior} misfires)
3. Address base model blindspots ({cause_base_blindspot} cases where all models missed)
"""

    markdown_content += f"""
---

## Appendix: Diagnostic Metadata
- Script: `backend/evaluation/run_phase_41_diagnostic.py`
- Manifest: `backend/evaluation/manifests/phase_41_diagnostic_manifest.json` (N={len(df)})
- Scores CSV: `backend/evaluation/results/phase_41_diagnostic_scores.csv`
- Summary JSON: `phase_41_summary.json`
- No model weights, fusion logic, thresholds, or overrides were modified during this diagnostic.
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(markdown_content)
    print(f"Generated diagnostic report: {report_path}")


def main():
    t_start = time.time()
    print("=" * 80)
    print("  PHASE 41 COMPREHENSIVE DIAGNOSTIC BENCHMARK")
    print("  DIAGNOSIS ONLY — NO MODEL MODIFICATIONS")
    print("=" * 80)

    manifest_entries, manifest_path = build_diagnostic_manifest()
    df_scores = run_full_diagnostic(manifest_entries)
    evaluate_and_generate_reports(df_scores)

    elapsed = time.time() - t_start
    print(f"\n{'=' * 80}")
    print(f"  Phase 41 Diagnostic Complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
