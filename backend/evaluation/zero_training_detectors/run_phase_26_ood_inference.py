"""
Phase 26 Priority 2: Frozen Model Inference on Out-of-Distribution Dataset.

Executes the frozen Phase 24 production pipeline on all manifest samples.
Records per-sample fused scores, detector scores, latencies, and verdicts.
Saves to backend/evaluation/results/phase_26_ood_scores.csv.
"""

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
eval_dir = backend_dir / "evaluation" / "zero_training_detectors"
if str(eval_dir) not in sys.path:
    sys.path.insert(0, str(eval_dir))

import cv2
import joblib
import numpy as np
import torch
from PIL import Image

from app.core.config import settings
from app.models.xception_detector import XceptionDetector
from image.gend_adapter import GenDAdapter, crop_face_or_center
from app.models.local_forensics import LocalForensicDetector
from app.fusion.score_calibrators import ScoreCalibrator

FROZEN_THRESHOLD = 0.52005


def extract_face_crop(frame: np.ndarray, face_detector, scale: float = 1.3) -> np.ndarray:
    """Quadratic face crop using YuNet with scale=1.3, falling back to center crop."""
    h, w = frame.shape[:2]
    if face_detector is not None:
        try:
            face_detector.setInputSize((w, h))
            _, faces = face_detector.detect(frame)
            if faces is not None and len(faces) > 0:
                box = faces[0][:4]
                bx, by, bw, bh = box
                size_bb = int(max(bw, bh) * scale)
                cx, cy = int(bx + bw / 2), int(by + bh / 2)
                x1 = max(0, cx - size_bb // 2)
                y1 = max(0, cy - size_bb // 2)
                x2 = min(w, x1 + size_bb)
                y2 = min(h, y1 + size_bb)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    return crop
        except Exception:
            pass
    sz = min(h, w)
    cy, cx = h // 2, w // 2
    return frame[cy - sz // 2: cy + sz // 2, cx - sz // 2: cx + sz // 2]


def run_ood_inference():
    print("=== Phase 26 Priority 2: Running Frozen Pipeline on OOD Dataset ===")

    manifest_path = backend_dir / "evaluation" / "manifests" / "phase_26_ood_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    entries = manifest_data["entries"]
    print(f"Loaded {len(entries)} items from manifest.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Execution device: {device}")

    # 1. Initialize detector backbones & calibrators
    print("\n--- Initializing Detectors ---")
    calibrator = ScoreCalibrator()

    fusion_pkl = backend_dir / "evaluation" / "results" / "phase_22_fusion_model.pkl"
    fusion_dict = joblib.load(fusion_pkl)
    fusion_model = fusion_dict["model"]
    feature_names = fusion_dict.get("feature_names", ["cal_gend", "cal_trufor", "cal_xception_score"])
    print(f"Loaded Fusion Model: {fusion_dict.get('model_name', 'learned_meta_v3')}")
    print(f"Feature Names: {feature_names} | Decision Threshold: tau = {FROZEN_THRESHOLD}")

    yunet_path = eval_dir / "weights" / "face_detection_yunet_2023mar.onnx"
    face_detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (300, 300)) if yunet_path.exists() else None

    xcep = XceptionDetector(device=device)
    xcep.load_model()
    print("[OK] XceptionDetector ready.")

    gend = GenDAdapter(device=device)
    print("[OK] GenDAdapter ready.")

    trufor = LocalForensicDetector()
    print("[OK] LocalForensicDetector (TruFor) ready.")

    # 2. Sequential Inference Loop
    results_rows: List[Dict[str, Any]] = []
    print(f"\n--- Processing {len(entries)} OOD Samples ---")
    t0_all = time.time()

    for idx, entry in enumerate(entries, 1):
        sid = entry["sample_id"]
        fpath = entry["file_path"]
        label = entry["label"]
        gt = entry["ground_truth"]
        family = entry["generator_family"]

        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Sample file not found: {fpath}")

        img_bgr = cv2.imread(fpath)
        if img_bgr is None:
            raise ValueError(f"Failed to decode image: {fpath}")

        t_sample_start = time.perf_counter()

        # Detector 1: XceptionNet
        t0_xcep = time.perf_counter()
        face_crop = extract_face_crop(img_bgr, face_detector)
        raw_xcep = float(xcep.predict_proba(face_crop, crop_face=False))
        cal_xcep = raw_xcep  # XceptionNet is directly calibrated via softmax probabilities in Phase 22
        t_xcep_ms = (time.perf_counter() - t0_xcep) * 1000

        # Detector 2: GenD CLIP ViT-L/14
        t0_gend = time.perf_counter()
        img_pil = Image.open(fpath).convert("RGB")
        crop_pil = crop_face_or_center(img_pil, (224, 224))
        inputs = gend.processor(images=[crop_pil.convert("RGB")], return_tensors="pt")
        with torch.no_grad():
            logits = gend.model(inputs["pixel_values"].to(device))
            probs = torch.softmax(logits, dim=-1)
            raw_gend = float(probs[:, 1].mean().item())
        cal_gend = float(calibrator.calibrate("gend", raw_gend))
        t_gend_ms = (time.perf_counter() - t0_gend) * 1000

        # Detector 3: TruFor Local Forensics
        t0_trufor = time.perf_counter()
        t_res = trufor.run_raw_inference(img_bgr)
        raw_trufor = float(t_res.get("forgery_detection_score", 0.5) or 0.5)
        cal_trufor = float(calibrator.calibrate("trufor", raw_trufor))
        t_trufor_ms = (time.perf_counter() - t0_trufor) * 1000

        # Fusion: learned_meta_v3
        feats = np.array([[cal_gend, cal_trufor, cal_xcep]])
        fused_score = float(fusion_model.predict_proba(feats)[0, 1])
        verdict = "MANIPULATED" if fused_score >= FROZEN_THRESHOLD else "AUTHENTIC"
        is_correct = (verdict == gt)

        t_total_ms = (time.perf_counter() - t_sample_start) * 1000

        row = {
            "sample_id": sid,
            "file_path": fpath,
            "ground_truth": gt,
            "label": label,
            "generator_family": family,
            "raw_xception": round(raw_xcep, 6),
            "cal_xception_score": round(cal_xcep, 6),
            "raw_gend": round(raw_gend, 6),
            "cal_gend": round(cal_gend, 6),
            "raw_trufor": round(raw_trufor, 6),
            "cal_trufor": round(cal_trufor, 6),
            "fused_score": round(fused_score, 6),
            "decision_threshold": FROZEN_THRESHOLD,
            "verdict": verdict,
            "is_correct": int(is_correct),
            "t_xcep_ms": round(t_xcep_ms, 2),
            "t_gend_ms": round(t_gend_ms, 2),
            "t_trufor_ms": round(t_trufor_ms, 2),
            "t_total_ms": round(t_total_ms, 2)
        }
        results_rows.append(row)

        print(f"[{idx:02d}/{len(entries):02d}] {sid[:24]} | GT: {gt:11s} -> Fused: {fused_score:.4f} ({verdict:11s}) [{'OK' if is_correct else 'FAIL'}] (Xcep={cal_xcep:.3f}, GenD={cal_gend:.3f}, TruFor={cal_trufor:.3f}) [{t_total_ms:.0f}ms]")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Validation & Assertions
    assert len(results_rows) == len(entries), f"Mismatch in count: {len(results_rows)} vs {len(entries)}"

    for r in results_rows:
        for k in ["cal_xception_score", "cal_gend", "cal_trufor", "fused_score"]:
            val = r[k]
            assert not np.isnan(val), f"NaN detected in sample {r['sample_id']} field {k}"
            assert 0.0 <= val <= 1.0, f"Score out of [0, 1] range: {val} in sample {r['sample_id']} field {k}"

    out_csv = backend_dir / "evaluation" / "results" / "phase_26_ood_scores.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(results_rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    elapsed_total = time.time() - t0_all
    print(f"\n[OK] Saved {len(results_rows)} OOD scores to -> {out_csv}")
    print(f"     Total elapsed: {elapsed_total:.2f}s (avg: {elapsed_total/len(results_rows):.2f}s/sample)")
    print("     Assertions: 100% coverage, 0 NaNs, all scores bounded in [0.0, 1.0].")

    return results_rows


if __name__ == "__main__":
    run_ood_inference()
