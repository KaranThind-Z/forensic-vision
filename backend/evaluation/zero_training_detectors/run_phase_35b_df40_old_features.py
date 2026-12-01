"""
Phase 35 Rev B - Priority 0: Extract Old Detector Features on DF40 Benchmark.
Runs XceptionNet, GenD/UnivFD, and TruFor across all 200 samples of DF40.
Outputs: backend/evaluation/results/phase_35_df40_old_features.csv
"""

import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import cv2
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.models.xception_detector import XceptionDetector
from app.models.global_forensics import GlobalForensicDetector
from app.models.local_forensics import LocalForensicDetector
from app.fusion.score_calibrators import ScoreCalibrator


def extract_face_crop(img_bgr: np.ndarray) -> np.ndarray:
    """Extract central face or image crop for Xception."""
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    h, w = img_bgr.shape[:2]
    sz = min(h, w)
    cy, cx = h // 2, w // 2
    return img_bgr[cy - sz // 2: cy + sz // 2, cx - sz // 2: cx + sz // 2]


def main():
    root = Path(__file__).resolve().parent.parent.parent.parent
    manifest_path = root / "backend" / "evaluation" / "manifests" / "df40_ood_manifest.json"
    out_csv = root / "backend" / "evaluation" / "results" / "phase_35_df40_old_features.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    entries = manifest["entries"]
    print(f"[Phase 35b P0] Loaded {len(entries)} DF40 entries from {manifest_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Phase 35b P0] Using device: {device}")

    # Initialize Old Models
    print("[Phase 35b P0] Initializing XceptionDetector...")
    xcep = XceptionDetector(device=device)
    xcep.load_model()

    print("[Phase 35b P0] Initializing GlobalForensicDetector (GenD/UnivFD)...")
    gend = GlobalForensicDetector(device=device)
    gend.load_model()

    print("[Phase 35b P0] Initializing LocalForensicDetector (TruFor)...")
    trufor = LocalForensicDetector(device=device)
    trufor.load_model()

    calibrator = ScoreCalibrator()

    rows = []
    t_start = time.time()

    for idx, entry in enumerate(entries, 1):
        sid = entry["sample_id"]
        fpath = entry["file_path"]
        label = int(entry["label"])
        gt = entry["ground_truth"]
        family = entry.get("generator_family", "unknown")

        img_bgr = cv2.imread(fpath)
        if img_bgr is None:
            print(f"Warning: Could not read image at {fpath}")
            continue

        # 1. XceptionNet
        face_crop = extract_face_crop(img_bgr)
        raw_xcep = float(xcep.predict_proba(face_crop, crop_face=False))
        cal_xcep = raw_xcep

        # 2. GenD / UnivFD
        res_gend = gend.analyze(img_bgr)
        raw_gend = float(res_gend.synthetic_probability if res_gend and res_gend.synthetic_probability is not None else 0.5)
        cal_gend = float(calibrator.calibrate("gend", raw_gend))

        # 3. TruFor
        res_trufor = trufor.run_raw_inference(img_bgr)
        raw_trufor = float(res_trufor.get("gated_forgery_score", 0.5) or res_trufor.get("forgery_detection_score", 0.5) or 0.5)
        cal_trufor = float(calibrator.calibrate("trufor", raw_trufor))

        rows.append({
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
            "cal_trufor": round(cal_trufor, 6)
        })

        if idx % 25 == 0 or idx == len(entries):
            elapsed = time.time() - t_start
            print(f"[{idx:03d}/{len(entries)}] Processed {sid} | Xcep={cal_xcep:.3f}, GenD={cal_gend:.3f}, TruFor={cal_trufor:.3f} ({elapsed:.1f}s)")

    fieldnames = [
        "sample_id", "file_path", "ground_truth", "label", "generator_family",
        "raw_xception", "cal_xception_score", "raw_gend", "cal_gend", "raw_trufor", "cal_trufor"
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Phase 35b P0] Successfully saved {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    main()
