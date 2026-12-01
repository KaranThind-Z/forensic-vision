"""
Phase 35 Rev B - Priority 1: Extract New Detector Features on FF++ Held-out Set (N=200).
Runs UniversalFakeDetect (CLIP probe), EfficientNet, and Wavelet-CLIP on all 200 held-out samples.
Outputs: backend/evaluation/results/phase_35_ffpp_new_features.csv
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

from app.models.universal_fake_detect import UniversalFakeDetectAdapter as UniversalFakeDetector
from app.models.efficientnet_detector import EfficientNetDetector
from app.models.wavelet_clip_detector import WaveletCLIPDetector


def extract_middle_frame(video_path: str) -> np.ndarray:
    """Extract representative middle frame from video."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None
    mid_idx = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
    ret, frame = cap.read()
    cap.release()
    if ret and frame is not None:
        return frame
    return None


def main():
    root = Path(__file__).resolve().parent.parent.parent.parent
    manifest_path = root / "backend" / "evaluation" / "manifests" / "faceforensics_c23_heldout_manifest.json"
    out_csv = root / "backend" / "evaluation" / "results" / "phase_35_ffpp_new_features.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    entries = manifest["entries"]
    print(f"[Phase 35b P1] Loaded {len(entries)} FF++ held-out entries from {manifest_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Phase 35b P1] Using device: {device}")

    print("[Phase 35b P1] Initializing UniversalFakeDetector...")
    univfd = UniversalFakeDetector(device=device)
    univfd.load_model()

    print("[Phase 35b P1] Initializing EfficientNetDetector...")
    effnet = EfficientNetDetector(device=device)
    effnet.load_model()

    print("[Phase 35b P1] Initializing WaveletCLIPDetector...")
    wavelet_clip = WaveletCLIPDetector(device=device)
    wavelet_clip.load_model()

    rows = []
    t_start = time.time()

    for idx, entry in enumerate(entries, 1):
        sid = entry["sample_id"]
        fpath = entry["file_path"]
        gt = entry["ground_truth"]
        label = 0 if gt == "AUTHENTIC" else 1
        is_auth = 1 if label == 0 else 0

        # Actor ID extraction
        if "ORIG_" in sid:
            actor_id = sid.split("ORIG_")[-1]
        elif "_" in sid:
            parts = sid.split("_")
            actor_id = parts[-2] if len(parts) >= 2 else sid
        else:
            actor_id = sid

        frame_bgr = extract_middle_frame(fpath)
        if frame_bgr is None:
            print(f"Warning: Could not extract frame from {fpath}")
            continue

        # 1. UniversalFakeDetect
        p_univfd = float(univfd.predict_proba(frame_bgr))

        # 2. EfficientNet
        p_effnet = float(effnet.predict_proba(frame_bgr))

        # 3. Wavelet-CLIP
        p_wavelet = float(wavelet_clip.predict_proba(frame_bgr))

        rows.append({
            "video_id": sid,
            "actor_id": actor_id,
            "label": label,
            "is_authentic": is_auth,
            "univfd_v2_score": round(p_univfd, 6),
            "efficientnet_score": round(p_effnet, 6),
            "wavelet_clip_score": round(p_wavelet, 6)
        })

        if idx % 25 == 0 or idx == len(entries):
            elapsed = time.time() - t_start
            print(f"[{idx:03d}/{len(entries)}] Processed {sid} | UnivFD={p_univfd:.3f}, EffNet={p_effnet:.3f}, Wavelet={p_wavelet:.3f} ({elapsed:.1f}s)")

    fieldnames = [
        "video_id", "actor_id", "label", "is_authentic",
        "univfd_v2_score", "efficientnet_score", "wavelet_clip_score"
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Phase 35b P1] Successfully saved {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    main()
