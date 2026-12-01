"""
Tier 2 Priority 0: Feature Extraction for Real-World Samples.
Extracts 7 features + ground truth label for all 77 samples in backend/data/real_world/{real,fake}/.
Outputs backend/data/real_world/features.csv.
"""

import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image

# Ensure backend root is in sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.global_forensics import GlobalForensicDetector
from app.models.ood_detector import CLIPOODDetector
from app.analyzers.local_forensic_analyzer import LocalForensicAnalyzer
from app.analyzers.content_analyzer import ContentAnalyzer
from app.services.quality_router import route_compression_profile
from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter


def get_compression_tier_code(tier_str: str) -> int:
    t = str(tier_str).upper()
    if "PRISTINE" in t:
        return 0
    elif "MILD" in t:
        return 1
    elif "HEAVY" in t:
        return 2
    return 1  # Default to MILD / mid tier


def main():
    print("[Priority 0] Starting feature extraction for 77 real-world samples...")
    t0 = time.time()

    real_dir = BACKEND_DIR / "data" / "real_world" / "real"
    fake_dir = BACKEND_DIR / "data" / "real_world" / "fake"

    real_files = sorted(list(real_dir.glob("*.*")))
    fake_files = sorted(list(fake_dir.glob("*.*")))
    print(f"  - Found {len(real_files)} real samples and {len(fake_files)} fake samples (Total: {len(real_files) + len(fake_files)})")

    # Load cached baseline data if available
    baseline_cache_file = BACKEND_DIR / "evaluation" / "results" / "real_world_baseline.json"
    cached_samples = {}
    if baseline_cache_file.exists():
        with open(baseline_cache_file, "r") as f:
            data = json.load(f)
            for s in data.get("samples", []):
                cached_samples[s["sample_id"]] = s

    # Lazy model initializers
    models = {}

    def get_models():
        if not models:
            print("  - Initializing frozen detector backbones for unscannable sample inference...")
            models["gfd"] = GlobalForensicDetector()
            models["ood"] = CLIPOODDetector.get_instance()
            models["ca"] = ContentAnalyzer()
            models["lfa"] = LocalForensicAnalyzer()
            models["gend"] = GenDAdapter(device="cpu")
        return models

    records = []
    all_targets = [("real", 0, p) for p in real_files] + [("fake", 1, p) for p in fake_files]

    for idx, (gt_str, label, file_path) in enumerate(all_targets, 1):
        filename = file_path.name
        img_bgr = cv2.imread(str(file_path))
        if img_bgr is None:
            raise RuntimeError(f"Could not read image: {file_path}")

        # 1. Laplacian sharpness variance
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # 2. Compression tier
        with open(file_path, "rb") as f:
            raw_b = f.read()
        tier_str, est_q, _ = route_compression_profile(image_bytes=raw_b, filename=filename)
        comp_tier_code = get_compression_tier_code(tier_str)

        # Check cached baseline
        cached = cached_samples.get(filename)
        if cached and cached.get("univfd_score") is not None:
            univfd_score = float(cached["univfd_score"])
            gend_score = float(cached["gend_score"])
            trufor_peak = float(cached["trufor_peak"])
            loc_coverage = float(cached["localization_max_coverage"])
            ood_distance = float(cached["ood_distance"])
            print(f"  [{idx:02d}/77] (cached) {filename[:25]:<25} | GT={gt_str.upper():<4} | UnivFD={univfd_score:.4f} | GenD={gend_score:.4f} | TruFor={trufor_peak:.4f} | LapVar={lap_var:.1f}")
        else:
            print(f"  [{idx:02d}/77] (computing) {filename[:25]:<25} | GT={gt_str.upper():<4}...")
            m = get_models()
            # UniVFD
            u_res = m["gfd"].analyze(img_bgr)
            univfd_score = float(u_res.synthetic_probability) if u_res else 0.5

            # OOD
            ood_res = m["ood"].evaluate_image(img_bgr, m["gfd"])
            ood_distance = float(ood_res.get("mahalanobis_distance", 0.0))

            # GenD
            pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            gend_score = float(m["gend"].predict_image(pil_img))

            # Content & Localization
            dets, faces, weak = m["ca"].analyze_image_content(img_bgr, return_weak=True)
            objs, mask = m["ca"].analyze_object_manipulation(img_bgr, dets, faces)
            coverages = [float(getattr(o, "manipulation_coverage", 0.0)) for o in (objs or [])]
            loc_coverage = float(max(coverages)) if coverages else 0.0

            # TruFor
            l_res = m["lfa"].analyze_local_forensics(img_bgr, dets, faces, f"extract_{idx}")
            trufor_peak = float(l_res.max_manipulation_score) if (l_res and l_res.max_manipulation_score is not None) else 0.0

            print(f"         Done -> UnivFD={univfd_score:.4f} | GenD={gend_score:.4f} | TruFor={trufor_peak:.4f} | LapVar={lap_var:.1f}")

        records.append({
            "sample_id": filename,
            "univfd_score": round(univfd_score, 6),
            "gend_score": round(gend_score, 6),
            "trufor_peak": round(trufor_peak, 6),
            "localization_max_coverage": round(loc_coverage, 6),
            "ood_distance": round(ood_distance, 4),
            "laplacian_var": round(lap_var, 4),
            "compression_tier": comp_tier_code,
            "label": label,
        })

    df = pd.DataFrame(records)
    out_csv = BACKEND_DIR / "data" / "real_world" / "features.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[Priority 0] Successfully saved {len(df)} samples to {out_csv} in {time.time() - t0:.2f}s")
    print(f"Summary:")
    print(f"  - Total rows: {len(df)}")
    print(f"  - Real count (0): {(df['label'] == 0).sum()}")
    print(f"  - Fake count (1): {(df['label'] == 1).sum()}")
    print(f"  - Columns: {list(df.columns)}")
    print(f"  - Null count:\n{df.isnull().sum()}")


if __name__ == "__main__":
    main()
