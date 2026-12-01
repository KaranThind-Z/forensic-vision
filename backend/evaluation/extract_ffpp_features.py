"""
Tier 2b Priority 0: Feature Extraction for 150 Domain-Mixed FF++ Videos.
Samples 75 real and 75 fake (15 from each of 5 families) FF++ C23 videos.
Ensures 100% actor-disjointness from Phase 41 diagnostic test set.
Extracts the 7 forensic features using the production pipeline.
Merges with 77 user samples to produce backend/data/real_world/combined_227_features.csv.
"""

import sys
import os
import json
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.global_forensics import GlobalForensicDetector
from app.models.ood_detector import CLIPOODDetector
from app.analyzers.local_forensic_analyzer import LocalForensicAnalyzer
from app.analyzers.content_analyzer import ContentAnalyzer
from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter


def get_test_actors():
    test_manifest_path = BACKEND_DIR / "evaluation" / "manifests" / "phase_42_test_manifest.json"
    with open(test_manifest_path, "r") as f:
        m = json.load(f)
    test_actors = set()
    for e in m["entries"]:
        if "actors" in e:
            for a in e["actors"]:
                test_actors.add(str(a))
        if "actor_id" in e and e["actor_id"] is not None:
            test_actors.add(str(e["actor_id"]))
    return test_actors


def sample_ffpp_videos(test_actors):
    ff_base = Path(r"D:\AutoCAD 2022\archive\FaceForensics++_C23")
    if not ff_base.exists():
        raise FileNotFoundError(f"FF++ base dir not found: {ff_base}")

    # 1. 75 Real videos from original/
    orig_vids = sorted(list((ff_base / "original").glob("*.mp4")))
    sampled_real = []
    for v in orig_vids:
        actor = v.stem
        if actor not in test_actors and actor.isdigit() and int(actor) < 500:
            sampled_real.append(v)
            if len(sampled_real) == 75:
                break

    # 2. 75 Fake videos across 5 families (15 each)
    fams = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
    sampled_fake = []
    for fam in fams:
        fam_dir = ff_base / fam
        if not fam_dir.exists():
            continue
        vids = sorted(list(fam_dir.glob("*.mp4")))
        count_this_fam = 0
        for v in vids:
            parts = v.stem.split("_")
            if all(p not in test_actors and p.isdigit() and int(p) < 500 for p in parts):
                sampled_fake.append((fam, v))
                count_this_fam += 1
                if count_this_fam == 15:
                    break

    assert len(sampled_real) == 75, f"Expected 75 real videos, got {len(sampled_real)}"
    assert len(sampled_fake) == 75, f"Expected 75 fake videos, got {len(sampled_fake)}"
    return sampled_real, sampled_fake


def main():
    print("==================================================================")
    print("   TIER 2b PRIORITY 0: DOMAIN-MIXED FF++ FEATURE EXTRACTION       ")
    print("==================================================================")

    test_actors = get_test_actors()
    print(f"Loaded {len(test_actors)} Phase 41 test actors to enforce disjointness.")

    sampled_real, sampled_fake = sample_ffpp_videos(test_actors)
    print(f"Sampled 75 real videos and 75 fake videos (Total 150).")

    # Intermediate cache to allow fast resuming
    cache_csv = BACKEND_DIR / "data" / "real_world" / "ffpp_150_features.csv"
    existing_records = {}
    if cache_csv.exists():
        existing_df = pd.read_csv(cache_csv)
        for _, row in existing_df.iterrows():
            existing_records[row["sample_id"]] = row.to_dict()
        print(f"Found {len(existing_records)} existing cached FF++ records.")

    all_targets = [("real", 0, "Camera_Original", p) for p in sampled_real] + \
                  [("fake", 1, fam, p) for fam, p in sampled_fake]

    print("Initializing forensic detectors...")
    gfd = GlobalForensicDetector()
    ood = CLIPOODDetector.get_instance()
    ca = ContentAnalyzer()
    lfa = LocalForensicAnalyzer()
    gend = GenDAdapter(device="cpu")
    print("All forensic models ready.")

    records = []
    t0 = time.time()

    for idx, (gt_str, label, fam, vpath) in enumerate(all_targets, 1):
        sample_id = f"ffpp_{fam.lower()}_{vpath.stem}"
        if sample_id in existing_records:
            records.append(existing_records[sample_id])
            continue

        # Extract frame 30 from video
        cap = cv2.VideoCapture(str(vpath))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None or frame.size == 0:
            raise RuntimeError(f"Failed to read frame 30 from {vpath}")

        # 1. Laplacian sharpness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # 2. Content & Localization
        dets, faces, weak = ca.analyze_image_content(frame, return_weak=True)
        objs, mask = ca.analyze_object_manipulation(frame, dets, faces)
        coverages = [float(getattr(o, "manipulation_coverage", 0.0)) for o in (objs or [])]
        loc_cov = float(max(coverages)) if coverages else 0.0

        # 3. UniVFD
        u_res = gfd.analyze(frame)
        univfd_score = float(u_res.synthetic_probability) if u_res else 0.5

        # 4. OOD
        ood_res = ood.evaluate_image(frame, gfd)
        ood_distance = float(ood_res.get("mahalanobis_distance", 0.0))

        # 5. GenD
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        gend_score = float(gend.predict_image(pil_img))

        # 6. TruFor
        l_res = lfa.analyze_local_forensics(frame, dets, faces, f"ffpp_{idx}")
        trufor_peak = float(l_res.max_manipulation_score) if (l_res and l_res.max_manipulation_score is not None) else 0.0

        # 7. Compression Tier: C23 video is MILD (1)
        comp_tier_code = 1

        rec = {
            "sample_id": sample_id,
            "univfd_score": round(univfd_score, 6),
            "gend_score": round(gend_score, 6),
            "trufor_peak": round(trufor_peak, 6),
            "localization_max_coverage": round(loc_cov, 6),
            "ood_distance": round(ood_distance, 4),
            "laplacian_var": round(lap_var, 4),
            "compression_tier": comp_tier_code,
            "label": label,
        }
        records.append(rec)

        if idx % 10 == 0 or idx == len(all_targets):
            # Save periodic progress
            pd.DataFrame(records).to_csv(cache_csv, index=False)
            elapsed = time.time() - t0
            print(f"[{idx:03d}/{len(all_targets)}] {sample_id:<32} | GT={gt_str.upper():<4} | UnivFD={univfd_score:.4f} | GenD={gend_score:.4f} | TruFor={trufor_peak:.4f} ({elapsed:.1f}s)")

    df_ffpp = pd.DataFrame(records)
    df_ffpp.to_csv(cache_csv, index=False)
    print(f"\nSaved 150 FF++ records to {cache_csv}")

    # Load 77 user samples
    user_csv = BACKEND_DIR / "data" / "real_world" / "features.csv"
    df_user = pd.read_csv(user_csv)
    print(f"Loaded {len(df_user)} user real-world samples.")

    # Merge into combined 227 samples
    df_combined = pd.concat([df_user, df_ffpp], ignore_index=True)
    combined_csv = BACKEND_DIR / "data" / "real_world" / "combined_227_features.csv"
    df_combined.to_csv(combined_csv, index=False)
    print(f"Successfully created combined dataset: {len(df_combined)} samples saved to {combined_csv}")
    print(f"  - Total Real (0): {(df_combined['label'] == 0).sum()} (35 user + 75 FF++)")
    print(f"  - Total Fake (1): {(df_combined['label'] == 1).sum()} (42 user + 75 FF++)")


if __name__ == "__main__":
    main()
