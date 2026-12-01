"""
Diagnose GenD 1.0000 spikes and test GenD confidence gating and compression gating.
"""

import os
import sys
import json
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.models.face_analyzer import InsightFaceAnalyzer
from app.services.quality_router import route_compression_profile


def main():
    manifest_path = "backend/evaluation/manifests/phase_41_diagnostic_manifest.json"
    scores_path = "backend/evaluation/results/phase_41_diagnostic_scores.csv"

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    scores_df = pd.read_csv(scores_path)
    sample_to_score = scores_df.set_index("sample_id").to_dict("index")

    face_analyzer = InsightFaceAnalyzer()
    face_analyzer.load_model()

    entries = manifest["entries"]
    records = []

    print(f"Extracting face and compression metrics for {len(entries)} samples...")

    for i, e in enumerate(entries):
        sid = e["sample_id"]
        fpath = e["file_path"]
        domain = e["domain"]
        gt = e["ground_truth"]
        label = e["label"]

        u_score = sample_to_score[sid]["univfd_score"]
        g_score = sample_to_score[sid]["gend_score"]

        # Run face detection
        img_bgr = cv2.imread(fpath)
        if img_bgr is None:
            max_face_conf = 0.0
            max_face_area_ratio = 0.0
            q_tier = "MILD"
            q_val = 85
        else:
            h, w = img_bgr.shape[:2]
            img_area = max(1, w * h)
            faces = face_analyzer.analyze_faces(img_bgr)
            if faces:
                max_face_conf = float(max(f.confidence for f in faces))
                max_face_area = max((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces)
                max_face_area_ratio = float(max_face_area / img_area)
            else:
                max_face_conf = 0.0
                max_face_area_ratio = 0.0

            from PIL import Image as PILImage
            pil_img = PILImage.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            q_tier, q_val, _ = route_compression_profile(pil_image=pil_img, filename=fpath)

        records.append({
            "sample_id": sid,
            "domain": domain,
            "ground_truth": gt,
            "label": label,
            "univfd_score": u_score,
            "gend_score": g_score,
            "max_face_conf": max_face_conf,
            "max_face_area_ratio": max_face_area_ratio,
            "compression_tier": q_tier,
            "estimated_q": q_val
        })

        if (i + 1) % 100 == 0 or (i + 1) == len(entries):
            print(f"[{i + 1}/{len(entries)}] processed.")

    df = pd.DataFrame(records)
    df.to_csv("backend/evaluation/results/phase_43_diagnostics_raw.csv", index=False)
    print("Saved phase_43_diagnostics_raw.csv")

    # Analyze RealWorld Photos
    rw = df[df["domain"] == "RealWorld_Photos"]
    print("\n" + "="*50)
    print("REAL WORLD PHOTOS DIAGNOSIS:")
    print("="*50)
    print("Spike samples (GenD >= 0.80):")
    spikes = rw[rw["gend_score"] >= 0.80]
    print(f"Total spikes: {len(spikes)} / {len(rw)}")
    for _, row in spikes.iterrows():
        print(f"  {row['sample_id']}: g={row['gend_score']:.3f}, u={row['univfd_score']:.3f}, face_conf={row['max_face_conf']:.3f}, face_area={row['max_face_area_ratio']:.4f}")

    print("\nNon-spike samples (GenD < 0.80):")
    non_spikes = rw[rw["gend_score"] < 0.80]
    print(f"Total non-spikes: {len(non_spikes)} / {len(rw)}")
    for _, row in non_spikes.head(5).iterrows():
        print(f"  {row['sample_id']}: g={row['gend_score']:.3f}, u={row['univfd_score']:.3f}, face_conf={row['max_face_conf']:.3f}, face_area={row['max_face_area_ratio']:.4f}")


if __name__ == "__main__":
    main()
