"""
Exports 11-dimensional feature matrices for calibration and heldout splits to CSV.
"""

import csv
import json
import os
import sys
import numpy as np

# Ensure path
_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.fusion.score_calibrators import ScoreCalibrator
from app.fusion.meta_features import extract_meta_feature_vector, FEATURE_NAMES


def build_features_for_split(
    manifest_path: str,
    raw_features_path: str,
    gend_checkpoint_path: str,
    calibrator: ScoreCalibrator,
    raw_detectors_checkpoint_path: str = None
) -> list:
    with open(manifest_path, "r", encoding="utf-8") as f:
        entries = json.load(f)["entries"]

    with open(raw_features_path, "r", encoding="utf-8") as f:
        raw_feats = json.load(f)

    gend_scores = {}
    if os.path.exists(gend_checkpoint_path):
        with open(gend_checkpoint_path, "r", encoding="utf-8") as f:
            gend_scores = json.load(f)

    raw_dets = {}
    if raw_detectors_checkpoint_path and os.path.exists(raw_detectors_checkpoint_path):
        with open(raw_detectors_checkpoint_path, "r", encoding="utf-8") as f:
            raw_dets = json.load(f)

    rows = []
    for entry in entries:
        sid = entry["sample_id"]
        feat = raw_feats.get(sid, {})
        gt_binary = 0 if entry["ground_truth"] == "AUTHENTIC" else 1

        # Detector scores
        g_score = float(gend_scores.get(sid, 0.0)) if gend_scores else float(raw_dets.get(sid, {}).get("predictions", {}).get("GenD_CLIP_L_14", {}).get("score", 0.0))
        u_score = float(feat.get("univfd_synthetic_probability", 0.0) or 0.0)
        t_score = float(feat.get("trufor_forgery_score", 0.0) or 0.0)

        # FTCN score
        f_raw = raw_dets.get(sid, {}).get("predictions", {}).get("FTCN", {}).get("score")
        if f_raw is not None:
            # Check if raw collapsed
            from evaluation.zero_training_detectors.video.ftcn_adapter import calibrate_ftcn_score
            f_score = calibrate_ftcn_score(float(f_raw))
        else:
            f_score = 0.5

        is_vid = (entry["media_type"].lower() == "video")
        face_cnt = int(feat.get("face_count", 1) or 1)
        crf_val = 23.0  # C23 standard

        vec = extract_meta_feature_vector(
            gend_score=g_score,
            univfd_score=u_score,
            trufor_score=t_score,
            ftcn_score=f_score,
            mouth_scores=None,
            eye_scores=None,
            crf=crf_val,
            is_video=is_vid,
            router_tier="HEAVY" if is_vid else "MILD",
            face_count=face_cnt,
            calibrator=calibrator
        )

        row_dict = {
            "sample_id": sid,
            "label": gt_binary,
            "ground_truth": entry["ground_truth"],
            "generator_family": entry.get("generator_family", "unknown")
        }
        for name, val in zip(FEATURE_NAMES, vec):
            row_dict[name] = round(float(val), 5)
        rows.append(row_dict)

    return rows


def main():
    results_dir = os.path.join(_base_dir, "..", "results")
    manifest_dir = os.path.join(_base_dir, "..", "manifests")

    calibrator = ScoreCalibrator()

    # 1. Calibration Split Features (N=100)
    tuning_manifest = os.path.join(manifest_dir, "faceforensics_c23_tuning_manifest.json")
    tuning_features = os.path.join(results_dir, "tuning_raw_features_checkpoint.json")
    tuning_gend = os.path.join(results_dir, "zero_training_tuning_gend_checkpoint.json")
    tuning_rows = build_features_for_split(tuning_manifest, tuning_features, tuning_gend, calibrator)

    csv_out_path = os.path.join(_base_dir, "phase_12_manifest_features.csv")
    fieldnames = ["sample_id", "label", "ground_truth", "generator_family"] + FEATURE_NAMES

    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in tuning_rows:
            writer.writerow(r)

    print(f"[OK] Exported {len(tuning_rows)} calibration feature vectors to: {csv_out_path}")


if __name__ == "__main__":
    main()
