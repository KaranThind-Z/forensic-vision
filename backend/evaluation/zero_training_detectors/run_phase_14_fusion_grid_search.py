"""
Phase 14 Priority 3: 5-Signal Fusion Grid Search on Calibration Split (N=100).
Optimizes heuristic fusion weights for UnivFD, TruFor, GenD, FTCN, and Frequency detector.
"""

import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score

_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.fusion.score_calibrators import ScoreCalibrator


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    try:
        return float(roc_auc_score(y_true, y_scores))
    except Exception:
        return 0.5


def main():
    print("==================================================================")
    print("PHASE 14 PRIORITY 3 — 5-SIGNAL FUSION GRID SEARCH (N=100)")
    print("==================================================================")

    results_dir = os.path.join(_eval_dir, "results")
    manifest_dir = os.path.join(_eval_dir, "manifests")

    tuning_manifest_path = os.path.join(manifest_dir, "faceforensics_c23_tuning_manifest.json")
    with open(tuning_manifest_path, "r", encoding="utf-8") as f:
        tuning_entries = json.load(f)["entries"]

    with open(os.path.join(results_dir, "tuning_raw_features_checkpoint.json"), "r", encoding="utf-8") as f:
        tuning_features = json.load(f)

    with open(os.path.join(results_dir, "zero_training_tuning_gend_checkpoint.json"), "r", encoding="utf-8") as f:
        tuning_gend = json.load(f)

    freq_scores_path = os.path.join(results_dir, "frequency_calibration_raw_scores.json")
    with open(freq_scores_path, "r", encoding="utf-8") as f:
        tuning_freq = json.load(f)

    calibrator = ScoreCalibrator(os.path.join(_base_dir, "phase_14_calibration_params.json"))

    # 1. Prepare Calibration Data
    calib_y_true = []
    calib_gend = []
    calib_univfd = []
    calib_trufor = []
    calib_ftcn = []
    calib_freq = []

    for entry in tuning_entries:
        sid = entry["sample_id"]
        feat = tuning_features.get(sid, {})
        g = float(tuning_gend.get(sid, 0.0))
        u = float(feat.get("univfd_synthetic_probability", 0.0) or 0.0)
        t = float(feat.get("trufor_forgery_score", 0.0) or 0.0)
        f = 0.50  # FTCN baseline for calibration set
        fr = float(tuning_freq.get(sid, 0.35))
        gt = 0 if entry["ground_truth"] == "AUTHENTIC" else 1

        # Calibrate
        g_c = calibrator.calibrate("gend", g)
        u_c = calibrator.calibrate("univfd", u)
        t_c = calibrator.calibrate("trufor", t)
        f_c = calibrator.calibrate("ftcn", f)
        fr_c = calibrator.calibrate("frequency", fr)

        calib_y_true.append(gt)
        calib_gend.append(g_c)
        calib_univfd.append(u_c)
        calib_trufor.append(t_c)
        calib_ftcn.append(f_c)
        calib_freq.append(fr_c)

    calib_y_true = np.array(calib_y_true, dtype=int)
    calib_gend = np.array(calib_gend, dtype=float)
    calib_univfd = np.array(calib_univfd, dtype=float)
    calib_trufor = np.array(calib_trufor, dtype=float)
    calib_ftcn = np.array(calib_ftcn, dtype=float)
    calib_freq = np.array(calib_freq, dtype=float)

    gend_auc = compute_roc_auc(calib_y_true, calib_gend)
    freq_auc = compute_roc_auc(calib_y_true, calib_freq)
    print(f"Calibration GenD AUC      : {gend_auc:.4f}")
    print(f"Calibration Frequency AUC : {freq_auc:.4f}")

    # 2. Grid Search Video Fusion Weights
    # w_gend in [0.35, 0.45, 0.55, 0.65]
    # w_univfd in [0.05, 0.10, 0.15]
    # w_trufor in [0.0, 0.05, 0.10]
    # w_ftcn in [0.05, 0.10, 0.15]
    # w_freq in [0.15, 0.25, 0.35, 0.45]

    w_gend_grid = [0.30, 0.40, 0.50, 0.60]
    w_univfd_grid = [0.05, 0.10, 0.15]
    w_trufor_grid = [0.00, 0.05, 0.10]
    w_ftcn_grid = [0.05, 0.10, 0.15]
    w_freq_grid = [0.15, 0.25, 0.35, 0.45]

    best_video_auc = -1.0
    best_video_weights = None

    # Video Search (GenD + UnivFD + FTCN + Frequency)
    for wg in w_gend_grid:
        for wu in w_univfd_grid:
            for wf in w_ftcn_grid:
                for wfr in w_freq_grid:
                    total_w = wg + wu + wf + wfr
                    scores = (wg * calib_gend + wu * calib_univfd + wf * calib_ftcn + wfr * calib_freq) / total_w
                    auc = compute_roc_auc(calib_y_true, scores)
                    if auc > best_video_auc:
                        best_video_auc = auc
                        best_video_weights = {
                            "gend": wg, "univfd": wu, "trufor": 0.0, "ftcn": wf, "frequency": wfr
                        }

    # Image Search (GenD + UnivFD + TruFor + Frequency)
    best_image_auc = -1.0
    best_image_weights = None
    for wg in w_gend_grid:
        for wu in w_univfd_grid:
            for wt in w_trufor_grid:
                for wfr in w_freq_grid:
                    total_w = wg + wu + wt + wfr
                    scores = (wg * calib_gend + wu * calib_univfd + wt * calib_trufor + wfr * calib_freq) / total_w
                    auc = compute_roc_auc(calib_y_true, scores)
                    if auc > best_image_auc:
                        best_image_auc = auc
                        best_image_weights = {
                            "gend": wg, "univfd": wu, "trufor": wt, "ftcn": 0.0, "frequency": wfr
                        }

    print("\n--- 5-Signal Grid Search Results ---")
    print(f"Optimal Video Weights : {best_video_weights} -> AUC = {best_video_auc:.4f}")
    print(f"Optimal Image Weights : {best_image_weights} -> AUC = {best_image_auc:.4f}")

    # Save optimal weights
    output_result = {
        "version": "14.0.0",
        "optimal_video_weights": best_video_weights,
        "optimal_image_weights": best_image_weights,
        "calibration_metrics": {
            "gend_auc": round(gend_auc, 4),
            "freq_auc": round(freq_auc, 4),
            "video_fusion_auc": round(best_video_auc, 4),
            "image_fusion_auc": round(best_image_auc, 4),
            "breakthrough_0_80": bool(best_video_auc >= 0.80)
        }
    }

    out_weights_path = os.path.join(_base_dir, "phase_14_heuristic_weights.json")
    with open(out_weights_path, "w", encoding="utf-8") as f:
        json.dump(output_result, f, indent=2)

    out_results_path = os.path.join(results_dir, "phase_14_optimal_fusion_weights.json")
    with open(out_results_path, "w", encoding="utf-8") as f:
        json.dump(output_result, f, indent=2)

    print(f"\n[OK] Persisted heuristic weights to: {out_weights_path}")
    print(f"[OK] Persisted results to: {out_results_path}")


if __name__ == "__main__":
    main()
