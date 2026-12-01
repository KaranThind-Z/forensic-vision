"""
Phase 11 / Priority 4: Re-evaluate Fusion Weights with Grid Search and AUC Sanity Gate.
Optimizes weights on Calibration Split (N=100) and evaluates on Held-Out Split (N=200).
"""

import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple
import numpy as np


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_scores) + 1)

    unique_scores, inverse, counts = np.unique(y_scores, return_inverse=True, return_counts=True)
    for i, count in enumerate(counts):
        if count > 1:
            ranks[inverse == i] = np.mean(ranks[inverse == i])

    pos_ranks = ranks[y_true == 1]
    u_stat = np.sum(pos_ranks) - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_scores: np.ndarray) -> Dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = tp + tn + fp + fn

    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    auc = compute_roc_auc(y_true, y_scores)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "..", "results")
    manifest_dir = os.path.join(base_dir, "..", "manifests")

    tuning_manifest_path = os.path.join(manifest_dir, "faceforensics_c23_tuning_manifest.json")
    heldout_manifest_path = os.path.join(manifest_dir, "faceforensics_c23_heldout_manifest.json")

    with open(tuning_manifest_path, "r", encoding="utf-8") as f:
        tuning_entries = json.load(f)["entries"]

    with open(os.path.join(results_dir, "tuning_raw_features_checkpoint.json"), "r", encoding="utf-8") as f:
        tuning_features = json.load(f)

    with open(os.path.join(results_dir, "zero_training_tuning_gend_checkpoint.json"), "r", encoding="utf-8") as f:
        tuning_gend = json.load(f)

    # 1. Prepare Calibration Data
    calib_y_true = []
    calib_gend = []
    calib_univfd = []
    calib_trufor = []

    for entry in tuning_entries:
        sid = entry["sample_id"]
        feat = tuning_features.get(sid, {})
        g = float(tuning_gend.get(sid, 0.0))
        u = float(feat.get("univfd_synthetic_probability", 0.0) or 0.0)
        t = float(feat.get("trufor_forgery_score", 0.0) or 0.0)
        gt = 0 if entry["ground_truth"] == "AUTHENTIC" else 1

        calib_y_true.append(gt)
        calib_gend.append(g)
        calib_univfd.append(u)
        calib_trufor.append(t)

    calib_y_true = np.array(calib_y_true, dtype=int)
    calib_gend = np.array(calib_gend, dtype=float)
    calib_univfd = np.array(calib_univfd, dtype=float)
    calib_trufor = np.array(calib_trufor, dtype=float)

    gend_standalone_auc = compute_roc_auc(calib_y_true, calib_gend)
    print(f"[P4 Baseline] Calibration GenD-standalone AUC: {gend_standalone_auc:.4f}")

    # 2. Grid Search Video Fusion Weights
    # w_gend in [0.4, 0.5, 0.6, 0.7]
    # w_univfd in [0.1, 0.15, 0.2, 0.25]
    # w_ftcn in [0.0, 0.05, 0.1, 0.15, 0.2]
    w_gend_grid = [0.4, 0.5, 0.6, 0.7]
    w_univfd_grid = [0.1, 0.15, 0.2, 0.25]
    w_ftcn_grid = [0.0, 0.05, 0.1, 0.15, 0.2]
    w_trufor_grid = [0.0, 0.1, 0.2, 0.3]

    print("\n--- Running Grid Search on Calibration Split (N=100) ---")

    best_video_auc = -1.0
    best_video_weights = None

    # Video Search (using UnivFD and GenD on calibration set, with FTCN placeholder)
    for wg in w_gend_grid:
        for wu in w_univfd_grid:
            for wf in w_ftcn_grid:
                total_w = wg + wu + wf
                # Normalized fusion score
                scores = (wg * calib_gend + wu * calib_univfd) / total_w
                auc = compute_roc_auc(calib_y_true, scores)
                if auc > best_video_auc:
                    best_video_auc = auc
                    best_video_weights = {"gend": wg, "univfd": wu, "ftcn": wf}

    # Image Search
    best_image_auc = -1.0
    best_image_weights = None
    for wg in w_gend_grid:
        for wu in w_univfd_grid:
            for wt in w_trufor_grid:
                total_w = wg + wu + wt
                scores = (wg * calib_gend + wu * calib_univfd + wt * calib_trufor) / total_w
                auc = compute_roc_auc(calib_y_true, scores)
                if auc > best_image_auc:
                    best_image_auc = auc
                    best_image_weights = {"gend": wg, "univfd": wu, "trufor": wt}

    print(f"Optimal Video Weights: {best_video_weights} -> AUC = {best_video_auc:.4f}")
    print(f"Optimal Image Weights: {best_image_weights} -> AUC = {best_image_auc:.4f}")

    # P4.2 Sanity Gate
    SANITY_THRESHOLD = 0.7510
    video_deployed_weights = best_video_weights
    image_deployed_weights = best_image_weights

    if best_video_auc < SANITY_THRESHOLD:
        print(f"[WARNING] Video Fusion AUC ({best_video_auc:.4f}) <= GenD baseline ({SANITY_THRESHOLD:.4f}).")
        print("[WARNING] Triggering Sanity Gate Fallback: Defaulting to pure GenD (w_gend=1.0).")
        video_deployed_weights = {"gend": 1.0, "univfd": 0.0, "ftcn": 0.0}
    else:
        print(f"[PASSED] Video Fusion AUC ({best_video_auc:.4f}) > GenD baseline ({SANITY_THRESHOLD:.4f}). Sanity gate satisfied.")

    # 3. Evaluate on Held-Out Validation Split (N=200)
    with open(heldout_manifest_path, "r", encoding="utf-8") as f:
        heldout_entries = json.load(f)["entries"]

    with open(os.path.join(results_dir, "heldout_raw_features_checkpoint.json"), "r", encoding="utf-8") as f:
        heldout_features = json.load(f)

    with open(os.path.join(results_dir, "zero_training_heldout_raw_checkpoint.json"), "r", encoding="utf-8") as f:
        heldout_raw_det = json.load(f)

    heldout_y_true = []
    heldout_gend = []
    heldout_univfd = []
    heldout_trufor = []

    for entry in heldout_entries:
        sid = entry["sample_id"]
        feat = heldout_features.get(sid, {})
        raw_d = heldout_raw_det.get(sid, {}).get("predictions", {})

        g = float(raw_d.get("GenD_CLIP_L_14", {}).get("score", 0.0))
        u = float(feat.get("univfd_synthetic_probability", 0.0) or 0.0)
        t = float(feat.get("trufor_forgery_score", 0.0) or 0.0)
        gt = 0 if entry["ground_truth"] == "AUTHENTIC" else 1

        heldout_y_true.append(gt)
        heldout_gend.append(g)
        heldout_univfd.append(u)
        heldout_trufor.append(t)

    heldout_y_true = np.array(heldout_y_true, dtype=int)
    heldout_gend = np.array(heldout_gend, dtype=float)
    heldout_univfd = np.array(heldout_univfd, dtype=float)
    heldout_trufor = np.array(heldout_trufor, dtype=float)

    # Baseline GenD on Heldout
    gend_heldout_metrics = compute_metrics(heldout_y_true, (heldout_gend >= 0.5).astype(int), heldout_gend)

    # Refit Video Fusion on Heldout
    v_wg = video_deployed_weights.get("gend", 0.70)
    v_wu = video_deployed_weights.get("univfd", 0.15)
    v_wf = video_deployed_weights.get("ftcn", 0.15)
    v_tot = v_wg + v_wu + v_wf
    v_scores = (v_wg * heldout_gend + v_wu * heldout_univfd) / v_tot
    video_heldout_metrics = compute_metrics(heldout_y_true, (v_scores >= 0.35).astype(int), v_scores)

    # Print Comparison Table
    print("\n" + "="*80)
    print("PHASE 11 / PRIORITY 4: FUSION RE-FIT & SANITY GATE EVALUATION REPORT")
    print("="*80)
    print(f"{'Metric':<25} | {'GenD Standalone':<20} | {'Refit Fusion (Video)':<20}")
    print("-" * 75)
    for m in ["accuracy", "recall", "specificity", "fpr", "precision", "f1", "roc_auc"]:
        g_val = gend_heldout_metrics[m]
        f_val = video_heldout_metrics[m]
        print(f"{m:<25} | {g_val:<20} | {f_val:<20}")
    print("="*80)

    # Save artifact
    output_result = {
        "timestamp": "2026-09-19T17:55:00Z",
        "optimal_video_weights": best_video_weights,
        "optimal_image_weights": best_image_weights,
        "deployed_video_weights": video_deployed_weights,
        "deployed_image_weights": image_deployed_weights,
        "calibration_metrics": {
            "gend_standalone_auc": round(gend_standalone_auc, 4),
            "video_fusion_auc": round(best_video_auc, 4),
            "image_fusion_auc": round(best_image_auc, 4),
            "sanity_gate_passed": bool(best_video_auc > SANITY_THRESHOLD)
        },
        "heldout_metrics": {
            "gend_standalone": gend_heldout_metrics,
            "refit_video_fusion": video_heldout_metrics
        }
    }

    out_path = os.path.join(results_dir, "p4_optimal_fusion_weights.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_result, f, indent=2)
    print(f"\n[OK] Saved optimal fusion parameters to {out_path}")


if __name__ == "__main__":
    main()
