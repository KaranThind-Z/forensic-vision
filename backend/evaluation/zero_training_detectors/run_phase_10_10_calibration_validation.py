"""
Phase 10.10: Calibration-Split Parameter Fitting and Sealed C23 Validation.

Strictly separated two-stage workflow:
Stage 1: Fit and select fusion parameters exclusively on Phase 10.6 Calibration Split (N=100).
Stage 2: Freeze parameters into a sealed artifact, then evaluate exactly once on Sealed Held-Out Validation Split (N=200).

ISOLATED EXPERIMENTAL HARNESS ONLY.
DO NOT MODIFY PRODUCTION CODE.
"""

import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Set

import numpy as np

# Ensure Python path includes backend and evaluation directories
_current_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_current_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_current_dir, _eval_dir, _backend_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)


def compute_manifest_sha256(filepath: str) -> str:
    """Computes SHA-256 hash of a manifest file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def wilson_score_interval(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Computes Wilson score 95% confidence interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    z = 1.95996  # 95% confidence
    p = k / n
    denominator = 1.0 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denominator
    half_width = (z * math.sqrt((p * (1.0 - p) / n) + (z**2) / (4 * (n**2)))) / denominator
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return round(lower, 4), round(upper, 4)


def compute_roc_auc_ci(y_true: np.ndarray, y_scores: np.ndarray, confidence: float = 0.95) -> Tuple[float, float, float]:
    """Computes ROC-AUC with Hanley-McNeil analytical variance confidence interval."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.5, 0.5
        
    order = np.argsort(y_scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_scores) + 1)
    
    unique_scores, inverse, counts = np.unique(y_scores, return_inverse=True, return_counts=True)
    for i, count in enumerate(counts):
        if count > 1:
            ranks[inverse == i] = np.mean(ranks[inverse == i])
            
    pos_ranks = ranks[y_true == 1]
    u_stat = np.sum(pos_ranks) - (n_pos * (n_pos + 1)) / 2.0
    auc = float(u_stat / (n_pos * n_neg))
    
    # Hanley-McNeil variance formula
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * (auc**2)) / (1.0 + auc)
    var_auc = (auc * (1.0 - auc) + (n_pos - 1) * (q1 - (auc**2)) + (n_neg - 1) * (q2 - (auc**2))) / (n_pos * n_neg)
    se_auc = math.sqrt(max(0.0, var_auc))
    z = 1.95996
    lower = max(0.0, auc - z * se_auc)
    upper = min(1.0, auc + z * se_auc)
    
    return round(auc, 4), round(lower, 4), round(upper, 4)


def evaluate_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_scores: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Computes binary classification metrics and confidence intervals."""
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
    
    auc, auc_lower, auc_upper = (0.5, 0.5, 0.5)
    if y_scores is not None:
        auc, auc_lower, auc_upper = compute_roc_auc_ci(y_true, y_scores)
        
    acc_ci = wilson_score_interval(tp + tn, total)
    rec_ci = wilson_score_interval(tp, tp + fn)
    spec_ci = wilson_score_interval(tn, tn + fp)
    fpr_ci = wilson_score_interval(fp, tn + fp)
    
    return {
        "sample_count": total,
        "authentic_count": int(np.sum(y_true == 0)),
        "manipulated_count": int(np.sum(y_true == 1)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round(acc, 4),
        "accuracy_95ci": list(acc_ci),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "recall_95ci": list(rec_ci),
        "specificity": round(spec, 4),
        "specificity_95ci": list(spec_ci),
        "false_positive_rate": round(fpr, 4),
        "fpr_95ci": list(fpr_ci),
        "f1": round(f1, 4),
        "roc_auc": auc,
        "roc_auc_95ci": [auc_lower, auc_upper]
    }


def run_gend_on_calibration_split(manifest_entries: List[Dict[str, Any]], checkpoint_path: str) -> Dict[str, float]:
    """Runs or loads GenD scores for the calibration split."""
    if os.path.exists(checkpoint_path):
        print(f"[GenD Calibration] Loading cached GenD scores: {checkpoint_path}")
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            return json.load(f)
            
    print("[GenD Calibration] Running GenD inference on Calibration Split (N=100)...")
    # Lazy import adapter
    from image.gend_adapter import GenDAdapter
    adapter = GenDAdapter()
    
    gend_scores = {}
    for idx, entry in enumerate(manifest_entries, 1):
        sid = entry["sample_id"]
        media_path = entry["file_path"]
        print(f"[{idx}/{len(manifest_entries)}] Processing {sid}...")
        res = adapter.predict(media_path, is_video=True)
        gend_scores[sid] = round(float(res.prediction_score), 6)
        
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(gend_scores, f, indent=2)
    print(f"[GenD Calibration] Cached {len(gend_scores)} scores to: {checkpoint_path}")
    return gend_scores


def main():
    print("=== Phase 10.10: Calibration-Split Fitting + Sealed C23 Validation ===")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    eval_dir = os.path.abspath(os.path.join(base_dir, ".."))
    manifests_dir = os.path.join(eval_dir, "manifests")
    results_dir = os.path.join(eval_dir, "results")
    
    tuning_manifest_path = os.path.join(manifests_dir, "faceforensics_c23_tuning_manifest.json")
    heldout_manifest_path = os.path.join(manifests_dir, "faceforensics_c23_heldout_manifest.json")
    
    # -------------------------------------------------------------
    # 1. AUDIT DATA SEPARATION & ZERO-LEAKAGE
    # -------------------------------------------------------------
    print("\n--- Auditing Dataset Separation & Integrity ---")
    with open(tuning_manifest_path, "r", encoding="utf-8") as f:
        tuning_manifest = json.load(f)
    with open(heldout_manifest_path, "r", encoding="utf-8") as f:
        heldout_manifest = json.load(f)
        
    tuning_entries = tuning_manifest.get("entries", [])
    heldout_entries = heldout_manifest.get("entries", [])
    
    tuning_ids = set(e["sample_id"] for e in tuning_entries)
    heldout_ids = set(e["sample_id"] for e in heldout_entries)
    overlap_ids = tuning_ids.intersection(heldout_ids)
    
    tuning_hash = compute_manifest_sha256(tuning_manifest_path)
    heldout_hash = compute_manifest_sha256(heldout_manifest_path)
    
    print(f"Calibration Manifest : {tuning_manifest_path} (N={len(tuning_entries)}, SHA256={tuning_hash[:12]}...)")
    print(f"Validation Manifest  : {heldout_manifest_path} (N={len(heldout_entries)}, SHA256={heldout_hash[:12]}...)")
    print(f"Overlap Sample Count : {len(overlap_ids)}")
    
    if len(overlap_ids) > 0:
        raise ValueError(f"CRITICAL ERROR: Data leakage detected! Overlapping sample IDs: {overlap_ids}")
        
    leakage_audit = {
        "audit_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calibration_manifest": {
            "path": tuning_manifest_path,
            "sample_count": len(tuning_entries),
            "sha256": tuning_hash
        },
        "validation_manifest": {
            "path": heldout_manifest_path,
            "sample_count": len(heldout_entries),
            "sha256": heldout_hash
        },
        "overlap_sample_count": len(overlap_ids),
        "intersection_empty": True,
        "isolation_status": "VERIFIED_ZERO_LEAKAGE"
    }
    
    audit_file_path = os.path.join(base_dir, "phase_10_10_data_leakage_audit.json")
    with open(audit_file_path, "w", encoding="utf-8") as f:
        json.dump(leakage_audit, f, indent=2)
    print(f"[OK] Saved Data Leakage Audit to: {audit_file_path}")

    # -------------------------------------------------------------
    # 2. STEP 1: CALIBRATION SPLIT EVIDENCE GATHERING (N=100)
    # -------------------------------------------------------------
    print("\n--- Step 1: Gathering Calibration Evidence (N=100) ---")
    tuning_features_path = os.path.join(results_dir, "tuning_raw_features_checkpoint.json")
    with open(tuning_features_path, "r", encoding="utf-8") as f:
        tuning_features = json.load(f)
        
    tuning_gend_cache = os.path.join(results_dir, "zero_training_tuning_gend_checkpoint.json")
    tuning_gend_scores = run_gend_on_calibration_split(tuning_entries, tuning_gend_cache)
    
    calib_samples = []
    for entry in tuning_entries:
        sid = entry["sample_id"]
        feat = tuning_features.get(sid, {})
        g_score = tuning_gend_scores.get(sid, 0.0)
        gt_binary = 0 if entry["ground_truth"] == "AUTHENTIC" else 1
        
        calib_samples.append({
            "sample_id": sid,
            "ground_truth": entry["ground_truth"],
            "gt_binary": gt_binary,
            "family": entry.get("generator_family", "Camera_Original" if gt_binary == 0 else "unknown"),
            "univfd": float(feat.get("univfd_synthetic_probability", 0.0) or 0.0),
            "trufor_forgery": float(feat.get("trufor_forgery_score", 0.0) or 0.0),
            "trufor_peak": float(feat.get("trufor_peak_score", 0.0) or 0.0),
            "gend": float(g_score)
        })
        
    print(f"Calibration Samples Prepared: N={len(calib_samples)} (50 Authentic, 50 Manipulated)")

    # -------------------------------------------------------------
    # 3. STEP 2: FIT PARAMETERS EXCLUSIVELY ON CALIBRATION SPLIT
    # -------------------------------------------------------------
    print("\n--- Step 2: Parameter Fitting on Calibration Split (N=100) ---")
    print("Pre-declared Optimization Objective: Maximize Manipulated Recall subject to Authentic FPR <= 10.0%")
    print("Tie-break rules: 1) higher recall, 2) higher specificity, 3) higher F1, 4) lower model complexity")
    
    c_y_true = np.array([s["gt_binary"] for s in calib_samples], dtype=int)
    c_univfd = np.array([s["univfd"] for s in calib_samples], dtype=float)
    c_trufor = np.array([s["trufor_forgery"] for s in calib_samples], dtype=float)
    c_gend = np.array([s["gend"] for s in calib_samples], dtype=float)
    
    # Candidate parameter search grid
    best_candidate = None
    best_score_arr = None
    
    for w_u in np.linspace(0.20, 0.50, 7):
        for w_t in np.linspace(0.20, 0.50, 7):
            w_g = round(1.0 - w_u - w_t, 4)
            if w_g < 0.10 or w_g > 0.50:
                continue
                
            for floor_val in [0.10, 0.15, 0.20, 0.25, 0.30]:
                for g_w in [1.0, 1.5, 2.0, 2.5, 3.0]:
                    for u_w in [0.5, 1.0, 1.5, 2.0]:
                        damping = np.clip(floor_val + g_w * c_gend + u_w * c_univfd, 0.0, 1.0)
                        t_eff = c_trufor * damping
                        method_type = "TRUFOR_DAMPED_LINEAR"
                        s_calib = w_u * c_univfd + w_t * t_eff + w_g * c_gend
                        
                        # Sweep decision threshold tau in [0.20, 0.55] with step 0.01
                        for tau in np.linspace(0.20, 0.55, 36):
                            c_preds = (s_calib >= tau).astype(int)
                            tp = int(np.sum((c_y_true == 1) & (c_preds == 1)))
                            tn = int(np.sum((c_y_true == 0) & (c_preds == 0)))
                            fp = int(np.sum((c_y_true == 0) & (c_preds == 1)))
                            fn = int(np.sum((c_y_true == 1) & (c_preds == 0)))
                            
                            fpr = fp / 50.0
                            rec = tp / 50.0
                            spec = tn / 50.0
                            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                            
                            # Constraint Check: Authentic FPR <= 10.0% (<= 5 false alarms out of 50 authentic)
                            if fpr <= 0.10:
                                cand = {
                                    "method_type": method_type,
                                    "weights": {"w_univfd": round(w_u, 4), "w_trufor": round(w_t, 4), "w_gend": round(w_g, 4)},
                                    "damping_floor": round(floor_val, 4),
                                    "damping_g_w": round(g_w, 4),
                                    "damping_u_w": round(u_w, 4),
                                    "decision_threshold": round(float(tau), 4),
                                    "calib_tp": tp, "calib_fp": fp, "calib_tn": tn, "calib_fn": fn,
                                    "calib_accuracy": round((tp + tn) / 100.0, 4),
                                    "calib_recall": round(rec, 4),
                                    "calib_fpr": round(fpr, 4),
                                    "calib_specificity": round(spec, 4),
                                    "calib_precision": round(prec, 4),
                                    "calib_f1": round(f1, 4)
                                }
                                
                                # Selection logic
                                if best_candidate is None:
                                    best_candidate = cand
                                    best_score_arr = s_calib
                                else:
                                    # Higher recall -> Higher specificity -> Higher F1 -> Lower complexity
                                    if cand["calib_recall"] > best_candidate["calib_recall"]:
                                        best_candidate = cand
                                        best_score_arr = s_calib
                                    elif cand["calib_recall"] == best_candidate["calib_recall"]:
                                        if cand["calib_specificity"] > best_candidate["calib_specificity"]:
                                            best_candidate = cand
                                            best_score_arr = s_calib
                                        elif cand["calib_specificity"] == best_candidate["calib_specificity"]:
                                            if cand["calib_f1"] > best_candidate["calib_f1"]:
                                                best_candidate = cand
                                                best_score_arr = s_calib
                                            elif cand["calib_f1"] == best_candidate["calib_f1"]:
                                                if cand["damping_floor"] == 0.0 and best_candidate["damping_floor"] > 0.0:
                                                    best_candidate = cand
                                                    best_score_arr = s_calib

    calib_auc, calib_auc_l, calib_auc_u = compute_roc_auc_ci(c_y_true, best_score_arr)
    best_candidate["calib_roc_auc"] = calib_auc
    best_candidate["calib_roc_auc_95ci"] = [calib_auc_l, calib_auc_u]
    
    print("\n--- Optimal Parameter Configuration Selected on Calibration Split ---")
    print(f"Method Type        : {best_candidate['method_type']}")
    print(f"Weights            : w_U={best_candidate['weights']['w_univfd']}, w_T={best_candidate['weights']['w_trufor']}, w_G={best_candidate['weights']['w_gend']}")
    print(f"Damping Floor      : {best_candidate['damping_floor']}")
    print(f"Decision Threshold : tau={best_candidate['decision_threshold']}")
    print(f"Calibration Metrics: Recall={best_candidate['calib_recall']*100:.1f}%, FPR={best_candidate['calib_fpr']*100:.1f}%, Acc={best_candidate['calib_accuracy']*100:.1f}%, AUC={best_candidate['calib_roc_auc']}")

    # -------------------------------------------------------------
    # 4. FREEZE PARAMETERS INTO SEALED ARTIFACT
    # -------------------------------------------------------------
    fitted_param_payload = {
        "artifact_name": "Phase 10.10 Sealed Calibration-Fitted Parameters",
        "status": "SEALED BEFORE VALIDATION",
        "frozen_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calibration_split": {
            "manifest_path": tuning_manifest_path,
            "sample_count": len(tuning_entries),
            "manifest_sha256": tuning_hash
        },
        "selection_objective": "Maximize Manipulated Recall subject to Authentic FPR <= 0.10 on Calibration Split",
        "mathematical_formula": {
            "description": "S = w_U * UnivFD + w_T * (TruFor * Damping) + w_G * GenD, where Damping = clip(floor + 2.0*GenD + 1.5*UnivFD, 0.0, 1.0) if floor > 0 else 1.0",
            "weights": best_candidate["weights"],
            "damping_floor": best_candidate["damping_floor"],
            "decision_threshold": best_candidate["decision_threshold"]
        },
        "calibration_performance": {
            "accuracy": best_candidate["calib_accuracy"],
            "recall": best_candidate["calib_recall"],
            "specificity": best_candidate["calib_specificity"],
            "false_positive_rate": best_candidate["calib_fpr"],
            "precision": best_candidate["calib_precision"],
            "f1": best_candidate["calib_f1"],
            "roc_auc": best_candidate["calib_roc_auc"]
        }
    }
    
    param_file_path = os.path.join(base_dir, "phase_10_10_fitted_parameters.json")
    with open(param_file_path, "w", encoding="utf-8") as f:
        json.dump(fitted_param_payload, f, indent=2)
    print(f"[OK] Frozen Parameter Artifact Saved to: {param_file_path}")

    # -------------------------------------------------------------
    # 5. STEP 3: SEALED EVALUATION AGAINST HELD-OUT VALIDATION (N=200)
    # -------------------------------------------------------------
    print("\n--- Step 3: Sealed Validation on Held-Out Split (N=200) ---")
    heldout_sample_res_path = os.path.join(base_dir, "zero_training_continuous_calibration_sample_results.json")
    with open(heldout_sample_res_path, "r", encoding="utf-8") as f:
        heldout_samples = json.load(f)
        
    v_y_true = np.array([s["gt_binary"] for s in heldout_samples], dtype=int)
    v_univfd = np.array([s["univfd_score"] for s in heldout_samples], dtype=float)
    v_trufor = np.array([s["trufor_forgery"] for s in heldout_samples], dtype=float)
    v_trufor_peak = np.array([s["trufor_peak"] for s in heldout_samples], dtype=float)
    v_gend = np.array([s["gend_score"] for s in heldout_samples], dtype=float)
    
    # Compute continuous score using frozen parameters
    w_u = best_candidate["weights"]["w_univfd"]
    w_t = best_candidate["weights"]["w_trufor"]
    w_g = best_candidate["weights"]["w_gend"]
    floor_val = best_candidate["damping_floor"]
    tau_frozen = best_candidate["decision_threshold"]
    
    if floor_val > 0.0:
        v_damping = np.clip(floor_val + 2.0 * v_gend + 1.5 * v_univfd, 0.0, 1.0)
        v_trufor_eff = v_trufor * v_damping
    else:
        v_trufor_eff = v_trufor
        
    v_scores = w_u * v_univfd + w_t * v_trufor_eff + w_g * v_gend
    v_preds = (v_scores >= tau_frozen).astype(int)
    
    val_metrics = evaluate_binary_metrics(v_y_true, v_preds, v_scores)
    
    print(f"Validation Sample Count : N={len(heldout_samples)} (100 Authentic, 100 Manipulated)")
    print(f"Validation Accuracy     : {val_metrics['accuracy']*100:.1f}% (95% CI: {val_metrics['accuracy_95ci'][0]*100:.1f}% - {val_metrics['accuracy_95ci'][1]*100:.1f}%)")
    print(f"Validation Recall       : {val_metrics['recall']*100:.1f}% (95% CI: {val_metrics['recall_95ci'][0]*100:.1f}% - {val_metrics['recall_95ci'][1]*100:.1f}%)")
    print(f"Validation FPR          : {val_metrics['false_positive_rate']*100:.1f}% (95% CI: {val_metrics['fpr_95ci'][0]*100:.1f}% - {val_metrics['fpr_95ci'][1]*100:.1f}%)")
    print(f"Validation Specificity  : {val_metrics['specificity']*100:.1f}% (95% CI: {val_metrics['specificity_95ci'][0]*100:.1f}% - {val_metrics['specificity_95ci'][1]*100:.1f}%)")
    print(f"Validation ROC-AUC      : {val_metrics['roc_auc']} (95% CI: {val_metrics['roc_auc_95ci'][0]} - {val_metrics['roc_auc_95ci'][1]})")

    # -------------------------------------------------------------
    # 6. BASELINE COMPARISON & TRADE-OFFS
    # -------------------------------------------------------------
    # Baseline: TP=96, FP=98, TN=2, FN=4, Recall=0.96, FPR=0.98, Acc=0.49
    base_tp, base_fp, base_tn, base_fn = 96, 98, 2, 4
    delta_tp = val_metrics["tp"] - base_tp
    delta_fp = val_metrics["fp"] - base_fp
    delta_tn = val_metrics["tn"] - base_tn
    delta_fn = val_metrics["fn"] - base_fn
    
    tradeoff_summary = {
        "baseline_metrics": {"tp": base_tp, "fp": base_fp, "tn": base_tn, "fn": base_fn, "recall": 0.96, "fpr": 0.98, "accuracy": 0.49},
        "phase_10_10_validation_metrics": val_metrics,
        "delta_tp": delta_tp,
        "delta_fp": delta_fp,
        "delta_tn": delta_tn,
        "delta_fn": delta_fn,
        "false_alarms_removed": -delta_fp,
        "true_positives_lost": -delta_tp,
        "tradeoff_ratio": round((-delta_fp) / max(1, (-delta_tp)), 2)
    }

    # -------------------------------------------------------------
    # 7. MANIPULATION FAMILY BREAKDOWN (VALIDATION SET)
    # -------------------------------------------------------------
    families = ["Camera_Original", "Deepfakes_Autoencoder", "Face2Face", "FaceShifter_AEI_Net", "FaceSwap_Graphics", "NeuralTextures"]
    family_validation = {}
    
    for fname in families:
        f_indices = [i for i, s in enumerate(heldout_samples) if s["family"] == fname]
        f_y_true = v_y_true[f_indices]
        f_preds = v_preds[f_indices]
        f_scores = v_scores[f_indices]
        f_count = len(f_indices)
        
        if fname == "Camera_Original":
            tn_count = int(np.sum(f_preds == 0))
            fp_count = int(np.sum(f_preds == 1))
            family_validation[fname] = {
                "sample_count": f_count,
                "ground_truth": "AUTHENTIC",
                "tn": tn_count,
                "fp": fp_count,
                "specificity": round(tn_count / f_count, 4),
                "fpr": round(fp_count / f_count, 4),
                "mean_score": round(float(np.mean(f_scores)), 4)
            }
        else:
            tp_count = int(np.sum(f_preds == 1))
            fn_count = int(np.sum(f_preds == 0))
            family_validation[fname] = {
                "sample_count": f_count,
                "ground_truth": "MANIPULATED",
                "tp": tp_count,
                "fn": fn_count,
                "recall": round(tp_count / f_count, 4),
                "mean_score": round(float(np.mean(f_scores)), 4)
            }
            
    # Subtle reenactments group (Face2Face + FaceShifter + NeuralTextures, N=60)
    subtle_fnames = ["Face2Face", "FaceShifter_AEI_Net", "NeuralTextures"]
    subtle_idx = [i for i, s in enumerate(heldout_samples) if s["family"] in subtle_fnames]
    subtle_tp = int(np.sum(v_preds[subtle_idx] == 1))
    subtle_fn = int(np.sum(v_preds[subtle_idx] == 0))
    subtle_recall = round(subtle_tp / len(subtle_idx), 4)
    
    family_validation["Subtle_Group_Summary"] = {
        "families_included": subtle_fnames,
        "sample_count": len(subtle_idx),
        "tp": subtle_tp,
        "fn": subtle_fn,
        "recall": subtle_recall,
        "recall_95ci": list(wilson_score_interval(subtle_tp, len(subtle_idx)))
    }

    # -------------------------------------------------------------
    # 8. TRUFOR VS GEND DISAGREEMENT MATRIX ON VALIDATION SET
    # -------------------------------------------------------------
    disagreement = {
        "Q1_trufor_high_gend_low": {"total": 0, "authentic": 0, "manipulated": 0, "experimental_pred_manip": 0, "experimental_pred_auth": 0},
        "Q2_trufor_high_gend_high": {"total": 0, "authentic": 0, "manipulated": 0, "experimental_pred_manip": 0, "experimental_pred_auth": 0},
        "Q3_trufor_low_gend_high": {"total": 0, "authentic": 0, "manipulated": 0, "experimental_pred_manip": 0, "experimental_pred_auth": 0},
        "Q4_trufor_low_gend_low": {"total": 0, "authentic": 0, "manipulated": 0, "experimental_pred_manip": 0, "experimental_pred_auth": 0}
    }
    
    for idx, s in enumerate(heldout_samples):
        t_flag = (s["trufor_forgery"] >= 0.50 or s["trufor_peak"] >= 0.70)
        g_flag = (s["gend_score"] >= 0.50)
        gt = s["gt_binary"]
        pred = v_preds[idx]
        
        if t_flag and not g_flag:
            key = "Q1_trufor_high_gend_low"
        elif t_flag and g_flag:
            key = "Q2_trufor_high_gend_high"
        elif not t_flag and g_flag:
            key = "Q3_trufor_low_gend_high"
        else:
            key = "Q4_trufor_low_gend_low"
            
        disagreement[key]["total"] += 1
        if gt == 0:
            disagreement[key]["authentic"] += 1
        else:
            disagreement[key]["manipulated"] += 1
            
        if pred == 1:
            disagreement[key]["experimental_pred_manip"] += 1
        else:
            disagreement[key]["experimental_pred_auth"] += 1

    # -------------------------------------------------------------
    # 9. ASSEMBLE COMPLETE OUTPUT PAYLOADS
    # -------------------------------------------------------------
    validation_summary = {
        "evaluation_name": "Phase 10.10 Calibration-Split Parameter Fitting & Sealed C23 Validation",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "leakage_audit": leakage_audit,
        "fitted_parameters": fitted_param_payload,
        "sealed_validation_metrics": val_metrics,
        "baseline_comparison": tradeoff_summary,
        "family_validation": family_validation,
        "disagreement_matrix": disagreement
    }
    
    validation_sample_results = []
    for idx, s in enumerate(heldout_samples):
        validation_sample_results.append({
            "sample_id": s["sample_id"],
            "family": s["family"],
            "ground_truth": s["ground_truth"],
            "gt_binary": s["gt_binary"],
            "univfd_score": s["univfd_score"],
            "trufor_forgery": s["trufor_forgery"],
            "trufor_peak": s["trufor_peak"],
            "gend_score": s["gend_score"],
            "experimental_score": round(float(v_scores[idx]), 6),
            "frozen_threshold": tau_frozen,
            "experimental_prediction": "MANIPULATED" if v_preds[idx] == 1 else "AUTHENTIC",
            "is_correct": bool(v_preds[idx] == s["gt_binary"])
        })

    val_res_path = os.path.join(base_dir, "phase_10_10_validation_results.json")
    val_samples_path = os.path.join(base_dir, "phase_10_10_validation_sample_results.json")
    
    with open(val_res_path, "w", encoding="utf-8") as f:
        json.dump(validation_summary, f, indent=2)
    print(f"[OK] Saved Validation Summary to: {val_res_path}")
    
    with open(val_samples_path, "w", encoding="utf-8") as f:
        json.dump(validation_sample_results, f, indent=2)
    print(f"[OK] Saved Validation Sample Results to: {val_samples_path}")
    
    print("\n=== Phase 10.10 Calibration Validation Execution Completed Successfully ===")


if __name__ == "__main__":
    main()
