"""
Phase 10.8: Isolated GenD Augmented Evidence Fusion Experiment.

Evaluates whether the pretrained zero-training GenD detector (CLIP ViT-L/14) provides
complementary global evidence alongside frozen UnivFD, TruFor, temporal, and spatial signals
on the complete FaceForensics++ C23 Held-Out dataset (N=200).

ISOLATED EXPERIMENTAL HARNESS ONLY.
DO NOT MODIFY PRODUCTION CODE.
"""

import json
import math
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_scores: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Computes binary classification metrics from pure numpy."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    roc_auc = None
    if y_scores is not None and len(np.unique(y_true)) == 2:
        try:
            pos_scores = y_scores[y_true == 1]
            neg_scores = y_scores[y_true == 0]
            n_pos = len(pos_scores)
            n_neg = len(neg_scores)
            
            all_scores = np.concatenate([pos_scores, neg_scores])
            all_labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
            order = np.argsort(all_scores)
            ranks = np.empty_like(order, dtype=float)
            ranks[order] = np.arange(1, len(all_scores) + 1)
            
            # Handle ties
            unique_scores, inverse, counts = np.unique(all_scores, return_inverse=True, return_counts=True)
            for i, count in enumerate(counts):
                if count > 1:
                    ranks[inverse == i] = np.mean(ranks[inverse == i])
                    
            r_pos = np.sum(ranks[:n_pos])
            u_stat = r_pos - (n_pos * (n_pos + 1)) / 2.0
            roc_auc = float(u_stat / (n_pos * n_neg))
        except Exception:
            roc_auc = None

    return {
        "sample_count": total,
        "authentic_count": int(np.sum(y_true == 0)),
        "manipulated_count": int(np.sum(y_true == 1)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
    }


def compute_pearson_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Computes Pearson r and Spearman rho between two continuous arrays."""
    # Pearson
    vx = x - np.mean(x)
    vy = y - np.mean(y)
    denom = np.sqrt(np.sum(vx**2) * np.sum(vy**2))
    r = float(np.sum(vx * vy) / denom) if denom > 1e-12 else 0.0
    
    # Spearman
    def rank_array(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(arr), dtype=float)
        unique_vals, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
        for i, count in enumerate(counts):
            if count > 1:
                ranks[inverse == i] = np.mean(ranks[inverse == i])
        return ranks
    
    rx = rank_array(x)
    ry = rank_array(y)
    vrx = rx - np.mean(rx)
    vry = ry - np.mean(ry)
    denom_r = np.sqrt(np.sum(vrx**2) * np.sum(vry**2))
    rho = float(np.sum(vrx * vry) / denom_r) if denom_r > 1e-12 else 0.0
    
    return round(r, 4), round(rho, 4)


def compute_distribution_stats(scores: List[float]) -> Dict[str, Any]:
    """Computes distribution summary statistics."""
    if not scores:
        return {}
    arr = np.array(scores, dtype=float)
    return {
        "count": len(arr),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6)
    }


def main():
    print("=== Phase 10.8: Isolated GenD Augmented Fusion Experiment ===")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "..", "results")
    
    baseline_path = os.path.join(results_dir, "heldout_raw_features_checkpoint.json")
    gend_results_path = os.path.join(results_dir, "zero_training_heldout_c23_results.json")
    
    print(f"Loading baseline features: {baseline_path}")
    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline_data = json.load(f)
        
    print(f"Loading GenD held-out results: {gend_results_path}")
    with open(gend_results_path, "r", encoding="utf-8") as f:
        gend_raw_data = json.load(f)
        
    # Build sample dictionary
    gend_by_sample = {}
    for sample in gend_raw_data.get("raw_samples", []):
        sid = sample["sample_id"]
        gend_by_sample[sid] = sample["predictions"]["GenD_CLIP_L_14"]["score"]
        
    print(f"Aligned samples: {len(baseline_data)} baseline, {len(gend_by_sample)} GenD")
    
    samples = []
    for sid, b_entry in baseline_data.items():
        gend_score = gend_by_sample.get(sid, 0.0)
        gt_str = b_entry["ground_truth"]
        gt_binary = 1 if gt_str == "MANIPULATED" else 0
        family = b_entry.get("generator_family", "Camera_Original" if gt_binary == 0 else "unknown")
        
        univfd = b_entry.get("univfd_synthetic_probability", 0.0) or 0.0
        trufor_forgery = b_entry.get("trufor_forgery_score", 0.0) or 0.0
        trufor_peak = b_entry.get("trufor_peak_score", 0.0) or 0.0
        overlap = b_entry.get("max_spatial_overlap", 0.0) or 0.0
        is_persistent = bool(b_entry.get("is_persistent", False))
        susp_pct = b_entry.get("suspicious_frame_pct", 0.0) or 0.0
        b_verdict = b_entry.get("baseline_verdict", "INDETERMINATE")
        
        samples.append({
            "sample_id": sid,
            "ground_truth": gt_str,
            "gt_binary": gt_binary,
            "family": family,
            "univfd": univfd,
            "trufor_forgery": trufor_forgery,
            "trufor_peak": trufor_peak,
            "overlap": overlap,
            "is_persistent": is_persistent,
            "susp_pct": susp_pct,
            "baseline_verdict": b_verdict,
            "gend_score": gend_score
        })
        
    y_true = np.array([s["gt_binary"] for s in samples], dtype=int)
    
    # -------------------------------------------------------------
    # 1. EVALUATE CONFIG A: FROZEN PRODUCTION BASELINE
    # -------------------------------------------------------------
    # In frozen baseline: LIKELY_MANIPULATED/LIKELY_AI_GENERATED -> 1, LIKELY_AUTHENTIC -> 0, INDETERMINATE -> 1 (conservative forensic fail-safe) or 0
    # Let's record both standard binary mapping (where any flagged anomaly = 1) and continuous composite score
    baseline_preds = []
    baseline_composite_scores = []
    for s in samples:
        # Standard frozen baseline decision mapping
        v = s["baseline_verdict"]
        pred = 1 if v in ["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"] else 0
        baseline_preds.append(pred)
        # Continuous composite: max of UnivFD and TruFor Forgery
        c_score = max(s["univfd"], s["trufor_forgery"])
        baseline_composite_scores.append(c_score)
        
    baseline_preds = np.array(baseline_preds, dtype=int)
    baseline_composite_scores = np.array(baseline_composite_scores, dtype=float)
    metrics_config_a = compute_binary_metrics(y_true, baseline_preds, baseline_composite_scores)
    
    # -------------------------------------------------------------
    # 2. EVALUATE CONFIG B: GEND AS INDEPENDENT FEATURE / MULTI-FEATURE COMPOSITE
    # -------------------------------------------------------------
    # GenD Standalone at official default threshold 0.50
    gend_scores = np.array([s["gend_score"] for s in samples], dtype=float)
    gend_preds = (gend_scores >= 0.50).astype(int)
    metrics_gend_standalone = compute_binary_metrics(y_true, gend_preds, gend_scores)
    
    # Multi-feature composite score: Balanced fusion of UnivFD (0.35), TruFor (0.35), GenD (0.30)
    composite_scores_b = []
    for s in samples:
        comp = 0.35 * s["univfd"] + 0.35 * s["trufor_forgery"] + 0.30 * s["gend_score"]
        composite_scores_b.append(comp)
    composite_scores_b = np.array(composite_scores_b, dtype=float)
    # Threshold at 0.50
    preds_b = (composite_scores_b >= 0.50).astype(int)
    metrics_config_b = compute_binary_metrics(y_true, preds_b, composite_scores_b)
    
    # -------------------------------------------------------------
    # 3. EVALUATE CONFIG C: EXPERIMENTAL GEND CORROBORATION / GATING
    # -------------------------------------------------------------
    # Experimental Decision Rules:
    # Rule 1: High GenD (>= 0.50) -> LIKELY_MANIPULATED (GenD has 0% FPR on C23, so high GenD is extremely high precision).
    # Rule 2: High UnivFD (>= 0.65) -> LIKELY_AI_GENERATED.
    # Rule 3: Corroborated Local Tampering:
    #         TruFor peak >= 0.70 AND TruFor forgery >= 0.60 AND overlap >= 30% AND persistent.
    # Rule 4: GenD Corroborated Moderate Tampering:
    #         TruFor peak >= 0.65 AND GenD score >= 0.10 AND overlap >= 15% AND persistent -> LIKELY_MANIPULATED.
    # Rule 5: Compression Artifact Suppression (The TruFor False-Alarm Filter):
    #         If TruFor flags elevated peak (>= 0.65) BUT:
    #            GenD < 0.05 AND UnivFD < 0.35 AND TruFor forgery < 0.60,
    #         then the TruFor local peak is classified as UNCORROBORATED COMPRESSION NOISE -> LIKELY_AUTHENTIC.
    # Rule 6: Default Authentic:
    #         GenD < 0.10 AND UnivFD < 0.35 AND TruFor forgery < 0.45 -> LIKELY_AUTHENTIC.
    
    config_c_verdicts = []
    config_c_preds = []
    config_c_scores = []
    
    for s in samples:
        g = s["gend_score"]
        u = s["univfd"]
        l_peak = s["trufor_peak"]
        f_score = s["trufor_forgery"]
        overlap = s["overlap"]
        persistent = s["is_persistent"]
        
        # Continuous score for ROC-AUC
        # Weighted combination emphasizing GenD corroboration
        continuous_score = max(g, 0.4 * u + 0.3 * f_score + 0.3 * g)
        config_c_scores.append(continuous_score)
        
        # Decision logic
        if g >= 0.50:
            verdict = "LIKELY_MANIPULATED"
            pred = 1
        elif u >= 0.65:
            verdict = "LIKELY_AI_GENERATED"
            pred = 1
        elif l_peak >= 0.70 and f_score >= 0.60 and overlap >= 30.0 and persistent:
            verdict = "LIKELY_MANIPULATED"
            pred = 1
        elif l_peak >= 0.65 and g >= 0.10 and overlap >= 15.0 and persistent:
            verdict = "LIKELY_MANIPULATED"
            pred = 1
        elif g < 0.05 and u < 0.35 and f_score < 0.60:
            # Compression false positive suppression!
            verdict = "LIKELY_AUTHENTIC"
            pred = 0
        elif g < 0.10 and u < 0.35 and f_score < 0.45:
            verdict = "LIKELY_AUTHENTIC"
            pred = 0
        else:
            verdict = "INDETERMINATE"
            # Indeterminate evaluated conservatively as authentic if lower risk
            pred = 0 if (g < 0.15 and u < 0.45) else 1
            
        config_c_verdicts.append(verdict)
        config_c_preds.append(pred)
        
    config_c_preds = np.array(config_c_preds, dtype=int)
    config_c_scores = np.array(config_c_scores, dtype=float)
    metrics_config_c = compute_binary_metrics(y_true, config_c_preds, config_c_scores)
    
    # -------------------------------------------------------------
    # 4. TRUFOR FALSE-POSITIVE SUPPRESSION DETAILED ANALYSIS
    # -------------------------------------------------------------
    # Examine the 100 Authentic samples (gt_binary == 0)
    authentic_samples = [s for s in samples if s["gt_binary"] == 0]
    trufor_fp_records = []
    
    for s in authentic_samples:
        # TruFor indicates manipulation if peak >= 0.65 or forgery >= 0.50
        trufor_flagged = (s["trufor_peak"] >= 0.65 or s["trufor_forgery"] >= 0.50)
        baseline_v = s["baseline_verdict"]
        # Find index
        idx = [i for i, item in enumerate(samples) if item["sample_id"] == s["sample_id"]][0]
        c_verdict = config_c_verdicts[idx]
        
        if trufor_flagged or baseline_v in ["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"]:
            suppressed = (c_verdict == "LIKELY_AUTHENTIC")
            trufor_fp_records.append({
                "sample_id": s["sample_id"],
                "trufor_peak": s["trufor_peak"],
                "trufor_forgery": s["trufor_forgery"],
                "univfd_score": s["univfd"],
                "gend_score": s["gend_score"],
                "overlap_pct": s["overlap"],
                "temporal_persistent": s["is_persistent"],
                "baseline_verdict": baseline_v,
                "experimental_verdict": c_verdict,
                "is_suppressed": suppressed
            })
            
    total_authentic = len(authentic_samples)
    baseline_authentic_fp = sum(1 for s in authentic_samples if s["baseline_verdict"] in ["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"])
    config_c_authentic_fp = int(metrics_config_c["fp"])
    suppressed_count = sum(1 for r in trufor_fp_records if r["is_suppressed"])
    
    # Check if any authentic sample was falsely turned into manipulated by GenD
    gend_induced_fp = [s["sample_id"] for s in authentic_samples if s["gend_score"] >= 0.50]
    
    # Check if any genuine manipulated sample was suppressed
    manipulated_samples = [s for s in samples if s["gt_binary"] == 1]
    suppressed_true_positives = []
    for s in manipulated_samples:
        idx = [i for i, item in enumerate(samples) if item["sample_id"] == s["sample_id"]][0]
        b_flag = s["baseline_verdict"] in ["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"]
        c_flag = config_c_preds[idx] == 1
        if b_flag and not c_flag:
            suppressed_true_positives.append({
                "sample_id": s["sample_id"],
                "family": s["family"],
                "baseline_verdict": s["baseline_verdict"],
                "experimental_verdict": config_c_verdicts[idx],
                "trufor_forgery": s["trufor_forgery"],
                "univfd": s["univfd"],
                "gend_score": s["gend_score"]
            })
            
    # -------------------------------------------------------------
    # 5. TRUFOR VS GEND DISAGREEMENT MATRIX
    # -------------------------------------------------------------
    # 4 Quadrants:
    # Q1: TruFor Manipulated (>=0.50), GenD Authentic (<0.50)
    # Q2: TruFor Manipulated (>=0.50), GenD Manipulated (>=0.50)
    # Q3: TruFor Authentic (<0.50), GenD Manipulated (>=0.50)
    # Q4: TruFor Authentic (<0.50), GenD Authentic (<0.50)
    
    disagreement_matrix = {
        "Q1_trufor_manip_gend_auth": {"total": 0, "authentic_count": 0, "manipulated_count": 0},
        "Q2_trufor_manip_gend_manip": {"total": 0, "authentic_count": 0, "manipulated_count": 0},
        "Q3_trufor_auth_gend_manip": {"total": 0, "authentic_count": 0, "manipulated_count": 0},
        "Q4_trufor_auth_gend_auth": {"total": 0, "authentic_count": 0, "manipulated_count": 0}
    }
    
    for s in samples:
        t_flag = (s["trufor_forgery"] >= 0.50 or s["trufor_peak"] >= 0.70)
        g_flag = (s["gend_score"] >= 0.50)
        gt = s["gt_binary"]
        
        if t_flag and not g_flag:
            key = "Q1_trufor_manip_gend_auth"
        elif t_flag and g_flag:
            key = "Q2_trufor_manip_gend_manip"
        elif not t_flag and g_flag:
            key = "Q3_trufor_auth_gend_manip"
        else:
            key = "Q4_trufor_auth_gend_auth"
            
        disagreement_matrix[key]["total"] += 1
        if gt == 0:
            disagreement_matrix[key]["authentic_count"] += 1
        else:
            disagreement_matrix[key]["manipulated_count"] += 1

    # -------------------------------------------------------------
    # 6. UNIVFD VS GEND CORRELATION ANALYSIS
    # -------------------------------------------------------------
    univfd_all = np.array([s["univfd"] for s in samples], dtype=float)
    gend_all = np.array([s["gend_score"] for s in samples], dtype=float)
    r_all, rho_all = compute_pearson_spearman(univfd_all, gend_all)
    
    univfd_auth = np.array([s["univfd"] for s in authentic_samples], dtype=float)
    gend_auth = np.array([s["gend_score"] for s in authentic_samples], dtype=float)
    r_auth, rho_auth = compute_pearson_spearman(univfd_auth, gend_auth)
    
    univfd_manip = np.array([s["univfd"] for s in manipulated_samples], dtype=float)
    gend_manip = np.array([s["gend_score"] for s in manipulated_samples], dtype=float)
    r_manip, rho_manip = compute_pearson_spearman(univfd_manip, gend_manip)

    # -------------------------------------------------------------
    # 7. FAMILY-LEVEL PERFORMANCE BREAKDOWN
    # -------------------------------------------------------------
    family_names = ["Camera_Original", "Deepfakes_Autoencoder", "Face2Face", "FaceShifter_AEI_Net", "FaceSwap_Graphics", "NeuralTextures"]
    family_breakdown = {}
    
    for fname in family_names:
        f_samples = [s for s in samples if s["family"] == fname]
        f_indices = [i for i, s in enumerate(samples) if s["family"] == fname]
        f_y_true = y_true[f_indices]
        
        f_base_preds = baseline_preds[f_indices]
        f_gend_preds = gend_preds[f_indices]
        f_conf_c_preds = config_c_preds[f_indices]
        
        f_gend_scores = [s["gend_score"] for s in f_samples]
        f_base_scores = [baseline_composite_scores[i] for i in f_indices]
        f_conf_c_scores = [config_c_scores[i] for i in f_indices]
        
        gt_label = "AUTHENTIC" if fname == "Camera_Original" else "MANIPULATED"
        
        if gt_label == "AUTHENTIC":
            base_rate = sum(1 for p in f_base_preds if p == 0) / len(f_samples)
            gend_rate = sum(1 for p in f_gend_preds if p == 0) / len(f_samples)
            conf_c_rate = sum(1 for p in f_conf_c_preds if p == 0) / len(f_samples)
        else:
            base_rate = sum(1 for p in f_base_preds if p == 1) / len(f_samples)
            gend_rate = sum(1 for p in f_gend_preds if p == 1) / len(f_samples)
            conf_c_rate = sum(1 for p in f_conf_c_preds if p == 1) / len(f_samples)
            
        family_breakdown[fname] = {
            "sample_count": len(f_samples),
            "ground_truth": gt_label,
            "baseline_accuracy": round(base_rate, 4),
            "gend_standalone_accuracy": round(gend_rate, 4),
            "config_c_accuracy": round(conf_c_rate, 4),
            "mean_gend_score": round(float(np.mean(f_gend_scores)), 6),
            "mean_baseline_score": round(float(np.mean(f_base_scores)), 6),
            "mean_config_c_score": round(float(np.mean(f_conf_c_scores)), 6),
            "gend_distribution": compute_distribution_stats(f_gend_scores)
        }

    # -------------------------------------------------------------
    # 8. PREPARE OUTPUT PAYLOADS
    # -------------------------------------------------------------
    confusion_matrices = {
        "config_a_frozen_baseline": {
            "tp": metrics_config_a["tp"],
            "tn": metrics_config_a["tn"],
            "fp": metrics_config_a["fp"],
            "fn": metrics_config_a["fn"]
        },
        "gend_standalone": {
            "tp": metrics_gend_standalone["tp"],
            "tn": metrics_gend_standalone["tn"],
            "fp": metrics_gend_standalone["fp"],
            "fn": metrics_gend_standalone["fn"]
        },
        "config_b_independent_composite": {
            "tp": metrics_config_b["tp"],
            "tn": metrics_config_b["tn"],
            "fp": metrics_config_b["fp"],
            "fn": metrics_config_b["fn"]
        },
        "config_c_gend_corroborated_gating": {
            "tp": metrics_config_c["tp"],
            "tn": metrics_config_c["tn"],
            "fp": metrics_config_c["fp"],
            "fn": metrics_config_c["fn"]
        }
    }
    
    experiment_summary = {
        "experiment_name": "Phase 10.8: Isolated GenD Augmented Fusion Experiment",
        "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_samples": len(samples),
        "authentic_count": int(np.sum(y_true == 0)),
        "manipulated_count": int(np.sum(y_true == 1)),
        "configurations": {
            "config_a_frozen_baseline": metrics_config_a,
            "gend_standalone_default_threshold": metrics_gend_standalone,
            "config_b_independent_composite": metrics_config_b,
            "config_c_gend_corroborated_gating": metrics_config_c
        },
        "authentic_c23_fp_analysis": {
            "total_authentic_samples": total_authentic,
            "baseline_false_positives": baseline_authentic_fp,
            "baseline_fpr": round(baseline_authentic_fp / total_authentic, 4),
            "config_c_false_positives": config_c_authentic_fp,
            "config_c_fpr": round(config_c_authentic_fp / total_authentic, 4),
            "total_trufor_flagged_authentic": len(trufor_fp_records),
            "trufor_fp_suppressed_by_gend": suppressed_count,
            "suppression_rate": round(suppressed_count / len(trufor_fp_records), 4) if trufor_fp_records else 1.0,
            "gend_induced_false_positives": len(gend_induced_fp),
            "suppressed_true_positives_count": len(suppressed_true_positives)
        },
        "disagreement_matrix": disagreement_matrix,
        "univfd_gend_correlation": {
            "all_samples": {"pearson_r": r_all, "spearman_rho": rho_all},
            "authentic_samples": {"pearson_r": r_auth, "spearman_rho": rho_auth},
            "manipulated_samples": {"pearson_r": r_manip, "spearman_rho": rho_manip}
        },
        "family_breakdown": family_breakdown
    }
    
    sample_results = []
    for idx, s in enumerate(samples):
        sample_results.append({
            "sample_id": s["sample_id"],
            "family": s["family"],
            "ground_truth": s["ground_truth"],
            "gt_binary": s["gt_binary"],
            "univfd_score": s["univfd"],
            "trufor_peak": s["trufor_peak"],
            "trufor_forgery": s["trufor_forgery"],
            "gend_score": s["gend_score"],
            "baseline_verdict": s["baseline_verdict"],
            "baseline_pred": int(baseline_preds[idx]),
            "config_c_verdict": config_c_verdicts[idx],
            "config_c_pred": int(config_c_preds[idx]),
            "config_c_score": round(float(config_c_scores[idx]), 6)
        })

    # Write JSON files to evaluation/zero_training_detectors/
    exp_json_path = os.path.join(base_dir, "zero_training_gend_fusion_experiment.json")
    cm_json_path = os.path.join(base_dir, "zero_training_gend_confusion_matrix.json")
    sample_json_path = os.path.join(base_dir, "zero_training_gend_sample_results.json")
    
    with open(exp_json_path, "w", encoding="utf-8") as f:
        json.dump(experiment_summary, f, indent=2)
    print(f"[OK] Saved summary to: {exp_json_path}")
    
    with open(cm_json_path, "w", encoding="utf-8") as f:
        json.dump(confusion_matrices, f, indent=2)
    print(f"[OK] Saved confusion matrices to: {cm_json_path}")
    
    with open(sample_json_path, "w", encoding="utf-8") as f:
        json.dump(sample_results, f, indent=2)
    print(f"[OK] Saved sample results to: {sample_json_path}")
    
    print("\n--- Summary of Results ---")
    print(f"Config A (Frozen Baseline)    : Acc={metrics_config_a['accuracy']:.4f}, FPR={metrics_config_a['false_positive_rate']:.4f}, Recall={metrics_config_a['recall']:.4f}, AUC={metrics_config_a['roc_auc']}")
    print(f"GenD Standalone (tau=0.50)    : Acc={metrics_gend_standalone['accuracy']:.4f}, FPR={metrics_gend_standalone['false_positive_rate']:.4f}, Recall={metrics_gend_standalone['recall']:.4f}, AUC={metrics_gend_standalone['roc_auc']}")
    print(f"Config B (Multi-Feature Comp) : Acc={metrics_config_b['accuracy']:.4f}, FPR={metrics_config_b['false_positive_rate']:.4f}, Recall={metrics_config_b['recall']:.4f}, AUC={metrics_config_b['roc_auc']}")
    print(f"Config C (GenD-Gated Fusion)  : Acc={metrics_config_c['accuracy']:.4f}, FPR={metrics_config_c['false_positive_rate']:.4f}, Recall={metrics_config_c['recall']:.4f}, AUC={metrics_config_c['roc_auc']}")
    print(f"\nAuthentic FPR: Baseline={metrics_config_a['false_positive_rate']*100:.1f}% -> Config C={metrics_config_c['false_positive_rate']*100:.1f}%")
    print(f"UnivFD vs GenD Correlation: Pearson r = {r_all:.4f}, Spearman rho = {rho_all:.4f}")
    print("=== Phase 10.8 Script Finished Successfully ===")


if __name__ == "__main__":
    main()
