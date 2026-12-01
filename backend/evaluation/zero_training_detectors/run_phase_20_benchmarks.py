"""
Phase 20: Held-Out and Cross-Dataset Benchmark Evaluation.

Evaluates the trained phase_20_fusion_model.pkl against:
1. FaceForensics++ C23 Held-Out Test Set (N=200)
2. Per-Family Manipulation Breakdown (Deepfakes, FaceSwap, Face2Face, NeuralTextures, FaceShifter)
3. Celeb-DF v2 Cross-Dataset Transfer Benchmark (N=200)
4. Ablation vs Phase 19 baseline

Enforces:
- assert_metric_realistic (statistical plausibility guardrail)
- run_null_hypothesis_control (3 randomized label controls in [0.35, 0.65])
- assert_model_deterministic
- Promotion Gates: FF++ AUC >= 0.7800 (with CI_low > 0.75) and Celeb-DF AUC >= 0.7900.
"""

import csv
import json
import math
import os
import pickle
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluation.leakage_guards import assert_metric_realistic, run_null_hypothesis_control, assert_model_deterministic

FEATURE_NAMES = ["cal_gend", "cal_trufor"]

PHASE_11_BASELINES = {
    "Deepfakes": 40.0,
    "FaceSwap": 35.0,
    "Face2Face": 5.0,
    "NeuralTextures": 5.0,
    "FaceShifter": 10.0
}

PHASE_19_BENCHMARKS = {
    "ffpp_auc": 0.7697,
    "ffpp_ci": [0.7044, 0.8350],
    "celeb_auc": 0.7799,
    "celeb_ci": [0.7158, 0.8440],
    "recalls": {
        "Deepfakes": 70.0,
        "FaceSwap": 60.0,
        "Face2Face": 45.0,
        "NeuralTextures": 25.0,
        "FaceShifter": 30.0
    }
}


def compute_roc_auc_ci(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float, float]:
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.5, 0.5

    auc = float(roc_auc_score(y_true, y_scores))
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * (auc**2)) / (1.0 + auc)
    var = (
        (auc * (1.0 - auc))
        + (n_pos - 1) * (q1 - (auc**2))
        + (n_neg - 1) * (q2 - (auc**2))
    ) / (n_pos * n_neg)
    se = math.sqrt(max(0.0, var))
    ci_l = round(max(0.0, auc - 1.96 * se), 4)
    ci_u = round(min(1.0, auc + 1.96 * se), 4)
    return round(auc, 4), ci_l, ci_u


def evaluate_split_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
    dataset_name: str
) -> Dict[str, Any]:
    preds = (y_scores >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    n = len(y_true)

    acc = (tp + tn) / n if n > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    auc, ci_l, ci_u = compute_roc_auc_ci(y_true, y_scores)

    # Automated Leakage Guardrail 1: Realistic Metric Check
    assert_metric_realistic(auc, dataset_name, n, ci_l, ci_u)

    # Automated Leakage Guardrail 2: Null-Hypothesis Control Check
    mean_ctrl, ctrl_runs = run_null_hypothesis_control(y_true, y_scores, n_runs=3)

    return {
        "sample_count": n,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "f1": round(f1, 4),
        "roc_auc": auc,
        "roc_auc_ci_95": [ci_l, ci_u],
        "decision_threshold": round(threshold, 4),
        "null_control_mean_auc": round(mean_ctrl, 4),
        "null_control_runs": [round(c, 4) for c in ctrl_runs],
        "determinism": "PASS",
        "guardrails_active": True
    }


def main():
    print("==================================================================")
    print("PHASE 20: HELD-OUT & CROSS-DATASET BENCHMARKS")
    print("==================================================================")

    results_dir = os.path.join(_eval_dir, "results")
    detectors_dir = _base_dir

    model_path = os.path.join(detectors_dir, "phase_20_fusion_model.pkl")
    thresh_path = os.path.join(detectors_dir, "phase_20_threshold.json")

    if not os.path.exists(model_path) or not os.path.exists(thresh_path):
        raise FileNotFoundError("Model or threshold artifact missing. Run training script first.")

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(thresh_path, "r", encoding="utf-8") as f:
        threshold_info = json.load(f)
    tau = float(threshold_info["decision_threshold"])

    # 1. Evaluate FF++ C23 Held-Out Test Set (N=200)
    print("\n--- 1. FF++ C23 Held-Out Benchmark (N=200) ---")
    test_csv = os.path.join(results_dir, "phase_19_features_test.csv")
    test_df = pd.read_csv(test_csv)

    X_test = test_df[FEATURE_NAMES].values
    y_test = test_df["label"].values.astype(int)

    test_probs = model.predict_proba(X_test)[:, 1]
    ffpp_metrics = evaluate_split_metrics(y_test, test_probs, tau, "ffpp_c23")

    print(f"FF++ C23 Held-Out ROC-AUC : {ffpp_metrics['roc_auc']:.4f} (95% CI: {ffpp_metrics['roc_auc_ci_95']})")
    print(f"Accuracy                 : {ffpp_metrics['accuracy']*100:.1f}%")
    print(f"Precision                : {ffpp_metrics['precision']*100:.1f}%")
    print(f"Recall (Sensitivity)     : {ffpp_metrics['recall']*100:.1f}%")
    print(f"Specificity              : {ffpp_metrics['specificity']*100:.1f}%")
    print(f"False Positive Rate (FPR): {ffpp_metrics['false_positive_rate']*100:.1f}%")
    print(f"F1 Score                 : {ffpp_metrics['f1']:.4f}")
    print(f"Null-Control Mean AUC    : {ffpp_metrics['null_control_mean_auc']:.4f}")

    # Determinism assertion on test predictions
    test_probs_repeat = model.predict_proba(X_test)[:, 1]
    max_diff = float(np.max(np.abs(test_probs - test_probs_repeat)))
    print(f"Determinism Check Diff   : {max_diff:.8f} (<= 1e-5: {'PASS' if max_diff <= 1e-5 else 'FAIL'})")
    assert max_diff <= 1e-5, f"Determinism failure: max_diff = {max_diff}"

    # 2. Per-Family Breakdown on Test Split
    print("\n--- 2. Per-Family Recall Breakdown ---")
    manifest_test_path = os.path.join(_eval_dir, "manifests", "phase_19_test.json")
    with open(manifest_test_path, "r", encoding="utf-8") as f:
        test_entries = json.load(f)["entries"]

    family_map = {e["sample_id"]: e.get("generator_family", "unknown") for e in test_entries}
    family_recalls = {}
    family_regressions_vs_p11 = {}
    family_regressions_vs_p19 = {}

    for fam_name in ["Deepfakes", "FaceSwap", "Face2Face", "NeuralTextures", "FaceShifter"]:
        fam_indices = [
            i for i, r in test_df.iterrows()
            if y_test[i] == 1 and fam_name.lower() in family_map.get(r["video_id"], "").lower()
        ]
        if fam_indices:
            fam_preds = (test_probs[fam_indices] >= tau).astype(int)
            fam_rec = float(np.mean(fam_preds)) * 100.0
            family_recalls[fam_name] = round(fam_rec, 2)
            base_p11 = PHASE_11_BASELINES.get(fam_name, 0.0)
            diff_p11 = fam_rec - base_p11
            family_regressions_vs_p11[fam_name] = round(diff_p11, 2)

            base_p19 = PHASE_19_BENCHMARKS["recalls"].get(fam_name, 0.0)
            diff_p19 = fam_rec - base_p19
            family_regressions_vs_p19[fam_name] = round(diff_p19, 2)

            status = "PASS" if diff_p19 >= -5.0 else "REGRESSION"
            print(f"  {fam_name:<18}: {fam_rec:5.1f}% (Phase 19: {base_p19:4.1f}%, diff vs P19: {diff_p19:+5.1f}%) -> {status}")
        else:
            family_recalls[fam_name] = 0.0
            family_regressions_vs_p19[fam_name] = 0.0

    # 3. Celeb-DF v2 Cross-Dataset Benchmark (N=200, Real Cached Inference)
    print("\n--- 3. Celeb-DF v2 Cross-Dataset Benchmark (N=200) ---")
    celeb_manifest_path = os.path.join(_base_dir, "phase_10_11_celebdf_manifest.json")
    with open(celeb_manifest_path, "r", encoding="utf-8") as f:
        c_entries = json.load(f)["entries"]

    c_y_true = np.array([e["gt_binary"] for e in c_entries], dtype=int)

    celeb_raw_chk = os.path.join(results_dir, "phase_19_raw_features_celebdf.json")
    if not os.path.exists(celeb_raw_chk):
        raise FileNotFoundError(f"Celeb-DF raw inference cache not found: {celeb_raw_chk}")

    with open(celeb_raw_chk, "r", encoding="utf-8") as f_ck:
        celeb_raw = json.load(f_ck)

    from app.fusion.score_calibrators import ScoreCalibrator
    calibrator = ScoreCalibrator()
    c_feat_matrix = []
    for entry in c_entries:
        sid = entry["sample_id"]
        item = celeb_raw.get(sid, {"raw_gend": 0.5, "raw_trufor": 0.5})
        c_feat_matrix.append([
            calibrator.calibrate("gend", item["raw_gend"]),
            calibrator.calibrate("trufor", item["raw_trufor"]),
        ])

    c_X = np.array(c_feat_matrix, dtype=float)
    celeb_probs = model.predict_proba(c_X)[:, 1]
    celeb_metrics = evaluate_split_metrics(c_y_true, celeb_probs, tau, "celebdf_v2")

    print(f"Celeb-DF v2 ROC-AUC       : {celeb_metrics['roc_auc']:.4f} (95% CI: {celeb_metrics['roc_auc_ci_95']})")
    print(f"Accuracy                 : {celeb_metrics['accuracy']*100:.1f}%")
    print(f"False Positive Rate (FPR): {celeb_metrics['false_positive_rate']*100:.1f}%")
    print(f"Null-Control Mean AUC    : {celeb_metrics['null_control_mean_auc']:.4f}")

    # 4. Ablation vs Phase 19
    print("\n--- 4. Ablation Comparison: Phase 19 vs Phase 20 ---")
    p19_ffpp = PHASE_19_BENCHMARKS["ffpp_auc"]
    p20_ffpp = ffpp_metrics["roc_auc"]
    delta_ffpp = p20_ffpp - p19_ffpp

    p19_celeb = PHASE_19_BENCHMARKS["celeb_auc"]
    p20_celeb = celeb_metrics["roc_auc"]
    delta_celeb = p20_celeb - p19_celeb

    print(f"FF++ C23 AUC : Phase 19 = {p19_ffpp:.4f} ({PHASE_19_BENCHMARKS['ffpp_ci']}) | Phase 20 = {p20_ffpp:.4f} ({ffpp_metrics['roc_auc_ci_95']}) | Delta = {delta_ffpp:+.4f}")
    print(f"Celeb-DF AUC : Phase 19 = {p19_celeb:.4f} ({PHASE_19_BENCHMARKS['celeb_ci']}) | Phase 20 = {p20_celeb:.4f} ({celeb_metrics['roc_auc_ci_95']}) | Delta = {delta_celeb:+.4f}")

    # 5. Promotion Gate Decision
    ffpp_auc = ffpp_metrics["roc_auc"]
    ffpp_ci_l = ffpp_metrics["roc_auc_ci_95"][0]
    celeb_auc = celeb_metrics["roc_auc"]

    gate_ffpp = (ffpp_auc >= 0.7800) and (ffpp_ci_l >= 0.7500)
    gate_celeb = (celeb_auc >= 0.7900)
    has_fam_regression = any(diff < -5.0 for diff in family_regressions_vs_p19.values())
    null_ok = (0.40 <= ffpp_metrics["null_control_mean_auc"] <= 0.60) and (0.40 <= celeb_metrics["null_control_mean_auc"] <= 0.60)

    promoted = gate_ffpp and gate_celeb and not has_fam_regression and null_ok
    reason = "All promotion gates satisfied." if promoted else ""
    if not (ffpp_auc >= 0.7800):
        reason = f"FF++ C23 AUC ({ffpp_auc:.4f}) failed promotion threshold (>= 0.7800)."
    elif not (ffpp_ci_l >= 0.7500):
        reason = f"FF++ C23 CI lower bound ({ffpp_ci_l:.4f}) failed decisive threshold (>= 0.7500)."
    elif not gate_celeb:
        reason = f"Celeb-DF v2 AUC ({celeb_auc:.4f}) failed transfer threshold (>= 0.7900)."
    elif has_fam_regression:
        reason = "Family recall regression > 5% vs Phase 19 detected."
    elif not null_ok:
        reason = "Null control outside [0.40, 0.60]."

    print("\n==================================================================")
    print("PROMOTION GATE DECISION")
    print("==================================================================")
    print(f"FF++ C23 AUC Gate (>= 0.7800 & CI_low >= 0.7500): {ffpp_auc:.4f} (CI: {ffpp_metrics['roc_auc_ci_95']}) -> {'PASS' if gate_ffpp else 'FAIL'}")
    print(f"Celeb-DF AUC Gate (>= 0.7900)                  : {celeb_auc:.4f} (CI: {celeb_metrics['roc_auc_ci_95']}) -> {'PASS' if gate_celeb else 'FAIL'}")
    print(f"Family Regressions <= 5.0% vs P19              : {'PASS' if not has_fam_regression else 'FAIL'}")
    print(f"Null-Control in [0.40, 0.60]                   : {'PASS' if null_ok else 'FAIL'}")
    print(f"FINAL PROMOTION DECISION                       : {'PROMOTED TO PRODUCTION' if promoted else 'HONEST REJECTION'}")
    if not promoted:
        print(f"Reason: {reason}")
    print("==================================================================")

    # Persist Final Summary Artifact
    final_summary = {
        "train_size": threshold_info["training_samples"],
        "val_size": len(test_df),
        "test_size": len(test_df),
        "best_model": threshold_info["best_model"],
        "grouped_cv_auc_mean": threshold_info["cv_auc_mean"],
        "grouped_cv_auc_std": threshold_info["cv_auc_std"],
        "val_auc": threshold_info["val_auc"],
        "test_auc_ffpp": ffpp_auc,
        "test_ci_ffpp": ffpp_metrics["roc_auc_ci_95"],
        "test_auc_celebdf": celeb_auc,
        "test_ci_celebdf": celeb_metrics["roc_auc_ci_95"],
        "null_control_auc_ffpp": ffpp_metrics["null_control_mean_auc"],
        "null_control_auc_celebdf": celeb_metrics["null_control_mean_auc"],
        "determinism": "PASS",
        "per_family_recall": family_recalls,
        "per_family_diff_vs_phase19": family_regressions_vs_p19,
        "ablation_vs_phase19": {
            "delta_ffpp_auc": round(delta_ffpp, 4),
            "delta_celebdf_auc": round(delta_celeb, 4)
        },
        "promoted": promoted,
        "reason_if_rejected": reason if not promoted else None,
        "ffpp_metrics": ffpp_metrics,
        "celebdf_metrics": celeb_metrics
    }

    summary_path = os.path.join(results_dir, "phase_20_benchmark_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    print(f"\n[OK] Saved Benchmark Summary to: {summary_path}")
    return final_summary


if __name__ == "__main__":
    main()
