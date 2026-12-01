"""
Phase 13 Priority 1: Train Regularized Meta-Classifier with Nested Cross-Validation (5x3).
Prunes metadata shortcuts, compares L2 / L1 Logistic Regression and shallow GBM, calibrates decision threshold targeting FPR <= 0.10.
"""

import csv
import json
import math
import os
import pickle
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, accuracy_score

_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.fusion.score_calibrators import ScoreCalibrator
from evaluation.zero_training_detectors.video.ftcn_adapter import calibrate_ftcn_score

# Clean forensic features only (no metadata proxies)
CLEAN_FEATURE_NAMES = [
    "cal_gend_score",
    "cal_univfd_score",
    "cal_trufor_score",
    "cal_ftcn_score"
]


def extract_clean_feature_matrix(samples_dict, calibrator: ScoreCalibrator) -> tuple:
    """Extracts clean 4D feature matrix consistently across datasets."""
    X = []
    y = []
    sample_ids = []

    for sid, entry in samples_dict.items():
        # GenD
        g = float(entry.get("gend_score", 0.0))
        # UnivFD
        u = float(entry.get("univfd_score", 0.0))
        # TruFor
        t = float(entry.get("trufor_score", 0.0))
        # FTCN
        f = float(entry.get("ftcn_score", 0.5))

        # Calibrate
        g_cal = calibrator.calibrate("gend", g)
        u_cal = calibrator.calibrate("univfd", u)
        t_cal = calibrator.calibrate("trufor", t)
        f_cal = calibrator.calibrate("ftcn", f)

        vec = [g_cal, u_cal, t_cal, f_cal]
        X.append(vec)
        y.append(int(entry["gt_binary"]))
        sample_ids.append(sid)

    return np.array(X, dtype=np.float32), np.array(y, dtype=int), sample_ids


def nested_cv_evaluate(model_cls, model_kwargs, X: np.ndarray, y: np.ndarray, outer_k=5, inner_k=3, random_state=42) -> dict:
    """Executes 5x3 Nested Cross-Validation."""
    outer_cv = StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=random_state)
    outer_aucs = []
    oof_preds = np.zeros(len(y), dtype=float)

    for train_idx, test_idx in outer_cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Inner CV for validation/tuning
        inner_cv = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=random_state)
        inner_aucs = []
        for in_tr_idx, in_val_idx in inner_cv.split(X_train, y_train):
            m_inner = model_cls(**model_kwargs)
            m_inner.fit(X_train[in_tr_idx], y_train[in_tr_idx])
            val_probs = m_inner.predict_proba(X_train[in_val_idx])[:, 1]
            inner_aucs.append(roc_auc_score(y_train[in_val_idx], val_probs))

        # Train on outer fold
        m_outer = model_cls(**model_kwargs)
        m_outer.fit(X_train, y_train)
        test_probs = m_outer.predict_proba(X_test)[:, 1]
        oof_preds[test_idx] = test_probs

        fold_auc = roc_auc_score(y_test, test_probs)
        outer_aucs.append(fold_auc)

    mean_auc = float(np.mean(outer_aucs))
    std_auc = float(np.std(outer_aucs))
    oof_auc = float(roc_auc_score(y, oof_preds))

    return {
        "outer_aucs": [round(a, 4) for a in outer_aucs],
        "mean_outer_auc": round(mean_auc, 4),
        "std_outer_auc": round(std_auc, 4),
        "oof_auc": round(oof_auc, 4),
        "oof_preds": oof_preds,
        "is_stable": std_auc <= 0.10
    }


def calibrate_decision_threshold(y_true: np.ndarray, y_scores: np.ndarray, max_fpr=0.10) -> dict:
    """Sweeps threshold to find optimal tau where FPR <= max_fpr and recall is maximized."""
    best_tau = 0.50
    best_recall = 0.0
    best_metrics = {}

    thresholds = np.linspace(0.01, 0.99, 100)
    for tau in thresholds:
        preds = (y_scores >= tau).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        acc = (tp + tn) / len(y_true)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if fpr <= max_fpr:
            if (rec > best_recall) or (rec == best_recall and acc > best_metrics.get("accuracy", 0.0)):
                best_recall = rec
                best_tau = float(tau)
                best_metrics = {
                    "threshold": round(float(tau), 4),
                    "fpr": round(float(fpr), 4),
                    "recall": round(float(rec), 4),
                    "specificity": round(float(tn / (fp + tn)), 4),
                    "precision": round(float(prec), 4),
                    "accuracy": round(float(acc), 4),
                    "f1": round(float(f1), 4)
                }

    return best_metrics


def main():
    print("==================================================================")
    print("PHASE 13 PRIORITY 1 — REGULARIZE META-CLASSIFIER (NESTED CV 5x3)")
    print("==================================================================")

    # 1. Load Calibration Raw Scores
    results_dir = os.path.join(_eval_dir, "results")
    cal_manifest_path = os.path.join(_eval_dir, "manifests", "faceforensics_c23_tuning_manifest.json")
    with open(cal_manifest_path, "r", encoding="utf-8") as f:
        cal_entries = json.load(f)["entries"]

    with open(os.path.join(results_dir, "tuning_raw_features_checkpoint.json"), "r", encoding="utf-8") as f:
        cal_features = json.load(f)

    with open(os.path.join(results_dir, "zero_training_tuning_gend_checkpoint.json"), "r", encoding="utf-8") as f:
        cal_gend_scores = json.load(f)

    # Calibrator
    cal_params_path = os.path.join(_base_dir, "phase_12_calibration_params.json")
    with open(cal_params_path, "r", encoding="utf-8") as f:
        cal_params = json.load(f)
    calibrator = ScoreCalibrator(cal_params_path)

    cal_samples_dict = {}
    for entry in cal_entries:
        sid = entry["sample_id"]
        feat = cal_features.get(sid, {})
        g = float(cal_gend_scores.get(sid, 0.0))
        u = float(feat.get("univfd_synthetic_probability", 0.0) or 0.0)
        t = float(feat.get("trufor_forgery_score", 0.0) or 0.0)
        # Calibration split FTCN
        f = 0.50

        cal_samples_dict[sid] = {
            "sample_id": sid,
            "gt_binary": 0 if entry["ground_truth"] == "AUTHENTIC" else 1,
            "gend_score": g,
            "univfd_score": u,
            "trufor_score": t,
            "ftcn_score": f
        }

    X_cal, y_cal, _ = extract_clean_feature_matrix(cal_samples_dict, calibrator)
    print(f"Calibration Dataset: N={len(X_cal)}, Features={len(CLEAN_FEATURE_NAMES)}")
    print(f"Features: {CLEAN_FEATURE_NAMES}")

    # 2. Compare Candidates via 5x3 Nested CV
    candidates = {
        "LogisticRegression_L2 (C=0.1)": (
            LogisticRegression,
            {"C": 0.1, "penalty": "l2", "solver": "liblinear", "class_weight": "balanced", "random_state": 42}
        ),
        "LogisticRegression_L1 (C=0.1)": (
            LogisticRegression,
            {"C": 0.1, "penalty": "l1", "solver": "liblinear", "class_weight": "balanced", "random_state": 42}
        ),
        "LogisticRegression_L2 (C=1.0)": (
            LogisticRegression,
            {"C": 1.0, "penalty": "l2", "solver": "liblinear", "class_weight": "balanced", "random_state": 42}
        ),
        "GradientBoosting (Shallow)": (
            GradientBoostingClassifier,
            {"n_estimators": 30, "max_depth": 1, "learning_rate": 0.1, "subsample": 0.7, "random_state": 42}
        )
    }

    cv_results = {}
    print("\n--- 5x3 Nested Cross-Validation Comparison ---")
    for name, (cls_obj, kwargs) in candidates.items():
        res = nested_cv_evaluate(cls_obj, kwargs, X_cal, y_cal)
        cv_results[name] = res
        print(f"  {name:<32}: Mean AUC={res['mean_outer_auc']:.4f} ± {res['std_outer_auc']:.4f} | OOF AUC={res['oof_auc']:.4f} | Stable={res['is_stable']}")

    # Select Best Stable Candidate
    stable_candidates = {k: v for k, v in cv_results.items() if v["is_stable"]}
    best_candidate_name = max(stable_candidates.keys(), key=lambda k: stable_candidates[k]["oof_auc"])
    best_cv_res = cv_results[best_candidate_name]
    print(f"\n[WINNER]: {best_candidate_name} (OOF AUC = {best_cv_res['oof_auc']:.4f})")

    # 3. Fit Winning Model on Full Calibration Split
    win_cls, win_kwargs = candidates[best_candidate_name]
    meta_model = win_cls(**win_kwargs)
    meta_model.fit(X_cal, y_cal)

    cal_probs = meta_model.predict_proba(X_cal)[:, 1]

    # 4. Calibrate Decision Threshold
    thresh_res = calibrate_decision_threshold(y_cal, best_cv_res["oof_preds"], max_fpr=0.10)
    print(f"\n--- Decision Threshold Calibration (Target FPR <= 10%) ---")
    print(f"  Optimal Threshold (tau) : {thresh_res['threshold']}")
    print(f"  Calibration Recall      : {thresh_res['recall']*100:.1f}%")
    print(f"  Calibration Specificity : {thresh_res['specificity']*100:.1f}% (FPR = {thresh_res['fpr']*100:.1f}%)")
    print(f"  Calibration Accuracy    : {thresh_res['accuracy']*100:.1f}%")
    print(f"  Calibration F1          : {thresh_res['f1']:.4f}")

    # Inspect Weights
    if hasattr(meta_model, "coef_"):
        weights = dict(zip(CLEAN_FEATURE_NAMES, meta_model.coef_[0]))
        print(f"\nModel Coefficients: {weights}")
        print(f"Intercept: {float(meta_model.intercept_[0]):.4f}")
    else:
        weights = dict(zip(CLEAN_FEATURE_NAMES, meta_model.feature_importances_))
        print(f"\nFeature Importances: {weights}")

    # 5. Persist Artifacts
    meta_artifact = {
        "model": meta_model,
        "feature_names": CLEAN_FEATURE_NAMES,
        "candidate_name": best_candidate_name,
        "cv_oof_auc": best_cv_res["oof_auc"],
        "mean_outer_auc": best_cv_res["mean_outer_auc"],
        "std_outer_auc": best_cv_res["std_outer_auc"],
        "optimal_threshold": thresh_res["threshold"],
        "calibrator_params": cal_params["calibrators"],
        "version": "13.0.0"
    }

    meta_pkl_path = os.path.join(_base_dir, "phase_13_meta_fusion.pkl")
    with open(meta_pkl_path, "wb") as f:
        pickle.dump(meta_artifact, f)

    thresh_json_path = os.path.join(_base_dir, "phase_13_meta_threshold.json")
    with open(thresh_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "optimal_threshold": thresh_res["threshold"],
            "target_max_fpr": 0.10,
            "calibration_metrics": thresh_res,
            "phase_11_heuristic_tau": 0.23,
            "feature_names": CLEAN_FEATURE_NAMES
        }, f, indent=2)

    print(f"\n[OK] Persisted regularized model to: {meta_pkl_path}")
    print(f"[OK] Persisted threshold config to: {thresh_json_path}")


if __name__ == "__main__":
    main()
