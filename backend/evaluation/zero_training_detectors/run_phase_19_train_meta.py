"""
Phase 19: Meta-Classifier Training and 5x3 Nested Cross-Validation.

Trains learned fusion classifier on 2 calibrated detector signals:
[cal_gend, cal_trufor]

NOTE: FTCN and NPR/UnivFD excluded from feature set.
FTCN: SlowFast/ResNet checkpoint vs FTCNNet 3D-conv backbone, 0/56 keys loaded, zero variance.
NPR: raw_univfd near-zero on val (std=0.028) and test (std=0.000029), no discriminable signal.

Evaluates:
1. LogisticRegression (C in [0.01, 0.1, 1.0])
2. GradientBoostingClassifier (n_estimators in [30, 100], max_depth in [1, 2], lr=0.05)
3. RandomForestClassifier (n_estimators=100, max_depth=3)

Performs 5x3 Stratified Nested Cross-Validation.
Fits decision threshold on validation set (FPR <= 0.10, maximize recall).
Persists:
- phase_19_fusion_model.pkl
- phase_19_threshold.json
- phase_19_cv_results.json
"""

import csv
import json
import os
import pickle
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluation.leakage_guards import assert_metric_realistic, run_null_hypothesis_control

# 2-detector feature set: FTCN (arch mismatch) and NPR/UnivFD (near-zero test variance) excluded.
FEATURE_NAMES = ["cal_gend", "cal_trufor"]


def load_dataset_csv(csv_path: str) -> Tuple[np.ndarray, np.ndarray, List[str], List[Dict[str, Any]]]:
    """Loads feature matrix X, binary labels y, video_ids, and raw rows."""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    X = np.array([[float(r[col]) for col in FEATURE_NAMES] for r in rows], dtype=float)
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    vids = [r["video_id"] for r in rows]
    return X, y, vids, rows


def evaluate_nested_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    estimator: Any,
    param_grid: Dict[str, List[Any]],
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Performs 5-fold outer, 3-fold inner Stratified Nested Cross-Validation.
    Reports outer-fold AUC mean and std.
    """
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    outer_aucs = []
    outer_best_params = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X_train, y_train), 1):
        X_tr, X_va = X_train[train_idx], X_train[val_idx]
        y_tr, y_va = y_train[train_idx], y_train[val_idx]

        grid = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1
        )
        grid.fit(X_tr, y_tr)

        best_est = grid.best_estimator_
        val_probs = best_est.predict_proba(X_va)[:, 1]
        fold_auc = float(roc_auc_score(y_va, val_probs))
        outer_aucs.append(fold_auc)
        outer_best_params.append(grid.best_params_)
        print(f"[{model_name}] Outer Fold {fold_idx}: AUC = {fold_auc:.4f}, Best Inner Params = {grid.best_params_}")

    mean_auc = float(np.mean(outer_aucs))
    std_auc = float(np.std(outer_aucs))

    print(f"[{model_name}] 5-Fold Nested CV ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    return {
        "model_name": model_name,
        "mean_auc": round(mean_auc, 4),
        "std_auc": round(std_auc, 4),
        "outer_aucs": [round(a, 4) for a in outer_aucs],
        "outer_best_params": outer_best_params,
        "is_stable": (std_auc <= 0.08)
    }


def compute_feature_importance(model: Any, model_name: str) -> Dict[str, float]:
    """Extracts normalized feature importance / absolute coefficient weights."""
    if hasattr(model, "coef_"):
        coefs = np.abs(model.coef_[0])
        total = np.sum(coefs)
        norm_imp = coefs / total if total > 0 else np.ones_like(coefs) / len(coefs)
    elif hasattr(model, "feature_importances_"):
        norm_imp = model.feature_importances_
    else:
        norm_imp = np.ones(len(FEATURE_NAMES)) / len(FEATURE_NAMES)

    return {name: round(float(imp), 4) for name, imp in zip(FEATURE_NAMES, norm_imp)}


def calibrate_decision_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    target_max_fpr: float = 0.10
) -> Dict[str, Any]:
    """
    Fits decision threshold on validation set targeting FPR <= 0.10 and maximizing recall.
    """
    best_tau = 0.50
    best_recall = -1.0
    best_spec = -1.0
    best_metrics = {}

    threshold_grid = np.linspace(0.05, 0.95, 181)

    for tau in threshold_grid:
        preds = (val_probs >= tau).astype(int)
        tp = int(np.sum((preds == 1) & (y_val == 1)))
        tn = int(np.sum((preds == 0) & (y_val == 0)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        fn = int(np.sum((preds == 0) & (y_val == 1)))

        n_pos = tp + fn
        n_neg = tn + fp
        fpr = fp / n_neg if n_neg > 0 else 0.0
        rec = tp / n_pos if n_pos > 0 else 0.0
        spec = tn / n_neg if n_neg > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        acc = (tp + tn) / (n_pos + n_neg) if (n_pos + n_neg) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if fpr <= target_max_fpr:
            if rec > best_recall or (rec == best_recall and spec > best_spec):
                best_recall = rec
                best_spec = spec
                best_tau = float(tau)
                best_metrics = {
                    "threshold": round(float(tau), 4),
                    "fpr": round(fpr, 4),
                    "recall": round(rec, 4),
                    "specificity": round(spec, 4),
                    "precision": round(prec, 4),
                    "accuracy": round(acc, 4),
                    "f1": round(f1, 4),
                    "tp": tp, "tn": tn, "fp": fp, "fn": fn
                }

    # Fallback if no threshold meets FPR <= target
    if not best_metrics:
        best_tau = 0.50
        preds = (val_probs >= best_tau).astype(int)
        tp = int(np.sum((preds == 1) & (y_val == 1)))
        tn = int(np.sum((preds == 0) & (y_val == 0)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        fn = int(np.sum((preds == 0) & (y_val == 1)))
        best_metrics = {
            "threshold": 0.50,
            "fpr": round(fp / (tn + fp), 4) if (tn + fp) > 0 else 0.0,
            "recall": round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0,
            "specificity": round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0.0,
            "precision": round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0,
            "accuracy": round((tp + tn) / len(y_val), 4),
            "f1": 0.0
        }

    return best_metrics


def main():
    print("==================================================================")
    print("PHASE 19 PRIORITY 2: LEARNED FUSION CLASSIFIER TRAINING & 5x3 CV")
    print("==================================================================")

    results_dir = os.path.join(_eval_dir, "results")
    detectors_dir = _base_dir

    train_csv = os.path.join(results_dir, "phase_19_features_train.csv")
    val_csv = os.path.join(results_dir, "phase_19_features_val.csv")

    if not os.path.exists(train_csv) or not os.path.exists(val_csv):
        raise FileNotFoundError(f"Feature CSVs not found! Ensure Priority 1 feature extraction has completed.")

    X_train, y_train, vids_tr, _ = load_dataset_csv(train_csv)
    X_val, y_val, vids_va, _ = load_dataset_csv(val_csv)

    print(f"Loaded Training Split   : N={len(y_train)} (Authentic={np.sum(y_train==0)}, Fake={np.sum(y_train==1)})")
    print(f"Loaded Validation Split : N={len(y_val)} (Authentic={np.sum(y_val==0)}, Fake={np.sum(y_val==1)})")

    # 1. Evaluate Candidate 1: Logistic Regression
    print("\n--- 1. Candidate 1: Logistic Regression ---")
    lr_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
    lr_base = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    lr_cv_res = evaluate_nested_cv(X_train, y_train, "LogisticRegression", lr_base, lr_grid)

    # 2. Evaluate Candidate 2: Gradient Boosting Classifier
    print("\n--- 2. Candidate 2: Gradient Boosting ---")
    gbm_grid = {
        "n_estimators": [30, 50, 100],
        "max_depth": [1, 2],
        "learning_rate": [0.05, 0.1]
    }
    gbm_base = GradientBoostingClassifier(random_state=42)
    gbm_cv_res = evaluate_nested_cv(X_train, y_train, "GradientBoosting", gbm_base, gbm_grid)

    # 3. Evaluate Candidate 3: Random Forest Classifier
    print("\n--- 3. Candidate 3: Random Forest ---")
    rf_grid = {
        "n_estimators": [50, 100],
        "max_depth": [2, 3]
    }
    rf_base = RandomForestClassifier(class_weight="balanced", random_state=42)
    rf_cv_res = evaluate_nested_cv(X_train, y_train, "RandomForest", rf_base, rf_grid)

    candidates = [lr_cv_res, gbm_cv_res, rf_cv_res]
    # Filter candidates with std <= 0.08
    stable_candidates = [c for c in candidates if c["is_stable"]]
    if not stable_candidates:
        raise ValueError("All candidate models failed stability criterion (std > 0.08)!")

    # Best model by mean CV AUC
    best_cand = max(stable_candidates, key=lambda c: c["mean_auc"])
    best_model_name = best_cand["model_name"]
    print(f"\n[Selection] Best Model Selected by Nested CV: {best_model_name} (Mean AUC = {best_cand['mean_auc']:.4f} ± {best_cand['std_auc']:.4f})")

    # Final Fit on full Training Split
    if best_model_name == "LogisticRegression":
        final_grid = GridSearchCV(lr_base, lr_grid, scoring="roc_auc", cv=5).fit(X_train, y_train)
    elif best_model_name == "GradientBoosting":
        final_grid = GridSearchCV(gbm_base, gbm_grid, scoring="roc_auc", cv=5).fit(X_train, y_train)
    else:
        final_grid = GridSearchCV(rf_base, rf_grid, scoring="roc_auc", cv=5).fit(X_train, y_train)

    final_model = final_grid.best_estimator_
    print(f"Final Model Fitted Hyperparameters: {final_grid.best_params_}")

    # Feature Importance Analysis
    feat_imp = compute_feature_importance(final_model, best_model_name)
    print("\n--- Feature Contributions / Importances ---")
    for fname, imp in feat_imp.items():
        print(f"  {fname:<15}: {imp * 100:.2f}%")

    max_imp = max(feat_imp.values())
    if max_imp > 0.70:
        print(f"[WARNING] Feature importance ({max_imp*100:.1f}%) exceeds 70% — flagged as potential single-feature dominance.")

    # Validation Set Evaluation
    val_probs = final_model.predict_proba(X_val)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_probs))
    print(f"\nValidation Split ROC-AUC: {val_auc:.4f}")

    # Decision Threshold Calibration on Validation Split (FPR <= 0.10)
    thresh_info = calibrate_decision_threshold(y_val, val_probs, target_max_fpr=0.10)
    print(f"\nFitted Validation Decision Threshold: tau = {thresh_info['threshold']:.4f}")
    print(f"Validation Metrics at tau: Recall = {thresh_info['recall']*100:.1f}%, FPR = {thresh_info['fpr']*100:.1f}%, F1 = {thresh_info['f1']:.4f}")

    # Save Model Artifacts
    model_pkl_path = os.path.join(detectors_dir, "phase_19_fusion_model.pkl")
    with open(model_pkl_path, "wb") as f:
        pickle.dump(final_model, f)
    print(f"[OK] Persisted Fusion Model to: {model_pkl_path}")

    thresh_json_path = os.path.join(detectors_dir, "phase_19_threshold.json")
    threshold_payload = {
        "version": "19.0.0",
        "best_model": best_model_name,
        "cv_auc_mean": best_cand["mean_auc"],
        "cv_auc_std": best_cand["std_auc"],
        "val_auc": round(val_auc, 4),
        "decision_threshold": thresh_info["threshold"],
        "validation_metrics": thresh_info,
        "feature_importances": feat_imp,
        "feature_names": FEATURE_NAMES
    }
    with open(thresh_json_path, "w", encoding="utf-8") as f:
        json.dump(threshold_payload, f, indent=2)
    print(f"[OK] Persisted Threshold Artifact to: {thresh_json_path}")

    cv_results_path = os.path.join(results_dir, "phase_19_cv_results.json")
    with open(cv_results_path, "w", encoding="utf-8") as f:
        json.dump({
            "candidates": candidates,
            "selected_model": best_model_name,
            "selected_cv_auc": best_cand["mean_auc"],
            "selected_cv_std": best_cand["std_auc"],
            "final_hyperparameters": final_grid.best_params_,
            "feature_importances": feat_imp,
            "validation_auc": round(val_auc, 4),
            "decision_threshold": thresh_info["threshold"]
        }, f, indent=2)

    print("\n[OK] Priority 2 Meta-Classifier Training & CV Complete.")


if __name__ == "__main__":
    main()
