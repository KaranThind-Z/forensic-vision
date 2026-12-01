"""
Phase 20: Meta-Classifier Retraining on Expanded Actor-Disjoint Dataset.

Merges:
- phase_19_features_train.csv (1000 samples)
- phase_20_features_ffpp_unused.csv (556 samples)
Total: 1556 training samples.

Enforces:
1. Complete actor disjointness with held-out test split (N=200).
2. GroupKFold(n_splits=5) grouped by actor_id — prevents intra-CV actor identity leakage.
3. Outer-fold CV AUC standard deviation <= 0.08.
4. Validation threshold calibration on phase_19_features_val.csv.
5. Saves model artifact: phase_20_fusion_model.pkl and phase_20_threshold.json.
"""

import csv
import json
import os
import pickle
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GroupKFold

_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluation.leakage_guards import assert_metric_realistic, run_null_hypothesis_control

FEATURE_NAMES = ["cal_gend", "cal_trufor"]


def evaluate_grouped_cv(
    model_name: str,
    estimator_fn,
    param_grid: List[Dict[str, Any]],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5
) -> Dict[str, Any]:
    """Evaluates candidate models using 5-fold GroupKFold by actor_id."""
    gkf = GroupKFold(n_splits=n_splits)

    best_score = -1.0
    best_params = None
    best_fold_aucs = []

    for params in param_grid:
        fold_aucs = []
        for train_idx, val_idx in gkf.split(X, y, groups=groups):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_va, y_va = X[val_idx], y[val_idx]

            clf = estimator_fn(**params)
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_va)[:, 1]
            fold_auc = roc_auc_score(y_va, probs)
            fold_aucs.append(fold_auc)

        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_score:
            best_score = mean_auc
            best_params = params
            best_fold_aucs = fold_aucs

    std_auc = float(np.std(best_fold_aucs))
    return {
        "model_name": model_name,
        "best_params": best_params,
        "mean_auc": round(best_score, 4),
        "std_auc": round(std_auc, 4),
        "fold_aucs": [round(a, 4) for a in best_fold_aucs],
        "std_acceptable": std_auc <= 0.08
    }


def main():
    print("==================================================================")
    print("PHASE 20: META-CLASSIFIER RETRAINING (GROUPED CV BY ACTOR)")
    print("==================================================================")

    results_dir = os.path.join(_eval_dir, "results")
    p19_train_path = os.path.join(results_dir, "phase_19_features_train.csv")
    p20_unused_path = os.path.join(results_dir, "phase_20_features_ffpp_unused.csv")
    val_path = os.path.join(results_dir, "phase_19_features_val.csv")
    test_path = os.path.join(results_dir, "phase_19_features_test.csv")

    if not os.path.exists(p19_train_path) or not os.path.exists(p20_unused_path):
        raise FileNotFoundError("Training CSVs not found! Ensure feature extraction has completed.")

    # 1. Merge datasets
    df_p19 = pd.read_csv(p19_train_path)
    df_p20 = pd.read_csv(p20_unused_path)

    print(f"Phase 19 train rows  : {len(df_p19)}")
    print(f"Phase 20 unused rows : {len(df_p20)}")

    df_combined = pd.concat([df_p19, df_p20], ignore_index=True)
    combined_csv_path = os.path.join(results_dir, "phase_20_features_train_combined.csv")
    df_combined.to_csv(combined_csv_path, index=False)
    print(f"Combined train rows  : {len(df_combined)} (Saved to {combined_csv_path})")

    # Assert no duplicate video_id
    assert len(df_combined["video_id"]) == len(df_combined["video_id"].unique()), "Duplicate video_id found in merged train!"

    # 2. Assert zero actor overlap with test split
    df_test = pd.read_csv(test_path)
    train_actors = set(df_combined["actor_id"].astype(str).str.zfill(3))
    test_actors = set(df_test["actor_id"].astype(str).str.zfill(3))
    overlap = train_actors & test_actors
    print(f"Unique train actors  : {len(train_actors)}")
    print(f"Unique test actors   : {len(test_actors)}")
    print(f"Train/Test Actor Overlap: {len(overlap)}")
    assert len(overlap) == 0, f"DATA LEAKAGE HALT: Overlapping actors found: {overlap}"

    X_train = df_combined[FEATURE_NAMES].values
    y_train = df_combined["label"].values.astype(int)
    groups_train = df_combined["actor_id"].astype(str).str.zfill(3).values

    # Check class balance
    n_auth = int(np.sum(y_train == 0))
    n_fake = int(np.sum(y_train == 1))
    print(f"Training split balance: {n_auth} Authentic, {n_fake} Manipulated (Ratio: {n_auth/len(y_train):.2%}:{n_fake/len(y_train):.2%})")

    # 3. Model candidate definitions
    candidates = [
        (
            "LogisticRegression",
            lambda **kw: LogisticRegression(random_state=42, max_iter=1000, **kw),
            [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}, {"C": 10.0}]
        ),
        (
            "GradientBoosting",
            lambda **kw: GradientBoostingClassifier(random_state=42, **kw),
            [
                {"n_estimators": 30, "max_depth": 1, "learning_rate": 0.05},
                {"n_estimators": 50, "max_depth": 1, "learning_rate": 0.05},
                {"n_estimators": 100, "max_depth": 1, "learning_rate": 0.05},
                {"n_estimators": 30, "max_depth": 2, "learning_rate": 0.05},
                {"n_estimators": 50, "max_depth": 2, "learning_rate": 0.05},
                {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.05},
            ]
        ),
        (
            "RandomForest",
            lambda **kw: RandomForestClassifier(random_state=42, **kw),
            [
                {"n_estimators": 50, "max_depth": 2},
                {"n_estimators": 100, "max_depth": 2},
                {"n_estimators": 100, "max_depth": 3},
            ]
        )
    ]

    print("\n--- 5-Fold Grouped Cross-Validation (by actor_id) ---")
    cv_results = []
    best_overall_auc = -1.0
    best_candidate = None

    for name, fn, p_grid in candidates:
        res = evaluate_grouped_cv(name, fn, p_grid, X_train, y_train, groups_train, n_splits=5)
        cv_results.append(res)
        status = "PASS" if res["std_acceptable"] else "REJECTED (std > 0.08)"
        print(f"[{name:<18}] Mean AUC: {res['mean_auc']:.4f} (std: {res['std_auc']:.4f}, folds: {res['fold_aucs']}) -> {status}")

        if res["std_acceptable"] and res["mean_auc"] > best_overall_auc:
            best_overall_auc = res["mean_auc"]
            best_candidate = (name, fn, res["best_params"])

    print(f"\nWinning Model: {best_candidate[0]} with params {best_candidate[2]} (CV AUC: {best_overall_auc:.4f})")

    # 4. Train winning model on full combined dataset
    winner_name, winner_fn, winner_params = best_candidate
    final_model = winner_fn(**winner_params)
    final_model.fit(X_train, y_train)

    # Report feature importance / coefficients
    print("\n--- Feature Contributions ---")
    if hasattr(final_model, "feature_importances_"):
        importances = final_model.feature_importances_
        for f_name, imp in zip(FEATURE_NAMES, importances):
            print(f"  {f_name:<15}: {imp*100:5.2f}%")
    elif hasattr(final_model, "coef_"):
        coefs = np.abs(final_model.coef_[0])
        norm_coefs = coefs / np.sum(coefs)
        for f_name, imp in zip(FEATURE_NAMES, norm_coefs):
            print(f"  {f_name:<15}: {imp*100:5.2f}% (normalized absolute coef)")

    # 5. Calibration & Threshold Search on Validation Split (N=200)
    df_val = pd.read_csv(val_path)
    X_val = df_val[FEATURE_NAMES].values
    y_val = df_val["label"].values.astype(int)

    val_probs = final_model.predict_proba(X_val)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_probs))
    print(f"\nValidation Split ROC-AUC: {val_auc:.4f}")

    # Search decision threshold targeting F1 maximization subject to FPR <= 10%
    thresholds = np.linspace(0.1, 0.9, 801)
    best_tau = 0.50
    best_f1 = -1.0

    for tau in thresholds:
        preds = (val_probs >= tau).astype(int)
        tn = int(np.sum((preds == 0) & (y_val == 0)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0

        if fpr <= 0.10:
            tp = int(np.sum((preds == 1) & (y_val == 1)))
            fn = int(np.sum((preds == 0) & (y_val == 1)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_tau = float(tau)

    print(f"Optimal Decision Threshold (FPR <= 10% on Val): tau = {best_tau:.4f} (Val F1: {best_f1:.4f})")

    # 6. Persist artifacts
    model_out_path = os.path.join(_base_dir, "phase_20_fusion_model.pkl")
    with open(model_out_path, "wb") as f:
        pickle.dump(final_model, f)
    print(f"[OK] Saved model to: {model_out_path}")

    threshold_info = {
        "best_model": winner_name,
        "best_params": winner_params,
        "cv_auc_mean": best_overall_auc,
        "cv_auc_std": [r["std_auc"] for r in cv_results if r["model_name"] == winner_name][0],
        "val_auc": round(val_auc, 4),
        "decision_threshold": round(best_tau, 4),
        "val_f1": round(best_f1, 4),
        "feature_names": FEATURE_NAMES,
        "training_samples": len(df_combined)
    }
    threshold_out_path = os.path.join(_base_dir, "phase_20_threshold.json")
    with open(threshold_out_path, "w", encoding="utf-8") as f:
        json.dump(threshold_info, f, indent=2)
    print(f"[OK] Saved threshold to: {threshold_out_path}")

    # Persist CV summary
    cv_summary_path = os.path.join(results_dir, "phase_20_cv_results.json")
    with open(cv_summary_path, "w", encoding="utf-8") as f:
        json.dump(cv_results, f, indent=2)
    print(f"[OK] Saved CV results to: {cv_summary_path}")


if __name__ == "__main__":
    main()
