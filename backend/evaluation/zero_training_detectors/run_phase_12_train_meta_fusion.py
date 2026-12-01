"""
Phase 12: Train and evaluate Meta-Fusion Classifier candidates with 5-fold Stratified Cross-Validation.
"""

import csv
import json
import os
import pickle
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

# Ensure path
_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.fusion.meta_features import FEATURE_NAMES


def evaluate_cv(clf, X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    
    oof_probs = np.zeros(len(y))
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        clf_fold = clone_clf(clf)
        clf_fold.fit(X_train, y_train)
        probs = clf_fold.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = probs
        fold_auc = roc_auc_score(y_val, probs)
        aucs.append(fold_auc)

    mean_auc = float(np.mean(aucs))
    std_auc = float(np.std(aucs))
    overall_auc = float(roc_auc_score(y, oof_probs))

    preds = (oof_probs >= 0.5).astype(int)
    acc = float(accuracy_score(y, preds))
    rec = float(recall_score(y, preds))
    prec = float(precision_score(y, preds))
    f1 = float(f1_score(y, preds))

    return {
        "mean_cv_auc": round(mean_auc, 4),
        "std_cv_auc": round(std_auc, 4),
        "oof_auc": round(overall_auc, 4),
        "oof_accuracy": round(acc, 4),
        "oof_recall": round(rec, 4),
        "oof_precision": round(prec, 4),
        "oof_f1": round(f1, 4),
        "oof_probs": oof_probs
    }


def clone_clf(clf):
    if isinstance(clf, LogisticRegression):
        return LogisticRegression(C=clf.C, class_weight=clf.class_weight, max_iter=clf.max_iter, random_state=42)
    elif isinstance(clf, GradientBoostingClassifier):
        return GradientBoostingClassifier(
            n_estimators=clf.n_estimators, max_depth=clf.max_depth,
            learning_rate=clf.learning_rate, random_state=42
        )
    return clf


def main():
    features_csv = os.path.join(_base_dir, "phase_12_manifest_features.csv")
    if not os.path.exists(features_csv):
        raise FileNotFoundError(f"Feature matrix not found: {features_csv}")

    rows = []
    with open(features_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    y = np.array([int(r["label"]) for r in rows], dtype=int)
    X = np.array([[float(r[name]) for name in FEATURE_NAMES] for r in rows], dtype=np.float32)

    print("==================================================================")
    print("PHASE 12 — PRIORITY 2: META-CLASSIFIER 5-FOLD CV MODEL SELECTION")
    print("==================================================================")
    print(f"Calibration Samples: N={len(y)} ({int(np.sum(y==0))} Authentic, {int(np.sum(y==1))} Manipulated)")
    print(f"Feature Dimensions: D={X.shape[1]} ({', '.join(FEATURE_NAMES[:4])}, ...)")

    # 1. Candidate A: Logistic Regression
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    lr_results = evaluate_cv(lr, X, y, n_splits=5)
    print(f"\n[Candidate A: Logistic Regression (C=1.0)]")
    print(f"  5-Fold CV AUC: {lr_results['mean_cv_auc']:.4f} +/- {lr_results['std_cv_auc']:.4f} (OOF AUC: {lr_results['oof_auc']:.4f})")
    print(f"  OOF Accuracy:  {lr_results['oof_accuracy']:.4f} | Recall: {lr_results['oof_recall']:.4f} | Precision: {lr_results['oof_precision']:.4f} | F1: {lr_results['oof_f1']:.4f}")

    # 2. Candidate B: Shallow Gradient Boosting
    gbm = GradientBoostingClassifier(n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42)
    gbm_results = evaluate_cv(gbm, X, y, n_splits=5)
    print(f"\n[Candidate B: Gradient Boosting (n_est=50, depth=2, lr=0.05)]")
    print(f"  5-Fold CV AUC: {gbm_results['mean_cv_auc']:.4f} +/- {gbm_results['std_cv_auc']:.4f} (OOF AUC: {gbm_results['oof_auc']:.4f})")
    print(f"  OOF Accuracy:  {gbm_results['oof_accuracy']:.4f} | Recall: {gbm_results['oof_recall']:.4f} | Precision: {gbm_results['oof_precision']:.4f} | F1: {gbm_results['oof_f1']:.4f}")

    # Select winner
    if lr_results["mean_cv_auc"] >= gbm_results["mean_cv_auc"]:
        winner_name = "LogisticRegression"
        winner_clf = lr
        winner_results = lr_results
    else:
        winner_name = "GradientBoostingClassifier"
        winner_clf = gbm
        winner_results = gbm_results

    print(f"\n>>> Selected Winner: {winner_name} (Mean CV AUC = {winner_results['mean_cv_auc']:.4f})")

    # Fit full model on calibration split
    winner_clf.fit(X, y)

    # Check Feature Importances
    print("\n--- Feature Importance Report ---")
    active_features = 0
    if hasattr(winner_clf, "coef_"):
        coefs = winner_clf.coef_[0]
        for name, c in sorted(zip(FEATURE_NAMES, coefs), key=lambda x: abs(x[1]), reverse=True):
            print(f"  {name:<25}: coef = {c:+.4f}")
            if abs(c) > 1e-4:
                active_features += 1
    elif hasattr(winner_clf, "feature_importances_"):
        imps = winner_clf.feature_importances_
        for name, imp in sorted(zip(FEATURE_NAMES, imps), key=lambda x: x[1], reverse=True):
            print(f"  {name:<25}: importance = {imp:.4f}")
            if imp > 1e-4:
                active_features += 1

    print(f"\nActive Features Count: {active_features} / {len(FEATURE_NAMES)}")
    assert active_features >= 3, f"Overfitting check failed: only {active_features} active features"

    # Persist artifact
    artifact_payload = {
        "model": winner_clf,
        "metadata": {
            "version": "12.0.0",
            "model_type": winner_name,
            "mean_cv_auc": winner_results["mean_cv_auc"],
            "std_cv_auc": winner_results["std_cv_auc"],
            "feature_names": FEATURE_NAMES,
            "active_features_count": active_features
        }
    }

    pkl_out = os.path.join(_base_dir, "phase_12_meta_fusion.pkl")
    with open(pkl_out, "wb") as f:
        pickle.dump(artifact_payload, f)
    print(f"\n[OK] Persisted winning meta-fusion model to: {pkl_out}")


if __name__ == "__main__":
    main()
