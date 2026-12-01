import os
import sys
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


def run_training():
    print("=" * 70)
    print("PHASE 22: PRIORITY 5 — COMBINE AND RE-TRAIN META-CLASSIFIER")
    print("=" * 70)

    results_dir = backend_dir / "evaluation" / "results"
    
    # 5.1 Merge feature sets
    p20_train_path = results_dir / "phase_20_features_train_combined.csv"
    p22_xcep_path = results_dir / "phase_22_features_xception.csv"

    df_p20 = pd.read_csv(p20_train_path)
    df_xcep = pd.read_csv(p22_xcep_path)

    print(f"Loaded existing Phase 20 train set: {len(df_p20)} rows.")
    print(f"Loaded Phase 22 Xception train features: {len(df_xcep)} rows.")

    merged_df = pd.merge(df_p20, df_xcep, on="video_id", how="inner")
    print(f"Merged train dataset shape: {merged_df.shape}")

    # 5.2 Assertions: 100% join coverage, zero NaNs
    assert len(merged_df) == len(df_p20) == 1556, f"Join coverage mismatch: {len(merged_df)} != 1556"
    assert merged_df.isna().sum().sum() == 0, f"NaNs detected in merged dataset:\n{merged_df.isna().sum()}"
    print(">> 100% join coverage and zero NaNs asserted.")

    # Save merged train dataset
    merged_train_path = results_dir / "phase_22_features_train_combined.csv"
    merged_df.to_csv(merged_train_path, index=False)
    print(f"Saved merged dataset to: {merged_train_path}")

    # Active feature set: cal_gend, cal_trufor, cal_xception
    # (cal_univfd and cal_ftcn were < 1% in Phase 21, dropped per Priority 5.1)
    feature_cols = ["cal_gend", "cal_trufor", "cal_xception_score"]
    print(f"Active feature columns ({len(feature_cols)}): {feature_cols}")

    X = merged_df[feature_cols].values
    y = merged_df["label"].values # 1 = fake, 0 = authentic
    groups = merged_df["actor_id"].values

    print(f"Training matrices: X shape = {X.shape}, y shape = {y.shape}")
    print(f"Unique actor groups: {len(np.unique(groups))}")

    # 5.3 Train candidates with GroupKFold(n_splits=5, groups=actor_id)
    candidates = [
        ("LogisticRegression(C=0.01)", LogisticRegression(C=0.01, random_state=42, max_iter=1000)),
        ("LogisticRegression(C=0.1)", LogisticRegression(C=0.1, random_state=42, max_iter=1000)),
        ("LogisticRegression(C=1.0)", LogisticRegression(C=1.0, random_state=42, max_iter=1000)),
        ("GradientBoosting(n=30, d=1)", GradientBoostingClassifier(n_estimators=30, max_depth=1, learning_rate=0.05, random_state=42)),
        ("GradientBoosting(n=30, d=2)", GradientBoostingClassifier(n_estimators=30, max_depth=2, learning_rate=0.05, random_state=42)),
        ("GradientBoosting(n=100, d=1)", GradientBoostingClassifier(n_estimators=100, max_depth=1, learning_rate=0.05, random_state=42)),
        ("GradientBoosting(n=100, d=2)", GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42)),
        ("RandomForest(n=100, d=3)", RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)),
    ]

    gkf = GroupKFold(n_splits=5)
    candidate_results = []

    print("\n--- Running 5-Fold Grouped Cross-Validation ---")
    for name, model in candidates:
        fold_aucs = []
        oof_preds = np.zeros(len(y))

        for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_va, y_va = X[val_idx], y[val_idx]

            # Fit candidate
            model.fit(X_tr, y_tr)
            probs = model.predict_proba(X_va)[:, 1]
            oof_preds[val_idx] = probs
            auc = float(roc_auc_score(y_va, probs))
            fold_aucs.append(auc)

        oof_auc = float(roc_auc_score(y, oof_preds))
        mean_cv_auc = float(np.mean(fold_aucs))
        std_cv_auc = float(np.std(fold_aucs))

        # Reject if outer-fold std > 0.08
        rejected = std_cv_auc > 0.08
        status = "REJECTED (std > 0.08)" if rejected else "QUALIFIED"

        print(f"  {name:30s} | OOF AUC: {oof_auc:.4f} | Mean CV: {mean_cv_auc:.4f} +/- {std_cv_auc:.4f} | {status}")
        candidate_results.append({
            "name": name,
            "model_obj": model,
            "oof_auc": oof_auc,
            "mean_cv_auc": mean_cv_auc,
            "std_cv_auc": std_cv_auc,
            "rejected": rejected
        })

    # Filter qualified candidates
    qualified = [c for c in candidate_results if not c["rejected"]]
    assert len(qualified) > 0, "All candidates rejected due to outer-fold variance!"

    # Winner selected by highest OOF AUC
    qualified.sort(key=lambda x: x["oof_auc"], reverse=True)
    winner = qualified[0]
    print(f"\n>> Selected Winner: {winner['name']} (OOF AUC = {winner['oof_auc']:.4f}, std = {winner['std_cv_auc']:.4f})")

    # Fit winner on full dataset
    final_model = winner["model_obj"]
    final_model.fit(X, y)

    # 5.4 Feature importances
    print("\n--- Feature Importances ---")
    importances: Dict[str, float] = {}
    if hasattr(final_model, "feature_importances_"):
        raw_imp = final_model.feature_importances_
        importances = {col: float(val) for col, val in zip(feature_cols, raw_imp)}
    elif hasattr(final_model, "coef_"):
        coef = np.abs(final_model.coef_[0])
        norm_coef = coef / np.sum(coef)
        importances = {col: float(val) for col, val in zip(feature_cols, norm_coef)}

    for col, imp in importances.items():
        print(f"  {col:25s}: {imp*100:.2f}%")

    non_zero = sum(1 for v in importances.values() if v > 0.001)
    assert non_zero >= 2, f"Fewer than 2 features contributed! ({non_zero} non-zero features)"
    print(f">> Feature contribution check PASS: {non_zero} features with non-zero weight.")

    # 5.5 Persist winner
    winner_payload = {
        "model_name": winner["name"],
        "model": final_model,
        "feature_names": feature_cols,
        "feature_importances": importances,
        "oof_auc": winner["oof_auc"],
        "cv_mean_auc": winner["mean_cv_auc"],
        "cv_std_auc": winner["std_cv_auc"],
        "n_samples": len(X),
        "n_groups": len(np.unique(groups))
    }

    model_out_path = results_dir / "phase_22_fusion_model.pkl"
    with open(model_out_path, "wb") as f:
        pickle.dump(winner_payload, f)
    print(f"Saved winner payload to: {model_out_path}")

    # Save summary json
    summary_path = results_dir / "phase_22_candidate_models.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump([
            {k: v for k, v in c.items() if k != "model_obj"}
            for c in candidate_results
        ], f, indent=2)
    print(f"Saved candidate comparison to: {summary_path}")

    return winner_payload


if __name__ == "__main__":
    run_training()
