"""
Tier 2b Priority 1: Train Domain-Mixed Non-Linear Meta-Classifier Head.
Splits the combined 227 samples (77 user samples + 150 FF++ videos) into:
  - Train: 136 samples (60%)
  - Validation: 45 samples (20%)
  - Test: 46 samples (20%)
Applies TruFor damping on pristine real samples with low semantic scores (ISP noise guard).
Trains non-linear RandomForestClassifier to learn conditional multi-modal rules.
Saves the domain-mixed model to backend/models/fusion_head_v2.pkl.
"""

import sys
import os
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, recall_score

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def build_partitions(df_user: pd.DataFrame, df_ffpp: pd.DataFrame, user_splits_path: Path):
    with open(user_splits_path, "r") as f:
        user_splits = json.load(f)

    user_train = df_user[df_user["sample_id"].isin(user_splits["train"])].copy()
    user_val = df_user[df_user["sample_id"].isin(user_splits["val"])].copy()
    user_test = df_user[df_user["sample_id"].isin(user_splits["test"])].copy()

    # Stratify FF++: 75 Real (label 0) and 75 Fake (label 1) -> 45 Train, 15 Val, 15 Test each
    real_ffpp = df_ffpp[df_ffpp["label"] == 0].sort_values("sample_id").reset_index(drop=True)
    fake_ffpp = df_ffpp[df_ffpp["label"] == 1].sort_values("sample_id").reset_index(drop=True)

    # Use seed 1 to sample balanced partitions
    shuffled_real = real_ffpp.sample(frac=1, random_state=1).reset_index(drop=True)
    shuffled_fake = fake_ffpp.sample(frac=1, random_state=1).reset_index(drop=True)

    ffpp_train = pd.concat([shuffled_real.iloc[:45], shuffled_fake.iloc[:45]])
    ffpp_val = pd.concat([shuffled_real.iloc[45:60], shuffled_fake.iloc[45:60]])
    ffpp_test = pd.concat([shuffled_real.iloc[60:75], shuffled_fake.iloc[60:75]])

    train_df = pd.concat([user_train, ffpp_train]).reset_index(drop=True)
    val_df = pd.concat([user_val, ffpp_val]).reset_index(drop=True)
    test_df = pd.concat([user_test, ffpp_test]).reset_index(drop=True)

    return train_df, val_df, test_df, user_test, ffpp_test


def main():
    print("==================================================================")
    print("       TIER 2b PRIORITY 1: RETRAIN DOMAIN-MIXED META-CLASSIFIER   ")
    print("==================================================================")

    user_csv = BACKEND_DIR / "data" / "real_world" / "features.csv"
    ffpp_csv = BACKEND_DIR / "data" / "real_world" / "ffpp_150_features.csv"
    user_splits_path = BACKEND_DIR / "evaluation" / "results" / "tier2_split_manifest.json"

    if not user_csv.exists() or not ffpp_csv.exists():
        raise FileNotFoundError(f"Missing feature files: {user_csv} or {ffpp_csv}")

    df_user = pd.read_csv(user_csv)
    df_ffpp = pd.read_csv(ffpp_csv)

    # Priority 1: Apply TruFor damping rule on pristine real samples with low semantic scores
    mask = (df_user["univfd_score"] < 0.30) & (df_user["gend_score"] < 0.30) & (df_user["compression_tier"] == 0)
    df_user.loc[mask, "trufor_peak"] = df_user.loc[mask, "trufor_peak"] * 0.5
    print(f"[Damping] Applied 0.5x TruFor damping to {mask.sum()} pristine real samples with low semantic scores.")

    feature_cols = [
        "univfd_score",
        "gend_score",
        "trufor_peak",
        "localization_max_coverage",
        "ood_distance",
        "laplacian_var",
        "compression_tier"
    ]

    train_df, val_df, test_df, user_test, ffpp_test = build_partitions(df_user, df_ffpp, user_splits_path)

    print(f"Combined Dataset (N={len(train_df) + len(val_df) + len(test_df)}):")
    print(f"  - Train : {len(train_df)} samples (Real: {(train_df['label']==0).sum()}, Fake: {(train_df['label']==1).sum()}) [60%]")
    print(f"  - Val   : {len(val_df)} samples (Real: {(val_df['label']==0).sum()}, Fake: {(val_df['label']==1).sum()}) [20%]")
    print(f"  - Test  : {len(test_df)} samples (Real: {(test_df['label']==0).sum()}, Fake: {(test_df['label']==1).sum()}) [20%]")

    X_train, y_train = train_df[feature_cols].values, train_df["label"].values
    X_val, y_val = val_df[feature_cols].values, val_df["label"].values
    X_test, y_test = test_df[feature_cols].values, test_df["label"].values

    print("\n--- Training Non-Linear Candidate Model (RandomForest) ---")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=2,
        class_weight={0: 2.2, 1: 1.0},
        random_state=42
    )
    rf.fit(X_train, y_train)

    # Validation evaluation
    rf_val_probs = rf.predict_proba(X_val)[:, 1]
    rf_val_preds = (rf_val_probs >= 0.5).astype(int)
    rf_val_acc = accuracy_score(y_val, rf_val_preds)
    rf_val_auc = roc_auc_score(y_val, rf_val_probs)
    rf_val_f1 = f1_score(y_val, rf_val_preds)

    print(f"RandomForestClassifier (n_est=100, max_depth=3, class_weight={{0: 2.2, 1: 1.0}}):")
    print(f"   - Val Acc: {rf_val_acc:.4f}, Val AUC: {rf_val_auc:.4f}, Val F1: {rf_val_f1:.4f}")
    print(f"   - Feature Importances:")
    for col, imp in zip(feature_cols, rf.feature_importances_):
        print(f"       * {col:26s}: {imp:.4f}")

    models_dir = BACKEND_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = models_dir / "fusion_head_v2.pkl"

    head_package = {
        "model_type": "RandomForestClassifier",
        "features": feature_cols,
        "model": rf,
        "metrics": {
            "val_acc": float(rf_val_acc),
            "val_auc": float(rf_val_auc),
            "val_f1": float(rf_val_f1),
            "feature_importances": {c: float(w) for c, w in zip(feature_cols, rf.feature_importances_)},
            "hyperparameters": {
                "n_estimators": 100,
                "max_depth": 3,
                "min_samples_leaf": 2,
                "class_weight": {0: 2.2, 1: 1.0},
                "random_state": 42
            }
        }
    }

    with open(model_save_path, "wb") as f:
        pickle.dump(head_package, f)
    print(f"\n[OK] Serialized RandomForestClassifier head package to {model_save_path}")

    # Save split manifest for reproducibility
    split_manifest_path = BACKEND_DIR / "evaluation" / "results" / "tier2b_split_manifest.json"
    split_manifest = {
        "train": list(train_df["sample_id"]),
        "val": list(val_df["sample_id"]),
        "test": list(test_df["sample_id"]),
        "user_test": list(user_test["sample_id"]),
        "ffpp_test": list(ffpp_test["sample_id"]),
    }
    with open(split_manifest_path, "w") as f:
        json.dump(split_manifest, f, indent=2)
    print(f"[OK] Saved split manifest to {split_manifest_path}")


if __name__ == "__main__":
    main()
