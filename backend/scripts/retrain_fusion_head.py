"""
Retrains the ML Fusion Head (v3) on the new 5-feature space:
Features:
  - efficientnet_score
  - wavelet_high_freq_ratio
  - gend_score
  - trufor_peak
  - compression_tier

Target:
  - label (0: Authentic, 1: Manipulated/AI)

Saves:
  - models/forensic/fusion_head_v3.pkl
  - backend/models/fusion_head_v3.pkl
  - phase_final_fusion_retrain.json
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def main():
    print("==================================================================")
    print("   PRIORITY 1: RETRAIN ML FUSION HEAD ON NEW 5-FEATURE SPACE     ")
    print("==================================================================")

    csv_path = BACKEND_DIR / "data" / "real_world" / "combined_227_features_v2.csv"
    if not csv_path.exists():
        csv_path = WORKSPACE_DIR / "combined_227_features_v2.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} samples from {csv_path}")

    feature_cols = [
        "efficientnet_score",
        "wavelet_high_freq_ratio",
        "gend_score",
        "trufor_peak",
        "compression_tier"
    ]

    X = df[feature_cols].values
    y = df["label"].values

    print(f"Feature matrix X: {X.shape}, Labels y: {np.bincount(y)}")

    # 5-Fold Stratified Cross-Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        class_weight={0: 1.2, 1: 1.0},
        random_state=42
    )
    cv_accs = cross_val_score(cv_clf, X, y, cv=cv, scoring="accuracy")
    cv_aucs = cross_val_score(cv_clf, X, y, cv=cv, scoring="roc_auc")
    cv_f1s = cross_val_score(cv_clf, X, y, cv=cv, scoring="f1")

    print("\n--- 5-Fold Cross-Validation ---")
    print(f"Mean CV Accuracy: {cv_accs.mean():.4f} (+/- {cv_accs.std():.4f})")
    print(f"Mean CV ROC-AUC : {cv_aucs.mean():.4f} (+/- {cv_aucs.std():.4f})")
    print(f"Mean CV F1 Score: {cv_f1s.mean():.4f} (+/- {cv_f1s.std():.4f})")

    # Final Fit on the 227 samples
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        class_weight={0: 1.2, 1: 1.0},
        random_state=42
    )
    rf_model.fit(X, y)

    train_probs = rf_model.predict_proba(X)[:, 1]
    train_preds = (train_probs >= 0.5).astype(int)

    train_acc = float(accuracy_score(y, train_preds))
    train_auc = float(roc_auc_score(y, train_probs))
    train_f1 = float(f1_score(y, train_preds))
    cm = confusion_matrix(y, train_preds).tolist()

    print("\n--- Final Model Training Metrics ---")
    print(f"Training Accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"Training ROC-AUC : {train_auc:.4f}")
    print(f"Training F1-Score: {train_f1:.4f}")
    print(f"Confusion Matrix (TN, FP / FN, TP):\n{cm}")

    importances = {col: round(float(imp), 4) for col, imp in zip(feature_cols, rf_model.feature_importances_)}
    print("\nFeature Importances:")
    for col, imp in importances.items():
        print(f"  - {col:<26}: {imp:.4f}")

    # Verify edge cases:
    print("\n--- Edge Cases Check ---")
    webcam_sample = np.array([[0.10, 0.15, 0.00, 0.20, 0]])
    studio_sample = np.array([[0.85, 0.16, 0.01, 0.22, 0]])
    ai_sample = np.array([[0.15, 0.20, 0.85, 0.95, 0]])
    df_sample = np.array([[0.95, 0.16, 0.50, 0.98, 1]])

    p_webcam = float(rf_model.predict_proba(webcam_sample)[0, 1])
    p_studio = float(rf_model.predict_proba(studio_sample)[0, 1])
    p_ai = float(rf_model.predict_proba(ai_sample)[0, 1])
    p_df = float(rf_model.predict_proba(df_sample)[0, 1])

    print(f"  1. Real Webcam         (eff=0.10, gend=0.00, trufor=0.20) -> Prob={p_webcam:.4f} (Authentic)")
    print(f"  2. Real Studio Lighting (eff=0.85, gend=0.01, trufor=0.22) -> Prob={p_studio:.4f} (Authentic)")
    print(f"  3. Full-Frame AI Image (eff=0.15, gend=0.85, trufor=0.95) -> Prob={p_ai:.4f} (Manipulated/AI)")
    print(f"  4. Facial Deepfake     (eff=0.95, gend=0.50, trufor=0.98) -> Prob={p_df:.4f} (Manipulated)")

    # Serialization package
    head_package = {
        "model": rf_model,
        "model_type": "RandomForestClassifier",
        "features": feature_cols,
        "n_features_in_": len(feature_cols),
        "threshold": 0.50,
        "video_threshold": 0.50,
        "metrics": {
            "train_accuracy": train_acc,
            "train_auc": train_auc,
            "train_f1": train_f1,
            "cv_accuracy_mean": float(cv_accs.mean()),
            "cv_auc_mean": float(cv_aucs.mean()),
            "cv_f1_mean": float(cv_f1s.mean()),
            "confusion_matrix": cm,
            "feature_importances": importances,
            "hyperparameters": {
                "n_estimators": 100,
                "max_depth": 5,
                "min_samples_leaf": 2,
                "class_weight": {0: 1.2, 1: 1.0},
                "random_state": 42
            }
        }
    }

    # Save destinations:
    # 1. models/forensic/fusion_head_v3.pkl
    # 2. backend/models/fusion_head_v3.pkl
    save_paths = [
        WORKSPACE_DIR / "models" / "forensic" / "fusion_head_v3.pkl",
        BACKEND_DIR / "models" / "fusion_head_v3.pkl"
    ]

    for p in save_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(head_package, f)
        print(f"[OK] Saved fusion head package to {p}")

    # Deliverable C: phase_final_fusion_retrain.json
    summary_path_1 = WORKSPACE_DIR / "phase_final_fusion_retrain.json"
    summary_path_2 = BACKEND_DIR / "phase_final_fusion_retrain.json"

    summary_data = {
        "phase": "Phase Final: ML Fusion Head Retrain on 5-Feature Space",
        "status": "COMPLETED",
        "timestamp": pd.Timestamp.now().isoformat(),
        "model": "RandomForestClassifier",
        "hyperparameters": {
            "n_estimators": 100,
            "max_depth": 5,
            "min_samples_leaf": 2,
            "class_weight": {0: 1.2, 1: 1.0},
            "random_state": 42
        },
        "feature_space": feature_cols,
        "dataset": {
            "source": "combined_227_features_v2.csv",
            "total_samples": len(df),
            "real_samples": int((df["label"] == 0).sum()),
            "fake_samples": int((df["label"] == 1).sum())
        },
        "training_accuracy": round(train_acc, 4),
        "training_roc_auc": round(train_auc, 4),
        "training_f1": round(train_f1, 4),
        "cross_validation": {
            "k_folds": 5,
            "mean_accuracy": round(float(cv_accs.mean()), 4),
            "std_accuracy": round(float(cv_accs.std()), 4),
            "mean_roc_auc": round(float(cv_aucs.mean()), 4),
            "mean_f1": round(float(cv_f1s.mean()), 4)
        },
        "confusion_matrix": {
            "true_negative": cm[0][0],
            "false_positive": cm[0][1],
            "false_negative": cm[1][0],
            "true_positive": cm[1][1]
        },
        "feature_importances": importances,
        "edge_case_verification": {
            "real_webcam": {"score": round(p_webcam, 4), "expected": "AUTHENTIC", "passed": p_webcam < 0.50},
            "real_studio": {"score": round(p_studio, 4), "expected": "AUTHENTIC", "passed": p_studio < 0.50},
            "full_frame_ai": {"score": round(p_ai, 4), "expected": "MANIPULATED", "passed": p_ai >= 0.50},
            "facial_deepfake": {"score": round(p_df, 4), "expected": "MANIPULATED", "passed": p_df >= 0.50}
        },
        "model_artifact": "models/forensic/fusion_head_v3.pkl",
        "active_configuration": {
            "USE_FINETUNED_HEAD": True,
            "FUSION_HEAD_PATH": "models/forensic/fusion_head_v3.pkl"
        }
    }

    with open(summary_path_1, "w") as f:
        json.dump(summary_data, f, indent=2)
    with open(summary_path_2, "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n[OK] Saved final summary to {summary_path_1}")


if __name__ == "__main__":
    main()
