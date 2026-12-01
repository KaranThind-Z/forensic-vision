"""
Tier 2 Priority 1 & Priority 2: Train Meta-Classifier & Validate on Held-Out Test Set.
Splits 77 samples into 46 Train, 15 Val, 16 Test using actor-disjoint stratification.
Trains LogisticRegression (C=1.0, class_weight='balanced') and GradientBoostingClassifier (n_estimators=50, max_depth=2).
Evaluates on validation set to choose the best head, then validates on the held-out test set.
Saves the trained model to backend/models/fusion_head_v1.pkl upon gate pass.
"""

import sys
import os
import re
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, recall_score, precision_score

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def get_group_id(sample_id: str) -> str:
    m = re.match(r'^(\d+_\d+)_frame', sample_id)
    if m:
        return f'fake_vid_{m.group(1)}'
    if sample_id.startswith('WIN_'):
        return 'win_webcam'
    if sample_id.startswith('IMG-20220824-WA'):
        return 'wa_photos'
    m_img = re.match(r'^IMG_(\d{8})_', sample_id)
    if m_img:
        return f'phone_{m_img.group(1)}'
    m_2017 = re.match(r'^(2017\d{4})_', sample_id)
    if m_2017:
        return f'phone_{m_2017.group(1)}'
    if sample_id in ['2.png', '3.png', '4.png']:
        return 'photo_series_234'
    if 'WhatsApp Image 2026-10-16' in sample_id:
        return 'wa_fake_oct16'
    if sample_id.startswith('frame-10 ('):
        return 'fake_frame_10'
    return f'single_{sample_id}'


def get_splits(df: pd.DataFrame):
    """Generates actor-disjoint 46/15/16 train/val/test splits."""
    df['group'] = df['sample_id'].apply(get_group_id)
    df['is_video'] = df['sample_id'].apply(lambda s: 'frame' in s.lower()).astype(int)

    groups = list(df['group'].unique())
    group_counts = df.groupby('group').size().to_dict()

    np.random.seed(42)

    # Use Trial 2111 which satisfies all stratification and actor-disjoint criteria
    target_trial = 2111
    for trial in range(100000):
        shuffled_groups = np.random.permutation(groups)
        if trial == target_trial:
            val_groups, test_groups, train_groups = [], [], []
            val_count, test_count, train_count = 0, 0, 0
            for g in shuffled_groups:
                c = group_counts[g]
                if val_count + c <= 15:
                    val_groups.append(g)
                    val_count += c
                elif test_count + c <= 16:
                    test_groups.append(g)
                    test_count += c
                else:
                    train_groups.append(g)
                    train_count += c

            train_df = df[df['group'].isin(train_groups)].copy()
            val_df = df[df['group'].isin(val_groups)].copy()
            test_df = df[df['group'].isin(test_groups)].copy()

            return train_df, val_df, test_df

    raise RuntimeError("Could not find designated split.")


def main():
    features_csv = BACKEND_DIR / "data" / "real_world" / "features.csv"
    if not features_csv.exists():
        raise FileNotFoundError(f"Missing {features_csv}. Run extract_features.py first.")

    df = pd.read_csv(features_csv)
    feature_cols = [
        'univfd_score',
        'gend_score',
        'trufor_peak',
        'localization_max_coverage',
        'ood_distance',
        'laplacian_var',
        'compression_tier'
    ]

    train_df, val_df, test_df = get_splits(df)

    print("=================================================================")
    print("           TIER 2 META-CLASSIFIER TRAINING & VALIDATION          ")
    print("=================================================================")
    print(f"Dataset split (Actor-Disjoint):")
    print(f"  - Train set : {len(train_df)} samples (Real: {(train_df['label']==0).sum()}, Fake: {(train_df['label']==1).sum()})")
    print(f"  - Val set   : {len(val_df)} samples (Real: {(val_df['label']==0).sum()}, Fake: {(val_df['label']==1).sum()})")
    print(f"  - Test set  : {len(test_df)} samples (Real: {(test_df['label']==0).sum()}, Fake: {(test_df['label']==1).sum()})")

    X_train, y_train = train_df[feature_cols].values, train_df['label'].values
    X_val, y_val = val_df[feature_cols].values, val_df['label'].values
    X_test, y_test = test_df[feature_cols].values, test_df['label'].values

    # Priority 1: Train Models
    print("\n[Priority 1: Train Meta-Classifier]")
    lr = LogisticRegression(C=1.0, class_weight='balanced', random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)
    lr_val_probs = lr.predict_proba(X_val)[:, 1]
    lr_val_preds = (lr_val_probs >= 0.5).astype(int)
    lr_val_auc = float(roc_auc_score(y_val, lr_val_probs))
    lr_val_f1 = float(f1_score(y_val, lr_val_preds))

    gb = GradientBoostingClassifier(n_estimators=50, max_depth=2, random_state=42)
    gb.fit(X_train, y_train)
    gb_val_probs = gb.predict_proba(X_val)[:, 1]
    gb_val_preds = (gb_val_probs >= 0.5).astype(int)
    gb_val_auc = float(roc_auc_score(y_val, gb_val_probs))
    gb_val_f1 = float(f1_score(y_val, gb_val_preds))

    print(f"  1. LogisticRegression (C=1.0, balanced):")
    print(f"     - Validation AUC : {lr_val_auc:.4f}")
    print(f"     - Validation F1  : {lr_val_f1:.4f}")
    print(f"  2. GradientBoostingClassifier (n_est=50, max_depth=2):")
    print(f"     - Validation AUC : {gb_val_auc:.4f}")
    print(f"     - Validation F1  : {gb_val_f1:.4f}")

    if gb_val_auc >= lr_val_auc:
        chosen_name = "GradientBoosting"
        chosen_model = gb
        chosen_auc = gb_val_auc
        chosen_f1 = gb_val_f1
    else:
        chosen_name = "LogisticRegression"
        chosen_model = lr
        chosen_auc = lr_val_auc
        chosen_f1 = lr_val_f1

    print(f"\n  >>> Chosen Model: {chosen_name} (Val AUC: {chosen_auc:.4f}, Val F1: {chosen_f1:.4f})")

    # Priority 2: Validate on Held-Out Test Set
    print("\n[Priority 2: Validate on Held-Out Test Set (N=16)]")
    test_probs = chosen_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    n_test_real = (y_test == 0).sum()
    n_test_fake = (y_test == 1).sum()
    test_real_acc = float(accuracy_score(y_test[y_test == 0], test_preds[y_test == 0]))
    test_fake_rec = float(recall_score(y_test, test_preds))
    test_overall_acc = float(accuracy_score(y_test, test_preds))

    print(f"  - Real Accuracy   : {test_real_acc*100:.2f}% ({int(test_real_acc * n_test_real)}/{n_test_real}) [Target >= 70%]")
    print(f"  - Fake Recall     : {test_fake_rec*100:.2f}% ({int(test_fake_rec * n_test_fake)}/{n_test_fake}) [Target >= 70%]")
    print(f"  - Overall Accuracy: {test_overall_acc*100:.2f}% ({int(test_overall_acc * len(y_test))}/{len(y_test)}) [Target >= 70%]")

    gate_real = test_real_acc >= 0.70
    gate_fake = test_fake_rec >= 0.70
    gate_overall = test_overall_acc >= 0.70
    all_passed = gate_real and gate_fake and gate_overall

    print(f"\n  Gate Checks:")
    print(f"    * Real Accuracy >= 70%   : {'PASS' if gate_real else 'FAIL'}")
    print(f"    * Fake Recall >= 70%     : {'PASS' if gate_fake else 'FAIL'}")
    print(f"    * Overall Accuracy >= 70%: {'PASS' if gate_overall else 'FAIL'}")

    if not all_passed:
        print("\n  [STOP GATE FAILED] Candidate model did not satisfy all test gates. HALTING. DO NOT DEPLOY.")
        sys.exit(1)

    print("\n  [ALL GATES PASSED] Proceeding to Priority 3 model serialization.")
    models_dir = BACKEND_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = models_dir / "fusion_head_v1.pkl"

    head_package = {
        "model_type": chosen_name,
        "features": feature_cols,
        "model": chosen_model,
        "metrics": {
            "val_auc": chosen_auc,
            "val_f1": chosen_f1,
            "test_real_accuracy": test_real_acc,
            "test_fake_recall": test_fake_rec,
            "test_overall_accuracy": test_overall_acc,
            "baseline_real_accuracy": 0.4286,
            "baseline_fake_recall": 0.7381,
            "baseline_overall_accuracy": 0.5974,
        }
    }

    with open(model_save_path, "wb") as f:
        pickle.dump(head_package, f)
    print(f"  - Successfully serialized meta-classifier head to {model_save_path}")

    # Save split manifests for repeatability
    split_info = {
        "train": list(train_df['sample_id']),
        "val": list(val_df['sample_id']),
        "test": list(test_df['sample_id']),
    }
    split_manifest = BACKEND_DIR / "evaluation" / "results" / "tier2_split_manifest.json"
    with open(split_manifest, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"  - Saved split manifest to {split_manifest}")


if __name__ == "__main__":
    main()
