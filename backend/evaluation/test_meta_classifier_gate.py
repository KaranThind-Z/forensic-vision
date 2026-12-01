"""
Tier 2 Priority 2: Standalone Held-Out Test Set Gate Validation.
Verifies that the serialized fusion head strictly satisfies:
- Real Accuracy >= 70%
- Fake Recall >= 70%
- Overall Accuracy >= 70%
"""

import sys
import pickle
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

BACKEND_DIR = Path(__file__).resolve().parent.parent

def main():
    head_path = BACKEND_DIR / "models" / "fusion_head_v1.pkl"
    manifest_path = BACKEND_DIR / "evaluation" / "results" / "tier2_split_manifest.json"
    features_csv = BACKEND_DIR / "data" / "real_world" / "features.csv"

    with open(head_path, "rb") as f:
        head_pkg = pickle.load(f)
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    df = pd.read_csv(features_csv)

    test_ids = set(manifest["test"])
    test_df = df[df["sample_id"].isin(test_ids)].copy()

    feature_cols = head_pkg["features"]
    model = head_pkg["model"]

    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    n_real = (y_test == 0).sum()
    n_fake = (y_test == 1).sum()
    real_acc = accuracy_score(y_test[y_test == 0], preds[y_test == 0])
    fake_rec = recall_score(y_test, preds)
    ov_acc = accuracy_score(y_test, preds)

    print("==================================================")
    print("      HELD-OUT TEST SET GATE VERIFICATION (N=16)  ")
    print("==================================================")
    print(f"Model: {head_pkg['model_type']}")
    print(f"Real Accuracy   : {real_acc*100:.2f}% ({int(real_acc * n_real)}/{n_real}) [Required >= 70%]")
    print(f"Fake Recall     : {fake_rec*100:.2f}% ({int(fake_rec * n_fake)}/{n_fake}) [Required >= 70%]")
    print(f"Overall Accuracy: {ov_acc*100:.2f}% ({int(ov_acc * len(y_test))}/{len(y_test)}) [Required >= 70%]")

    assert real_acc >= 0.70, f"Real accuracy {real_acc} < 0.70"
    assert fake_rec >= 0.70, f"Fake recall {fake_rec} < 0.70"
    assert ov_acc >= 0.70, f"Overall accuracy {ov_acc} < 0.70"
    print("STATUS: ALL PRIORITY 2 GATES PASSED")

if __name__ == "__main__":
    main()
