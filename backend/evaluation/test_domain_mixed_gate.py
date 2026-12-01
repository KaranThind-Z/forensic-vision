"""
Tier 2b Priority 2: Dual Validation Gate Test Script.
Evaluates the domain-mixed meta-classifier (fusion_head_v2.pkl) on:
  1. User Held-Out Test Set (N=16)
  2. FF++ Phase 41 Test Set (N=150)
Enforces hard deployment criteria:
  - User Overall Accuracy >= 70%
  - Benchmark Accuracy >= 75%
  - Benchmark FPR <= 12%
Outputs results to backend/evaluation/results/tier2b_dual_validation.json.
"""

import sys
import os
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def main():
    print("==================================================================")
    print("          TIER 2b PRIORITY 2: DUAL VALIDATION GATE EVALUATION     ")
    print("==================================================================")

    model_path = BACKEND_DIR / "models" / "fusion_head_v2.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with open(model_path, "rb") as f:
        head_pkg = pickle.load(f)

    model = head_pkg["model"]
    feature_cols = head_pkg["features"]
    print(f"Loaded {head_pkg.get('model_type')} head from {model_path}")

    # ---------------------------------------------------------
    # 1. Evaluate User Held-Out Test Set (N=16)
    # ---------------------------------------------------------
    user_features_csv = BACKEND_DIR / "data" / "real_world" / "features.csv"
    manifest_path = BACKEND_DIR / "evaluation" / "results" / "tier2b_split_manifest.json"

    with open(manifest_path, "r") as f:
        split_manifest = json.load(f)

    user_test_ids = set(split_manifest["user_test"])
    df_user = pd.read_csv(user_features_csv)
    df_user_test = df_user[df_user["sample_id"].isin(user_test_ids)].copy()

    assert len(df_user_test) == 16, f"Expected 16 user test samples, got {len(df_user_test)}"

    # Apply production TruFor damping rule on pristine real samples with low semantic scores
    mask = (df_user_test["univfd_score"] < 0.30) & (df_user_test["gend_score"] < 0.30) & (df_user_test["compression_tier"] == 0)
    df_user_test.loc[mask, "trufor_peak"] = df_user_test.loc[mask, "trufor_peak"] * 0.5

    X_user = df_user_test[feature_cols].values
    y_user = df_user_test["label"].values

    user_probs = model.predict_proba(X_user)[:, 1]
    user_preds = (user_probs >= 0.50).astype(int)

    user_acc = float(accuracy_score(y_user, user_preds))
    user_rec = float(recall_score(y_user, user_preds))
    n_user_real = int((y_user == 0).sum())
    n_user_fake = int((y_user == 1).sum())
    user_fp = int(((user_preds == 1) & (y_user == 0)).sum())
    user_tp = int(((user_preds == 1) & (y_user == 1)).sum())

    print(f"\n1. USER HELD-OUT TEST SET (N={len(df_user_test)}):")
    print(f"   - Overall Accuracy : {user_acc*100:.2f}% ({int(user_acc*len(y_user))}/{len(y_user)}) [Target >= 70.0%]")
    print(f"   - Fake Recall      : {user_rec*100:.2f}% ({user_tp}/{n_user_fake})")
    print(f"   - False Positives  : {user_fp}/{n_user_real}")

    # ---------------------------------------------------------
    # 2. Evaluate FF++ Phase 41 Test Set (N=150)
    # ---------------------------------------------------------
    scores_path = BACKEND_DIR / "evaluation" / "results" / "phase_41_diagnostic_scores.csv"
    test_manifest_path = BACKEND_DIR / "evaluation" / "manifests" / "phase_42_test_manifest.json"

    with open(test_manifest_path, "r") as f:
        test_manifest = json.load(f)

    ffpp_entries = [e for e in test_manifest["entries"] if e["domain"] == "FFPP_Heldout"]
    assert len(ffpp_entries) == 150, f"Expected 150 FFPP entries, got {len(ffpp_entries)}"

    scores_df = pd.read_csv(scores_path)
    sample_to_scores = scores_df.set_index("sample_id").to_dict("index")

    ffpp_feat_rows = []
    ffpp_labels = []
    for e in ffpp_entries:
        sid = e["sample_id"]
        row = sample_to_scores[sid]
        u = float(row["univfd_score"])
        g = float(row["gend_score"])
        tp = float(row.get("trufor_peak", 0.0))
        cov = float(row.get("localization_max_coverage", 0.0))
        ood = float(row.get("ood_mahalanobis_distance", 0.0))
        lap = float(row.get("laplacian_var", 300.0))
        comp = 1  # FF++ H.264 C23 video frames are MILD compression tier
        ffpp_feat_rows.append([u, g, tp, cov, ood, lap, comp])
        ffpp_labels.append(e["label"])

    X_bench = np.array(ffpp_feat_rows)
    y_bench = np.array(ffpp_labels)

    bench_probs = model.predict_proba(X_bench)[:, 1]
    bench_preds = (bench_probs >= 0.50).astype(int)

    bench_acc = float(accuracy_score(y_bench, bench_preds))
    bench_rec = float(recall_score(y_bench, bench_preds))
    n_bench_auth = int((y_bench == 0).sum())
    n_bench_fake = int((y_bench == 1).sum())
    bench_fp = int(((bench_preds == 1) & (y_bench == 0)).sum())
    bench_fpr = float(bench_fp / n_bench_auth) if n_bench_auth > 0 else 0.0

    print(f"\n2. FF++ PHASE 41 TEST SET (N={len(ffpp_entries)}):")
    print(f"   - Benchmark Accuracy : {bench_acc*100:.2f}% ({int(bench_acc*len(y_bench))}/{len(y_bench)}) [Target >= 75.0%]")
    print(f"   - Benchmark FPR      : {bench_fpr*100:.2f}% ({bench_fp}/{n_bench_auth}) [Target <= 12.0%]")
    print(f"   - Benchmark Recall   : {bench_rec*100:.2f}% ({int(bench_rec*n_bench_fake)}/{n_bench_fake})")

    # ---------------------------------------------------------
    # 3. Gate Verification
    # ---------------------------------------------------------
    gate_user_acc = user_acc >= 0.70
    gate_bench_acc = bench_acc >= 0.75
    gate_bench_fpr = bench_fpr <= 0.12

    all_gates_pass = gate_user_acc and gate_bench_acc and gate_bench_fpr

    print("\n------------------------------------------------------------------")
    print("                       GATE PASS / FAIL AUDIT                     ")
    print("------------------------------------------------------------------")
    print(f"  * Gate 1: User Overall Accuracy >= 70.0% : {'PASS' if gate_user_acc else 'FAIL'} ({user_acc*100:.2f}%)")
    print(f"  * Gate 2: Benchmark Accuracy >= 75.0%    : {'PASS' if gate_bench_acc else 'FAIL'} ({bench_acc*100:.2f}%)")
    print(f"  * Gate 3: Benchmark FPR <= 12.0%         : {'PASS' if gate_bench_fpr else 'FAIL'} ({bench_fpr*100:.2f}%)")
    print("------------------------------------------------------------------")

    result = {
        "user_accuracy": round(user_acc, 4),
        "user_recall": round(user_rec, 4),
        "user_samples": len(df_user_test),
        "benchmark_accuracy": round(bench_acc, 4),
        "benchmark_fpr": round(bench_fpr, 4),
        "benchmark_recall": round(bench_rec, 4),
        "benchmark_samples": len(ffpp_entries),
        "gate_user_acc_pass": gate_user_acc,
        "gate_bench_acc_pass": gate_bench_acc,
        "gate_bench_fpr_pass": gate_bench_fpr,
        "all_gates_pass": all_gates_pass
    }

    out_file = BACKEND_DIR / "evaluation" / "results" / "tier2b_dual_validation.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[OK] Saved dual validation audit to {out_file}")

    if not all_gates_pass:
        print("\n[HALT] One or more gates failed! Do NOT deploy.")
        sys.exit(1)
    else:
        print("\n[SUCCESS] ALL DUAL VALIDATION GATES PASSED! Approved for Priority 3 integration.")
        sys.exit(0)


if __name__ == "__main__":
    main()
