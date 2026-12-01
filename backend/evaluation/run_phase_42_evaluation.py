"""
Phase 42 Evaluation Runner.
Executes the simplified 2-model EvidenceFusionEngine.fuse() across:
1. Held-out test split (N=300, actor-disjoint)
2. Full Phase 41 diagnostic benchmark (N=500)
Calculates 95% CI, null controls, and per-domain failure rates.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.config import settings
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.schemas.analysis import (
    MediaType,
    MediaMetadata,
    QualityMetrics,
    GlobalForensicResult,
    AuthenticityClassification,
)


def bootstrap_ci(y_true, y_pred_or_score, metric_fn, n_bootstraps=2000, seed=42):
    rng = np.random.RandomState(seed)
    scores = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2 and metric_fn == roc_auc_score:
            continue
        scores.append(metric_fn(y_true[idx], y_pred_or_score[idx]))
    if not scores:
        return 0.0, 0.0
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def run_evaluation(manifest_path, scores_csv_path, output_prefix):
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    scores_df = pd.read_csv(scores_csv_path)
    sample_to_scores = scores_df.set_index("sample_id").to_dict("index")

    entries = manifest["entries"]
    records = []

    for e in entries:
        sid = e["sample_id"]
        gt = e["ground_truth"]
        label = e["label"]
        domain = e["domain"]
        technique = e.get("technique", "none")

        row = sample_to_scores[sid]
        u_score = float(row["univfd_score"])
        g_score = float(row["gend_score"])

        # Construct GlobalForensicResult for UnivFD
        forensic_res = GlobalForensicResult(
            available=True,
            model_name="UnivFD_CLIP_L14",
            model_version="1.0.0",
            synthetic_probability=u_score,
            authentic_probability=round(1.0 - u_score, 4),
            confidence=float(max(u_score, 1.0 - u_score)),
            classification=AuthenticityClassification.LIKELY_AI_GENERATED if u_score >= settings.FUSION_SIMPLE_THRESHOLD else AuthenticityClassification.LIKELY_AUTHENTIC,
            reliability="HIGH"
        )

        metadata = MediaMetadata(
            filename=f"{sid}.jpg",
            file_size_bytes=100000,
            media_type=MediaType.IMAGE,
            quality_metrics=QualityMetrics(
                has_meaningful_content=True,
                compression_tier="MILD"
            )
        )

        # Call the actual simplified EvidenceFusionEngine.fuse
        report = EvidenceFusionEngine.fuse(
            media_type=MediaType.IMAGE,
            scannable=True,
            metadata=metadata,
            forensics=forensic_res,
            gend_score=g_score
        )

        fused_verdict = report.final_assessment.value
        fused_score = float(report.meta_fusion_confidence or 0.5)

        # Correctness mapping
        if gt == "MANIPULATED":
            is_correct = (fused_verdict in ["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"])
        elif gt == "AUTHENTIC":
            is_correct = (fused_verdict == "LIKELY_AUTHENTIC")
        else:
            is_correct = False

        records.append({
            "sample_id": sid,
            "domain": domain,
            "technique": technique,
            "ground_truth": gt,
            "label": label,
            "univfd_score": u_score,
            "gend_score": g_score,
            "fused_score": fused_score,
            "verdict": fused_verdict,
            "confidence": report.confidence_level.value,
            "is_correct": is_correct
        })

    res_df = pd.DataFrame(records)
    csv_out = f"backend/evaluation/results/{output_prefix}_scores.csv"
    res_df.to_csv(csv_out, index=False)

    y_true = res_df["label"].values
    fused_scores = res_df["fused_score"].values
    preds = np.array([1 if r["verdict"] in ["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"] else 0 for r in records])

    acc = float(accuracy_score(y_true, preds))
    acc_ci = bootstrap_ci(y_true, preds, accuracy_score)

    auc = float(roc_auc_score(y_true, fused_scores))
    auc_ci = bootstrap_ci(y_true, fused_scores, roc_auc_score)

    f1 = float(f1_score(y_true, preds))
    f1_ci = bootstrap_ci(y_true, preds, f1_score)

    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    overall_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    # Null control: shuffle labels
    rng = np.random.RandomState(42)
    null_labels = rng.permutation(y_true)
    null_auc = float(roc_auc_score(null_labels, fused_scores))
    null_acc = float(accuracy_score(null_labels, preds))

    # Real-World Photos FPR
    rw_mask = res_df["domain"] == "RealWorld_Photos"
    if rw_mask.sum() > 0:
        rw_preds = preds[rw_mask]
        rw_fp = int((rw_preds == 1).sum())
        rw_fpr = float(rw_fp / rw_mask.sum())
    else:
        rw_fp, rw_fpr = 0, 0.0

    # Per domain failure rates
    domain_stats = {}
    for d in res_df["domain"].unique():
        sub = res_df[res_df["domain"] == d]
        n_sub = len(sub)
        n_corr = int(sub["is_correct"].sum())
        fail_rate = float(1.0 - (n_corr / n_sub))
        domain_stats[d] = {
            "n_samples": n_sub,
            "correct": n_corr,
            "accuracy": round(float(n_corr / n_sub), 4),
            "failure_rate": round(fail_rate, 4)
        }

    summary = {
        "output_prefix": output_prefix,
        "n_samples": len(records),
        "threshold": float(settings.FUSION_SIMPLE_THRESHOLD),
        "accuracy": round(acc, 4),
        "accuracy_95_ci": [round(acc_ci[0], 4), round(acc_ci[1], 4)],
        "roc_auc": round(auc, 4),
        "roc_auc_95_ci": [round(auc_ci[0], 4), round(auc_ci[1], 4)],
        "f1": round(f1, 4),
        "f1_95_ci": [round(f1_ci[0], 4), round(f1_ci[1], 4)],
        "overall_fpr": round(overall_fpr, 4),
        "real_world_fpr": round(rw_fpr, 4),
        "real_world_fp_count": rw_fp,
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
        "null_control": {
            "null_roc_auc": round(null_auc, 4),
            "null_accuracy": round(null_acc, 4)
        },
        "per_domain_stats": domain_stats
    }

    json_out = f"backend/evaluation/results/{output_prefix}_summary.json"
    with open(json_out, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def main():
    scores_path = "backend/evaluation/results/phase_41_diagnostic_scores.csv"

    print("Running Evaluation on HELD-OUT TEST SPLIT (N=300)...")
    test_manifest = "backend/evaluation/manifests/phase_42_test_manifest.json"
    test_summary = run_evaluation(test_manifest, scores_path, "phase_42_heldout_test")
    print(f"Test Accuracy: {test_summary['accuracy']*100:.2f}% (CI: {test_summary['accuracy_95_ci']})")
    print(f"Test ROC-AUC: {test_summary['roc_auc']:.4f} (CI: {test_summary['roc_auc_95_ci']})")
    print(f"Test Overall FPR: {test_summary['overall_fpr']*100:.2f}%")
    print(f"Test Real-World FPR: {test_summary['real_world_fpr']*100:.2f}%")
    print(f"Null-Control AUC: {test_summary['null_control']['null_roc_auc']:.4f}")

    print("\nRunning Evaluation on FULL PHASE 41 MANIFEST (N=500)...")
    full_manifest = "backend/evaluation/manifests/phase_41_diagnostic_manifest.json"
    full_summary = run_evaluation(full_manifest, scores_path, "phase_42_full_diagnostic")
    print(f"Full Accuracy: {full_summary['accuracy']*100:.2f}% (CI: {full_summary['accuracy_95_ci']})")
    print(f"Full ROC-AUC: {full_summary['roc_auc']:.4f} (CI: {full_summary['roc_auc_95_ci']})")
    print(f"Full Overall FPR: {full_summary['overall_fpr']*100:.2f}%")
    print(f"Full Real-World FPR: {full_summary['real_world_fpr']*100:.2f}%")
    print(f"Null-Control AUC: {full_summary['null_control']['null_roc_auc']:.4f}")


if __name__ == "__main__":
    main()
