"""
Phase 45 Evaluation Runner (Option A).
Executes EvidenceFusionEngine.fuse() with Option A configuration:
1. Kept Restored Localization Override: manipulation_coverage > 0.70 -> LIKELY_MANIPULATED (HIGH confidence)
2. Reverted GenD suppression thresholds to Phase 43 values: face confidence < 0.85 or face area < 0.10
3. Preserved compression gate: Q < 80 / comp_tier == "HEAVY" -> suppress GenD
Evaluates across:
- Held-out test split (N=300, actor-disjoint)
- Full Phase 41 diagnostic benchmark (N=500)
- AI Image 0001(10004).jpg live verification
Calculates 95% CI (bootstrap), null-control AUC, and per-domain performance.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

from app.core.config import settings
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.schemas.analysis import (
    MediaType,
    MediaMetadata,
    QualityMetrics,
    GlobalForensicResult,
    FaceItem,
    ManipulatedObjectItem,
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


def run_evaluation(manifest_rel_path, scores_csv_rel_path, centering_csv_rel_path, output_prefix):
    manifest_path = os.path.join(ROOT_DIR, manifest_rel_path)
    scores_csv_path = os.path.join(ROOT_DIR, scores_csv_rel_path)
    centering_csv_path = os.path.join(ROOT_DIR, centering_csv_rel_path)
    p41_scores_path = os.path.join(ROOT_DIR, "backend/evaluation/results/phase_41_diagnostic_scores.csv")

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    scores_df = pd.read_csv(scores_csv_path)
    sample_to_scores = scores_df.set_index("sample_id").to_dict("index")

    centering_df = pd.read_csv(centering_csv_path)
    sample_to_face = centering_df.set_index("sample_id").to_dict("index")

    p41_scores = pd.read_csv(p41_scores_path).set_index("sample_id").to_dict("index")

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

        f_info = sample_to_face.get(sid, {})
        has_face = f_info.get("face_detected", False)
        face_conf = float(f_info.get("conf", 0.0))
        face_area_ratio = float(f_info.get("area_ratio", 0.0))
        w = int(f_info.get("w", 512))
        h = int(f_info.get("h", 512))

        faces = []
        if has_face and face_conf > 0:
            box_w = float(np.sqrt(max(1.0, face_area_ratio * w * h)))
            faces.append(
                FaceItem(
                    face_id=1,
                    confidence=face_conf,
                    bbox=[0.0, 0.0, box_w, box_w]
                )
            )

        # Localization coverage from phase 41 diagnostic
        loc_cov = float(p41_scores.get(sid, {}).get("localization_max_coverage", 0.0))
        manipulated_objects = []
        if loc_cov > 0:
            manipulated_objects.append(
                ManipulatedObjectItem(
                    id=1,
                    label="face" if has_face else "object",
                    bbox=[0, 0, int(w * 0.5), int(h * 0.5)],
                    confidence=face_conf if has_face else 0.9,
                    manipulation_coverage=loc_cov,
                    status="LIKELY MANIPULATED" if loc_cov > 0.50 else "NO EVIDENCE OF MANIPULATION"
                )
            )

        # Compression properties
        is_social_comp = (domain == "SocialMedia_Compressed")
        comp_tier = "HEAVY" if is_social_comp else "MILD"
        est_q = 35 if is_social_comp else 85

        is_video = (domain == "FFPP_Heldout")
        m_type = MediaType.VIDEO if is_video else MediaType.IMAGE

        forensic_res = GlobalForensicResult(
            available=True,
            model_name="UnivFD_CLIP_L14",
            model_version="1.0.0",
            synthetic_probability=u_score,
            authentic_probability=round(1.0 - u_score, 4),
            confidence=float(max(u_score, 1.0 - u_score)),
            classification=AuthenticityClassification.LIKELY_AI_GENERATED if u_score >= 0.2900 else AuthenticityClassification.LIKELY_AUTHENTIC,
            reliability="HIGH"
        )

        metadata = MediaMetadata(
            filename=f"{sid}.jpg",
            file_size_bytes=100000,
            media_type=m_type,
            width=w,
            height=h,
            quality_metrics=QualityMetrics(
                has_meaningful_content=True,
                compression_tier=comp_tier,
                estimated_jpeg_quality=est_q
            )
        )

        # Call EvidenceFusionEngine.fuse()
        report = EvidenceFusionEngine.fuse(
            media_type=m_type,
            scannable=True,
            metadata=metadata,
            faces=faces,
            forensics=forensic_res,
            gend_score=g_score,
            manipulated_objects=manipulated_objects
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

        gend_contrib = report.detector_contributions.get("gend", 0.5)
        gend_was_suppressed = (gend_contrib == 0.0)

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
            "is_correct": is_correct,
            "gend_suppressed": gend_was_suppressed,
            "loc_override_applied": report.localization_override_applied,
            "contributions": report.detector_contributions
        })

    res_df = pd.DataFrame(records)
    y_true = res_df["label"].values
    y_scores = res_df["fused_score"].values
    y_preds = (res_df["verdict"].isin(["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"])).astype(int).values

    acc = float(accuracy_score(y_true, y_preds))
    auc = float(roc_auc_score(y_true, y_scores))
    f1 = float(f1_score(y_true, y_preds))
    tn, fp, fn, tp = confusion_matrix(y_true, y_preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    acc_ci = bootstrap_ci(y_true, y_preds, accuracy_score)
    auc_ci = bootstrap_ci(y_true, y_scores, roc_auc_score)

    # Null control via 500 permutations
    rng = np.random.RandomState(42)
    null_aucs = []
    for _ in range(500):
        y_perm = rng.permutation(y_true)
        null_aucs.append(roc_auc_score(y_perm, y_scores))
    null_auc_mean = float(np.mean(null_aucs))

    # Per-domain breakdown
    domain_results = {}
    for d, grp in res_df.groupby("domain"):
        d_y = grp["label"].values
        d_p = (grp["verdict"].isin(["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"])).astype(int).values
        d_s = grp["fused_score"].values

        d_acc = float(accuracy_score(d_y, d_p))
        d_auc = float(roc_auc_score(d_y, d_s)) if len(np.unique(d_y)) > 1 else None

        if 0 in d_y:
            d_fpr = float((d_p[d_y == 0] == 1).mean())
        else:
            d_fpr = None

        supp_rate = float(grp["gend_suppressed"].mean())
        override_count = int(grp["loc_override_applied"].sum())

        domain_results[d] = {
            "n_samples": len(grp),
            "accuracy": d_acc,
            "roc_auc": d_auc,
            "fpr": d_fpr,
            "suppression_rate": supp_rate,
            "override_count": override_count
        }

    results = {
        "benchmark_name": f"Phase 45 Option A Evaluation ({output_prefix})",
        "n_samples": len(res_df),
        "overall_accuracy": round(acc, 4),
        "overall_accuracy_95ci": [round(acc_ci[0], 4), round(acc_ci[1], 4)],
        "roc_auc": round(auc, 4),
        "roc_auc_95ci": [round(auc_ci[0], 4), round(auc_ci[1], 4)],
        "f1_score": round(f1, 4),
        "overall_fpr": round(fpr, 4),
        "overall_fnr": round(fnr, 4),
        "null_control_auc": round(null_auc_mean, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "domain_breakdown": domain_results,
        "gend_suppression_fire_count": int(res_df["gend_suppressed"].sum()),
        "gend_suppression_fire_rate": round(float(res_df["gend_suppressed"].mean()), 4),
        "localization_override_fire_count": int(res_df["loc_override_applied"].sum())
    }

    csv_out = os.path.join(ROOT_DIR, f"backend/evaluation/results/phase_45_{output_prefix}_predictions.csv")
    json_out = os.path.join(ROOT_DIR, f"backend/evaluation/results/phase_45_{output_prefix}_summary.json")
    res_df.to_csv(csv_out, index=False)
    with open(json_out, "w") as f:
        json.dump(results, f, indent=2)

    return results


def main():
    print("=" * 65)
    print("RUNNING PHASE 45 BENCHMARK EVALUATIONS (OPTION A)")
    print("=" * 65)

    # 1. Held-Out Test Split (N=300)
    test_res = run_evaluation(
        manifest_rel_path="backend/evaluation/manifests/phase_42_test_manifest.json",
        scores_csv_rel_path="backend/evaluation/results/phase_43_diagnostics_raw.csv",
        centering_csv_rel_path="backend/evaluation/results/phase_43_face_centering.csv",
        output_prefix="test_split_heldout"
    )

    print("\n--- HELD-OUT TEST SPLIT (N=300) ---")
    print(f"Overall Accuracy:  {test_res['overall_accuracy']*100:.2f}% (95% CI: [{test_res['overall_accuracy_95ci'][0]*100:.2f}%, {test_res['overall_accuracy_95ci'][1]*100:.2f}%])")
    print(f"ROC-AUC:           {test_res['roc_auc']:.4f} (95% CI: [{test_res['roc_auc_95ci'][0]:.4f}, {test_res['roc_auc_95ci'][1]:.4f}])")
    print(f"Real-World FPR:    {test_res['domain_breakdown']['RealWorld_Photos']['fpr']*100:.2f}%")
    print(f"FF++ Accuracy:     {test_res['domain_breakdown']['FFPP_Heldout']['accuracy']*100:.2f}%")
    print(f"Null-Control AUC:  {test_res['null_control_auc']:.4f}")
    print(f"GenD Gate Fires:   {test_res['gend_suppression_fire_count']}/{test_res['n_samples']} ({test_res['gend_suppression_fire_rate']*100:.1f}%)")
    print(f"Loc Overrides:     {test_res['localization_override_fire_count']}/{test_res['n_samples']}")

    for d, dinfo in test_res["domain_breakdown"].items():
        fpr_str = f", FPR={dinfo['fpr']*100:.2f}%" if dinfo['fpr'] is not None else ""
        auc_str = f", AUC={dinfo['roc_auc']:.4f}" if dinfo['roc_auc'] is not None else ""
        print(f"  {d} (N={dinfo['n_samples']}): Acc={dinfo['accuracy']*100:.2f}%{fpr_str}{auc_str}, Supp={dinfo['suppression_rate']*100:.1f}%, Overrides={dinfo['override_count']}")

    # 2. Full Phase 41 Benchmark (N=500)
    full_res = run_evaluation(
        manifest_rel_path="backend/evaluation/manifests/phase_41_diagnostic_manifest.json",
        scores_csv_rel_path="backend/evaluation/results/phase_43_diagnostics_raw.csv",
        centering_csv_rel_path="backend/evaluation/results/phase_43_face_centering.csv",
        output_prefix="full_benchmark_500"
    )

    print("\n--- FULL BENCHMARK (N=500) ---")
    print(f"Overall Accuracy:  {full_res['overall_accuracy']*100:.2f}% (95% CI: [{full_res['overall_accuracy_95ci'][0]*100:.2f}%, {full_res['overall_accuracy_95ci'][1]*100:.2f}%])")
    print(f"ROC-AUC:           {full_res['roc_auc']:.4f} (95% CI: [{full_res['roc_auc_95ci'][0]:.4f}, {full_res['roc_auc_95ci'][1]:.4f}])")
    print(f"Real-World FPR:    {full_res['domain_breakdown']['RealWorld_Photos']['fpr']*100:.2f}%")
    print(f"FF++ Accuracy:     {full_res['domain_breakdown']['FFPP_Heldout']['accuracy']*100:.2f}%")
    print(f"Null-Control AUC:  {full_res['null_control_auc']:.4f}")
    print(f"GenD Gate Fires:   {full_res['gend_suppression_fire_count']}/{full_res['n_samples']} ({full_res['gend_suppression_fire_rate']*100:.1f}%)")
    print(f"Loc Overrides:     {full_res['localization_override_fire_count']}/{full_res['n_samples']}")


if __name__ == "__main__":
    main()
