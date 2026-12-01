"""
Candidate D Experimental Evaluation Runner (Phase 10.5).

Evaluates the Phase 10.3A pilot raw evidence under:
1. Baseline Production Fusion (Control Group)
2. Candidate A (Spatial Corroboration)
3. Candidate B (Multi-Head TruFor)
4. Candidate C (Temporal Modulation)
5. Candidate D (Unified Multi-Factor Fusion)
6. Full 10-Component Ablation Matrix (A - J)

Generates standardized experimental CSV, JSON summary, and comparative metrics.
ISOLATED EVALUATION SCRIPT ONLY.
"""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evaluation.benchmark_schema import BinaryMetrics, MultiClassMetrics
from evaluation.confusion_matrix import build_confusion_matrix, format_confusion_matrix_markdown
from evaluation.experimental.candidate_d_config import CandidateDConfig
from evaluation.experimental.candidate_d_fusion import CandidateDFusionEngine
from evaluation.metrics import calculate_binary_metrics, calculate_multiclass_metrics


BASE_DIR = Path(__file__).resolve().parent.parent.parent


def load_pilot_csv(csv_path: Path) -> List[Dict[str, Any]]:
    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
    return records


def parse_float(val: Optional[str]) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def parse_bool(val: Optional[str]) -> bool:
    if val is None:
        return False
    return str(val).strip().lower() in ["true", "1", "yes"]


def evaluate_ablation_configurations(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluates 10 ablation configurations across the pilot dataset.
    """
    y_true_raw = [r["ground_truth"].upper() for r in records]
    y_true_binary = [0 if yt == "AUTHENTIC" else 1 for yt in y_true_raw]

    ablation_results = {}

    # Helper normalizer
    def norm_pred(p: str) -> str:
        p_up = (p or "INDETERMINATE").upper()
        if "AUTHENTIC" in p_up:
            return "AUTHENTIC"
        if "MANIPULATED" in p_up:
            return "MANIPULATED"
        if "AI_GENERATED" in p_up or "AI" in p_up:
            return "AI_GENERATED"
        return "INDETERMINATE"

    def compute_all_metrics(task_name: str, y_pred_raw: List[str]) -> Dict[str, Any]:
        y_pred_norm = [norm_pred(p) for p in y_pred_raw]
        mc = calculate_multiclass_metrics(y_true_raw, y_pred_norm)
        # Binary task: 0 = Authentic, 1 = Manipulated / Fake
        y_pred_bin = [0 if yp == "AUTHENTIC" else 1 for yp in y_pred_norm]
        bm = calculate_binary_metrics(y_true_binary, y_pred_bin, task_name=task_name)
        cm = build_confusion_matrix(y_true_raw, y_pred_norm)
        return {
            "task_name": task_name,
            "multiclass": mc.model_dump(),
            "binary": bm.model_dump(),
            "confusion_matrix": cm.model_dump(),
        }

    # Config A: UnivFD Global Alone (synth >= 0.65 -> Manipulated/AI, else Authentic)
    preds_a = []
    for r in records:
        s = parse_float(r.get("univfd_synthetic_probability")) or 0.0
        preds_a.append("LIKELY_AI_GENERATED" if s >= 0.65 else "LIKELY_AUTHENTIC")
    ablation_results["A_UnivFD_Global_Alone"] = compute_all_metrics("UnivFD Global Alone", preds_a)

    # Config B: TruFor Peak Alone (peak >= 0.65 -> Manipulated, else Authentic)
    preds_b = []
    for r in records:
        p = parse_float(r.get("trufor_peak_local_evidence")) or 0.0
        preds_b.append("LIKELY_MANIPULATED" if p >= 0.65 else "LIKELY_AUTHENTIC")
    ablation_results["B_TruFor_Peak_Alone"] = compute_all_metrics("TruFor Peak Alone (>=0.65)", preds_b)

    # Config C: TruFor Forgery Score Alone (forgery >= 0.60 -> Manipulated, else Authentic)
    preds_c = []
    for r in records:
        f = parse_float(r.get("trufor_forgery_detection_score")) or 0.0
        preds_c.append("LIKELY_MANIPULATED" if f >= 0.60 else "LIKELY_AUTHENTIC")
    ablation_results["C_TruFor_Forgery_Score_Alone"] = compute_all_metrics("TruFor Forgery Score Alone (>=0.60)", preds_c)

    # Config D: Spatial Overlap Alone (overlap >= 30% -> Manipulated, else Authentic)
    preds_d = []
    for r in records:
        ov = parse_float(r.get("subject_max_anomaly_overlap_pct")) or 0.0
        preds_d.append("LIKELY_MANIPULATED" if ov >= 30.0 else "LIKELY_AUTHENTIC")
    ablation_results["D_Spatial_Overlap_Alone"] = compute_all_metrics("Spatial Overlap Alone (>=30%)", preds_d)

    # Config E: Temporal Persistence Alone (persistent -> Manipulated, else Authentic)
    preds_e = []
    for r in records:
        persist = parse_bool(r.get("video_persistent_anomaly"))
        preds_e.append("LIKELY_MANIPULATED" if persist else "LIKELY_AUTHENTIC")
    ablation_results["E_Temporal_Persistence_Alone"] = compute_all_metrics("Temporal Persistence Alone", preds_e)

    # Config F: Baseline Production Fusion (Frozen Control Group)
    preds_f = [r.get("final_verdict") for r in records]
    ablation_results["F_Baseline_Production_Fusion"] = compute_all_metrics("Baseline Production Fusion (Control Group)", preds_f)

    # Config G: Candidate A (Spatial Corroboration: Peak >= 0.65 AND Overlap >= 30%)
    preds_g = []
    for r in records:
        p = parse_float(r.get("trufor_peak_local_evidence")) or 0.0
        ov = parse_float(r.get("subject_max_anomaly_overlap_pct")) or 0.0
        persist = parse_bool(r.get("video_persistent_anomaly"))
        if p >= 0.65 and ov >= 30.0 and persist:
            preds_g.append("LIKELY_MANIPULATED")
        elif (parse_float(r.get("univfd_synthetic_probability")) or 0.0) <= 0.35 and ov < 30.0:
            preds_g.append("LIKELY_AUTHENTIC")
        else:
            preds_g.append("INDETERMINATE")
    ablation_results["G_Candidate_A_Spatial"] = compute_all_metrics("Candidate A (Spatial Corroboration)", preds_g)

    # Config H: Candidate B (Multi-Head TruFor: Peak >= 0.70 AND Forgery >= 0.60)
    preds_h = []
    for r in records:
        p = parse_float(r.get("trufor_peak_local_evidence")) or 0.0
        f = parse_float(r.get("trufor_forgery_detection_score")) or 0.0
        persist = parse_bool(r.get("video_persistent_anomaly"))
        g = parse_float(r.get("univfd_synthetic_probability")) or 0.0
        if p >= 0.70 and f >= 0.60 and persist:
            preds_h.append("LIKELY_MANIPULATED")
        elif g <= 0.35 and f < 0.45:
            preds_h.append("LIKELY_AUTHENTIC")
        else:
            preds_h.append("INDETERMINATE")
    ablation_results["H_Candidate_B_MultiHead"] = compute_all_metrics("Candidate B (Multi-Head TruFor)", preds_h)

    # Config I: Candidate C (Temporal Confidence Modulation - Uncorroborated peak -> INDETERMINATE)
    preds_i = []
    for r in records:
        p = parse_float(r.get("trufor_peak_local_evidence")) or 0.0
        g = parse_float(r.get("univfd_synthetic_probability")) or 0.0
        f = parse_float(r.get("trufor_forgery_detection_score")) or 0.0
        if g >= 0.65:
            preds_i.append("LIKELY_AI_GENERATED")
        elif p >= 0.70 and f >= 0.65:
            preds_i.append("LIKELY_MANIPULATED")
        elif g <= 0.35 and p >= 0.65:
            preds_i.append("INDETERMINATE")
        elif g <= 0.35 and f < 0.45:
            preds_i.append("LIKELY_AUTHENTIC")
        else:
            preds_i.append("INDETERMINATE")
    ablation_results["I_Candidate_C_TemporalModulation"] = compute_all_metrics("Candidate C (Temporal Modulation)", preds_i)

    # Config J: Candidate D (Unified Multi-Factor Video Evidence Fusion)
    preds_j = []
    for r in records:
        g = parse_float(r.get("univfd_synthetic_probability"))
        p = parse_float(r.get("trufor_peak_local_evidence"))
        f = parse_float(r.get("trufor_forgery_detection_score"))
        ov = parse_float(r.get("subject_max_anomaly_overlap_pct"))
        persist = parse_bool(r.get("video_persistent_anomaly"))
        susp_pct = parse_float(r.get("video_suspicious_frame_pct"))
        
        verdict, _, _ = CandidateDFusionEngine.evaluate_sample(
            univfd_synthetic_probability=g,
            trufor_peak_local_evidence=p,
            trufor_forgery_score=f,
            subject_max_anomaly_overlap_pct=ov,
            video_persistent_anomaly=persist,
            video_suspicious_frame_pct=susp_pct,
        )
        preds_j.append(verdict)
    ablation_results["J_Candidate_D_UnifiedMultiFactor"] = compute_all_metrics("Candidate D (Unified Multi-Factor)", preds_j)

    return ablation_results


def run_candidate_d_experiment(
    pilot_csv_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes full Phase 10.5 experimental validation workflow.
    """
    output_dir = output_dir or (BASE_DIR / "evaluation" / "results")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Locate latest raw evaluation CSV if not provided
    if pilot_csv_path is None:
        csv_candidates = list(output_dir.glob("raw_evaluations_*.csv"))
        if not csv_candidates:
            raise FileNotFoundError(f"No raw evaluation CSV files found in {output_dir}")
        pilot_csv_path = sorted(csv_candidates)[-1]

    records = load_pilot_csv(pilot_csv_path)

    # Run Candidate D per sample
    comparison_rows = []
    for r in records:
        g = parse_float(r.get("univfd_synthetic_probability"))
        p = parse_float(r.get("trufor_peak_local_evidence"))
        f = parse_float(r.get("trufor_forgery_detection_score"))
        ov = parse_float(r.get("subject_max_anomaly_overlap_pct"))
        persist = parse_bool(r.get("video_persistent_anomaly"))
        susp_pct = parse_float(r.get("video_suspicious_frame_pct"))

        cand_verdict, cand_conf, cand_reason = CandidateDFusionEngine.evaluate_sample(
            univfd_synthetic_probability=g,
            trufor_peak_local_evidence=p,
            trufor_forgery_score=f,
            subject_max_anomaly_overlap_pct=ov,
            video_persistent_anomaly=persist,
            video_suspicious_frame_pct=susp_pct,
        )

        comparison_rows.append({
            "sample_id": r.get("sample_id"),
            "ground_truth": r.get("ground_truth"),
            "manipulation_type": r.get("manipulation_type"),
            "generator_family": r.get("generator_family"),
            "baseline_verdict": r.get("final_verdict"),
            "candidate_d_verdict": cand_verdict,
            "candidate_d_confidence": cand_conf,
            "candidate_d_decision_reason": cand_reason,
            "univfd_synthetic_probability": g,
            "trufor_peak_local_evidence": p,
            "trufor_forgery_detection_score": f,
            "subject_max_anomaly_overlap_pct": ov,
            "video_persistent_anomaly": persist,
            "video_suspicious_frame_pct": susp_pct,
        })

    # Run Ablation Comparison
    ablation_matrix = evaluate_ablation_configurations(records)

    # Save Comparison CSV
    comp_csv_path = output_dir / f"candidate_d_comparison_{timestamp_str}.csv"
    if comparison_rows:
        keys = list(comparison_rows[0].keys())
        with open(comp_csv_path, "w", newline="", encoding="utf-8") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=keys)
            writer.writeheader()
            writer.writerows(comparison_rows)

    # Compile Summary JSON
    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "experiment_name": "Phase 10.5 Candidate D Controlled Validation",
        "pilot_csv_source": str(pilot_csv_path),
        "total_samples": len(records),
        "available_compression_tiers": ["C23"],
        "experimental_config": CandidateDConfig.to_dict(),
        "baseline_metrics": ablation_matrix["F_Baseline_Production_Fusion"],
        "candidate_d_metrics": ablation_matrix["J_Candidate_D_UnifiedMultiFactor"],
        "ablation_matrix": ablation_matrix,
        "sample_comparisons": comparison_rows,
    }

    summary_json_path = output_dir / f"candidate_d_summary_{timestamp_str}.json"
    with open(summary_json_path, "w", encoding="utf-8") as f_out:
        json.dump(summary_data, f_out, indent=2)

    return summary_data


if __name__ == "__main__":
    res = run_candidate_d_experiment()
    print("=== Candidate D Experimental Run Finished Successfully ===")
    bm = res["candidate_d_metrics"]["binary"]
    print(f"Candidate D Accuracy: {bm.get('accuracy')}")
    print(f"Candidate D Precision: {bm.get('precision')}")
    print(f"Candidate D Recall: {bm.get('recall')}")
    print(f"Candidate D Specificity: {bm.get('specificity')}")
    print(f"Candidate D F1: {bm.get('f1_score')}")
