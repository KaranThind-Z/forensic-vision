"""
Held-Out C23 Evaluation Runner for Zero-Training / Zero-Fine-Tuning Detectors.
Evaluates NPR, GenD, and FTCN on faceforensics_c23_heldout_manifest.json (200 samples).
"""

import os
import sys
import json
import time
from typing import Dict, Any, List
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from common.results import DetectorResult
from image.npr_adapter import NPRAdapter
from image.gend_adapter import GenDAdapter
from video.ftcn_adapter import FTCNAdapter

MANIFEST_PATH = os.path.join(
    CURRENT_DIR, "..", "manifests", "faceforensics_c23_heldout_manifest.json"
)
OUTPUT_RESULTS_PATH = os.path.join(
    CURRENT_DIR, "..", "results", "zero_training_heldout_c23_results.json"
)
CHECKPOINT_RAW_PATH = os.path.join(
    CURRENT_DIR, "..", "results", "zero_training_heldout_raw_checkpoint.json"
)


def load_manifest(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_distribution_stats(scores: List[float]) -> Dict[str, float]:
    if not scores:
        return {
            "count": 0, "min": 0.0, "max": 0.0, "mean": 0.0,
            "median": 0.0, "std": 0.0, "p25": 0.0, "p75": 0.0, "p90": 0.0
        }
    arr = np.array(scores)
    return {
        "count": len(arr),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6)
    }


def compute_binary_metrics(ground_truths: List[int], predicted_scores: List[float], threshold: float = 0.5) -> Dict[str, Any]:
    y_true = np.array(ground_truths)
    y_scores = np.array(predicted_scores)
    y_pred = (y_scores >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    n = len(y_true)
    acc = (tp + tn) / n if n > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Mann-Whitney U for ROC-AUC
    pos = y_scores[y_true == 1]
    neg = y_scores[y_true == 0]
    if len(pos) > 0 and len(neg) > 0:
        u_score = 0.0
        for p in pos:
            for ng in neg:
                if p > ng:
                    u_score += 1.0
                elif p == ng:
                    u_score += 0.5
        auc = u_score / (len(pos) * len(neg))
    else:
        auc = 0.5

    auth_scores = [float(s) for s, gt in zip(y_scores, y_true) if gt == 0]
    fake_scores = [float(s) for s, gt in zip(y_scores, y_true) if gt == 1]

    return {
        "sample_count": n,
        "authentic_count": len(neg),
        "manipulated_count": len(pos),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "specificity": round(float(spec), 4),
        "false_positive_rate": round(float(fpr), 4),
        "false_negative_rate": round(float(fnr), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "authentic_distribution": compute_distribution_stats(auth_scores),
        "manipulated_distribution": compute_distribution_stats(fake_scores),
        "score_separation": round(float(np.mean(fake_scores) - np.mean(auth_scores)), 4) if (auth_scores and fake_scores) else 0.0
    }


def run_heldout_evaluation():
    print(f"=== Starting Phase 10.7: Held-Out C23 Evaluation ===")
    print(f"Loading manifest: {MANIFEST_PATH}")
    manifest = load_manifest(MANIFEST_PATH)
    entries = manifest.get("entries", [])
    total_samples = len(entries)
    print(f"Total held-out samples: {total_samples}")

    # Check for existing checkpoint to enable safe resume
    evaluated_records = {}
    if os.path.exists(CHECKPOINT_RAW_PATH):
        try:
            with open(CHECKPOINT_RAW_PATH, "r", encoding="utf-8") as f:
                evaluated_records = json.load(f)
            print(f"[Resume] Found existing raw checkpoint with {len(evaluated_records)} evaluated samples.")
        except Exception as e:
            print(f"[Warning] Could not load checkpoint: {e}")

    # Initialize detectors
    print("\n--- Initializing Pretrained Detectors ---")
    npr = NPRAdapter()
    gend = GenDAdapter()
    ftcn = FTCNAdapter()

    detectors = {
        "NPR": npr,
        "GenD_CLIP_L_14": gend,
        "FTCN": ftcn
    }

    start_eval_time = time.time()

    for idx, entry in enumerate(entries, 1):
        sample_id = entry["sample_id"]
        file_path = entry["file_path"]
        ground_truth = entry["ground_truth"]
        gt_binary = 1 if ground_truth == "MANIPULATED" else 0
        manipulation_type = entry.get("manipulation_type", "none")
        generator_family = entry.get("generator_family", "Camera_Original")

        if sample_id in evaluated_records:
            print(f"[{idx}/{total_samples}] {sample_id} ({ground_truth}) - Already evaluated in checkpoint.")
            continue

        print(f"[{idx}/{total_samples}] Processing {sample_id} | GT: {ground_truth} | Family: {generator_family}...")
        sample_preds = {}

        for det_name, det_adapter in detectors.items():
            t0 = time.perf_counter()
            try:
                res: DetectorResult = det_adapter.predict(file_path, is_video=True)
                sample_preds[det_name] = {
                    "score": res.prediction_score,
                    "label": res.prediction_label,
                    "time_ms": res.inference_time_ms,
                    "error": res.error
                }
            except Exception as ex:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                sample_preds[det_name] = {
                    "score": 0.5,
                    "label": "ERROR",
                    "time_ms": elapsed_ms,
                    "error": str(ex)
                }

        evaluated_records[sample_id] = {
            "sample_id": sample_id,
            "file_path": file_path,
            "ground_truth": ground_truth,
            "gt_binary": gt_binary,
            "manipulation_type": manipulation_type,
            "generator_family": generator_family,
            "predictions": sample_preds
        }

        # Periodic checkpoint save every 5 samples
        if idx % 5 == 0 or idx == total_samples:
            with open(CHECKPOINT_RAW_PATH, "w", encoding="utf-8") as f:
                json.dump(evaluated_records, f, indent=2)

    total_eval_duration = time.time() - start_eval_time
    print(f"\nEvaluation loop completed in {total_eval_duration:.1f}s.")

    # Aggregate results
    all_samples = list(evaluated_records.values())
    detector_names = ["NPR", "GenD_CLIP_L_14", "FTCN"]

    overall_metrics = {}
    family_metrics = {}
    latencies = {name: [] for name in detector_names}
    failures = {name: 0 for name in detector_names}

    # Group by family
    families = sorted(list(set(s["generator_family"] for s in all_samples)))
    for fam in families:
        family_metrics[fam] = {}

    for det_name in detector_names:
        gts = []
        scores = []
        for s in all_samples:
            pred = s["predictions"].get(det_name, {})
            if pred.get("error") is not None:
                failures[det_name] += 1
            else:
                gts.append(s["gt_binary"])
                scores.append(pred.get("score", 0.5))
                latencies[det_name].append(pred.get("time_ms", 0.0))

        m = compute_binary_metrics(gts, scores, threshold=0.5)
        m["avg_latency_ms"] = round(float(np.mean(latencies[det_name])), 2) if latencies[det_name] else 0.0
        m["total_failures"] = failures[det_name]
        overall_metrics[det_name] = m

        # Per-family metrics
        for fam in families:
            fam_samples = [s for s in all_samples if s["generator_family"] == fam]
            fam_gts = [s["gt_binary"] for s in fam_samples]
            fam_scores = [s["predictions"].get(det_name, {}).get("score", 0.5) for s in fam_samples]
            
            # Simple family summary
            fam_y_pred = [(sc >= 0.5) for sc in fam_scores]
            fam_correct = sum(1 for p, gt in zip(fam_y_pred, fam_gts) if p == bool(gt))
            family_metrics[fam][det_name] = {
                "sample_count": len(fam_samples),
                "accuracy": round(fam_correct / len(fam_samples), 4) if fam_samples else 0.0,
                "score_distribution": compute_distribution_stats(fam_scores)
            }

    # Complete output payload
    final_output = {
        "evaluation_name": "FaceForensics++ C23 Zero-Training Held-Out Benchmark (Phase 10.7)",
        "manifest_path": MANIFEST_PATH,
        "manifest_version": manifest.get("manifest_version", "1.0.0"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_samples": len(all_samples),
        "authentic_count": sum(1 for s in all_samples if s["ground_truth"] == "AUTHENTIC"),
        "manipulated_count": sum(1 for s in all_samples if s["ground_truth"] == "MANIPULATED"),
        "family_distribution": {fam: sum(1 for s in all_samples if s["generator_family"] == fam) for fam in families},
        "overall_metrics": overall_metrics,
        "family_breakdown": family_metrics,
        "runtime": {
            "total_duration_seconds": round(total_eval_duration, 2),
            "device": "cpu",
            "provider": "PyTorch CPU"
        },
        "raw_samples": all_samples
    }

    os.makedirs(os.path.dirname(OUTPUT_RESULTS_PATH), exist_ok=True)
    with open(OUTPUT_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\n[OK] Machine-readable results saved to: {OUTPUT_RESULTS_PATH}")
    return final_output


if __name__ == "__main__":
    run_heldout_evaluation()
