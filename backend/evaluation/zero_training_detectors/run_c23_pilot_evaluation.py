"""
Evaluation Runner for Zero-Training Detectors on FaceForensics++ C23 Pilot Dataset.
Evaluates candidates strictly on the frozen 20-sample pilot manifest without modifying labels or splits.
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
    CURRENT_DIR, "..", "manifests", "faceforensics_c23_pilot_manifest.json"
)
OUTPUT_RESULTS_PATH = os.path.join(
    CURRENT_DIR, "..", "results", "zero_training_pilot_results.json"
)


def load_pilot_manifest(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_metrics(ground_truths: List[int], predicted_scores: List[float], threshold: float = 0.5) -> Dict[str, Any]:
    y_true = np.array(ground_truths)
    y_scores = np.array(predicted_scores)
    y_pred = (y_scores >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Mann-Whitney U for ROC-AUC
    pos = y_scores[y_true == 1]
    neg = y_scores[y_true == 0]
    if len(pos) > 0 and len(neg) > 0:
        u_score = 0.0
        for p in pos:
            for n in neg:
                if p > n:
                    u_score += 1.0
                elif p == n:
                    u_score += 0.5
        auc = u_score / (len(pos) * len(neg))
    else:
        auc = 0.5

    # Score distributions
    auth_scores = [float(s) for s, gt in zip(y_scores, y_true) if gt == 0]
    fake_scores = [float(s) for s, gt in zip(y_scores, y_true) if gt == 1]

    return {
        "sample_count": len(y_true),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "auth_score_mean": round(float(np.mean(auth_scores)), 4) if auth_scores else 0.0,
        "auth_score_std": round(float(np.std(auth_scores)), 4) if auth_scores else 0.0,
        "fake_score_mean": round(float(np.mean(fake_scores)), 4) if fake_scores else 0.0,
        "fake_score_std": round(float(np.std(fake_scores)), 4) if fake_scores else 0.0,
        "score_separation": round(float(np.mean(fake_scores) - np.mean(auth_scores)), 4) if (auth_scores and fake_scores) else 0.0
    }


def run_evaluation():
    print(f"=== Starting Zero-Training Detector Evaluation on C23 Pilot ===")
    print(f"Loading manifest: {MANIFEST_PATH}")
    manifest = load_pilot_manifest(MANIFEST_PATH)
    entries = manifest.get("entries", [])
    print(f"Total pilot samples: {len(entries)}")

    # Initialize candidate detectors
    print("\n--- Initializing Detectors ---")
    detectors = {
        "NPR": NPRAdapter(),
        "GenD_CLIP_L_14": GenDAdapter(),
        "FTCN": FTCNAdapter()
    }

    results_by_detector = {name: [] for name in detectors}
    sample_evaluations = []

    for idx, entry in enumerate(entries, 1):
        sample_id = entry["sample_id"]
        file_path = entry["file_path"]
        ground_truth = entry["ground_truth"]  # 'AUTHENTIC' or 'MANIPULATED'
        gt_binary = 1 if ground_truth == "MANIPULATED" else 0
        manipulation_type = entry.get("manipulation_type", "none")
        generator_family = entry.get("generator_family", "unknown")

        print(f"\n[{idx}/{len(entries)}] Sample: {sample_id} | GT: {ground_truth} | Type: {manipulation_type}")
        print(f"  Path: {file_path}")

        sample_record = {
            "sample_id": sample_id,
            "file_path": file_path,
            "ground_truth": ground_truth,
            "gt_binary": gt_binary,
            "manipulation_type": manipulation_type,
            "generator_family": generator_family,
            "predictions": {}
        }

        for det_name, det_adapter in detectors.items():
            t0 = time.perf_counter()
            res: DetectorResult = det_adapter.predict(file_path, is_video=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            sample_record["predictions"][det_name] = {
                "score": res.prediction_score,
                "label": res.prediction_label,
                "time_ms": res.inference_time_ms,
                "error": res.error
            }

            results_by_detector[det_name].append({
                "sample_id": sample_id,
                "gt_binary": gt_binary,
                "ground_truth": ground_truth,
                "score": res.prediction_score,
                "label": res.prediction_label,
                "time_ms": res.inference_time_ms,
                "error": res.error
            })

            print(f"    [{det_name}] Score: {res.prediction_score:.4f} ({res.prediction_label}) in {elapsed_ms:.1f}ms")

        sample_evaluations.append(sample_record)

    # Compute overall benchmark metrics
    summary_metrics = {}
    print("\n=======================================================")
    print("=== ZERO-TRAINING DETECTOR PILOT EVALUATION SUMMARY ===")
    print("=======================================================")

    for det_name, recs in results_by_detector.items():
        gts = [r["gt_binary"] for r in recs if r["error"] is None]
        scores = [r["score"] for r in recs if r["error"] is None]
        times = [r["time_ms"] for r in recs if r["error"] is None]

        m = calculate_metrics(gts, scores)
        m["avg_latency_ms"] = round(float(np.mean(times)), 2) if times else 0.0
        summary_metrics[det_name] = m

        print(f"\nDetector: {det_name}")
        print(f"  Accuracy:  {m['accuracy'] * 100:.1f}% ({m['tp'] + m['tn']}/{m['sample_count']})")
        print(f"  Precision: {m['precision'] * 100:.1f}% | Recall: {m['recall'] * 100:.1f}% | F1: {m['f1']:.4f}")
        print(f"  ROC-AUC:   {m['roc_auc']:.4f}")
        print(f"  Confusion: TP={m['tp']}, TN={m['tn']}, FP={m['fp']}, FN={m['fn']}")
        print(f"  Authentic Score Mean: {m['auth_score_mean']:.4f} (std: {m['auth_score_std']:.4f})")
        print(f"  Fake Score Mean:      {m['fake_score_mean']:.4f} (std: {m['fake_score_std']:.4f})")
        print(f"  Score Separation (Fake - Real): {m['score_separation']:.4f}")
        print(f"  Avg Latency: {m['avg_latency_ms']:.1f} ms / sample")

    # Output full report JSON
    full_output = {
        "manifest": manifest.get("manifest_name"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sample_count": len(entries),
        "summary_metrics": summary_metrics,
        "sample_evaluations": sample_evaluations
    }

    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_RESULTS_PATH)), exist_ok=True)
    with open(OUTPUT_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2)

    print(f"\n[OK] Results saved successfully to {OUTPUT_RESULTS_PATH}")
    return full_output


if __name__ == "__main__":
    run_evaluation()
