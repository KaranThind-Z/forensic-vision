"""
Forensic Localization Evaluator.
Computes pixel-level Intersection over Union (IoU), Dice coefficient, precision, recall,
and threshold sweeps against ground truth manipulation masks.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


def compute_mask_iou_dice(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    eps: float = 1e-7
) -> Dict[str, float]:
    """
    Computes binary segmentation metrics between predicted and ground-truth boolean masks.
    """
    pred_bin = (pred_mask > 0).astype(bool)
    gt_bin = (gt_mask > 0).astype(bool)

    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    pred_sum = pred_bin.sum()
    gt_sum = gt_bin.sum()

    # Edge cases: Both masks empty (perfect authentic localization)
    if union == 0:
        return {
            "iou": 1.0,
            "dice": 1.0,
            "pixel_precision": 1.0,
            "pixel_recall": 1.0,
            "pixel_f1": 1.0,
            "pred_positive_pixels": 0,
            "gt_positive_pixels": 0,
        }

    iou = float(intersection / (union + eps))
    dice = float((2.0 * intersection) / (pred_sum + gt_sum + eps))
    precision = float(intersection / (pred_sum + eps)) if pred_sum > 0 else 0.0
    recall = float(intersection / (gt_sum + eps)) if gt_sum > 0 else 0.0

    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "pixel_precision": round(precision, 4),
        "pixel_recall": round(recall, 4),
        "pixel_f1": round(dice, 4),
        "pred_positive_pixels": int(pred_sum),
        "gt_positive_pixels": int(gt_sum),
    }


def evaluate_localization(
    pred_heatmap: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Thresholds continuous heatmap in [0.0, 1.0] and computes IoU and Dice against binary GT.
    """
    if pred_heatmap.shape != gt_mask.shape:
        import cv2
        pred_heatmap = cv2.resize(pred_heatmap, (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_LINEAR)

    pred_bin = (pred_heatmap >= threshold).astype(np.uint8)
    gt_bin = (gt_mask > 0.5).astype(np.uint8)
    return compute_mask_iou_dice(pred_bin, gt_bin)


def batch_evaluate_localization(
    samples: List[Dict[str, Any]],
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluates a batch of localization predictions across datasets and families.
    Each item in `samples` should contain:
    {
      "sample_id": str,
      "family": str,
      "pred_heatmap": np.ndarray (or binary mask),
      "gt_mask": np.ndarray
    }
    """
    if not samples:
        return {"sample_count": 0, "mean_iou": 0.0, "mean_dice": 0.0, "per_family": {}}

    ious = []
    dices = []
    family_metrics: Dict[str, Dict[str, List[float]]] = {}

    for s in samples:
        res = evaluate_localization(s["pred_heatmap"], s["gt_mask"], threshold=threshold)
        ious.append(res["iou"])
        dices.append(res["dice"])

        fam = s.get("family", "unknown")
        if fam not in family_metrics:
            family_metrics[fam] = {"ious": [], "dices": []}
        family_metrics[fam]["ious"].append(res["iou"])
        family_metrics[fam]["dices"].append(res["dice"])

    per_family_summary = {}
    for fam, vals in family_metrics.items():
        per_family_summary[fam] = {
            "count": len(vals["ious"]),
            "mean_iou": round(float(np.mean(vals["ious"])), 4),
            "mean_dice": round(float(np.mean(vals["dices"])), 4)
        }

    return {
        "sample_count": len(samples),
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
        "median_iou": round(float(np.median(ious)), 4),
        "median_dice": round(float(np.median(dices)), 4),
        "per_family": per_family_summary
    }
