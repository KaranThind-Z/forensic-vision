import pytest
import numpy as np
from evaluation.localization_eval import (
    compute_mask_iou_dice,
    evaluate_localization,
    batch_evaluate_localization
)


def test_compute_mask_iou_dice_perfect_overlap():
    mask_a = np.ones((100, 100), dtype=np.uint8)
    mask_b = np.ones((100, 100), dtype=np.uint8)

    res = compute_mask_iou_dice(mask_a, mask_b)
    assert res["iou"] == 1.0
    assert res["dice"] == 1.0
    assert res["pixel_precision"] == 1.0
    assert res["pixel_recall"] == 1.0


def test_compute_mask_iou_dice_zero_overlap():
    mask_a = np.zeros((100, 100), dtype=np.uint8)
    mask_b = np.zeros((100, 100), dtype=np.uint8)
    mask_a[:50, :] = 1
    mask_b[50:, :] = 1

    res = compute_mask_iou_dice(mask_a, mask_b)
    assert res["iou"] == 0.0
    assert res["dice"] == 0.0
    assert res["pixel_precision"] == 0.0
    assert res["pixel_recall"] == 0.0


def test_compute_mask_iou_dice_both_empty():
    mask_a = np.zeros((100, 100), dtype=np.uint8)
    mask_b = np.zeros((100, 100), dtype=np.uint8)

    res = compute_mask_iou_dice(mask_a, mask_b)
    assert res["iou"] == 1.0
    assert res["dice"] == 1.0


def test_evaluate_localization_heatmap():
    heatmap = np.zeros((50, 50), dtype=np.float32)
    heatmap[10:30, 10:30] = 0.8  # 400 pixels >= 0.5
    gt = np.zeros((50, 50), dtype=np.uint8)
    gt[10:30, 10:30] = 1  # 400 pixels

    res = evaluate_localization(heatmap, gt, threshold=0.5)
    assert res["iou"] == 1.0
    assert res["dice"] == 1.0


def test_batch_evaluate_localization():
    samples = [
        {
            "sample_id": "s1",
            "family": "Deepfakes",
            "pred_heatmap": np.ones((20, 20), dtype=np.float32),
            "gt_mask": np.ones((20, 20), dtype=np.uint8)
        },
        {
            "sample_id": "s2",
            "family": "Face2Face",
            "pred_heatmap": np.zeros((20, 20), dtype=np.float32),
            "gt_mask": np.ones((20, 20), dtype=np.uint8)
        }
    ]

    summary = batch_evaluate_localization(samples, threshold=0.5)
    assert summary["sample_count"] == 2
    assert summary["mean_iou"] == 0.5
    assert "Deepfakes" in summary["per_family"]
    assert summary["per_family"]["Deepfakes"]["mean_iou"] == 1.0
    assert summary["per_family"]["Face2Face"]["mean_iou"] == 0.0
