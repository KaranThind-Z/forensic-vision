import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from evaluation.benchmark_schema import (
    BinaryMetrics,
    ClassMetrics,
    MultiClassMetrics,
    ThresholdSweepPoint,
)


def calculate_binary_metrics(
    y_true: List[int],
    y_pred: List[int],
    task_name: str = "Binary Task",
    y_scores: Optional[List[float]] = None,
) -> BinaryMetrics:
    """
    Calculates standard binary statistical classification metrics.
    Assumes 1 = Positive (e.g. Manipulated / AI-Generated) and 0 = Negative (Authentic).
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}")

    total = len(y_true)
    if total == 0:
        return BinaryMetrics(task_name=task_name, total_samples=0)

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    accuracy = (tp + tn) / total if total > 0 else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp == 0 and fp == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if tp == 0 and fn == 0 else 0.0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else (1.0 if tn == 0 and fp == 0 else 0.0)

    if precision is not None and recall is not None and (precision + recall) > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0.0

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    roc_auc = None
    pr_auc = None
    if y_scores is not None and len(y_scores) == total:
        unique_classes = set(y_true)
        if len(unique_classes) > 1:
            try:
                _, _, roc_auc = calculate_roc_curve(y_true, y_scores)
                _, _, pr_auc = calculate_pr_curve(y_true, y_scores)
            except Exception:
                roc_auc = None
                pr_auc = None

    return BinaryMetrics(
        task_name=task_name,
        total_samples=total,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=round(accuracy, 4) if accuracy is not None else None,
        precision=round(precision, 4) if precision is not None else None,
        recall=round(recall, 4) if recall is not None else None,
        specificity=round(specificity, 4) if specificity is not None else None,
        f1_score=round(f1_score, 4) if f1_score is not None else None,
        false_positive_rate=round(fpr, 4) if fpr is not None else None,
        false_negative_rate=round(fnr, 4) if fnr is not None else None,
        roc_auc=round(roc_auc, 4) if roc_auc is not None else None,
        pr_auc=round(pr_auc, 4) if pr_auc is not None else None,
    )


def calculate_multiclass_metrics(
    y_true: List[str],
    y_pred: List[str],
    eval_classes: Optional[List[str]] = None,
) -> MultiClassMetrics:
    """
    Calculates multi-class classification metrics across verified ground-truth classes.
    Treats 'INDETERMINATE' and 'UNSCANNABLE' explicitly without remapping.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}")

    total = len(y_true)
    if total == 0:
        return MultiClassMetrics(total_samples=0)

    classes = eval_classes or ["AUTHENTIC", "MANIPULATED", "AI_GENERATED"]

    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    overall_accuracy = correct / total

    indet_count = sum(1 for yp in y_pred if yp == "INDETERMINATE")
    unscan_count = sum(1 for yp in y_pred if yp == "UNSCANNABLE")

    per_class: Dict[str, ClassMetrics] = {}
    f1_list = []
    support_list = []

    for cls_name in classes:
        # Ground truth positives for this class
        support = sum(1 for yt in y_true if yt == cls_name)
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls_name and yp == cls_name)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls_name and yp == cls_name)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls_name and yp != cls_name)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class[cls_name] = ClassMetrics(
            class_name=cls_name,
            support=support,
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1_score=round(f1, 4),
        )

        if support > 0:
            f1_list.append(f1)
            support_list.append(support)

    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0
    weighted_f1 = (
        float(np.sum([f * s for f, s in zip(f1_list, support_list)]) / sum(support_list))
        if support_list and sum(support_list) > 0
        else 0.0
    )

    return MultiClassMetrics(
        total_samples=total,
        overall_accuracy=round(overall_accuracy, 4),
        macro_f1=round(macro_f1, 4),
        weighted_f1=round(weighted_f1, 4),
        per_class_metrics=per_class,
        indeterminate_count=indet_count,
        unscannable_count=unscan_count,
    )


def calculate_threshold_sweep(
    y_true_binary: List[int],
    y_scores: List[float],
    steps: int = 101,
) -> List[ThresholdSweepPoint]:
    """
    Sweeps decision threshold from 0.0 to 1.0 to evaluate sensitivity/specificity tradeoffs.
    """
    if len(y_true_binary) != len(y_scores):
        raise ValueError("Length mismatch between labels and scores")

    total = len(y_true_binary)
    if total == 0:
        return []

    sweep_points: List[ThresholdSweepPoint] = []
    thresholds = np.linspace(0.0, 1.0, steps)

    for tau in thresholds:
        t = float(round(tau, 4))
        y_pred = [1 if s >= t else 0 for s in y_scores]

        tp = sum(1 for yt, yp in zip(y_true_binary, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true_binary, y_pred) if yt == 0 and yp == 1)
        tn = sum(1 for yt, yp in zip(y_true_binary, y_pred) if yt == 0 and yp == 0)
        fn = sum(1 for yt, yp in zip(y_true_binary, y_pred) if yt == 1 and yp == 0)

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tpr
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        sweep_points.append(
            ThresholdSweepPoint(
                threshold=t,
                tp=tp,
                fp=fp,
                tn=tn,
                fn=fn,
                tpr=round(tpr, 4),
                fpr=round(fpr, 4),
                precision=round(prec, 4),
                recall=round(rec, 4),
                f1=round(f1, 4),
            )
        )

    return sweep_points


def calculate_roc_curve(
    y_true: List[int],
    y_scores: List[float],
) -> Tuple[List[float], List[float], float]:
    """
    Computes exact ROC points (FPR, TPR) and Area Under Curve (AUC) via trapezoidal rule.
    """
    # Sort distinct thresholds descending
    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], 0.5

    tprs = [0.0]
    fprs = [0.0]

    cur_tp = 0
    cur_fp = 0

    for score, label in paired:
        if label == 1:
            cur_tp += 1
        else:
            cur_fp += 1
        tprs.append(cur_tp / n_pos)
        fprs.append(cur_fp / n_neg)

    # Trapezoidal integration for AUC
    auc = 0.0
    for i in range(1, len(fprs)):
        auc += (fprs[i] - fprs[i - 1]) * (tprs[i] + tprs[i - 1]) / 2.0

    return [round(f, 4) for f in fprs], [round(t, 4) for t in tprs], round(auc, 4)


def calculate_pr_curve(
    y_true: List[int],
    y_scores: List[float],
) -> Tuple[List[float], List[float], float]:
    """
    Computes Precision-Recall curve points and PR-AUC.
    """
    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    n_pos = sum(y_true)

    if n_pos == 0:
        return [0.0], [0.0], 0.0

    precisions = []
    recalls = []

    cur_tp = 0
    cur_fp = 0

    for score, label in paired:
        if label == 1:
            cur_tp += 1
        else:
            cur_fp += 1
        rec = cur_tp / n_pos
        prec = cur_tp / (cur_tp + cur_fp)
        precisions.append(prec)
        recalls.append(rec)

    # PR-AUC via trapezoidal rule over sorted recall intervals
    pr_auc = 0.0
    prev_rec = 0.0
    prev_prec = 1.0 if precisions else 0.0

    for r, p in zip(recalls, precisions):
        pr_auc += (r - prev_rec) * (p + prev_prec) / 2.0
        prev_rec = r
        prev_prec = p

    return [round(p, 4) for p in precisions], [round(r, 4) for r in recalls], round(pr_auc, 4)
