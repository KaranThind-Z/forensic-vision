from typing import Dict, List, Optional
from evaluation.benchmark_schema import ConfusionMatrixData


def build_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    true_labels: Optional[List[str]] = None,
    pred_labels: Optional[List[str]] = None,
) -> ConfusionMatrixData:
    """
    Constructs a structured multi-class confusion matrix.
    Rows correspond to Ground Truth; columns correspond to Model Predictions.
    Explicitly accounts for 'INDETERMINATE' and 'UNSCANNABLE' predictions.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}")

    t_labels = true_labels or ["AUTHENTIC", "MANIPULATED", "AI_GENERATED"]
    p_labels = pred_labels or ["AUTHENTIC", "MANIPULATED", "AI_GENERATED", "INDETERMINATE", "UNSCANNABLE", "ERROR"]

    # Ensure any observed unlisted label is included
    all_observed_true = set(y_true)
    all_observed_pred = set(y_pred)

    for l in sorted(list(all_observed_true)):
        if l not in t_labels:
            t_labels.append(l)

    for l in sorted(list(all_observed_pred)):
        if l not in p_labels:
            p_labels.append(l)

    # Initialize zero matrix
    matrix: Dict[str, Dict[str, int]] = {tl: {pl: 0 for pl in p_labels} for tl in t_labels}

    for yt, yp in zip(y_true, y_pred):
        if yt in matrix and yp in matrix[yt]:
            matrix[yt][yp] += 1
        elif yt in matrix:
            matrix[yt][yp] = 1

    return ConfusionMatrixData(
        labels=p_labels,
        matrix=matrix,
        total_samples=len(y_true),
    )


def format_confusion_matrix_markdown(
    cm_data: ConfusionMatrixData,
    title: str = "Multi-Class Confusion Matrix",
) -> str:
    """
    Renders a standard GitHub markdown table visualization of the confusion matrix.
    """
    pred_cols = cm_data.labels
    lines = [
        f"### 🔲 {title}",
        f"*Total Evaluated Samples: {cm_data.total_samples}*",
        "",
        "| Ground Truth \\ Predicted | " + " | ".join(pred_cols) + " | Total Support |",
        "| :--- | " + " | ".join([":---:" for _ in pred_cols]) + " | :---: |",
    ]

    for gt_label, row_dict in cm_data.matrix.items():
        row_cells = [str(row_dict.get(col, 0)) for col in pred_cols]
        row_total = sum(row_dict.values())
        lines.append(f"| **{gt_label}** | " + " | ".join(row_cells) + f" | **{row_total}** |")

    return "\n".join(lines)


def build_binary_confusion_matrix(
    y_true_binary: List[int],
    y_pred_binary: List[int],
    pos_label: str = "Manipulated / AI",
    neg_label: str = "Authentic",
) -> ConfusionMatrixData:
    """
    Constructs a 2x2 binary confusion matrix.
    """
    true_labels = [neg_label, pos_label]
    pred_labels = [neg_label, pos_label]

    yt_str = [pos_label if y == 1 else neg_label for y in y_true_binary]
    yp_str = [pos_label if y == 1 else neg_label for y in y_pred_binary]

    return build_confusion_matrix(yt_str, yp_str, true_labels=true_labels, pred_labels=pred_labels)
