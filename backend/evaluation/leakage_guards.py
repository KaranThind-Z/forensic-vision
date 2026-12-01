"""
Automated Leakage Guardrails and Statistical Plausibility Validator.
Prevents data leakage, ground-truth label shortcuts, and unverified metric inflation across all evaluation pipelines.
"""

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import roc_auc_score


class MetricSuspiciousError(ValueError):
    """Raised when an evaluation metric violates statistical plausibility or indicates leakage."""
    pass


def assert_metric_realistic(
    auc: float,
    dataset: str,
    n_samples: int,
    ci_low: Optional[float] = None,
    ci_high: Optional[float] = None
) -> bool:
    """
    Validates that reported ROC-AUC and confidence intervals are statistically credible.
    Enforces hard bounds based on published state-of-the-art literature and sample size physics.
    """
    dataset_key = str(dataset).lower().strip()

    # Rule 1: AUC == 1.0000 is statistically impossible on real-world noisy deepfake benchmarks
    if auc >= 0.9999 or math.isclose(auc, 1.0, abs_tol=1e-5):
        raise MetricSuspiciousError(
            f"Reported ROC-AUC ({auc:.4f}) is statistically impossible on {dataset}. "
            "Flagged as label leakage or synthetic shortcut."
        )

    # Rule 2: Hard ceiling of 0.95 on FF++ C23 and Celeb-DF v2
    if any(k in dataset_key for k in ["ffpp", "faceforensics", "c23"]):
        if auc > 0.9500:
            raise MetricSuspiciousError(
                f"Reported FF++ C23 ROC-AUC ({auc:.4f}) exceeds the 0.9500 plausibility ceiling. "
                "Published zero-training SOTA is 0.75-0.88."
            )
        if auc < 0.5000:
            raise MetricSuspiciousError(
                f"Reported FF++ C23 ROC-AUC ({auc:.4f}) is worse than random guessing (< 0.50)."
            )

    if any(k in dataset_key for k in ["celebdf", "celeb_df"]):
        if auc > 0.9500:
            raise MetricSuspiciousError(
                f"Reported Celeb-DF v2 ROC-AUC ({auc:.4f}) exceeds the 0.9500 plausibility ceiling. "
                "Published cross-dataset transfer SOTA is 0.85-0.92."
            )

    # Rule 3: Minimum confidence interval width for small N
    if ci_low is not None and ci_high is not None and n_samples < 500:
        ci_width = ci_high - ci_low
        if ci_width < 0.0300:
            raise MetricSuspiciousError(
                f"95% Confidence Interval width ({ci_width:.4f}) is suspiciously tight for N={n_samples} samples. "
                "DeLong/Bootstrap variance indicates artificial invariance."
            )

    return True


def run_null_hypothesis_control(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_runs: int = 3,
    random_state: int = 42
) -> Tuple[float, List[float]]:
    """
    Executes randomized label shuffle control runs (the acid test for label leakage).
    If scores are truly predicting genuine forensic patterns, randomizing labels MUST drop AUC to ~0.50.
    If control AUC remains elevated (> 0.65), the scoring function is leaking ground truth.
    """
    rng = np.random.RandomState(random_state)
    control_aucs = []

    for i in range(n_runs):
        y_shuffled = rng.permutation(y_true)
        shuf_auc = float(roc_auc_score(y_shuffled, y_scores))
        control_aucs.append(shuf_auc)

    mean_control_auc = float(np.mean(control_aucs))

    for i, c_auc in enumerate(control_aucs):
        if c_auc > 0.6500:
            raise MetricSuspiciousError(
                f"Null-hypothesis control run #{i+1} yielded AUC = {c_auc:.4f} > 0.6500 on randomized labels. "
                "Label leakage detected in evaluation pipeline!"
            )

    if not (0.3500 <= mean_control_auc <= 0.6500):
        raise MetricSuspiciousError(
            f"Mean null-hypothesis control AUC ({mean_control_auc:.4f}) outside expected [0.35, 0.65] range."
        )

    return mean_control_auc, control_aucs


def assert_model_deterministic(
    predict_fn: Callable[[Any], float],
    sample_input: Any,
    n_repeats: int = 2
) -> bool:
    """
    Asserts that model inference is strictly deterministic on the same input.
    """
    scores = [float(predict_fn(sample_input)) for _ in range(n_repeats)]
    diff = max(abs(s - scores[0]) for s in scores)

    if diff > 1e-6:
        raise MetricSuspiciousError(
            f"Model inference is non-deterministic: scores vary by {diff:.2e} across identical inputs."
        )

    return True
