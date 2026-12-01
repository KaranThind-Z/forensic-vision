"""
Meta-Feature Vector Extractor for Stacked Generalization Fusion.
Produces standardized 5-dimensional or 12-dimensional feature representations from multi-modal forensic signals.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
from app.fusion.score_calibrators import ScoreCalibrator

FEATURE_NAMES_5D = [
    "cal_gend_score",
    "cal_univfd_score",
    "cal_trufor_score",
    "cal_ftcn_score",
    "cal_frequency_score"
]

FEATURE_NAMES = [
    "cal_gend_score",
    "cal_univfd_score",
    "cal_trufor_score",
    "cal_ftcn_score",
    "cal_frequency_score",
    "mouth_score_std",
    "mouth_score_mean",
    "eye_score_max",
    "crf_estimate",
    "is_video",
    "router_tier",
    "face_count"
]


def extract_meta_feature_vector(
    gend_score: Optional[float] = None,
    univfd_score: Optional[float] = None,
    trufor_score: Optional[float] = None,
    ftcn_score: Optional[float] = None,
    frequency_score: Optional[float] = None,
    mouth_scores: Optional[List[float]] = None,
    eye_scores: Optional[List[float]] = None,
    crf: Optional[float] = None,
    is_video: bool = False,
    router_tier: str = "MILD",
    face_count: int = 1,
    calibrator: Optional[ScoreCalibrator] = None,
    clean_5d: bool = False
) -> np.ndarray:
    """
    Constructs a 5-dimensional (clean) or 12-dimensional numerical vector for meta-classifier inference.
    Handles missing values safely with conservative imputation defaults.
    """
    if calibrator is None:
        calibrator = ScoreCalibrator()

    # 1-5. Calibrated Detector Scores
    raw_g = float(gend_score) if gend_score is not None else 0.0
    cal_gend = calibrator.calibrate("gend", raw_g)

    raw_u = float(univfd_score) if univfd_score is not None else 0.0
    cal_univfd = calibrator.calibrate("univfd", raw_u)

    raw_t = float(trufor_score) if trufor_score is not None else 0.0
    cal_trufor = calibrator.calibrate("trufor", raw_t)

    raw_f = float(ftcn_score) if ftcn_score is not None else 0.5
    cal_ftcn = float(np.clip(raw_f, 0.0, 1.0))

    raw_freq = float(frequency_score) if frequency_score is not None else 0.35
    cal_freq = calibrator.calibrate("frequency", raw_freq)

    if clean_5d:
        return np.array([
            cal_gend,
            cal_univfd,
            cal_trufor,
            cal_ftcn,
            cal_freq
        ], dtype=np.float32)

    # 6-7. Anatomical Mouth Crops
    if mouth_scores and len(mouth_scores) > 0:
        m_arr = np.array(mouth_scores, dtype=float)
        mouth_std = float(np.std(m_arr))
        mouth_mean = float(np.mean(m_arr))
    else:
        mouth_std = 0.0
        mouth_mean = cal_gend  # fallback to global score

    # 8. Anatomical Eye Crop Peak
    if eye_scores and len(eye_scores) > 0:
        eye_max = float(np.max(eye_scores))
    else:
        eye_max = cal_gend  # fallback to global score

    # 9. Compression CRF Estimate
    if crf is not None:
        crf_norm = float(np.clip(crf / 51.0, 0.0, 1.0))
    else:
        # Default ~23 CRF for standard web/C23
        crf_norm = 23.0 / 51.0

    # 10. Modality Flag
    v_flag = 1.0 if is_video else 0.0

    # 11. Router Tier
    tier_upper = str(router_tier).upper()
    if "PRISTINE" in tier_upper:
        tier_val = 0.0
    elif "HEAVY" in tier_upper:
        tier_val = 2.0
    else:
        tier_val = 1.0  # MILD

    # 12. Face Count (clipped to 5)
    f_count = float(np.clip(face_count, 0, 5))

    vec = np.array([
        cal_gend,
        cal_univfd,
        cal_trufor,
        cal_ftcn,
        cal_freq,
        mouth_std,
        mouth_mean,
        eye_max,
        crf_norm,
        v_flag,
        tier_val,
        f_count
    ], dtype=np.float32)

    return vec
