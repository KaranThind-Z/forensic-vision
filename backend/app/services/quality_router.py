"""
Compression-Quality Router Service.
Estimates image/video compression level and routes inference to tier-specific fusion weight profiles:
- PRISTINE: JPEG Q > 85 or lossless PNG -> UnivFD: 0.35, TruFor: 0.45, GenD: 0.20
- MILD: JPEG Q 65-85 or WebP -> UnivFD: 0.20, TruFor: 0.30, GenD: 0.50
- HEAVY: JPEG Q < 65 or compressed video frames -> UnivFD: 0.10, TruFor: 0.0, GenD: 0.90
"""

import io
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
from PIL import Image

from app.core.logging_config import logger


COMPRESSION_PROFILES: Dict[str, Dict[str, float]] = {
    "PRISTINE": {"univfd": 0.50, "gend": 0.50},
    "MILD": {"univfd": 0.50, "gend": 0.50},
    "HEAVY": {"univfd": 0.70, "gend": 0.30},
}


def estimate_jpeg_quality_from_pil(img: Image.Image) -> Optional[int]:
    """
    Attempts to estimate JPEG quality factor from the DQT quantization tables.
    """
    if not hasattr(img, "quantization") or not img.quantization:
        return None

    try:
        # Standard luminance quantization table 50%
        std_lum_quant = np.array([
            16, 11, 10, 16, 24, 40, 51, 61,
            12, 12, 14, 19, 26, 58, 60, 55,
            14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62,
            18, 22, 37, 56, 68, 109, 103, 77,
            24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101,
            72, 92, 95, 98, 112, 100, 103, 99
        ], dtype=float)

        q_table = np.array(img.quantization[0], dtype=float)
        if len(q_table) != 64:
            return None

        # Scaling factor S
        scaling = np.mean(q_table / std_lum_quant) * 100.0
        if scaling <= 100.0:
            quality = int(round(100.0 - scaling / 2.0))
        else:
            quality = int(round(5000.0 / scaling))
        return int(np.clip(quality, 1, 100))
    except Exception as e:
        logger.debug(f"[QualityRouter] Failed to parse DQT quantization table: {e}")
        return None


def route_compression_profile(
    image_bytes: Optional[bytes] = None,
    pil_image: Optional[Image.Image] = None,
    filename: Optional[str] = None,
    is_video_frame: bool = False
) -> Tuple[str, Optional[int], Dict[str, float]]:
    """
    Determines compression tier and returns (tier_name, estimated_quality, weight_profile).
    """
    if is_video_frame:
        return "HEAVY", None, COMPRESSION_PROFILES["HEAVY"]

    ext = ""
    if filename:
        ext = filename.lower().split(".")[-1]

    # Lossless formats
    if ext in ["png", "bmp", "tiff", "tif"]:
        return "PRISTINE", 100, COMPRESSION_PROFILES["PRISTINE"]

    img = pil_image
    if img is None and image_bytes:
        try:
            img = Image.open(io.BytesIO(image_bytes))
        except Exception:
            pass

    if img is not None:
        if img.format in ["PNG", "BMP", "TIFF"]:
            return "PRISTINE", 100, COMPRESSION_PROFILES["PRISTINE"]

        est_q = estimate_jpeg_quality_from_pil(img)
        if est_q is not None:
            if est_q >= 90:
                return "PRISTINE", est_q, COMPRESSION_PROFILES["PRISTINE"]
            elif est_q >= 80:
                return "MILD", est_q, COMPRESSION_PROFILES["MILD"]
            else:
                return "HEAVY", est_q, COMPRESSION_PROFILES["HEAVY"]

        if img.format == "WEBP":
            return "MILD", 75, COMPRESSION_PROFILES["MILD"]

    # Default fallback based on extension or general mild compression
    if ext in ["webp"]:
        return "MILD", 75, COMPRESSION_PROFILES["MILD"]

    return "MILD", 80, COMPRESSION_PROFILES["MILD"]
