import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple


def _crop_square_region(
    image_bgr: np.ndarray,
    center_x: float,
    center_y: float,
    box_size: int
) -> np.ndarray:
    """Crops a square box of size box_size centered at (center_x, center_y), clamping to image bounds."""
    h, w = image_bgr.shape[:2]
    half = box_size / 2.0

    x1 = int(round(max(0, center_x - half)))
    y1 = int(round(max(0, center_y - half)))
    x2 = int(round(min(w, center_x + half)))
    y2 = int(round(min(h, center_y + half)))

    if x2 <= x1 or y2 <= y1:
        # Fallback to full image
        return image_bgr.copy()

    crop = image_bgr[y1:y2, x1:x2]
    return crop


def extract_anatomical_crops(
    image_bgr: np.ndarray,
    bbox: Optional[List[float]] = None,
    landmarks: Optional[List[List[float]]] = None,
    target_size: Tuple[int, int] = (224, 224)
) -> Dict[str, np.ndarray]:
    """
    Extracts multi-crop anatomical facial regions for targeted deepfake reenactment analysis:
    1. Full face (existing bounding box)
    2. Mouth region (60% x 60% box centered on mouth landmarks)
    3. Eye region (100% x 50% box centered on eye landmarks)
    
    Each extracted crop is resized to target_size (default 224x224).
    """
    if image_bgr is None or image_bgr.size == 0:
        empty = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
        return {"full": empty, "mouth": empty, "eyes": empty}

    h, w = image_bgr.shape[:2]

    # Default bbox is the entire image if not provided
    if bbox is None or len(bbox) < 4:
        bbox = [0.0, 0.0, float(w), float(h)]

    bx1, by1, bx2, by2 = bbox
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)

    # 1. Full Face Crop (existing face bounding box)
    fx1 = max(0, int(round(bx1)))
    fy1 = max(0, int(round(by1)))
    fx2 = min(w, int(round(bx2)))
    fy2 = min(h, int(round(by2)))

    if fx2 > fx1 and fy2 > fy1:
        crop_full = image_bgr[fy1:fy2, fx1:fx2]
    else:
        crop_full = image_bgr

    # 2. Mouth Region Crop (60% x 60% box centered on mouth landmarks)
    if landmarks is not None and len(landmarks) >= 5:
        # Landmark 3: Left mouth corner, Landmark 4: Right mouth corner
        lm_l_mouth = landmarks[3]
        lm_r_mouth = landmarks[4]
        mouth_cx = (lm_l_mouth[0] + lm_r_mouth[0]) / 2.0
        mouth_cy = (lm_l_mouth[1] + lm_r_mouth[1]) / 2.0
    else:
        # Fallback: centered lower mouth area
        mouth_cx = (bx1 + bx2) / 2.0
        mouth_cy = by1 + 0.75 * bh

    mw = 0.60 * bw
    mh = 0.60 * bh
    mx1 = max(0, int(round(mouth_cx - mw / 2.0)))
    my1 = max(0, int(round(mouth_cy - mh / 2.0)))
    mx2 = min(w, int(round(mouth_cx + mw / 2.0)))
    my2 = min(h, int(round(mouth_cy + mh / 2.0)))
    crop_mouth = image_bgr[my1:my2, mx1:mx2] if (mx2 > mx1 and my2 > my1) else crop_full

    # 3. Eye Region Crop (100% x 50% box centered on eye landmarks)
    if landmarks is not None and len(landmarks) >= 5:
        # Landmark 0: Left eye, Landmark 1: Right eye
        lm_l_eye = landmarks[0]
        lm_r_eye = landmarks[1]
        eyes_cx = (lm_l_eye[0] + lm_r_eye[0]) / 2.0
        eyes_cy = (lm_l_eye[1] + lm_r_eye[1]) / 2.0
    else:
        # Fallback: centered upper eye area
        eyes_cx = (bx1 + bx2) / 2.0
        eyes_cy = by1 + 0.30 * bh

    ew = 1.00 * bw
    eh = 0.50 * bh
    ex1 = max(0, int(round(eyes_cx - ew / 2.0)))
    ey1 = max(0, int(round(eyes_cy - eh / 2.0)))
    ex2 = min(w, int(round(eyes_cx + ew / 2.0)))
    ey2 = min(h, int(round(eyes_cy + eh / 2.0)))
    crop_eyes = image_bgr[ey1:ey2, ex1:ex2] if (ex2 > ex1 and ey2 > ey1) else crop_full

    # Resize all crops to target dimensions (224x224)
    res_full = cv2.resize(crop_full, target_size, interpolation=cv2.INTER_CUBIC)
    res_mouth = cv2.resize(crop_mouth, target_size, interpolation=cv2.INTER_CUBIC)
    res_eyes = cv2.resize(crop_eyes, target_size, interpolation=cv2.INTER_CUBIC)

    return {
        "full": res_full,
        "mouth": res_mouth,
        "eyes": res_eyes
    }
