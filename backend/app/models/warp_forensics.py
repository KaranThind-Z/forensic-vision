"""
Geometric Warping and Blending Boundary Forensic Detector.
Analyzes transfer mechanics in reenactment deepfakes:
- Inner vs. outer face deformation discrepancy and rigid skull decoupling
- Landmark jerk (third-order temporal acceleration) across mouth and eyes
- Blending boundary energy ratio (Laplacian high-frequency boundary seams)
- Inner/outer synchronization correlation
"""

import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from app.core.config import settings
from app.core.logging_config import logger


class WarpForensicDetector:
    """
    Geometric Warping & Blending Boundary Detector for facial reenactment detection.
    Zero-training heuristic based on geometric distortion physics and alpha-blending seams.
    """
    _instance = None

    @classmethod
    def reset_instance(cls):
        cls._instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(WarpForensicDetector, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str = "buffalo_l"):
        if getattr(self, "_initialized", False):
            return

        self.model_name = model_name
        self._app = None
        self.is_loaded = False
        self._init_error = None
        self._device = "cpu"

        if settings.ENABLE_ML_ON_STARTUP:
            try:
                self.load_model()
            except Exception as e:
                self._init_error = str(e)
                self.is_loaded = False
                logger.warning(f"[WarpForensics] Init deferred: {e}")

        self._initialized = True

    def load_model(self) -> bool:
        """
        Loads InsightFace 3D 68 landmark analysis engine.
        """
        if self.is_loaded and self._app is not None:
            return True

        try:
            from insightface.app import FaceAnalysis

            self._device = "cuda" if settings.DEVICE == "cuda" else "cpu"
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self._device == "cuda" else ['CPUExecutionProvider']

            self._app = FaceAnalysis(
                name=self.model_name,
                providers=providers,
                allowed_modules=['detection', 'landmark_3d_68']
            )
            ctx_id = 0 if self._device == "cuda" else -1
            self._app.prepare(ctx_id=ctx_id, det_size=(320, 320))

            self.is_loaded = True
            self._init_error = None
            logger.info(f"[WarpForensics] Loaded {self.model_name} 3D68 on {self._device}")
            return True
        except Exception as e:
            self.is_loaded = False
            self._init_error = str(e)
            logger.warning(f"[WarpForensics] Failed to load 3D landmark engine: {e}")
            return False

    @staticmethod
    def extract_boundary_energy(frame_bgr: np.ndarray, lm3d: np.ndarray, bbox: np.ndarray) -> float:
        """
        Extracts high-frequency blending boundary energy ratio along the inner-outer face seam.
        """
        try:
            H, W = frame_bgr.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if (x2 - x1) < 20 or (y2 - y1) < 20:
                return 1.0

            face_crop = frame_bgr[y1:y2, x1:x2]
            face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

            # High-pass Laplacian of Gaussian
            blurred = cv2.GaussianBlur(face_gray, (3, 3), 0)
            laplacian = np.abs(cv2.Laplacian(blurred, cv2.CV_64F))

            # Inner face points relative to crop: mouth (48..67) + eyes (36..47) + nose (27..35)
            inner_pts = lm3d[27:68, :2].copy()
            inner_pts[:, 0] -= x1
            inner_pts[:, 1] -= y1
            inner_pts = np.int32(np.clip(inner_pts, [0, 0], [x2 - x1 - 1, y2 - y1 - 1]))

            # Convex hull mask
            hull = cv2.convexHull(inner_pts)
            mask_inner = np.zeros(face_gray.shape, dtype=np.uint8)
            cv2.fillConvexPoly(mask_inner, hull, 255)

            # 5-pixel dilated boundary ring
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask_dilated = cv2.dilate(mask_inner, kernel, iterations=1)
            mask_boundary = cv2.subtract(mask_dilated, mask_inner)

            boundary_energy = float(np.mean(laplacian[mask_boundary > 0])) if np.any(mask_boundary > 0) else 1.0
            interior_energy = float(np.mean(laplacian[mask_inner > 0])) if np.any(mask_inner > 0) else 1.0

            return float(boundary_energy / (interior_energy + 1e-6))
        except Exception:
            return 1.0

    def extract_frame_features(self, frame_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Extracts 3D geometric shape and boundary features from a single frame.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        if not self.is_loaded or self._app is None:
            if not self.load_model():
                return None

        try:
            faces = self._app.get(frame_bgr)
            if not faces:
                return None

            face = faces[0]
            lm3d = face.landmark_3d_68 if hasattr(face, "landmark_3d_68") and face.landmark_3d_68 is not None else None
            bbox = face.bbox if hasattr(face, "bbox") and face.bbox is not None else np.array([0, 0, 100, 100])

            if lm3d is None or len(lm3d) < 68:
                return None

            # Inter-ocular distance (IOD)
            left_eye_center = np.mean(lm3d[36:42, :2], axis=0)
            right_eye_center = np.mean(lm3d[42:48, :2], axis=0)
            iod = float(np.linalg.norm(left_eye_center - right_eye_center))
            scale = max(10.0, iod)

            # Region landmarks
            mouth_lm = lm3d[48:68, :]
            eyes_lm = lm3d[36:48, :]
            jaw_lm = lm3d[0:17, :]

            # Inner face area / scale
            inner_area = float(cv2.contourArea(np.int32(lm3d[27:68, :2]))) / (scale * scale)
            outer_area = float(cv2.contourArea(np.int32(lm3d[0:27, :2]))) / (scale * scale)
            inner_outer_ratio = inner_area / (outer_area + 1e-6)

            # Jawline curvature (2nd discrete derivative along jawline contour)
            jaw_diff2 = np.diff(np.diff(jaw_lm[:, :2], axis=0), axis=0)
            jaw_curvature = float(np.mean(np.linalg.norm(jaw_diff2, axis=1))) / scale

            # Boundary energy ratio
            boundary_ratio = self.extract_boundary_energy(frame_bgr, lm3d, bbox)

            return {
                "mouth_pos": np.mean(mouth_lm[:, :3], axis=0) / scale,
                "eyes_pos": np.mean(eyes_lm[:, :3], axis=0) / scale,
                "inner_outer_ratio": inner_outer_ratio,
                "jaw_curvature": jaw_curvature,
                "boundary_ratio": boundary_ratio,
                "iod": iod
            }
        except Exception as e:
            logger.debug(f"[WarpForensics] Frame extraction error: {e}")
            return None

    def extract_video_features(self, frames: List[np.ndarray], fps: float = 25.0) -> Dict[str, Any]:
        """
        Extracts sequence-level geometric warping and blending boundary statistics.
        """
        if not frames:
            return {
                "mouth_jerk_std": 0.0,
                "eyes_jerk_std": 0.0,
                "inner_outer_sync": 1.0,
                "warping_spike_count": 0,
                "mean_boundary_ratio": 1.0,
                "max_boundary_ratio": 1.0,
                "jaw_curvature_var": 0.0,
                "deformation_discrepancy": 0.0,
                "valid_frames_count": 0
            }

        frame_data = []
        for frame in frames:
            feat = self.extract_frame_features(frame)
            if feat is not None:
                frame_data.append(feat)

        n_valid = len(frame_data)
        if n_valid < 4:
            return {
                "mouth_jerk_std": 0.0,
                "eyes_jerk_std": 0.0,
                "inner_outer_sync": 1.0,
                "warping_spike_count": 0,
                "mean_boundary_ratio": 1.0,
                "max_boundary_ratio": 1.0,
                "jaw_curvature_var": 0.0,
                "deformation_discrepancy": 0.0,
                "valid_frames_count": n_valid
            }

        mouth_series = np.array([f["mouth_pos"] for f in frame_data], dtype=np.float64)  # (N, 3)
        eyes_series = np.array([f["eyes_pos"] for f in frame_data], dtype=np.float64)    # (N, 3)
        ratios = np.array([f["inner_outer_ratio"] for f in frame_data], dtype=np.float64)
        curvatures = np.array([f["jaw_curvature"] for f in frame_data], dtype=np.float64)
        boundary_ratios = np.array([f["boundary_ratio"] for f in frame_data], dtype=np.float64)

        # 1. 3rd-order landmark jerk (3rd finite difference)
        mouth_jerk = np.diff(np.diff(np.diff(mouth_series, axis=0), axis=0), axis=0)
        eyes_jerk = np.diff(np.diff(np.diff(eyes_series, axis=0), axis=0), axis=0)

        mouth_jerk_mag = np.linalg.norm(mouth_jerk, axis=1)
        eyes_jerk_mag = np.linalg.norm(eyes_jerk, axis=1)

        mouth_jerk_std = float(np.std(mouth_jerk_mag))
        eyes_jerk_std = float(np.std(eyes_jerk_mag))

        # 2. Warping spike count (MAD-based anomaly spikes)
        med_jerk = np.median(mouth_jerk_mag)
        mad_jerk = np.median(np.abs(mouth_jerk_mag - med_jerk)) + 1e-6
        spikes = int(np.sum(mouth_jerk_mag > (med_jerk + 2.5 * mad_jerk)))

        # 3. Inner vs Outer deformation sync (Pearson correlation of derivatives)
        d_mouth = np.linalg.norm(np.diff(mouth_series, axis=0), axis=1)
        d_jaw = np.diff(curvatures)
        if len(d_mouth) > 2 and np.std(d_mouth) > 1e-6 and np.std(d_jaw) > 1e-6:
            corr_mat = np.corrcoef(d_mouth[:len(d_jaw)], d_jaw)
            inner_outer_sync = float(corr_mat[0, 1]) if not np.isnan(corr_mat[0, 1]) else 0.5
        else:
            inner_outer_sync = 0.5

        # 4. Boundary energy statistics
        mean_boundary_ratio = float(np.mean(boundary_ratios))
        max_boundary_ratio = float(np.percentile(boundary_ratios, 90))

        # 5. Jaw curvature variance & deformation discrepancy
        jaw_curvature_var = float(np.var(curvatures))
        deformation_discrepancy = float(np.std(ratios))

        return {
            "mouth_jerk_std": mouth_jerk_std,
            "eyes_jerk_std": eyes_jerk_std,
            "inner_outer_sync": inner_outer_sync,
            "warping_spike_count": spikes,
            "mean_boundary_ratio": mean_boundary_ratio,
            "max_boundary_ratio": max_boundary_ratio,
            "jaw_curvature_var": jaw_curvature_var,
            "deformation_discrepancy": deformation_discrepancy,
            "valid_frames_count": n_valid
        }

    @staticmethod
    def compute_anomaly_score(features: Dict[str, Any]) -> float:
        """
        Computes normalized geometric warping & boundary anomaly score in [0.0, 1.0].
        """
        if features.get("valid_frames_count", 0) < 4:
            return 0.50

        # Reference priors for natural motion vs warping artifacts
        # (reference_authentic_mean, anomaly_scaling)
        priors = {
            "mouth_jerk_std": (0.015, 0.020),
            "eyes_jerk_std": (0.010, 0.015),
            "mean_boundary_ratio": (1.05, 0.35),
            "max_boundary_ratio": (1.15, 0.45),
            "jaw_curvature_var": (0.005, 0.008),
            "deformation_discrepancy": (0.015, 0.025)
        }

        deviations = []
        for feat, (ref_mean, scale) in priors.items():
            val = float(features.get(feat, ref_mean))
            dev = np.clip((val - ref_mean) / scale, 0.0, 1.0)
            deviations.append(dev)

        # Sync penalty (desynchronized inner/outer motion is anomalous)
        sync = float(features.get("inner_outer_sync", 0.5))
        sync_dev = np.clip(1.0 - sync, 0.0, 1.0)
        deviations.append(sync_dev)

        raw_score = float(np.mean(deviations))
        return float(np.clip(raw_score, 0.01, 0.99))

    def predict_score(self, frames: List[np.ndarray], fps: float = 25.0) -> float:
        """
        Calculates geometric warping anomaly score for a video sequence.
        """
        feats = self.extract_video_features(frames, fps=fps)
        return self.compute_anomaly_score(feats)

    def get_status(self) -> Dict[str, Any]:
        return {
            "status": "ready" if self.is_loaded else "standby",
            "model_name": "InsightFace-GeometricWarping",
            "device": self._device,
            "is_loaded": self.is_loaded,
            "init_error": self._init_error
        }
