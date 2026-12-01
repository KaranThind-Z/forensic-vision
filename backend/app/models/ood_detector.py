"""
CLIP Mahalanobis Distance Out-of-Distribution (OOD) Detector.

Flags unseen modern generative AI models by measuring the distance between
the input image's CLIP ViT-L/14 embedding and the authentic FaceForensics++
training distribution. Overrides the final verdict to UNKNOWN_SYNTHESIS
when distance exceeds the calibrated safety threshold.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import cv2

from app.core.config import settings
from app.core.logging_config import logger


class CLIPOODDetector:
    """
    Mahalanobis distance-based OOD detector on frozen CLIP vision embeddings.
    
    Trained/Calibrated on:
    - Authentic FaceForensics++ (and FFHQ) training embeddings
    - Out-Of-Distribution generative AI sets (StyleGAN, Diffusion, unseen modern generators)
    """
    _instance: Optional["CLIPOODDetector"] = None

    @classmethod
    def get_instance(cls) -> "CLIPOODDetector":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def __init__(self, distribution_path: Optional[str] = None, threshold: Optional[float] = None):
        self.distribution_path = distribution_path or getattr(
            settings,
            "CLIP_OOD_DISTRIBUTION_PATH",
            str(settings.BASE_DIR / "backend" / "evaluation" / "results" / "phase_37_ood_baseline_v2.npz")
        )
        self.default_threshold = threshold or getattr(settings, "CLIP_OOD_MAHALANOBIS_THRESHOLD", 48.0)
        
        self.mean: Optional[np.ndarray] = None
        self.precision: Optional[np.ndarray] = None
        self.threshold: float = self.default_threshold
        self.is_loaded: bool = False
        
        self._load_distribution()

    def _load_distribution(self) -> bool:
        """Loads the pre-calculated authentic mean and precision matrix."""
        candidate_paths = [
            Path(self.distribution_path),
            settings.BASE_DIR / "backend" / "evaluation" / "results" / "phase_37_ood_baseline_v2.npz",
            settings.BASE_DIR / "models" / "forensic" / "clip_ood_distribution.npz",
            settings.BASE_DIR / "backend" / "evaluation" / "results" / "phase_32_clip_ood_distribution.npz",
        ]

        found_path = None
        for cp in candidate_paths:
            if cp.exists():
                found_path = cp
                break

        if found_path is None:
            logger.warning(f"[CLIPOODDetector] Distribution file not found at {candidate_paths}. Using fallback unit Gaussian.")
            self.mean = np.zeros(768, dtype=np.float32)
            self.precision = np.eye(768, dtype=np.float32)
            self.threshold = self.default_threshold
            self.is_loaded = False
            return False

        try:
            data = np.load(str(found_path))
            self.mean = data["mean"].astype(np.float32)
            self.precision = data["precision"].astype(np.float32)
            self.threshold = float(getattr(settings, "CLIP_OOD_MAHALANOBIS_THRESHOLD", self.default_threshold))
            self.is_loaded = True
            logger.info(f"[CLIPOODDetector] Loaded authentic CLIP distribution from {found_path} (dim={self.mean.shape[0]}, threshold={self.threshold:.1f})")
            return True
        except Exception as e:
            logger.error(f"[CLIPOODDetector] Failed to load distribution from {found_path}: {e}")
            self.mean = np.zeros(768, dtype=np.float32)
            self.precision = np.eye(768, dtype=np.float32)
            self.threshold = self.default_threshold
            self.is_loaded = False
            return False

    def compute_distance(self, embedding: np.ndarray) -> float:
        """
        Computes the Mahalanobis distance:
        D(x) = sqrt((x - mu)^T * Sigma^{-1} * (x - mu))
        """
        if self.mean is None or self.precision is None:
            return 0.0

        emb = embedding.flatten().astype(np.float32)
        # Ensure L2 normalization if not already normalized
        norm = np.linalg.norm(emb)
        if norm > 1e-6 and abs(norm - 1.0) > 1e-3:
            emb = emb / norm

        if emb.shape[0] != self.mean.shape[0]:
            logger.warning(f"[CLIPOODDetector] Embedding dim mismatch: expected {self.mean.shape[0]}, got {emb.shape[0]}")
            return 0.0

        delta = emb - self.mean
        dist_sq = float(np.dot(np.dot(delta, self.precision), delta))
        return float(np.sqrt(max(0.0, dist_sq)))

    def evaluate_embedding(self, embedding: np.ndarray) -> Dict[str, Any]:
        """
        Evaluates a 768-dim normalized CLIP embedding against the authentic distribution.
        """
        dist = self.compute_distance(embedding)
        is_ood = dist > self.threshold
        ood_status = "unknown_synthesis" if is_ood else "normal"

        return {
            "mahalanobis_distance": round(dist, 2),
            "threshold": round(self.threshold, 2),
            "is_ood": is_ood,
            "ood_status": ood_status,
            "explanation": (
                f"Image exhibits out-of-distribution feature geometry (Mahalanobis distance: {dist:.1f} > threshold {self.threshold:.1f}). Flagged as UNKNOWN_SYNTHESIS safety override."
                if is_ood else
                f"Embedding is in-distribution (Mahalanobis distance: {dist:.1f} <= threshold {self.threshold:.1f})."
            )
        }

    def evaluate_image(self, image_bgr: np.ndarray, global_detector: Any = None) -> Dict[str, Any]:
        """
        Extracts CLIP embedding using the GlobalForensicDetector backbone and evaluates OOD status.
        """
        if global_detector is None:
            from app.models.global_forensics import GlobalForensicDetector
            global_detector = GlobalForensicDetector()
            global_detector.load_model()

        if image_bgr is None or image_bgr.size == 0:
            return {
                "mahalanobis_distance": 0.0,
                "threshold": self.threshold,
                "is_ood": False,
                "ood_status": "normal",
                "explanation": "Empty image provided."
            }

        pixel_tensor = global_detector._preprocess_image(image_bgr)
        if pixel_tensor is None:
            return {
                "mahalanobis_distance": 0.0,
                "threshold": self.threshold,
                "is_ood": False,
                "ood_status": "normal",
                "explanation": "Image preprocessing failed."
            }

        with torch.no_grad():
            outputs = global_detector._backbone(pixel_values=pixel_tensor)
            embeds = outputs.image_embeds
            embeds_norm = embeds / torch.norm(embeds, p=2, dim=-1, keepdim=True)
            emb_np = embeds_norm.cpu().numpy()[0]

        return self.evaluate_embedding(emb_np)

    def analyze(self, image_bgr: np.ndarray, global_detector: Any = None) -> Dict[str, Any]:
        """Alias for evaluate_image to match uniform detector interface."""
        return self.evaluate_image(image_bgr, global_detector=global_detector)

    def mahalanobis_distance(self, image_bgr: np.ndarray, global_detector: Any = None) -> float:
        """Phase 67: Computes and returns scalar Mahalanobis distance for an image."""
        res = self.evaluate_image(image_bgr, global_detector=global_detector)
        return float(res.get("mahalanobis_distance", 0.0))
