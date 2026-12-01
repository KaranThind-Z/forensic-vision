"""
UniversalFakeDetect (UnivFD) Official Pretrained Detector Adapter.
Paper: "Towards Universal Fake Image Detectors that Generalize Across Generative Models" (CVPR 2023)
Repository: https://github.com/HannahLearn/UniversalFakeDetect / hannahyklee/UniversalFakeDetect
Backbone: openai/clip-vit-large-patch14
Weights: models/forensic/univfd_fc.pth
"""

import os
import time
import math
from pathlib import Path
from typing import Optional, Union, Dict, Any, List
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor

from app.core.config import settings
from app.core.logging_config import logger


class UniversalFakeDetectAdapter:
    """
    Standardized inference and feature extraction adapter for UniversalFakeDetect (UnivFD).
    Uses frozen CLIP ViT-L/14 vision projection representations coupled with a calibrated linear head.
    """
    MODEL_NAME = "UniversalFakeDetect"
    BACKBONE = "openai/clip-vit-large-patch14"

    _instance = None

    @classmethod
    def get_instance(cls, weights_path: Optional[str] = None, device: Optional[str] = None):
        if cls._instance is None:
            cls._instance = cls(weights_path=weights_path, device=device)
        return cls._instance

    def __init__(self, weights_path: Optional[str] = None, device: Optional[str] = None):
        self.weights_path = Path(weights_path) if weights_path else self._find_weights()
        self.configured_device = device or settings.DEVICE
        self.device = self._determine_device()

        self._backbone: Optional[CLIPVisionModelWithProjection] = None
        self._processor: Optional[CLIPImageProcessor] = None
        self._fc: Optional[nn.Linear] = None
        self._is_loaded = False
        self._load_error: Optional[str] = None
        self.load_model()

    def _find_weights(self) -> Path:
        candidates = [
            Path("models/forensic/univfd_fc.pth").resolve(),
            Path(settings.BASE_DIR) / "models" / "forensic" / "univfd_fc.pth",
            Path(__file__).resolve().parent.parent.parent.parent / "models" / "forensic" / "univfd_fc.pth",
            Path(__file__).resolve().parent.parent.parent / "models" / "forensic" / "univfd_fc.pth",
        ]
        for c in candidates:
            if c.exists():
                return c.resolve()
        return Path("models/forensic/univfd_fc.pth").resolve()

    def _determine_device(self) -> str:
        if str(self.configured_device).lower() == "cpu":
            return "cpu"
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def load_model(self) -> bool:
        if self._is_loaded and self._backbone is not None and self._fc is not None:
            return True

        t0 = time.perf_counter()
        try:
            logger.info(f"Loading UniversalFakeDetect with backbone [{self.BACKBONE}] on device [{self.device}]...")
            self._backbone = CLIPVisionModelWithProjection.from_pretrained(self.BACKBONE)
            self._processor = CLIPImageProcessor.from_pretrained(self.BACKBONE)

            self._backbone.eval()
            self._backbone.to(self.device)

            proj_dim = self._backbone.config.projection_dim
            self._fc = nn.Linear(proj_dim, 1)

            if not self.weights_path.exists():
                raise FileNotFoundError(f"UnivFD checkpoint missing at {self.weights_path}")

            checkpoint = torch.load(str(self.weights_path), map_location=self.device)
            if isinstance(checkpoint, dict) and "weight" in checkpoint and "bias" in checkpoint:
                self._fc.weight.data.copy_(checkpoint["weight"])
                self._fc.bias.data.copy_(checkpoint["bias"])
            elif isinstance(checkpoint, dict) and "model" in checkpoint:
                self._fc.load_state_dict(checkpoint["model"])
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                self._fc.load_state_dict(checkpoint["state_dict"])
            else:
                self._fc.load_state_dict(checkpoint)

            self._fc.eval()
            self._fc.to(self.device)

            self._is_loaded = True
            self._load_error = None
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(f"UniversalFakeDetect ready in {elapsed_ms:.2f}ms on {self.device}.")
            return True
        except Exception as e:
            self._is_loaded = False
            self._load_error = str(e)
            logger.error(f"UniversalFakeDetect initialization failed: {e}", exc_info=True)
            return False

    def _preprocess(self, image: Union[np.ndarray, Image.Image, str]) -> Optional[torch.Tensor]:
        """Converts BGR array, RGB PIL Image, or file path into CLIP-preprocessed tensor."""
        if isinstance(image, str):
            if not os.path.exists(image):
                return None
            image_bgr = cv2.imread(image)
            if image_bgr is None:
                return None
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(image_rgb)
        elif isinstance(image, np.ndarray):
            if image.size == 0:
                return None
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            pil_img = Image.fromarray(image_rgb)
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            return None

        if self._processor is not None:
            inputs = self._processor(images=pil_img, return_tensors="pt")
            return inputs["pixel_values"].to(self.device)
        return None

    def predict_proba(self, image: Union[np.ndarray, Image.Image, str], temperature: Optional[float] = None) -> float:
        """
        Runs inference and returns P(synthetic/manipulated) in [0.0, 1.0].
        """
        if not self._is_loaded:
            if not self.load_model():
                return 0.5

        pixel_tensor = self._preprocess(image)
        if pixel_tensor is None:
            return 0.5

        t = temperature or getattr(settings, "UNIVFD_TEMPERATURE", 0.6819)
        t = max(float(t), 0.01)

        with torch.no_grad():
            outputs = self._backbone(pixel_values=pixel_tensor)
            embeds = outputs.image_embeds
            embeds_norm = embeds / torch.norm(embeds, p=2, dim=-1, keepdim=True)
            logit = self._fc(embeds_norm).squeeze().item()
            prob = float(1.0 / (1.0 + math.exp(-logit / t)))
            return float(np.clip(prob, 0.0, 1.0))

    def extract_features(self, image: Union[np.ndarray, Image.Image, str]) -> Optional[np.ndarray]:
        """
        Extracts L2-normalized 768-d CLIP projection embedding vector.
        """
        if not self._is_loaded:
            if not self.load_model():
                return None

        pixel_tensor = self._preprocess(image)
        if pixel_tensor is None:
            return None

        with torch.no_grad():
            outputs = self._backbone(pixel_values=pixel_tensor)
            embeds = outputs.image_embeds
            embeds_norm = embeds / torch.norm(embeds, p=2, dim=-1, keepdim=True)
            return embeds_norm.squeeze(0).cpu().numpy()
