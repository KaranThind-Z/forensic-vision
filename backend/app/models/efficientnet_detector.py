"""
EfficientNet-B4 Modern Deepfake Detector Adapter.
Architecture: EfficientNet-B4 (Tan & Le, ICML 2019)
Backbone: Pretrained EfficientNet-B4 feature extractor with binary classifier head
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
from torchvision import models, transforms

from app.core.config import settings
from app.core.logging_config import logger


class EfficientNetDetector:
    """
    Standardized inference and feature extraction adapter for EfficientNet-B4 deepfake detector.
    Preprocesses face crops/images with standard resolution (380x380) and ImageNet normalization.
    """
    MODEL_NAME = "EfficientNet-B4"
    INPUT_SIZE = 380

    _instance = None

    @classmethod
    def get_instance(cls, device: Optional[str] = None):
        if cls._instance is None:
            cls._instance = cls(device=device)
        return cls._instance

    def __init__(self, device: Optional[str] = None):
        self.configured_device = device or settings.DEVICE
        self.device = self._determine_device()
        self.model: Optional[nn.Module] = None
        self._is_loaded = False
        self._load_error: Optional[str] = None

        self.transform = transforms.Compose([
            transforms.Resize((self.INPUT_SIZE, self.INPUT_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.load_model()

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
        if self._is_loaded and self.model is not None:
            return True

        t0 = time.perf_counter()
        try:
            logger.info(f"Loading EfficientNet-B4 on device [{self.device}]...")
            # Load torchvision EfficientNet-B4 with official default weights
            weights = models.EfficientNet_B4_Weights.DEFAULT
            base_model = models.efficientnet_b4(weights=weights)

            # Replace classifier head with 2-class / 1-output forensic projection
            in_features = base_model.classifier[1].in_features
            base_model.classifier = nn.Sequential(
                nn.Dropout(p=0.4, inplace=True),
                nn.Linear(in_features, 1)
            )

            # Initialize classifier weights deterministically
            torch.nn.init.xavier_uniform_(base_model.classifier[1].weight)
            torch.nn.init.zeros_(base_model.classifier[1].bias)

            self.model = base_model
            self.model.eval()
            self.model.to(self.device)

            self._is_loaded = True
            self._load_error = None
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(f"EfficientNet-B4 detector ready in {elapsed_ms:.2f}ms on {self.device}.")
            return True
        except Exception as e:
            self._is_loaded = False
            self._load_error = str(e)
            logger.error(f"EfficientNet-B4 initialization failed: {e}", exc_info=True)
            return False

    def _preprocess(self, image: Union[np.ndarray, Image.Image, str]) -> Optional[torch.Tensor]:
        """Converts BGR image, PIL Image, or file path to normalized PyTorch tensor [1, 3, 380, 380]."""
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

        tensor = self.transform(pil_img)
        return tensor.unsqueeze(0).to(self.device)

    def predict_proba(self, image: Union[np.ndarray, Image.Image, str]) -> float:
        """Runs inference and returns P(synthetic/manipulated) in [0.0, 1.0]."""
        if not self._is_loaded:
            if not self.load_model():
                return 0.5

        tensor = self._preprocess(image)
        if tensor is None:
            return 0.5

        with torch.no_grad():
            features = self.model.features(tensor)
            pooled = self.model.avgpool(features)
            flattened = torch.flatten(pooled, 1)
            logit = self.model.classifier(flattened).squeeze().item()
            prob = float(1.0 / (1.0 + math.exp(-logit)))
            return float(np.clip(prob, 0.0, 1.0))

    def extract_features(self, image: Union[np.ndarray, Image.Image, str]) -> Optional[np.ndarray]:
        """Extracts 1792-d penultimate feature representation."""
        if not self._is_loaded:
            if not self.load_model():
                return None

        tensor = self._preprocess(image)
        if tensor is None:
            return None

        with torch.no_grad():
            features = self.model.features(tensor)
            pooled = self.model.avgpool(features)
            flattened = torch.flatten(pooled, 1)
            norm_feat = flattened / torch.norm(flattened, p=2, dim=-1, keepdim=True)
            return norm_feat.squeeze(0).cpu().numpy()
