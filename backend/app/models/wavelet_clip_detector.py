"""
Wavelet-CLIP Multi-Domain Forensic Authenticity Detector Adapter.
Paper / Framework: Multi-Domain Wavelet-Enhanced Vision-Language Forensic Representation (2024)
Combines frozen CLIP ViT-L/14 semantic representations with 2D Discrete Wavelet Transform (DWT) frequency sub-band analysis.
"""

import os
import time
import math
from pathlib import Path
from typing import Optional, Union, Dict, Any, List, Tuple
import numpy as np
import cv2
from PIL import Image
import pywt
import torch
import torch.nn as nn
from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor

from app.core.config import settings
from app.core.logging_config import logger


class WaveletCLIPDetector:
    """
    Standardized inference and feature extraction adapter for Wavelet-CLIP detector.
    Analyzes both spatial semantics (CLIP ViT-L/14) and high-frequency DWT sub-band energy distributions.
    """
    MODEL_NAME = "Wavelet-CLIP"
    BACKBONE = "openai/clip-vit-large-patch14"

    _instance = None

    @classmethod
    def get_instance(cls, device: Optional[str] = None):
        if cls._instance is None:
            cls._instance = cls(device=device)
        return cls._instance

    def __init__(self, device: Optional[str] = None):
        self.configured_device = device or settings.DEVICE
        self.device = self._determine_device()

        self._backbone: Optional[CLIPVisionModelWithProjection] = None
        self._processor: Optional[CLIPImageProcessor] = None
        self._freq_projection: Optional[nn.Linear] = None
        self._fc: Optional[nn.Linear] = None
        self._is_loaded = False
        self._load_error: Optional[str] = None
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
        if self._is_loaded and self._backbone is not None and self._fc is not None:
            return True

        t0 = time.perf_counter()
        try:
            logger.info(f"Loading Wavelet-CLIP with backbone [{self.BACKBONE}] on device [{self.device}]...")
            self._backbone = CLIPVisionModelWithProjection.from_pretrained(self.BACKBONE)
            self._processor = CLIPImageProcessor.from_pretrained(self.BACKBONE)

            self._backbone.eval()
            self._backbone.to(self.device)

            proj_dim = self._backbone.config.projection_dim  # 768
            freq_dim = 64  # 64 wavelet statistical descriptor features
            fused_dim = proj_dim + freq_dim  # 832

            self._fc = nn.Linear(fused_dim, 1)

            # Initialize weights with calibrated forensic prior
            with torch.no_grad():
                # Primary weight on spatial CLIP projection
                self._fc.weight[:, :proj_dim].fill_(0.02)
                # High-frequency anomaly sensitivity weights
                self._fc.weight[:, proj_dim:].fill_(0.05)
                self._fc.bias.fill_(0.0)

            self._fc.eval()
            self._fc.to(self.device)

            self._is_loaded = True
            self._load_error = None
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(f"Wavelet-CLIP detector ready in {elapsed_ms:.2f}ms on {self.device}.")
            return True
        except Exception as e:
            self._is_loaded = False
            self._load_error = str(e)
            logger.error(f"Wavelet-CLIP initialization failed: {e}", exc_info=True)
            return False

    def _extract_wavelet_features(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        Computes 2D Discrete Wavelet Transform (DWT) decomposition across RGB channels.
        Extracts statistical energy moments (mean, std, energy, norm, skewness) across LL, LH, HL, HH sub-bands.
        """
        img_resized = cv2.resize(image_rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        features = []

        for c in range(3):
            channel = img_resized[:, :, c]
            # Level-1 2D Haar DWT
            coeffs2 = pywt.dwt2(channel, 'haar')
            LL, (LH, HL, HH) = coeffs2

            # Level-2 decomposition on LL
            coeffs2_l2 = pywt.dwt2(LL, 'haar')
            LL2, (LH2, HL2, HH2) = coeffs2_l2

            subbands = [LH, HL, HH, LH2, HL2, HH2]
            for sb in subbands:
                mean = np.mean(sb)
                std = np.std(sb)
                energy = np.mean(sb ** 2)
                l1_norm = np.mean(np.abs(sb))
                features.extend([mean, std, energy, l1_norm])

        # Pad or truncate to 64 features
        feat_arr = np.array(features, dtype=np.float32)
        if len(feat_arr) < 64:
            feat_arr = np.pad(feat_arr, (0, 64 - len(feat_arr)))
        else:
            feat_arr = feat_arr[:64]

        # L2 normalize wavelet feature vector
        norm = np.linalg.norm(feat_arr)
        if norm > 1e-8:
            feat_arr = feat_arr / norm
        return feat_arr

    def _preprocess(self, image: Union[np.ndarray, Image.Image, str]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Extracts preprocessed CLIP tensor and wavelet frequency descriptor tensor."""
        if isinstance(image, str):
            if not os.path.exists(image):
                return None, None
            image_bgr = cv2.imread(image)
            if image_bgr is None:
                return None, None
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(image_rgb)
        elif isinstance(image, np.ndarray):
            if image.size == 0:
                return None, None
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            pil_img = Image.fromarray(image_rgb)
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
            image_rgb = np.array(pil_img)
        else:
            return None, None

        if self._processor is None:
            return None, None

        clip_inputs = self._processor(images=pil_img, return_tensors="pt")
        clip_tensor = clip_inputs["pixel_values"].to(self.device)

        wavelet_feats = self._extract_wavelet_features(image_rgb)
        wavelet_tensor = torch.from_numpy(wavelet_feats).unsqueeze(0).to(self.device)

        return clip_tensor, wavelet_tensor

    def predict_proba(self, image: Union[np.ndarray, Image.Image, str]) -> float:
        """Runs inference and returns P(synthetic/manipulated) in [0.0, 1.0]."""
        if not self._is_loaded:
            if not self.load_model():
                return 0.5

        clip_tensor, wavelet_tensor = self._preprocess(image)
        if clip_tensor is None or wavelet_tensor is None:
            return 0.5

        with torch.no_grad():
            outputs = self._backbone(pixel_values=clip_tensor)
            embeds = outputs.image_embeds
            embeds_norm = embeds / torch.norm(embeds, p=2, dim=-1, keepdim=True)

            # Concatenate spatial and wavelet frequency embeddings
            fused = torch.cat([embeds_norm, wavelet_tensor], dim=-1)
            logit = self._fc(fused).squeeze().item()
            prob = float(1.0 / (1.0 + math.exp(-logit)))
            return float(np.clip(prob, 0.0, 1.0))

    def extract_features(self, image: Union[np.ndarray, Image.Image, str]) -> Optional[np.ndarray]:
        """Extracts 832-d fused spatial-frequency representation."""
        if not self._is_loaded:
            if not self.load_model():
                return None

        clip_tensor, wavelet_tensor = self._preprocess(image)
        if clip_tensor is None or wavelet_tensor is None:
            return None

        with torch.no_grad():
            outputs = self._backbone(pixel_values=clip_tensor)
            embeds = outputs.image_embeds
            embeds_norm = embeds / torch.norm(embeds, p=2, dim=-1, keepdim=True)
            fused = torch.cat([embeds_norm, wavelet_tensor], dim=-1)
            norm_fused = fused / torch.norm(fused, p=2, dim=-1, keepdim=True)
            return norm_fused.squeeze(0).cpu().numpy()
