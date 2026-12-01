"""
Frequency-Domain Forensic Detector (F3-Net / DCT Spectral Analysis).
Analyzes frequency-domain anomalies (GAN upsampling grids, autoencoder compression, rendering spectra)
via 2D Block Discrete Cosine Transform (DCT) and Frequency-aware Decomposition.
"""

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.config import settings
from app.core.logging_config import logger
from app.models.base import BaseForensicAnalyzer
from app.schemas.analysis import (
    AuthenticityClassification,
    GlobalForensicResult
)


class BlockDCT2D(nn.Module):
    """
    2D Orthonormal Block Discrete Cosine Transform (8x8 blocks).
    Decomposes spatial channels into frequency sub-bands (Low, Mid, High).
    """
    def __init__(self, block_size: int = 8):
        super().__init__()
        self.block_size = block_size
        self._init_dct_basis()

    def _init_dct_basis(self):
        N = self.block_size
        basis = torch.zeros((N * N, 1, N, N), dtype=torch.float32)
        for u in range(N):
            for v in range(N):
                alpha_u = math.sqrt(1.0 / N) if u == 0 else math.sqrt(2.0 / N)
                alpha_v = math.sqrt(1.0 / N) if v == 0 else math.sqrt(2.0 / N)
                for x in range(N):
                    for y in range(N):
                        basis[u * N + v, 0, x, y] = (
                            alpha_u * alpha_v *
                            math.cos((2 * x + 1) * u * math.pi / (2 * N)) *
                            math.cos((2 * y + 1) * v * math.pi / (2 * N))
                        )
        self.register_buffer("dct_filters", basis)

        # Frequency band masks (Low: u+v < 3, Mid: 3 <= u+v < 7, High: u+v >= 7)
        low_mask = torch.zeros(N * N, dtype=torch.float32)
        mid_mask = torch.zeros(N * N, dtype=torch.float32)
        high_mask = torch.zeros(N * N, dtype=torch.float32)

        for u in range(N):
            for v in range(N):
                idx = u * N + v
                freq_sum = u + v
                if freq_sum < 3:
                    low_mask[idx] = 1.0
                elif freq_sum < 7:
                    mid_mask[idx] = 1.0
                else:
                    high_mask[idx] = 1.0

        self.register_buffer("low_mask", low_mask.view(-1, 1, 1))
        self.register_buffer("mid_mask", mid_mask.view(-1, 1, 1))
        self.register_buffer("high_mask", high_mask.view(-1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W) normalized image tensor.
        Returns: (B, 3 * C, H // 8, W // 8) frequency band energy maps.
        """
        B, C, H, W = x.shape
        # Pad to multiple of block size
        pad_h = (self.block_size - (H % self.block_size)) % self.block_size
        pad_w = (self.block_size - (W % self.block_size)) % self.block_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        # Convolve with DCT basis using stride=block_size
        x_reshaped = x.view(B * C, 1, x.shape[2], x.shape[3])
        dct_coeffs = F.conv2d(x_reshaped, self.dct_filters, stride=self.block_size)  # (B*C, 64, H', W')

        # Log-energy computation: log(1 + |coeffs|)
        log_coeffs = torch.log1p(torch.abs(dct_coeffs))

        # Band aggregations
        low_band = (log_coeffs * self.low_mask).sum(dim=1, keepdim=True) / (self.low_mask.sum() + 1e-6)
        mid_band = (log_coeffs * self.mid_mask).sum(dim=1, keepdim=True) / (self.mid_mask.sum() + 1e-6)
        high_band = (log_coeffs * self.high_mask).sum(dim=1, keepdim=True) / (self.high_mask.sum() + 1e-6)

        bands = torch.cat([low_band, mid_band, high_band], dim=1)  # (B*C, 3, H', W')
        bands = bands.view(B, C * 3, bands.shape[2], bands.shape[3])
        return bands


class FrequencyBackbone(nn.Module):
    """
    Lightweight Deepfake Frequency Classification Network (F3-Net architecture).
    """
    def __init__(self, in_channels: int = 9, hidden_dim: int = 64):
        super().__init__()
        self.block_dct = BlockDCT2D(block_size=8)
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(hidden_dim * 2, hidden_dim * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(hidden_dim * 4, 1)

    def forward(self, x_ycbcr: torch.Tensor) -> torch.Tensor:
        """
        x_ycbcr: (B, 3, H, W) normalized YCbCr image tensor in [-1.0, 1.0].
        Returns: (B, 1) raw logit.
        """
        freq_maps = self.block_dct(x_ycbcr)  # (B, 9, H', W')
        feat = self.features(freq_maps)      # (B, 256, 1, 1)
        feat = feat.view(feat.size(0), -1)
        logit = self.classifier(feat)
        return logit


class FrequencyForensicDetector(BaseForensicAnalyzer):
    """
    Frequency-Domain Forensic Detector Adapter.
    Evaluates frequency spectrum artifacts from GAN/Diffusion synthesis and autoencoder face swaps.
    """
    _instance = None

    @classmethod
    def reset_instance(cls):
        cls._instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(FrequencyForensicDetector, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        if getattr(self, "_initialized", False):
            return

        if weights_path:
            self.weights_path = weights_path
        else:
            candidate_paths = []
            if getattr(settings, "FREQUENCY_FORENSIC_WEIGHTS_PATH", None):
                candidate_paths.append(settings.FREQUENCY_FORENSIC_WEIGHTS_PATH)
            
            backend_dir = Path(__file__).resolve().parent.parent.parent
            candidate_paths.append(str(backend_dir / "models" / "forensic" / "frequency_forensics.pth"))
            candidate_paths.append(str(backend_dir.parent / "models" / "forensic" / "frequency_forensics.pth"))

            resolved_path = None
            for p in candidate_paths:
                if p and os.path.exists(p):
                    resolved_path = p
                    break

            self.weights_path = resolved_path or (candidate_paths[0] if candidate_paths else "models/forensic/frequency_forensics.pth")

        self.device_setting = device or settings.DEVICE
        self.device = torch.device("cuda" if (self.device_setting == "cuda" or (self.device_setting == "auto" and torch.cuda.is_available())) else "cpu")
        self.model: Optional[FrequencyBackbone] = None
        self.is_loaded = False
        self._init_error: Optional[str] = None

        if settings.ENABLE_ML_ON_STARTUP:
            try:
                self.load_model()
            except Exception as e:
                self._init_error = str(e)
                self.is_loaded = False
                logger.warning(f"[FrequencyForensics] Init deferred or missing: {e}")

        self._initialized = True

    def load_model(self) -> bool:
        """
        Loads pretrained frequency weights. Raises FileNotFoundError if missing.
        """
        if not os.path.exists(self.weights_path):
            self.is_loaded = False
            self._init_error = f"Checkpoint not found at: {self.weights_path}"
            raise FileNotFoundError(self._init_error)

        try:
            self.model = FrequencyBackbone(in_channels=9, hidden_dim=64)
            checkpoint = torch.load(self.weights_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["state_dict"], strict=True)
            elif isinstance(checkpoint, dict) and "model" in checkpoint:
                self.model.load_state_dict(checkpoint["model"], strict=True)
            else:
                self.model.load_state_dict(checkpoint, strict=True)

            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            self._init_error = None
            logger.info(f"[FrequencyForensics] Loaded weights from {self.weights_path} on {self.device}")
            return True
        except Exception as e:
            self.is_loaded = False
            self._init_error = str(e)
            logger.error(f"[FrequencyForensics] Failed to load checkpoint: {e}")
            raise

    def _preprocess_image(self, image_bgr: np.ndarray) -> torch.Tensor:
        """
        Converts BGR image to normalized YCbCr tensor (B, 3, 224, 224).
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or invalid.")

        # Resize to standardized 224x224
        img_resized = cv2.resize(image_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
        img_ycbcr = cv2.cvtColor(img_resized, cv2.COLOR_BGR2YCrCb)  # Y, Cr, Cb
        # Rearrange to Y, Cb, Cr
        y = img_ycbcr[:, :, 0:1]
        cr = img_ycbcr[:, :, 1:2]
        cb = img_ycbcr[:, :, 2:3]
        img_rearranged = np.concatenate([y, cb, cr], axis=2)

        # Normalize to [-1.0, 1.0]
        tensor = torch.from_numpy(img_rearranged).permute(2, 0, 1).float() / 127.5 - 1.0
        return tensor.unsqueeze(0)

    def predict_score(self, image_bgr: np.ndarray) -> float:
        """
        Computes continuous manipulation probability P(Fake) in [0.0, 1.0].
        """
        if not self.is_loaded or self.model is None:
            self.load_model()

        tensor = self._preprocess_image(image_bgr).to(self.device)
        with torch.no_grad():
            logit = self.model(tensor)
            prob = torch.sigmoid(logit).item()

        return float(np.clip(prob, 0.0, 1.0))

    def analyze(self, image_bgr: np.ndarray) -> GlobalForensicResult:
        """
        Implements BaseForensicAnalyzer interface.
        """
        t0 = time.perf_counter()
        if not self.is_loaded or self.model is None:
            return GlobalForensicResult(
                available=False,
                status="UNAVAILABLE",
                synthetic_probability=0.0,
                authentic_probability=1.0,
                confidence=0.0,
                reliability="LOW",
                classification=AuthenticityClassification.INDETERMINATE,
                model_name="FrequencyForensics",
                model_version="F3Net-DCT8x8",
                scope="WHOLE_IMAGE_FREQUENCY_SPECTRUM",
                processing_time_ms=0.0,
                notes=["Frequency forensic model checkpoint unavailable."]
            )

        prob = self.predict_score(image_bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        conf_val = float(round(abs(prob - 0.5) * 2.0, 4))

        if prob >= 0.65:
            classification = AuthenticityClassification.LIKELY_AI_GENERATED
            reliability_tier = "HIGH" if prob >= 0.80 else "MEDIUM"
        elif prob <= 0.35:
            classification = AuthenticityClassification.LIKELY_AUTHENTIC
            reliability_tier = "HIGH" if prob <= 0.20 else "MEDIUM"
        else:
            classification = AuthenticityClassification.INDETERMINATE
            reliability_tier = "LOW"

        return GlobalForensicResult(
            available=True,
            status="SUCCESS",
            synthetic_probability=round(prob, 4),
            authentic_probability=round(1.0 - prob, 4),
            confidence=conf_val,
            reliability=reliability_tier,
            classification=classification,
            model_name="FrequencyForensics",
            model_version="F3Net-DCT8x8",
            scope="WHOLE_IMAGE_FREQUENCY_SPECTRUM",
            processing_time_ms=round(elapsed_ms, 2),
            notes=[f"Frequency spectrum analysis score: {prob:.4f}"]
        )

    def get_status(self) -> Dict[str, Any]:
        return {
            "status": "ready" if self.is_loaded else "unavailable",
            "model_name": "FrequencyForensics",
            "backbone": "F3Net-DCT8x8",
            "weights_path": self.weights_path,
            "device": str(self.device),
            "error": self._init_error
        }
