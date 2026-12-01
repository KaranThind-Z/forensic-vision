"""
NPR (Neural Pattern Residual) Pretrained Detector Adapter.
Published at CVPR 2024: 'Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection'
Official source: https://github.com/chuangchuangtan/NPR-DeepfakeDetection
Checkpoint: npr_resnet50.pth (~5.84 MB)
"""

import os
from pathlib import Path
from typing import Optional, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet50

from app.core.config import settings
from app.core.logging_config import logger


class NPRNet(nn.Module):
    """
    Truncated ResNet-50 architecture (layers 1-2) with linear classification head.
    Tailored for Neural Pattern Residual (NPR) sub-pixel features.
    """
    def __init__(self):
        super().__init__()
        base = resnet50()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 1)

    def forward(self, residual_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(residual_tensor * (2.0 / 3.0))
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        out = self.fc1(x)
        return out


class NPRDetector:
    """
    Compression-robust deepfake forensic detector leveraging Neural Pattern Residuals.
    Activated conditionally when media compression tier = HEAVY.
    """
    MODEL_NAME = "NPR (Neural Pattern Residual)"
    MODEL_VERSION = "CVPR2024-ResNet50"

    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() and settings.DEVICE != "cpu" else "cpu")
        else:
            self.device = torch.device(device)

        primary_path = Path(checkpoint_path or getattr(settings, "NPR_MODEL_PATH", "backend/models/forensic/npr_resnet50.pth"))
        fallback_path = Path(__file__).resolve().parent.parent.parent / "evaluation" / "zero_training_detectors" / "checkpoints" / "npr_resnet50.pth"

        if primary_path.exists() and primary_path.stat().st_size > 1000000:
            self.checkpoint_path = str(primary_path)
        elif fallback_path.exists() and fallback_path.stat().st_size > 1000000:
            self.checkpoint_path = str(fallback_path)
        else:
            self.checkpoint_path = str(primary_path)

        self.model: Optional[NPRNet] = None
        self._load_model()

    def _load_model(self):
        try:
            if not os.path.exists(self.checkpoint_path):
                logger.warning(f"[NPRDetector] Checkpoint not found at {self.checkpoint_path}")
                return

            self.model = NPRNet()
            state_dict = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=True)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"[NPRDetector] Loaded NPR ResNet-50 weights from {self.checkpoint_path} on {self.device}")
        except Exception as e:
            logger.error(f"[NPRDetector] Failed to load checkpoint: {e}")
            self.model = None

    @staticmethod
    def extract_subpixel_residual(img_tensor: torch.Tensor) -> torch.Tensor:
        """
        Extract sub-pixel residual: image - bicubic_downsample_then_upsample.
        Downsamples 0.5x then bicubic upsamples back to match input resolution.
        """
        down = F.interpolate(img_tensor, scale_factor=0.5, mode="bicubic", align_corners=False)
        up = F.interpolate(down, size=img_tensor.shape[-2:], mode="bicubic", align_corners=False)
        return img_tensor - up

    def predict_image(self, image: Union[Image.Image, np.ndarray]) -> float:
        """
        Inference on an image input.
        Input: image resized to 224x224
        Preprocessing: extract sub-pixel residual (image - bicubic_downsample_then_upsample)
        Output: 1-dim logit -> sigmoid -> P(synthetic) in [0.0, 1.0]
        """
        if self.model is None:
            self._load_model()
            if self.model is None:
                return 0.5

        if isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image).convert("RGB")
        else:
            pil_img = image.convert("RGB")

        # Resize to 224x224
        resized = pil_img.resize((224, 224), Image.BICUBIC)

        # Preprocessing: convert to tensor, scale and normalize, compute bicubic residual
        t = transforms.ToTensor()(resized).unsqueeze(0) * 8.0
        t = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(t.squeeze(0)).unsqueeze(0)
        t = t.to(self.device)

        residual = self.extract_subpixel_residual(t)

        with torch.no_grad():
            logit = self.model(residual)
            prob = torch.sigmoid(logit).item()

        return float(prob)
