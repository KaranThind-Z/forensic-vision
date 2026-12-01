import os
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.models.base import BaseDetector
from app.schemas.analysis import DetectionItem


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1,
                 stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(SeparableConv2d, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            stride, padding, dilation, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.pointwise(x)
        return x


class Block(nn.Module):
    def __init__(self, in_filters: int, out_filters: int, reps: int, strides: int = 1,
                 start_with_relu: bool = True, grow_first: bool = True):
        super(Block, self).__init__()

        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None

        self.relu = nn.ReLU(inplace=True)
        rep = []

        filters = in_filters
        if grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for _ in range(reps - 1):
            rep.append(self.relu)
            rep.append(SeparableConv2d(filters, filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(filters))

        if not grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))

        if not start_with_relu:
            rep = rep[1:]
        else:
            rep[0] = nn.ReLU(inplace=False)

        if strides != 1:
            rep.append(nn.MaxPool2d(3, strides, 1))
        self.rep = nn.Sequential(*rep)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.rep(inp)
        if self.skip is not None:
            skip = self.skip(inp)
            skip = self.skipbn(skip)
        else:
            skip = inp
        x += skip
        return x


class XceptionBackbone(nn.Module):
    def __init__(self, num_classes: int = 2, mode: str = 'original', inc: int = 3, dropout: bool = False):
        super(XceptionBackbone, self).__init__()
        self.num_classes = num_classes
        self.mode = mode

        # Entry flow
        self.conv1 = nn.Conv2d(inc, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1 = Block(64, 128, 2, 2, start_with_relu=False, grow_first=True)
        self.block2 = Block(128, 256, 2, 2, start_with_relu=True, grow_first=True)
        self.block3 = Block(256, 728, 2, 2, start_with_relu=True, grow_first=True)

        # Middle flow
        self.block4 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block5 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block6 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block7 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block8 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block9 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block10 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block11 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)

        # Exit flow
        self.block12 = Block(728, 1024, 2, 2, start_with_relu=True, grow_first=False)
        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(1536)
        self.conv4 = SeparableConv2d(1536, 2048, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(2048)

        self.last_linear = nn.Linear(2048, self.num_classes)
        self.adjust_channel = nn.Sequential(
            nn.Conv2d(2048, 512, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=False),
        )

    def features(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv1(inp)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.conv4(x)
        x = self.bn4(x)
        return x

    def classifier(self, features: torch.Tensor) -> torch.Tensor:
        x = self.relu(features)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        out = self.last_linear(x)
        return out

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.features(inp)
        out = self.classifier(x)
        return out


class XceptionNet(nn.Module):
    """
    Wrapper module matching checkpoint key structure (backbone.*)
    """
    def __init__(self, num_classes: int = 2):
        super(XceptionNet, self).__init__()
        self.backbone = XceptionBackbone(num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class XceptionDetector(BaseDetector):
    """
    Pretrained XceptionNet classifier trained on FaceForensics++ C23.
    """
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    TARGET_SIZE = (299, 299)

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        lora_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None
    ):
        if checkpoint_path is None:
            # Default to models/forensic/xception_ffpp_c23.pth
            root = Path(__file__).resolve().parent.parent.parent.parent
            self.checkpoint_path = root / "models" / "forensic" / "xception_ffpp_c23.pth"
        else:
            self.checkpoint_path = Path(checkpoint_path)

        self.lora_path = Path(lora_path) if lora_path is not None else None

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model: Optional[XceptionNet] = None
        self.model_status: str = "UNAVAILABLE"
        self._sha256: Optional[str] = None
        self.lora_loaded: bool = False
        self.lora_sha256: Optional[str] = None

    def preprocess_image(self, image: Union[np.ndarray, Image.Image]) -> torch.Tensor:
        """
        RGB conversion, resize to 299x299 bicubic, ImageNet normalization.
        Returns: (1, 3, 299, 299) float tensor on self.device.
        """
        if isinstance(image, np.ndarray):
            # Assume BGR if uint8 3-channel numpy from OpenCV
            if image.ndim == 3 and image.shape[2] == 3:
                # Convert BGR to RGB
                image = image[:, :, ::-1]
            pil_img = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        # Resize to 299x299 with bicubic interpolation
        pil_img = pil_img.resize(self.TARGET_SIZE, resample=Image.BICUBIC)

        # To tensor [0, 1]
        arr = np.array(pil_img, dtype=np.float32) / 255.0
        # Normalize
        mean = np.array(self.IMAGENET_MEAN, dtype=np.float32)
        std = np.array(self.IMAGENET_STD, dtype=np.float32)
        arr = (arr - mean) / std

        # Transpose HWC -> CHW
        arr = np.transpose(arr, (2, 0, 1))
        # Add batch dim -> (1, 3, 299, 299)
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device, dtype=torch.float32)
        return tensor

    def load_model(self) -> bool:
        """
        Load checkpoint with strict=True. Missing checkpoint or key mismatch raises error.
        NO fallback to random weights.
        """
        if not self.checkpoint_path.exists():
            self.model_status = "UNAVAILABLE"
            raise FileNotFoundError(f"Xception checkpoint not found at: {self.checkpoint_path}")

        # Compute SHA-256 of base model
        sha256_hash = hashlib.sha256()
        with open(self.checkpoint_path, "rb") as f:
            for byte_block in iter(lambda: f.read(65536), b""):
                sha256_hash.update(byte_block)
        self._sha256 = sha256_hash.hexdigest()

        try:
            model = XceptionNet(num_classes=2)
            ckpt = torch.load(str(self.checkpoint_path), map_location="cpu")
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
            elif isinstance(ckpt, dict) and "model" in ckpt:
                state_dict = ckpt["model"]
            elif isinstance(ckpt, dict):
                state_dict = ckpt
            else:
                raise ValueError("Loaded checkpoint is not a dictionary")

            # Must load base with strict=True
            model.load_state_dict(state_dict, strict=True)

            # Optional LoRA injection & weight loading
            if self.lora_path is not None and self.lora_path.exists():
                from app.training.lora_adapter import inject_lora_into_xception, load_lora_weights
                model, _ = inject_lora_into_xception(model, r=8, lora_alpha=16.0)
                lora_state = torch.load(str(self.lora_path), map_location="cpu", weights_only=True)
                load_lora_weights(model, lora_state)
                
                l_hash = hashlib.sha256()
                with open(self.lora_path, "rb") as lf:
                    for byte_block in iter(lambda: lf.read(65536), b""):
                        l_hash.update(byte_block)
                self.lora_sha256 = l_hash.hexdigest()
                self.lora_loaded = True

            model.to(self.device)
            model.eval()
            self.model = model
            self.model_status = "READY"
            return True
        except Exception as e:
            self.model_status = "UNAVAILABLE"
            self.model = None
            raise RuntimeError(f"Failed to load Xception model with strict=True: {str(e)}") from e

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Deterministic forward pass returning logits of shape (B, 2).
        """
        if self.model is None or self.model_status != "READY":
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            logits = self.model(x)
        return logits

    def extract_face_crop(self, frame: np.ndarray, scale: float = 1.3) -> np.ndarray:
        """
        Extracts quadratic face crop with scale expansion using YuNet (OpenCV).
        Falls back to center-crop if no face is detected or YuNet fails.
        """
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return frame

        h, w = frame.shape[:2]
        yunet_path = self.checkpoint_path.parent / "face_detection_yunet_2023mar.onnx"
        if yunet_path.exists():
            try:
                import cv2
                face_detector = cv2.FaceDetectorYN_create(str(yunet_path), "", (w, h))
                _, faces = face_detector.detect(frame)
                if faces is not None and len(faces) > 0:
                    box = faces[0][:4]
                    bx, by, bw, bh = box
                    size_bb = int(max(bw, bh) * scale)
                    cx, cy = int(bx + bw / 2), int(by + bh / 2)
                    x1 = max(0, cx - size_bb // 2)
                    y1 = max(0, cy - size_bb // 2)
                    x2 = min(w, x1 + size_bb)
                    y2 = min(h, y1 + size_bb)
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        return crop
            except Exception:
                pass

        # Fallback to center quadratic crop
        sz = min(h, w)
        cy, cx = h // 2, w // 2
        return frame[cy - sz // 2: cy + sz // 2, cx - sz // 2: cx + sz // 2]

    def predict_proba(self, image: Union[np.ndarray, Image.Image, torch.Tensor], crop_face: bool = False) -> float:
        """
        Returns P(Fake) in [0.0, 1.0].
        If crop_face=True and input is numpy frame, detects and crops face region.
        """
        if crop_face and isinstance(image, np.ndarray):
            image = self.extract_face_crop(image)

        if isinstance(image, torch.Tensor):
            x = image
        else:
            x = self.preprocess_image(image)

        logits = self.forward(x)
        probs = F.softmax(logits, dim=1)
        p_fake = probs[0, 1].item()
        return float(p_fake)

    def detect(self, image_bgr: np.ndarray, confidence_threshold: float = 0.25) -> List[DetectionItem]:
        """
        BaseDetector implementation for compatibility.
        """
        p_fake = self.predict_proba(image_bgr)
        label = "manipulated" if p_fake >= 0.5 else "authentic"
        item = DetectionItem(
            class_name=label,
            confidence=p_fake if label == "manipulated" else (1.0 - p_fake),
            box=[0, 0, image_bgr.shape[1], image_bgr.shape[0]],
        )
        return [item]

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_name": "XceptionNet",
            "model_status": self.model_status,
            "device": self.device,
            "checkpoint_path": str(self.checkpoint_path),
            "sha256": self._sha256,
            "strict_loaded": (self.model_status == "READY"),
            "lora_loaded": self.lora_loaded,
            "lora_sha256": self.lora_sha256
        }
