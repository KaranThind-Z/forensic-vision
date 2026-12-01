"""
NPR (Neighboring Pixel Relationships) Zero-Training Detector Adapter.
Published at CVPR 2024: 'Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection'
Official Checkpoint: model_epoch_last_3090.pth (5.84 MB)
"""

import os
import time
import urllib.request
from typing import Optional, Union, Dict, Any
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet50

try:
    from ..common.results import DetectorResult
    from ..common.preprocessing import load_image_rgb, extract_video_frames, crop_face_or_center
except ImportError:
    from common.results import DetectorResult
    from common.preprocessing import load_image_rgb, extract_video_frames, crop_face_or_center


class NPRNet(nn.Module):
    """
    Truncated ResNet-50 architecture tailored for Neighboring Pixel Relationship residual features.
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
        self.fc1 = nn.Linear(512, 1)

    def forward(self, npr_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(npr_tensor * (2.0 / 3.0))
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x).mean(dim=(2, 3), keepdim=False)
        out = self.fc1(x)
        return out


class NPRAdapter:
    """
    Standardized inference adapter for NPR detector.
    """
    CHECKPOINT_URL = "https://raw.githubusercontent.com/chuangchuangtan/NPR-DeepfakeDetection/main/model_epoch_last_3090.pth"
    MODEL_NAME = "NPR (Neighboring Pixel Relationships)"
    MODEL_VERSION = "CVPR2024-v1.0"

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path or os.path.join(
            os.path.dirname(__file__), "..", "checkpoints", "npr_resnet50.pth"
        )
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.model: Optional[NPRNet] = None
        self._ensure_checkpoint_and_load()

    def _ensure_checkpoint_and_load(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.checkpoint_path)), exist_ok=True)
        if not os.path.exists(self.checkpoint_path) or os.path.getsize(self.checkpoint_path) < 1000000:
            print(f"[NPR] Downloading official pretrained checkpoint to {self.checkpoint_path}...")
            urllib.request.urlretrieve(self.CHECKPOINT_URL, self.checkpoint_path)
            print(f"[NPR] Checkpoint downloaded successfully ({os.path.getsize(self.checkpoint_path)} bytes).")

        self.model = NPRNet()
        state_dict = torch.load(self.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _compute_npr_residual(img_tensor: torch.Tensor) -> torch.Tensor:
        """
        NPR residual computation: img - nearest_down_up_sampled(img)
        """
        _, _, h, w = img_tensor.shape
        # Ensure even dimensions
        if h % 2 == 1:
            img_tensor = img_tensor[:, :, :-1, :]
        if w % 2 == 1:
            img_tensor = img_tensor[:, :, :, :-1]

        down = F.interpolate(img_tensor, scale_factor=0.5, mode="nearest", recompute_scale_factor=True)
        up = F.interpolate(down, scale_factor=2.0, mode="nearest", recompute_scale_factor=True)
        return img_tensor - up

    def predict_image(self, image: Image.Image) -> float:
        """
        Inference on a single PIL RGB image. Returns probability of being MANIPULATED [0.0, 1.0].
        """
        img_t = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        npr_t = self._compute_npr_residual(img_t)

        with torch.no_grad():
            logit = self.model(npr_t)
            prob = torch.sigmoid(logit).item()
        return float(prob)

    def predict(self, media_path: str, is_video: Optional[bool] = None) -> DetectorResult:
        """
        Runs inference on an image or video file.
        For video, aggregates frame-level NPR predictions across equidistant sampled frames.
        """
        start_time = time.perf_counter()
        if not os.path.exists(media_path):
            return DetectorResult(
                model_name=self.MODEL_NAME,
                model_version=self.MODEL_VERSION,
                modality="unknown",
                prediction_score=0.5,
                prediction_label="ERROR",
                raw_output=None,
                inference_time_ms=0.0,
                error=f"File not found: {media_path}"
            )

        # Detect modality
        ext = os.path.splitext(media_path)[1].lower()
        video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        actual_is_video = is_video if is_video is not None else (ext in video_extensions)

        try:
            if actual_is_video:
                frames = extract_video_frames(media_path, num_frames=8, equidistant=True)
                frame_scores = []
                for f in frames:
                    crop = crop_face_or_center(f, (224, 224))
                    score = self.predict_image(crop)
                    frame_scores.append(score)

                # Mean aggregation (robust forensic standard)
                final_score = float(np.mean(frame_scores))
                raw_out = {
                    "frame_scores": [round(s, 4) for s in frame_scores],
                    "num_frames_evaluated": len(frames),
                    "score_variance": float(np.var(frame_scores))
                }
                modality = "video"
            else:
                img = load_image_rgb(media_path)
                crop = crop_face_or_center(img, (224, 224))
                final_score = self.predict_image(crop)
                raw_out = {"image_score": round(final_score, 6)}
                modality = "image"

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            label = "MANIPULATED" if final_score >= 0.5 else "AUTHENTIC"

            return DetectorResult(
                model_name=self.MODEL_NAME,
                model_version=self.MODEL_VERSION,
                modality=modality,
                prediction_score=final_score,
                prediction_label=label,
                raw_output=raw_out,
                inference_time_ms=elapsed_ms,
                input_metadata={"media_path": media_path, "is_video": actual_is_video},
                model_metadata={"checkpoint_size_bytes": os.path.getsize(self.checkpoint_path), "device": str(self.device)}
            )
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return DetectorResult(
                model_name=self.MODEL_NAME,
                model_version=self.MODEL_VERSION,
                modality="video" if actual_is_video else "image",
                prediction_score=0.5,
                prediction_label="ERROR",
                raw_output=None,
                inference_time_ms=elapsed_ms,
                error=str(e)
            )
