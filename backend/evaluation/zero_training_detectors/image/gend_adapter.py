"""
GenD (Generalizing Deepfake Detection via Parameter-Efficient Encoders) Adapter.
Published at WACV 2026: 'Deepfake Detection that Generalizes Across Benchmarks'
Hugging Face: yermandy/GenD_CLIP_L_14
"""

import os
import time
from typing import Optional, Union, Dict, Any, List
from PIL import Image
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import CLIPVisionModel, CLIPImageProcessor

try:
    from ..common.results import DetectorResult
    from ..common.preprocessing import load_image_rgb, extract_video_frames, crop_face_or_center
except ImportError:
    from common.results import DetectorResult
    from common.preprocessing import load_image_rgb, extract_video_frames, crop_face_or_center


class GenD_CLIP_Detector(nn.Module):
    """
    GenD model leveraging CLIP ViT-L/14 with tuned LayerNorm parameters and a linear head.
    """
    def __init__(self, vision_model: CLIPVisionModel, feat_dim: int = 1024, num_classes: int = 2):
        super().__init__()
        self.vision_model = vision_model
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.vision_model(pixel_values=pixel_values)
        # GenD classification uses the CLIP CLS token representation at index 0
        feat = outputs.last_hidden_state[:, 0, :]
        logits = self.head(feat)
        return logits


class GenDAdapter:
    """
    Standardized inference adapter for GenD_CLIP_L_14.
    """
    REPO_ID = "yermandy/GenD_CLIP_L_14"
    MODEL_NAME = "GenD (CLIP ViT-L/14)"
    MODEL_VERSION = "WACV2026-v1.0"

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.processor: Optional[CLIPImageProcessor] = None
        self.model: Optional[GenD_CLIP_Detector] = None
        self._load_model()

    def _load_model(self):
        print(f"[GenD] Loading pretrained checkpoint from Hugging Face ({self.REPO_ID})...")
        base_clip_id = "openai/clip-vit-large-patch14"
        self.processor = CLIPImageProcessor.from_pretrained(base_clip_id)

        # Download safetensors
        weights_path = hf_hub_download(repo_id=self.REPO_ID, filename="model.safetensors")
        state_dict = load_file(weights_path)

        # Initialize base vision model
        vision_model = CLIPVisionModel.from_pretrained(base_clip_id)
        
        # Load weights into vision model and head
        vision_sd = {}
        head_weight = None
        head_bias = None

        for k, v in state_dict.items():
            if k.startswith("feature_extractor.vision_model."):
                new_k = k.replace("feature_extractor.vision_model.", "")
                vision_sd[new_k] = v
            elif k == "model.linear.weight":
                head_weight = v
            elif k == "model.linear.bias":
                head_bias = v

        if vision_sd:
            vision_model.load_state_dict(vision_sd, strict=False)

        feat_dim = vision_model.config.hidden_size or 1024
        self.model = GenD_CLIP_Detector(vision_model, feat_dim=feat_dim, num_classes=2)

        if head_weight is not None and head_bias is not None:
            self.model.head.weight.data.copy_(head_weight)
            self.model.head.bias.data.copy_(head_bias)

        self.model.to(self.device)
        self.model.eval()
        print(f"[GenD] Loaded model successfully on {self.device}.")

    def predict_image(self, image: Image.Image) -> float:
        """
        Inference on a single PIL RGB image. Returns probability of MANIPULATED [0.0, 1.0].
        """
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with torch.no_grad():
            logits = self.model(pixel_values)
            probs = F.softmax(logits, dim=-1)
            fake_prob = probs[0, 1].item()
        return float(fake_prob)

    def predict_image_multicrop(
        self,
        image_bgr: np.ndarray,
        bbox: Optional[List[float]] = None,
        landmarks: Optional[List[List[float]]] = None
    ) -> Dict[str, float]:
        """
        Runs inference on multi-crop anatomical regions (full, mouth, eyes) and returns max probability.
        """
        from app.analyzers.anatomical_crops import extract_anatomical_crops
        crops = extract_anatomical_crops(image_bgr, bbox=bbox, landmarks=landmarks)
        
        crop_pils = [
            Image.fromarray(cv2.cvtColor(crops["full"], cv2.COLOR_BGR2RGB)),
            Image.fromarray(cv2.cvtColor(crops["mouth"], cv2.COLOR_BGR2RGB)),
            Image.fromarray(cv2.cvtColor(crops["eyes"], cv2.COLOR_BGR2RGB))
        ]
        inputs = self.processor(images=crop_pils, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with torch.no_grad():
            logits = self.model(pixel_values)
            probs = F.softmax(logits, dim=-1)
            scores = probs[:, 1].tolist()

        return {
            "full": float(scores[0]),
            "mouth": float(scores[1]),
            "eyes": float(scores[2]),
            "max": float(max(scores))
        }

    def predict(self, media_path: str, is_video: Optional[bool] = None) -> DetectorResult:
        """
        Runs inference on image or video media.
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

        ext = os.path.splitext(media_path)[1].lower()
        video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        actual_is_video = is_video if is_video is not None else (ext in video_extensions)

        try:
            if actual_is_video:
                frames = extract_video_frames(media_path, num_frames=8, equidistant=True)
                if not frames:
                    frame_scores = [0.0]
                else:
                    crops = [crop_face_or_center(f, (224, 224)) for f in frames]
                    inputs = self.processor(images=[c.convert("RGB") for c in crops], return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(self.device)
                    with torch.no_grad():
                        logits = self.model(pixel_values)
                        probs = F.softmax(logits, dim=-1)
                        frame_scores = probs[:, 1].tolist()

                final_score = float(np.mean(frame_scores))
                raw_out = {
                    "frame_scores": [round(s, 4) for s in frame_scores],
                    "num_frames_evaluated": len(frames),
                    "score_variance": float(np.var(frame_scores)) if len(frames) > 1 else 0.0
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
                model_metadata={"repo_id": self.REPO_ID, "device": str(self.device)}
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
