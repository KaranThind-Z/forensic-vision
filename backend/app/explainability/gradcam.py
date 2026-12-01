"""
Grad-CAM Explainability Module for Pretrained XceptionNet (Phase 29).
Computes Gradient-Weighted Class Activation Maps to visualize the spatial regions
driving fake/manipulation predictions in frozen XceptionNet representations.

HARD RULE: Post-hoc visualization only — zero weight modifications or fine-tuning.
"""

import os
import time
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from app.core.config import settings
from app.core.logging_config import logger


class XceptionGradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) for XceptionNet.
    Hooks into the final convolutional feature extractor block (conv4/bn4)
    prior to global average pooling.
    """
    def __init__(self, xception_model: nn.Module, target_layer: Optional[nn.Module] = None, device: Optional[str] = None):
        self.model = xception_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        # Ensure all ReLUs in the network are non-inplace to protect autograd gradient tracking
        for m in self.model.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False

        # Locate target layer: last conv block in backbone
        if target_layer is not None:
            self.target_layer = target_layer
        elif hasattr(self.model, "backbone") and hasattr(self.model.backbone, "bn4"):
            self.target_layer = self.model.backbone.bn4
        elif hasattr(self.model, "bn4"):
            self.target_layer = self.model.bn4
        else:
            raise ValueError("Could not automatically locate the target convolutional layer in XceptionNet.")

        self.activations: Optional[torch.Tensor] = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        """Registers forward hook on the target convolutional layer."""
        def forward_hook(module, input, output):
            self.activations = output
            if output.requires_grad:
                output.retain_grad()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))


    def remove_hooks(self):
        """Cleanly deregisters hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def generate_heatmap(
        self,
        image_input: Union[np.ndarray, torch.Tensor],
        target_class: int = 1
    ) -> Tuple[np.ndarray, float]:
        """
        Computes the Grad-CAM heatmap for the specified target class (default: 1 = fake/manipulated).
        Returns: (heatmap_2d: np.ndarray in [0.0, 1.0], computation_latency_ms: float)
        """
        t0 = time.perf_counter()

        # Preprocess input tensor if given as numpy array
        if isinstance(image_input, np.ndarray):
            # Input image BGR or RGB -> tensor [1, 3, 299, 299]
            h, w = image_input.shape[:2]
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB) if image_input.ndim == 3 and image_input.shape[2] == 3 else image_input
            resized = cv2.resize(img_rgb, (299, 299), interpolation=cv2.INTER_LINEAR)
            norm_img = resized.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm_img = (norm_img - mean) / std
            tensor = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        else:
            tensor = image_input.to(self.device)
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)

        # Enable gradients for backward pass on frozen model
        tensor.requires_grad_(True)
        self.model.zero_grad()

        # Forward pass
        logits = self.model(tensor)
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        num_classes = logits.shape[-1]
        score_class = target_class if target_class < num_classes else 0
        target_score = logits[:, score_class]

        # Backward pass to extract gradients with respect to target activation map
        target_score.backward(retain_graph=False)

        gradients = self.activations.grad if self.activations is not None else None
        if self.activations is None or gradients is None:
            logger.warning("[GradCAM] Activations or gradients were not captured during forward/backward pass.")
            latency_ms = (time.perf_counter() - t0) * 1000
            return np.zeros((299, 299), dtype=np.float32), latency_ms

        # Compute global average pooled gradients (importance weights alpha_k)
        # activations: [1, 2048, H_feat, W_feat], gradients: [1, 2048, H_feat, W_feat]
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # [1, 2048, 1, 1]


        # Linear combination of weighted forward activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # [1, 1, H_feat, W_feat]

        # Apply ReLU (only features that have a positive influence on the target class)
        cam = F.relu(cam)

        cam_np = cam.squeeze().detach().cpu().numpy()


        # Robust normalization to [0, 1]
        min_val = float(np.min(cam_np))
        max_val = float(np.max(cam_np))
        denom = max_val - min_val
        if denom > 1e-8:
            heatmap = (cam_np - min_val) / denom
        else:
            heatmap = np.zeros_like(cam_np, dtype=np.float32)

        heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000
        return heatmap, latency_ms

    @staticmethod
    def create_overlay(
        original_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.55,
        beta: float = 0.45
    ) -> np.ndarray:
        """
        Creates a high-contrast explainability overlay:
        0.55 * original image + 0.45 * Turbo-colored heatmap.
        Returns: overlay in RGB uint8 format.
        """
        h, w = original_image.shape[:2]
        # Resize heatmap to match original image dimensions
        resized_heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
        resized_heatmap = np.clip(resized_heatmap, 0.0, 1.0)

        # Convert to 8-bit for OpenCV colormap
        heatmap_uint8 = np.uint8(255 * resized_heatmap)

        # Apply Turbo colormap (or JET if Turbo is unavailable)
        try:
            colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_TURBO)
        except Exception:
            colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        # Convert original to RGB if BGR
        orig_bgr = original_image.copy()
        if orig_bgr.ndim == 2:
            orig_bgr = cv2.cvtColor(orig_bgr, cv2.COLOR_GRAY2BGR)

        # Blend original with heatmap
        blended_bgr = cv2.addWeighted(orig_bgr, alpha, colored_heatmap, beta, 0)
        return blended_bgr

    @staticmethod
    def save_overlay(overlay_bgr: np.ndarray, output_path: Union[str, Path]) -> str:
        """Persists the explainability overlay PNG to disk."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), overlay_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 4])
        return str(path)
