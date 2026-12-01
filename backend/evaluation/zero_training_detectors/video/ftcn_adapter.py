"""
FTCN (Fully Temporal Convolution Network) Zero-Training Detector Adapter.
Published at ICCV 2021: 'Exploring Temporal Coherence for More General Video Face Forgery Detection'
Official Checkpoint: ftcn_tt.pth (59.2 MB)
Repaired in Phase 21: Full SlowFast ResNet-3D Backbone + Temporal Transformer Head (275/275 weights loaded).
"""

import os
import time
import urllib.request
from collections import OrderedDict
from typing import Optional, Union, Dict, Any, List, Tuple
from PIL import Image
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..common.results import DetectorResult
    from ..common.preprocessing import load_image_rgb, extract_video_frames, crop_face_or_center
except ImportError:
    from common.results import DetectorResult
    from common.preprocessing import load_image_rgb, extract_video_frames, crop_face_or_center


CANONICAL_5_LANDMARKS_224 = np.array([
    [70.0, 85.0],   # left eye
    [154.0, 85.0],  # right eye
    [112.0, 125.0], # nose tip
    [78.0, 165.0],  # left mouth corner
    [146.0, 165.0]  # right mouth corner
], dtype=np.float32)


def align_face_to_canonical(
    image_bgr: np.ndarray,
    landmarks: Optional[List[List[float]]] = None,
    target_size: Tuple[int, int] = (224, 224)
) -> Tuple[np.ndarray, bool]:
    """Applies landmark-stabilized similarity transform to align face to canonical template."""
    if landmarks is not None and len(landmarks) >= 3:
        try:
            pts_src = np.array(landmarks, dtype=np.float32)[:5]
            pts_dst = CANONICAL_5_LANDMARKS_224[:len(pts_src)]
            M, _ = cv2.estimateAffinePartial2D(pts_src, pts_dst)
            if M is not None:
                aligned = cv2.warpAffine(image_bgr, M, target_size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
                return aligned, True
        except Exception:
            pass
    crop = cv2.resize(image_bgr, target_size, interpolation=cv2.INTER_CUBIC)
    return crop, False


# =====================================================================
# Official FTCN Architecture Components (ICCV 2021)
# =====================================================================

class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(3, 64, kernel_size=(5, 1, 1), stride=(1, 1, 1), padding=(2, 0, 0), bias=False)
        self.bn = nn.Sequential(nn.BatchNorm3d(64), nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)))
        self.relu = nn.ReLU(inplace=True)
        self.pool_layer = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool_layer(x)
        return x


class Bottleneck(nn.Module):
    def __init__(self, in_planes: int, planes: int, out_planes: int, temp_k: int = 3, has_branch1: bool = False, wrap_bn_seq: bool = False):
        super().__init__()
        self.has_branch1 = has_branch1
        if has_branch1:
            self.branch1 = nn.Conv3d(in_planes, out_planes, (1, 1, 1), bias=False)
            if wrap_bn_seq:
                self.branch1_bn = nn.Sequential(nn.BatchNorm3d(out_planes), nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)))
            else:
                self.branch1_bn = nn.BatchNorm3d(out_planes)
        pad = (temp_k - 1) // 2
        branch2 = OrderedDict([
            ('a', nn.Conv3d(in_planes, planes, (temp_k, 1, 1), padding=(pad, 0, 0), bias=False)),
            ('a_bn', nn.BatchNorm3d(planes)),
            ('b', nn.Conv3d(planes, planes, (1, 1, 1), bias=False)),
            ('b_bn', nn.Sequential(nn.BatchNorm3d(planes), nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))) if wrap_bn_seq else nn.BatchNorm3d(planes)),
            ('c', nn.Conv3d(planes, out_planes, (1, 1, 1), bias=False)),
            ('c_bn', nn.BatchNorm3d(out_planes)),
        ])
        self.branch2 = nn.ModuleDict(branch2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        if self.has_branch1:
            identity = self.branch1(x)
            identity = self.branch1_bn(identity)

        out = self.relu(self.branch2['a_bn'](self.branch2['a'](x)))
        out = self.relu(self.branch2['b_bn'](self.branch2['b'](out)))
        out = self.branch2['c_bn'](self.branch2['c'](out))

        out += identity
        return self.relu(out)


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x) + x


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(self.norm(x))


class Attention(nn.Module):
    def __init__(self, dim: int = 1024, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.to_qkv = nn.Linear(dim, 3072, bias=False)
        self.to_out = nn.Sequential(nn.Linear(1024, 1024), nn.Dropout(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        h = self.heads
        d = c // h
        q, k, v = [t.view(b, n, h, d).transpose(1, 2) for t in qkv]
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = torch.softmax(dots, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, n, c)
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim: int = 1024, hidden_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(0.0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TimeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, 17, 1024))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 1024))
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([
            nn.ModuleList([
                Residual(PreNorm(1024, Attention(1024, heads=8))),
                Residual(PreNorm(1024, FeedForward(1024, 2048)))
            ])
        ])
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding
        for attn_block, ff_block in self.transformer.layers:
            x = attn_block(x)
            x = ff_block(x)
        cls_out = x[:, 0]
        return self.mlp_head(cls_out)


class RepairedOfficialFTCN(nn.Module):
    """
    Exact, full implementation of the official ICCV 2021 FTCN model.
    Matches all 275 keys in ftcn_tt.pth checkpoint.
    """
    def __init__(self):
        super().__init__()
        resnet = nn.Module()
        resnet.s1 = nn.Module()
        resnet.s1.pathway0_stem = Stem()
        resnet.pathway0_pool = nn.MaxPool3d(kernel_size=(2, 1, 1), stride=(2, 1, 1))

        # s2: 3 blocks
        resnet.s2 = nn.Module()
        resnet.s2.pathway0_res0 = Bottleneck(64, 64, 256, temp_k=3, has_branch1=True, wrap_bn_seq=False)
        resnet.s2.pathway0_res1 = Bottleneck(256, 64, 256, temp_k=3, has_branch1=False)
        resnet.s2.pathway0_res2 = Bottleneck(256, 64, 256, temp_k=3, has_branch1=False)

        # s3: 4 blocks
        resnet.s3 = nn.Module()
        resnet.s3.pathway0_res0 = Bottleneck(256, 128, 512, temp_k=3, has_branch1=True, wrap_bn_seq=True)
        resnet.s3.pathway0_res1 = Bottleneck(512, 128, 512, temp_k=1, has_branch1=False)
        resnet.s3.pathway0_res2 = Bottleneck(512, 128, 512, temp_k=3, has_branch1=False)
        resnet.s3.pathway0_res3 = Bottleneck(512, 128, 512, temp_k=1, has_branch1=False)

        # s4: 6 blocks
        resnet.s4 = nn.Module()
        resnet.s4.pathway0_res0 = Bottleneck(512, 256, 1024, temp_k=3, has_branch1=True, wrap_bn_seq=True)
        resnet.s4.pathway0_res1 = Bottleneck(1024, 256, 1024, temp_k=1, has_branch1=False)
        resnet.s4.pathway0_res2 = Bottleneck(1024, 256, 1024, temp_k=3, has_branch1=False)
        resnet.s4.pathway0_res3 = Bottleneck(1024, 256, 1024, temp_k=1, has_branch1=False)
        resnet.s4.pathway0_res4 = Bottleneck(1024, 256, 1024, temp_k=3, has_branch1=False)
        resnet.s4.pathway0_res5 = Bottleneck(1024, 256, 1024, temp_k=1, has_branch1=False)

        resnet.head = nn.Module()
        resnet.head.spatial_pool = nn.AvgPool3d((1, 14, 14))
        resnet.head.time_T = TimeTransformer()

        self.resnet = resnet

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x shape: [B, 3, 32, 224, 224]
        x = self.resnet.s1.pathway0_stem(x)
        x = self.resnet.pathway0_pool(x)

        x = self.resnet.s2.pathway0_res0(x)
        x = self.resnet.s2.pathway0_res1(x)
        x = self.resnet.s2.pathway0_res2(x)

        x = self.resnet.s3.pathway0_res0(x)
        x = self.resnet.s3.pathway0_res1(x)
        x = self.resnet.s3.pathway0_res2(x)
        x = self.resnet.s3.pathway0_res3(x)

        x = self.resnet.s4.pathway0_res0(x)
        x = self.resnet.s4.pathway0_res1(x)
        x = self.resnet.s4.pathway0_res2(x)
        x = self.resnet.s4.pathway0_res3(x)
        x = self.resnet.s4.pathway0_res4(x)
        x = self.resnet.s4.pathway0_res5(x)

        x = self.resnet.head.spatial_pool(x)
        b, c, t, _, _ = x.shape
        x = x.view(b, c, t).permute(0, 2, 1)
        logit = self.resnet.head.time_T(x)
        prob = torch.sigmoid(logit)
        return logit, prob


class FTCNAdapter:
    """
    Standardized inference adapter for FTCN video deepfake detector.
    Uses official weights ftcn_tt.pth with 100% strict architecture match.
    """
    CHECKPOINT_URL = "https://github.com/yinglinzheng/FTCN/releases/download/weights/ftcn_tt.pth"
    MODEL_NAME = "FTCN (Fully Temporal Convolution Network)"
    MODEL_VERSION = "ICCV2021-Repaired"

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path or os.path.join(
            os.path.dirname(__file__), "..", "checkpoints", "ftcn_tt.pth"
        )
        # Official normalization: mean and std scaled to 255.0
        self.mean = torch.tensor([0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0], dtype=torch.float32).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0], dtype=torch.float32).view(1, 3, 1, 1, 1)
        self.model: Optional[RepairedOfficialFTCN] = None
        self._ensure_checkpoint_and_load()

    def _ensure_checkpoint_and_load(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.checkpoint_path)), exist_ok=True)
        if not os.path.exists(self.checkpoint_path) or os.path.getsize(self.checkpoint_path) < 10000000:
            print(f"[FTCN] Downloading official pretrained checkpoint from {self.CHECKPOINT_URL}...")
            urllib.request.urlretrieve(self.CHECKPOINT_URL, self.checkpoint_path)
            print(f"[FTCN] Checkpoint downloaded successfully ({os.path.getsize(self.checkpoint_path)} bytes).")

        self.model = RepairedOfficialFTCN()
        state_dict = torch.load(self.checkpoint_path, map_location=self.device)
        
        # Load weights with 100% strict verification
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.mean = self.mean.to(self.device)
        self.std = self.std.to(self.device)
        print(f"[FTCN] Loaded 275/275 official weights with strict=True on {self.device}.")

    def predict_sequence(
        self,
        frames: List[Union[Image.Image, np.ndarray]],
        landmarks_seq: Optional[List[Optional[List[List[float]]]]] = None,
        target_frames: int = 32
    ) -> float:
        """
        Runs temporal inference on video frames (interpolated or sliced to target_frames=32).
        Returns probability in [0.0, 1.0].
        """
        if len(frames) == 0:
            return 0.5

        # Sample or interpolate to 32 frames
        if len(frames) != target_frames:
            indices = np.linspace(0, len(frames) - 1, target_frames, dtype=int)
            frames = [frames[i] for i in indices]

        tensors = []
        for i, f in enumerate(frames):
            if isinstance(f, Image.Image):
                img_bgr = cv2.cvtColor(np.array(f), cv2.COLOR_RGB2BGR)
            elif isinstance(f, np.ndarray):
                img_bgr = f if len(f.shape) == 3 and f.shape[2] == 3 else cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
            else:
                raise ValueError(f"Unsupported frame type: {type(f)}")

            landmarks = landmarks_seq[i] if landmarks_seq and i < len(landmarks_seq) else None
            aligned_bgr, _ = align_face_to_canonical(img_bgr, landmarks=landmarks, target_size=(224, 224))
            aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
            
            # Tensor in [0, 255] float range
            t = torch.from_numpy(aligned_rgb).permute(2, 0, 1).float() # (3, 224, 224)
            tensors.append(t)

        # Stack into [B, 3, T, H, W] = [1, 3, 32, 224, 224]
        seq_tensor = torch.stack(tensors, dim=1).unsqueeze(0).to(self.device)
        # Normalize with official mean and std
        seq_tensor = (seq_tensor - self.mean) / self.std

        with torch.no_grad():
            _, prob = self.model(seq_tensor)
            score = float(prob.item())

        return score

    def predict(self, media_path: str, is_video: Optional[bool] = None) -> DetectorResult:
        start_time = time.perf_counter()
        if not os.path.exists(media_path):
            return DetectorResult(
                model_name=self.MODEL_NAME,
                model_version=self.MODEL_VERSION,
                modality="video",
                prediction_score=0.5,
                prediction_label="ERROR",
                raw_output=None,
                inference_time_ms=0.0,
                error=f"File not found: {media_path}"
            )

        try:
            frames = extract_video_frames(media_path, num_frames=32, equidistant=True)
            score = self.predict_sequence(frames)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            label = "MANIPULATED" if score >= 0.5 else "AUTHENTIC"

            return DetectorResult(
                model_name=self.MODEL_NAME,
                model_version=self.MODEL_VERSION,
                modality="video",
                prediction_score=score,
                prediction_label=label,
                raw_output={"sequence_length": len(frames), "score": round(score, 6)},
                inference_time_ms=elapsed_ms,
                input_metadata={"media_path": media_path, "frames_extracted": len(frames)},
                model_metadata={"checkpoint_size_bytes": os.path.getsize(self.checkpoint_path), "device": str(self.device)}
            )
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return DetectorResult(
                model_name=self.MODEL_NAME,
                model_version=self.MODEL_VERSION,
                modality="video",
                prediction_score=0.5,
                prediction_label="ERROR",
                raw_output=None,
                inference_time_ms=elapsed_ms,
                error=str(e)
            )
