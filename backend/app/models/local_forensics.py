import time
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from yacs.config import CfgNode as CN

from app.core.config import settings
from app.core.logging_config import logger
from app.models.base import BaseLocalForensicAnalyzer


def codec_normalize(image_bgr: np.ndarray, crf_estimate: Optional[float] = None) -> np.ndarray:
    """
    Applies matched JPEG re-compression to attenuate H.264 macroblock boundary quantization spikes
    when input media has high compression (CRF >= 23).
    """
    if image_bgr is None or image_bgr.size == 0 or crf_estimate is None:
        return image_bgr

    if crf_estimate >= 23.0:
        target_q = int(np.clip(95 - (crf_estimate - 23.0) * 2, 60, 90))
        success, encoded = cv2.imencode('.jpg', image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), target_q])
        if success:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is not None:
                return decoded
    return image_bgr


class LocalForensicDetector(BaseLocalForensicAnalyzer):
    """
    TruFor (CVPR 2023) Local Manipulation Detection & Pixel-Level Forensic Localization adapter.
    
    Architecture:
    - RGB stream + Noiseprint++ (DnCNN) stream
    - Multi-modal MixVisionTransformer (SegFormer MiT-B2) backbone
    - Dual SegFormer MLP Decoders for localization anomaly map and confidence/reliability map
    - Global detection head for whole-image manipulation score
    
    Outputs:
    - Continuous manipulation localization map in [0.0, 1.0]
    - Localization reliability / confidence map in [0.0, 1.0]
    - Whole-image manipulation / integrity score in [0.0, 1.0]
    """
    _instance = None

    @classmethod
    def reset_instance(cls):
        """Resets singleton instance for clean re-initialization in testing."""
        cls._instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(LocalForensicDetector, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        if getattr(self, "_initialized", False):
            return

        self.weights_path = Path(weights_path or settings.LOCAL_FORENSIC_WEIGHTS_PATH)
        self.configured_device = device or settings.DEVICE
        self.device = "cpu"

        self._model = None
        self._is_loaded = False
        self._load_error: Optional[str] = None
        self._init_duration_ms: Optional[float] = None
        self._initialized = True

    def _determine_device(self) -> str:
        if self.configured_device.lower() == "cpu":
            return "cpu"
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def _build_model_config(self) -> CN:
        """Constructs the standard TruFor configuration node."""
        cfg = CN()
        cfg.MODEL = CN()
        cfg.MODEL.NAME = 'detconfcmx'
        cfg.MODEL.MODS = ('RGB', 'NP++')
        cfg.MODEL.PRETRAINED = None
        cfg.MODEL.EXTRA = CN()
        cfg.MODEL.EXTRA.BACKBONE = 'mit_b2'
        cfg.MODEL.EXTRA.DECODER = 'MLPDecoder'
        cfg.MODEL.EXTRA.DECODER_EMBED_DIM = 512
        cfg.MODEL.EXTRA.PREPRC = 'imagenet'
        cfg.MODEL.EXTRA.BN_EPS = 0.001
        cfg.MODEL.EXTRA.BN_MOMENTUM = 0.1
        cfg.MODEL.EXTRA.DETECTION = 'confpool'
        cfg.MODEL.EXTRA.CONF = True
        cfg.DATASET = CN()
        cfg.DATASET.NUM_CLASSES = 2
        return cfg

    def load_model(self) -> bool:
        """
        Loads the TruFor model architecture and official pretrained weights once.
        Reuses the in-memory singleton across subsequent requests.
        """
        if self._is_loaded and self._model is not None:
            return True

        t0 = time.perf_counter()
        try:
            if not self.weights_path.exists():
                self._is_loaded = False
                self._load_error = f"TruFor checkpoint not found at {self.weights_path}"
                logger.warning(f"Local Forensic Detector ({settings.LOCAL_FORENSIC_MODEL_NAME}) unavailable: {self._load_error}")
                return False

            self.device = self._determine_device()
            logger.info(f"Loading TruFor Local Forensic model from [{self.weights_path}] on device [{self.device}]...")

            from app.models.trufor.cmx.builder_np_conf import myEncoderDecoder

            cfg = self._build_model_config()
            self._model = myEncoderDecoder(cfg=cfg)

            checkpoint = torch.load(str(self.weights_path), map_location=self.device, weights_only=False)
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
            self._model.load_state_dict(state_dict)

            self._model.eval()
            if self.device == "cuda":
                self._model.to("cuda")
            else:
                self._model.to("cpu")

            self._is_loaded = True
            self._load_error = None
            self._init_duration_ms = (time.perf_counter() - t0) * 1000
            logger.info(f"Local Forensic Detector ({settings.LOCAL_FORENSIC_MODEL_NAME}) successfully ready in {self._init_duration_ms:.2f}ms on {self.device}.")
            return True
        except Exception as e:
            self._is_loaded = False
            self._load_error = str(e)
            logger.error(f"Local Forensic Detector initialization failed: {e}", exc_info=True)
            return False

    def _prepare_input_tensor(self, image_bgr: np.ndarray) -> Tuple[Optional[torch.Tensor], int, int, int, int]:
        """
        Converts BGR NumPy image to normalized RGB PyTorch tensor padded to multiples of 32.
        For small inputs (min(H, W) < 384), applies resolution-aware bicubic upscaling to min(H, W) == 512
        while preserving original aspect ratio, allowing TruFor's SegFormer and DnCNN feature extractors
        to operate at their expected receptive field scale.
        
        Returns: (tensor, orig_h, orig_w, scaled_h, scaled_w)
        """
        if image_bgr is None or image_bgr.size == 0:
            return None, 0, 0, 0, 0

        orig_h, orig_w = image_bgr.shape[:2]

        # Convert BGR to RGB without modifying input buffer
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Resolution-aware preprocessing for small inputs (< 384 on shorter side)
        if min(orig_h, orig_w) < 384:
            scale = 512.0 / min(orig_h, orig_w)
            scaled_w = int(round(orig_w * scale))
            scaled_h = int(round(orig_h * scale))
            image_proc = cv2.resize(image_rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_CUBIC)
        else:
            scaled_h, scaled_w = orig_h, orig_w
            image_proc = image_rgb

        # Pad height and width to nearest multiple of 32 for transformer patch embedding alignment
        pad_h = (32 - (scaled_h % 32)) % 32
        pad_w = (32 - (scaled_w % 32)) % 32

        if pad_h > 0 or pad_w > 0:
            image_padded = cv2.copyMakeBorder(
                image_proc, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101
            )
        else:
            image_padded = image_proc

        # Normalize to float tensor [0.0, 1.0] (matching TruFor data_core /256.0 or /255.0)
        tensor = torch.from_numpy(image_padded).float().permute(2, 0, 1) / 255.0
        tensor = tensor.unsqueeze(0).to(self.device)
        return tensor, orig_h, orig_w, scaled_h, scaled_w

    def run_raw_inference(
        self,
        image_bgr: np.ndarray,
        crf_estimate: Optional[float] = None,
        compression_tier: Optional[str] = None,
        estimated_q: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Executes TruFor raw inference and returns continuous numpy arrays.
        """
        t0 = time.perf_counter()

        if not self._is_loaded or self._model is None:
            if not self.load_model():
                elapsed_ms = (time.perf_counter() - t0) * 1000
                return {
                    "success": False,
                    "status": "MODEL_UNAVAILABLE" if not self.weights_path.exists() else "ERROR",
                    "error": self._load_error or "Model failed to load",
                    "processing_time_ms": elapsed_ms
                }

        try:
            # 1.1 Codec-aware preprocessing
            proc_bgr = codec_normalize(image_bgr, crf_estimate)
            tensor, orig_h, orig_w, scaled_h, scaled_w = self._prepare_input_tensor(proc_bgr)
            if tensor is None:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                return {
                    "success": False,
                    "status": "ERROR",
                    "error": "Invalid or empty image array",
                    "processing_time_ms": elapsed_ms
                }

            with torch.no_grad():
                pred, conf, det, npp = self._model(tensor)

                # Extract continuous localization map: softmax across 2 classes (0: Pristine, 1: Tampered)
                # Shape: [1, 2, H, W] -> [H, W]
                pred_softmax = F.softmax(pred, dim=1)[0, 1].cpu().numpy()

                # Extract continuous reliability map: sigmoid
                # Shape: [1, 1, H, W] -> [H, W]
                conf_sig = torch.sigmoid(conf)[0, 0].cpu().numpy()

                # Extract whole-image raw forgery detection score: sigmoid
                forgery_score = float(torch.sigmoid(det).item()) if det is not None else None

                # 1. Unpad maps from multiple-of-32 padded dimensions to (scaled_h, scaled_w)
                loc_unpadded = pred_softmax[:scaled_h, :scaled_w]
                conf_unpadded = conf_sig[:scaled_h, :scaled_w]

                # 2. Map coordinates back to original image dimensions (orig_h, orig_w)
                if (scaled_h, scaled_w) != (orig_h, orig_w):
                    loc_map_orig = cv2.resize(loc_unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                    conf_map_orig = cv2.resize(conf_unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                else:
                    loc_map_orig = loc_unpadded
                    conf_map_orig = conf_unpadded

                # 1.2 Reliability-gate the anomaly map
                anomaly_gated = loc_map_orig * (conf_map_orig > 0.50).astype(np.float32)
                flat_gated = anomaly_gated.ravel()
                k_pixels = max(1, int(len(flat_gated) * 0.02))
                topk_vals = np.partition(flat_gated, -k_pixels)[-k_pixels:]
                topk_mean_val = float(np.mean(topk_vals))
                mean_gated = float(np.mean(anomaly_gated))
                trufor_gated_score = float(0.5 * mean_gated + 0.5 * topk_mean_val)

                # 1.3 Compression Damping: Attenuate high-frequency false positives caused by JPEG quantization grids & mild compression
                damping_factor = 1.0
                if estimated_q is not None and estimated_q <= 95:
                    if estimated_q <= 85:
                        damping_factor = 0.22
                    elif estimated_q <= 92:
                        # Q90 -> 0.22 + (90-85)*(0.08/7) = 0.277 (< 30%)
                        damping_factor = 0.22 + (estimated_q - 85) * (0.08 / 7.0)
                    else:
                        damping_factor = 0.30 + (estimated_q - 92) * (0.70 / 3.0)
                elif compression_tier == "MILD":
                    damping_factor = 0.27
                elif compression_tier == "HEAVY":
                    damping_factor = 0.15
                elif crf_estimate is not None and crf_estimate >= 20.0:
                    damping_factor = max(0.15, 1.0 - (crf_estimate - 20.0) * 0.05)

                loc_map_orig = loc_map_orig * damping_factor
                anomaly_gated = anomaly_gated * damping_factor
                trufor_gated_score = float(trufor_gated_score * damping_factor)
                if forgery_score is not None:
                    forgery_score = float(forgery_score * damping_factor)

                elapsed_ms = (time.perf_counter() - t0) * 1000

                return {
                    "success": True,
                    "status": "SUCCESS",
                    "localization_map": loc_map_orig,
                    "reliability_map": conf_map_orig,
                    "anomaly_gated_map": anomaly_gated,
                    "forgery_detection_score": round(trufor_gated_score, 4),
                    "raw_forgery_score": round(forgery_score, 4) if forgery_score is not None else None,
                    "gated_forgery_score": round(trufor_gated_score, 4),
                    "integrity_score": round(trufor_gated_score, 4),
                    "orig_shape": (orig_h, orig_w),
                    "damping_factor": round(damping_factor, 4),
                    "processing_time_ms": round(elapsed_ms, 2)
                }
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error(f"Error during TruFor inference: {e}", exc_info=True)
            return {
                "success": False,
                "status": "ERROR",
                "error": str(e),
                "processing_time_ms": round(elapsed_ms, 2)
            }

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": f"Local Forensic Detector ({settings.LOCAL_FORENSIC_MODEL_NAME})",
            "model_name": settings.LOCAL_FORENSIC_MODEL_NAME,
            "weights_path": str(self.weights_path),
            "loaded": self._is_loaded,
            "device": self.device,
            "error": self._load_error,
            "status": "READY" if self._is_loaded else ("UNAVAILABLE" if not self.weights_path.exists() else "STANDBY"),
            "trufor_reliability_ok": bool(self._is_loaded and self._model is not None and self.weights_path.exists())
        }


# Type alias for backward compatibility
LocalForensicLocalizationDetector = LocalForensicDetector

