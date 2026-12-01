import time
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
import pywt

from app.core.config import settings
from app.core.logging_config import logger
from app.models.base import BaseForensicAnalyzer
from app.schemas.analysis import (
    AuthenticityClassification,
    GlobalForensicResult,
    ForensicsReport
)


def set_deterministic_seeds(seed: int = 42) -> None:
    """
    Sets random, numpy, and torch seeds to ensure deterministic inference.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_tta_variants(image_bgr: np.ndarray, minimal: bool = False) -> List[np.ndarray]:
    """
    Generates deterministic test-time augmented variants for whole-image forensic authenticity:
    Full mode (5 variants):
      1. Original image
      2. Horizontal flip (cv2.flip)
      3. Slight rotation (+5 degrees, center-rotated with reflect border)
      4. Slight rotation (-5 degrees, center-rotated with reflect border)
      5. Brightness +10% (scaled and clipped to [0, 255])
    Minimal mode (2 variants):
      1. Original image
      2. Horizontal flip
    """
    if image_bgr is None or image_bgr.size == 0:
        return []

    set_deterministic_seeds(42)
    variants = []

    # 1. Original
    variants.append(image_bgr.copy())

    # 2. Horizontal flip
    variants.append(cv2.flip(image_bgr, 1))

    if minimal:
        return variants

    h, w = image_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)

    # 3. Slight rotation +5 degrees
    m_pos = cv2.getRotationMatrix2D(center, 5.0, 1.0)
    rot_pos = cv2.warpAffine(image_bgr, m_pos, (w, h), borderMode=cv2.BORDER_REFLECT)
    variants.append(rot_pos)

    # 4. Slight rotation -5 degrees
    m_neg = cv2.getRotationMatrix2D(center, -5.0, 1.0)
    rot_neg = cv2.warpAffine(image_bgr, m_neg, (w, h), borderMode=cv2.BORDER_REFLECT)
    variants.append(rot_neg)

    # 5. Brightness +10%
    bright = cv2.convertScaleAbs(image_bgr, alpha=1.10, beta=0)
    variants.append(bright)

    return variants


class TTAWrapper:
    """
    Test-Time Augmentation (TTA) wrapper for whole-image forensic authenticity.
    Generates 5 deterministic variants (or 2 in minimal mode), executes UniVFD and GenD
    on each variant, averages scores, and returns mean scores with standard deviation
    for confidence estimation.
    """
    def __init__(
        self,
        univfd_detector: Optional["GlobalForensicDetector"] = None,
        gend_adapter: Optional[Any] = None,
        enabled: Optional[bool] = None,
        minimal: Optional[bool] = None
    ):
        self.univfd_detector = univfd_detector or GlobalForensicDetector()
        self._gend_adapter = gend_adapter
        self.enabled = getattr(settings, "TTA_ENABLED", False) if enabled is None else enabled
        self.minimal = getattr(settings, "TTA_MINIMAL_MODE", False) if minimal is None else minimal

    def _get_gend_adapter(self):
        if self._gend_adapter is None:
            try:
                from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter
                device = getattr(self.univfd_detector, "device", "cpu")
                self._gend_adapter = GenDAdapter(device=device)
            except Exception as e:
                logger.warning(f"[TTAWrapper] Could not initialize GenDAdapter: {e}")
                self._gend_adapter = None
        return self._gend_adapter

    def generate_variants(self, image_bgr: np.ndarray, minimal: Optional[bool] = None) -> List[np.ndarray]:
        is_minimal = self.minimal if minimal is None else minimal
        return generate_tta_variants(image_bgr, minimal=is_minimal)

    def run_univfd_variants(self, variants: List[np.ndarray]) -> Tuple[List[float], float, float]:
        """
        Evaluates UniVFD on each augmented variant. Returns (scores, mean, std).
        """
        set_deterministic_seeds(42)
        scores = []
        for v in variants:
            res = self.univfd_detector.analyze(v, use_tta=False)
            p = float(res.synthetic_probability if res and res.synthetic_probability is not None else 0.5)
            scores.append(p)
        mean = float(np.mean(scores)) if scores else 0.5
        std = float(np.std(scores)) if scores else 0.0
        return scores, round(mean, 4), round(std, 4)

    def run_gend_variants(self, variants: List[np.ndarray]) -> Tuple[List[float], float, float]:
        """
        Evaluates GenD on each augmented variant. Returns (scores, mean, std).
        """
        set_deterministic_seeds(42)
        gend = self._get_gend_adapter()
        if gend is None:
            return [], 0.5, 0.0

        scores = []
        for v in variants:
            rgb = cv2.cvtColor(v, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            score = float(gend.predict_image(pil_img))
            scores.append(score)
        mean = float(np.mean(scores)) if scores else 0.5
        std = float(np.std(scores)) if scores else 0.0
        return scores, round(mean, 4), round(std, 4)

    def run_tta(
        self,
        image_bgr: np.ndarray,
        minimal: Optional[bool] = None
    ) -> Dict[str, Any]:
        """
        Executes complete Test-Time Augmentation across UniVFD and GenD.
        Returns dictionary with per-model scores, mean, std, and aggregate ensemble metrics.
        """
        set_deterministic_seeds(42)
        is_minimal = self.minimal if minimal is None else minimal
        variants = self.generate_variants(image_bgr, minimal=is_minimal)

        if not variants:
            return {
                "variants_count": 0,
                "mean_score": 0.5,
                "std_score": 0.0,
                "confidence": 0.5,
                "univfd_mean": 0.5,
                "univfd_std": 0.0,
                "gend_mean": 0.5,
                "gend_std": 0.0,
                "minimal": is_minimal
            }

        u_scores, u_mean, u_std = self.run_univfd_variants(variants)
        g_scores, g_mean, g_std = self.run_gend_variants(variants)

        # Combined ensemble score per variant and aggregate
        if u_scores and g_scores and len(u_scores) == len(g_scores):
            combined_scores = [(u + g) / 2.0 for u, g in zip(u_scores, g_scores)]
        elif u_scores:
            combined_scores = u_scores
        elif g_scores:
            combined_scores = g_scores
        else:
            combined_scores = [0.5]

        mean_score = float(np.mean(combined_scores))
        std_score = float(np.std(combined_scores))

        # Confidence derived from extremity penalized by augmentation variance (std)
        raw_conf = max(mean_score, 1.0 - mean_score)
        calibrated_conf = max(0.0, min(1.0, raw_conf - std_score))

        return {
            "variants_count": len(variants),
            "mean_score": round(mean_score, 4),
            "std_score": round(std_score, 4),
            "confidence": round(calibrated_conf, 4),
            "univfd": {
                "scores": u_scores,
                "mean": u_mean,
                "std": u_std
            },
            "gend": {
                "scores": g_scores,
                "mean": g_mean,
                "std": g_std
            },
            "minimal": is_minimal
        }

    def run_gend_multicrop(self, crops: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Executes GenD multi-crop analysis on anatomical crops using this wrapper's GenD adapter.
        """
        gend = self._get_gend_adapter()
        return run_gend_multicrop(crops, gend_adapter=gend)


def run_gend_multicrop(
    crops: Dict[str, np.ndarray],
    gend_adapter: Optional[Any] = None,
    reenactment_delta: float = 0.20
) -> Dict[str, Any]:
    """
    Phase 60: Multi-crop face analysis for deepfake detection.
    Runs GenD on each anatomical crop:
      - Full face
      - Mouth region (60% x 60% box)
      - Eye region (100% x 50% box)
    Score = max(GenD_score_full, GenD_score_mouth, GenD_score_eyes).
    If max score > full-face score by > reenactment_delta (0.20):
      flags 'Localized facial reenactment detected.'
    """
    if gend_adapter is None:
        try:
            from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter
            gend_adapter = GenDAdapter(device="cpu")
        except Exception as e:
            logger.warning(f"[run_gend_multicrop] Could not initialize GenDAdapter: {e}")
            return {
                "full": 0.0,
                "mouth": 0.0,
                "eyes": 0.0,
                "max": 0.0,
                "score": 0.0,
                "delta": 0.0,
                "localized_reenactment": False,
                "flag": None
            }

    crop_keys = ["full", "mouth", "eyes"]
    crop_pils = [
        Image.fromarray(cv2.cvtColor(crops.get(k, np.zeros((224, 224, 3), dtype=np.uint8)), cv2.COLOR_BGR2RGB))
        for k in crop_keys
    ]

    try:
        if hasattr(gend_adapter, "processor") and hasattr(gend_adapter, "model") and gend_adapter.processor is not None and gend_adapter.model is not None:
            inputs = gend_adapter.processor(images=crop_pils, return_tensors="pt")
            with torch.no_grad():
                pixel_values = inputs["pixel_values"].to(gend_adapter.device)
                logits = gend_adapter.model(pixel_values)
                probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
            g_full = float(probs[0])
            g_mouth = float(probs[1])
            g_eyes = float(probs[2])
        else:
            g_full = float(gend_adapter.predict_image(crop_pils[0]))
            g_mouth = float(gend_adapter.predict_image(crop_pils[1]))
            g_eyes = float(gend_adapter.predict_image(crop_pils[2]))
    except Exception as inf_err:
        logger.warning(f"[run_gend_multicrop] GenD crop inference failed: {inf_err}")
        return {
            "full": 0.0,
            "mouth": 0.0,
            "eyes": 0.0,
            "max": 0.0,
            "score": 0.0,
            "delta": 0.0,
            "localized_reenactment": False,
            "flag": None
        }

    max_score = max(g_full, g_mouth, g_eyes)
    delta = max_score - g_full
    delta_threshold = getattr(settings, "MULTICROP_REENACTMENT_DELTA", reenactment_delta)
    is_localized = bool(delta > delta_threshold)
    flag_msg = "Localized facial reenactment detected." if is_localized else None

    return {
        "full": round(g_full, 4),
        "mouth": round(g_mouth, 4),
        "eyes": round(g_eyes, 4),
        "max": round(max_score, 4),
        "score": round(max_score, 4),
        "delta": round(delta, 4),
        "localized_reenactment": is_localized,
        "flag": flag_msg
    }




def extract_haar_wavelet_features(image_rgb: np.ndarray) -> Dict[str, Any]:
    """
    Computes 2D Haar Discrete Wavelet Transform (DWT) spatial-frequency decomposition.
    Extracts high-frequency sub-band energy moments (LH, HL, HH) across Level-1 and Level-2.
    """
    if image_rgb is None or image_rgb.size == 0:
        return {
            "hf_energy_l1": 0.0,
            "hf_energy_l2": 0.0,
            "energy_ratio": 1.0,
            "frequency_anomaly_score": 0.0,
        }

    # Normalize image to float32 [0, 1] resized to 256x256 for consistent frequency spectrum
    img_resized = cv2.resize(image_rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    energies_l1 = []
    energies_l2 = []
    stds = []

    num_channels = min(3, img_resized.shape[2]) if img_resized.ndim == 3 else 1
    for c in range(num_channels):
        channel = img_resized[:, :, c] if img_resized.ndim == 3 else img_resized
        # Level-1 2D Haar DWT
        coeffs = pywt.dwt2(channel, 'haar')
        LL, (LH, HL, HH) = coeffs
        e_l1 = np.mean(LH ** 2 + HL ** 2 + HH ** 2)
        energies_l1.append(e_l1)
        stds.extend([np.std(LH), np.std(HL), np.std(HH)])

        # Level-2 2D Haar DWT on LL
        coeffs_l2 = pywt.dwt2(LL, 'haar')
        LL2, (LH2, HL2, HH2) = coeffs_l2
        e_l2 = np.mean(LH2 ** 2 + HL2 ** 2 + HH2 ** 2)
        energies_l2.append(e_l2)

    hf_l1 = float(np.mean(energies_l1)) if energies_l1 else 0.0
    hf_l2 = float(np.mean(energies_l2)) if energies_l2 else 0.0
    energy_ratio = float(hf_l1 / (hf_l2 + 1e-6))
    mean_std = float(np.mean(stds)) if stds else 0.0

    # In natural authentic images, high-frequency energy attenuates smoothly across scales.
    # Synthesis artifacts (checkerboard, upsampling, frequency attenuation) disrupt energy_ratio.
    freq_anomaly = 0.0
    if energy_ratio > 0.60:
        freq_anomaly = min(1.0, (energy_ratio - 0.60) / 0.80)
    elif energy_ratio < 0.02 and hf_l1 < 0.001:
        # Over-smoothed diffusion/generative blur
        freq_anomaly = 0.35

    return {
        "hf_energy_l1": round(hf_l1, 6),
        "hf_energy_l2": round(hf_l2, 6),
        "energy_ratio": round(energy_ratio, 4),
        "hf_std": round(mean_std, 6),
        "frequency_anomaly_score": round(freq_anomaly, 4),
    }


class GlobalForensicDetector(BaseForensicAnalyzer):
    """
    EfficientNet-B2 Global Forensic Authenticity Detector with 2D Haar Wavelet Spatial-Frequency Fusion.
    
    Architecture:
    - Pretrained EfficientNet-B2 backbone with binary classification head (nn.Linear(1408, 2))
    - Multi-level 2D Haar Discrete Wavelet Transform (DWT) spatial-frequency residual feature analysis
    
    Semantic Interpretation & Decision Logic:
    - Extracts spatial convolutional deepfake features from uncropped image.
    - Extracts high-frequency Wavelet sub-band energy statistics (LH, HL, HH at Level-1 & Level-2).
    - Fuses spatial logits with frequency energy distribution.
    - Temperature scaling applied for calibrated posterior probabilities.
    
    Threshold Strategy:
    - P(synthetic) >= HIGH_SYNTHETIC_THRESHOLD (0.65) -> LIKELY_AI_GENERATED
    - P(synthetic) <= LOW_SYNTHETIC_THRESHOLD (0.35)  -> LIKELY_AUTHENTIC
    - 0.35 < P(synthetic) < 0.65                     -> INDETERMINATE
    """
    _instance = None

    @classmethod
    def reset_instance(cls):
        """Resets singleton instance for clean re-initialization in testing."""
        cls._instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(GlobalForensicDetector, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        backbone_name: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        if getattr(self, "_initialized", False):
            return

        self.backbone_name = backbone_name or settings.GLOBAL_FORENSIC_BACKBONE
        self.weights_path = Path(weights_path or settings.GLOBAL_FORENSIC_WEIGHTS_PATH)
        self.configured_device = device or settings.DEVICE
        self.device = "cpu"
        
        self.model: Optional[nn.Module] = None
        self.transform: Optional[transforms.Compose] = None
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

    def load_model(self) -> bool:
        """
        Loads the EfficientNet-B2 backbone and fine-tuned forensic weights.
        Reuses the in-memory singleton across subsequent requests.
        """
        if self._is_loaded and self.model is not None:
            return True

        t0 = time.perf_counter()
        try:
            self.device = self._determine_device()
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info(f"Loading Global Forensic Backbone [{self.backbone_name}] on device [{self.device}]...")
            
            base_model = models.efficientnet_b2()
            base_model.classifier[1] = nn.Linear(1408, 2)

            if not self.weights_path.exists():
                raise FileNotFoundError(f"EfficientNet-B2 checkpoint missing at {self.weights_path}")

            logger.info(f"Loading EfficientNet-B2 weights from {self.weights_path}")
            checkpoint = torch.load(str(self.weights_path), map_location=self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            base_model.load_state_dict(state_dict)

            base_model.eval()
            base_model.to(self.device)
            self.model = base_model

            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((260, 260), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

            self._is_loaded = True
            self._load_error = None
            self._init_duration_ms = (time.perf_counter() - t0) * 1000
            logger.info(f"Global Forensic Detector ({settings.GLOBAL_FORENSIC_MODEL_NAME}) ready in {self._init_duration_ms:.2f}ms on {self.device}.")
            return True
        except Exception as e:
            self._is_loaded = False
            self._load_error = str(e)
            logger.error(f"Global Forensic Detector initialization failed: {e}", exc_info=True)
            return False

    def _preprocess_image(self, image_bgr: np.ndarray) -> Optional[torch.Tensor]:
        if image_bgr is None or image_bgr.size == 0:
            return None
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            return self.transform(image_rgb).unsqueeze(0).to(self.device)
        else:
            img_resized = cv2.resize(image_rgb, (260, 260), interpolation=cv2.INTER_CUBIC)
            tensor = torch.from_numpy(img_resized).float().permute(2, 0, 1) / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            tensor = (tensor - mean) / std
            return tensor.unsqueeze(0).to(self.device)

    def analyze(
        self,
        image_bgr: np.ndarray,
        use_tta: Optional[bool] = None,
        tta_minimal: bool = False
    ) -> GlobalForensicResult:
        """
        Executes whole-image forensic synthetic authenticity inference with
        EfficientNet-B2 spatial modeling and 2D Haar Wavelet spatial-frequency fusion.
        """
        t0 = time.perf_counter()

        if use_tta is None:
            use_tta = getattr(settings, "TTA_ENABLED", False)

        if use_tta:
            variants = generate_tta_variants(image_bgr, minimal=tta_minimal)
            if variants and len(variants) > 1:
                synth_probs = []
                logits = []
                for v in variants:
                    sub_res = self.analyze(v, use_tta=False)
                    if sub_res.available and sub_res.synthetic_probability is not None:
                        synth_probs.append(sub_res.synthetic_probability)
                        if sub_res.raw_score is not None:
                            logits.append(sub_res.raw_score)

                if synth_probs:
                    mean_synth = float(np.mean(synth_probs))
                    std_synth = float(np.std(synth_probs))
                    mean_logit = float(np.mean(logits)) if logits else None

                    high_thresh = settings.HIGH_SYNTHETIC_THRESHOLD
                    low_thresh = settings.LOW_SYNTHETIC_THRESHOLD

                    if mean_synth >= high_thresh:
                        classification = AuthenticityClassification.LIKELY_AI_GENERATED
                    elif mean_synth <= low_thresh:
                        classification = AuthenticityClassification.LIKELY_AUTHENTIC
                    else:
                        classification = AuthenticityClassification.INDETERMINATE

                    confidence = round(max(mean_synth, 1.0 - mean_synth), 4)
                    if confidence >= 0.70:
                        reliability = "HIGH"
                    elif confidence >= 0.58:
                        reliability = "MEDIUM"
                    else:
                        reliability = "LOW"

                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    return GlobalForensicResult(
                        available=True,
                        model_name=settings.GLOBAL_FORENSIC_MODEL_NAME,
                        model_version=self.backbone_name,
                        classification=classification,
                        synthetic_probability=round(mean_synth, 4),
                        authentic_probability=round(1.0 - mean_synth, 4),
                        raw_score=round(mean_logit, 4) if mean_logit is not None else None,
                        confidence=confidence,
                        reliability=reliability,
                        scope="WHOLE_IMAGE",
                        processing_time_ms=round(elapsed_ms, 2),
                        notes=[
                            "Evaluated whole-image synthetic / generative artifact distribution with Test-Time Augmentation (TTA).",
                            f"TTA variants: {len(variants)}, mean: {mean_synth:.4f}, std: {std_synth:.4f}"
                        ],
                        details={
                            "backbone": self.backbone_name,
                            "device": self.device,
                            "high_threshold": high_thresh,
                            "low_threshold": low_thresh,
                            "tta": {
                                "enabled": True,
                                "variants_count": len(variants),
                                "mean": round(mean_synth, 4),
                                "std": round(std_synth, 4),
                                "scores": synth_probs,
                                "minimal": tta_minimal
                            }
                        }
                    )

        if not self._is_loaded or self.model is None:
            if not self.load_model():
                elapsed_ms = (time.perf_counter() - t0) * 1000
                return GlobalForensicResult(
                    available=False,
                    model_name=settings.GLOBAL_FORENSIC_MODEL_NAME,
                    model_version=self.backbone_name,
                    classification=AuthenticityClassification.FORENSIC_ANALYSIS_UNAVAILABLE,
                    synthetic_probability=0.5,
                    authentic_probability=0.5,
                    raw_score=None,
                    confidence=0.0,
                    reliability="LOW",
                    scope="WHOLE_IMAGE",
                    processing_time_ms=round(elapsed_ms, 2),
                    notes=[f"Forensic model failed to initialize: {self._load_error}"]
                )

        try:
            pixel_tensor = self._preprocess_image(image_bgr)
            if pixel_tensor is None:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                return GlobalForensicResult(
                    available=False,
                    model_name=settings.GLOBAL_FORENSIC_MODEL_NAME,
                    model_version=self.backbone_name,
                    classification=AuthenticityClassification.FORENSIC_ANALYSIS_UNAVAILABLE,
                    synthetic_probability=0.5,
                    authentic_probability=0.5,
                    confidence=0.0,
                    reliability="LOW",
                    scope="WHOLE_IMAGE",
                    processing_time_ms=round(elapsed_ms, 2),
                    notes=["Invalid or empty image tensor provided."]
                )

            with torch.no_grad():
                logits = self.model(pixel_tensor)
                temperature = max(float(getattr(settings, "UNIVFD_TEMPERATURE", 1.0)), 0.01)
                scaled_logits = logits / temperature
                probs = torch.softmax(scaled_logits, dim=-1)
                spatial_synth_prob = float(probs[0, 1].item())
                raw_logit = float((scaled_logits[0, 1] - scaled_logits[0, 0]).item())

            # 2D Haar Wavelet Transform (Spatial-Frequency fusion)
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            wavelet_info = extract_haar_wavelet_features(image_rgb)
            freq_anomaly = float(wavelet_info.get("frequency_anomaly_score", 0.0))

            # Calibrated Spatial-Frequency Fusion:
            # Spatial EfficientNet-B2 provides high-fidelity feature extraction.
            # 2D Haar Wavelet provides orthogonal frequency residual corroboration.
            if spatial_synth_prob < 0.25 and freq_anomaly < 0.35:
                # Strong dual authentic corroboration
                synthetic_prob = spatial_synth_prob * 0.95
            elif spatial_synth_prob >= 0.65 and freq_anomaly > 0.50:
                # Strong dual synthetic corroboration
                synthetic_prob = min(1.0, spatial_synth_prob * 1.05)
            else:
                synthetic_prob = 0.90 * spatial_synth_prob + 0.10 * freq_anomaly

            synthetic_prob = float(np.clip(synthetic_prob, 0.0, 1.0))
            authentic_prob = float(1.0 - synthetic_prob)

            # Apply configurable threshold decision strategy
            high_thresh = settings.HIGH_SYNTHETIC_THRESHOLD
            low_thresh = settings.LOW_SYNTHETIC_THRESHOLD

            if synthetic_prob >= high_thresh:
                classification = AuthenticityClassification.LIKELY_AI_GENERATED
            elif synthetic_prob <= low_thresh:
                classification = AuthenticityClassification.LIKELY_AUTHENTIC
            else:
                classification = AuthenticityClassification.INDETERMINATE

            confidence = round(max(synthetic_prob, authentic_prob), 4)

            # Determine reliability tier (calibrated natural breakpoints)
            if confidence >= 0.70:
                reliability = "HIGH"
            elif confidence >= 0.58:
                reliability = "MEDIUM"
            else:
                reliability = "LOW"

            elapsed_ms = (time.perf_counter() - t0) * 1000

            notes = [
                f"Evaluated whole-image synthetic authenticity with {self.backbone_name}.",
                f"Spatial-Frequency Fusion: 2D Haar Wavelet energy ratio={wavelet_info['energy_ratio']}."
            ]
            if classification == AuthenticityClassification.INDETERMINATE:
                notes.append("Forensic detector did not produce sufficiently strong evidence to exceed decision thresholds.")

            logger.info(
                f"Global Forensic Analysis ({self.backbone_name}): Verdict={classification} (Synth={synthetic_prob:.4f}, Auth={authentic_prob:.4f}, "
                f"Spatial={spatial_synth_prob:.4f}, FreqAnomaly={freq_anomaly:.4f}, Conf={confidence:.4f}) in {elapsed_ms:.2f}ms on {self.device}."
            )

            return GlobalForensicResult(
                available=True,
                model_name=settings.GLOBAL_FORENSIC_MODEL_NAME,
                model_version=self.backbone_name,
                classification=classification,
                synthetic_probability=round(synthetic_prob, 4),
                authentic_probability=round(authentic_prob, 4),
                raw_score=round(raw_logit, 4),
                confidence=confidence,
                reliability=reliability,
                scope="WHOLE_IMAGE",
                processing_time_ms=round(elapsed_ms, 2),
                notes=notes,
                details={
                    "backbone": self.backbone_name,
                    "device": self.device,
                    "spatial_probability": round(spatial_synth_prob, 4),
                    "wavelet_metrics": wavelet_info,
                    "high_threshold": high_thresh,
                    "low_threshold": low_thresh
                }
            )
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error(f"Error during global forensic inference: {e}", exc_info=True)
            return GlobalForensicResult(
                available=False,
                model_name=settings.GLOBAL_FORENSIC_MODEL_NAME,
                model_version=self.backbone_name,
                classification=AuthenticityClassification.FORENSIC_ANALYSIS_UNAVAILABLE,
                synthetic_probability=0.5,
                authentic_probability=0.5,
                confidence=0.0,
                reliability="LOW",
                scope="WHOLE_IMAGE",
                processing_time_ms=round(elapsed_ms, 2),
                notes=[f"Inference runtime error: {str(e)}"]
            )

    def run_gend_multicrop(
        self,
        crops: Dict[str, np.ndarray],
        gend_adapter: Optional[Any] = None,
        reenactment_delta: float = 0.20
    ) -> Dict[str, Any]:
        """
        Executes GenD multi-crop analysis on anatomical crops.
        """
        return run_gend_multicrop(crops, gend_adapter=gend_adapter, reenactment_delta=reenactment_delta)

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": f"Global Forensic Detector ({settings.GLOBAL_FORENSIC_MODEL_NAME})",
            "backbone": self.backbone_name,
            "weights_path": str(self.weights_path),
            "loaded": self._is_loaded,
            "device": self.device,
            "error": self._load_error,
            "status": "READY" if self._is_loaded else "STANDBY",
            "univfd_probe_ok": bool(self._is_loaded and self.weights_path.exists()),
            "spatial_frequency_fusion": "2D-Haar-Wavelet + EfficientNet-B2"
        }
