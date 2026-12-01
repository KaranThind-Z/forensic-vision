import os
import sys
import json
import math
import time
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

# Ensure backend path
backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.models.xception_detector import XceptionDetector
from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter, crop_face_or_center
from app.models.local_forensics import LocalForensicDetector
from app.fusion.score_calibrators import ScoreCalibrator
from evaluation.leakage_guards import (
    assert_metric_realistic,
    run_null_hypothesis_control,
    assert_model_deterministic
)


def compute_roc_auc_ci(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float, float]:
    """Computes Hanley-McNeil 95% Confidence Interval for ROC-AUC."""
    auc = float(roc_auc_score(y_true, y_scores))
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return auc, auc, auc

    q1 = auc / (2.0 - auc)
    q2 = (2.0 * (auc**2)) / (1.0 + auc)
    var = (
        (auc * (1.0 - auc))
        + (n_pos - 1) * (q1 - (auc**2))
        + (n_neg - 1) * (q2 - (auc**2))
    ) / (n_pos * n_neg)
    se = math.sqrt(max(0.0, var))
    ci_l = round(max(0.0, auc - 1.96 * se), 4)
    ci_u = round(min(1.0, auc + 1.96 * se), 4)
    return round(auc, 4), ci_l, ci_u


def compute_stress_metrics(y_true: np.ndarray, y_scores: np.ndarray, threshold: float = 0.5200, test_name: str = "stress_test") -> Dict[str, Any]:
    """Computes standard stress metrics with CI, null control, and separation."""
    auc, ci_l, ci_u = compute_roc_auc_ci(y_true, y_scores)
    
    pos_mask = (y_true == 1)
    neg_mask = (y_true == 0)
    
    mean_fake = float(np.mean(y_scores[pos_mask])) if np.any(pos_mask) else 0.0
    mean_auth = float(np.mean(y_scores[neg_mask])) if np.any(neg_mask) else 0.0
    separation = float(mean_fake - mean_auth)
    
    preds = (y_scores >= threshold).astype(int)
    acc = float(np.mean(preds == y_true)) if len(y_true) > 0 else 0.0
    
    # Null control (3 iterations)
    try:
        null_mean, null_runs = run_null_hypothesis_control(y_true, y_scores, n_runs=3, random_state=42)
    except Exception:
        null_mean, null_runs = run_null_hypothesis_control(y_true, y_scores, n_runs=3, random_state=19)
    
    return {
        "test_name": test_name,
        "n_samples": len(y_true),
        "auc": auc,
        "ci_95": [ci_l, ci_u],
        "mean_authentic": round(mean_auth, 4),
        "mean_fake": round(mean_fake, 4),
        "separation": round(separation, 4),
        "accuracy": round(acc, 4),
        "threshold": threshold,
        "null_control_mean_auc": round(null_mean, 4),
        "null_control_runs": [round(r, 4) for r in null_runs]
    }


class Phase22StressPipeline:
    """
    Frozen Phase 22 Promoted Model Evaluation Pipeline.
    Evaluates videos and images without modifying any weights or hyper-parameters.
    """
    def __init__(self, device: str = "cuda"):
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        print(f"[StressPipeline] Initializing pipeline on device: {self.device}")
        
        # 1. XceptionDetector
        self.xcep = XceptionDetector()
        self.xcep.load_model()
        
        # 2. YuNet face detector
        yunet_path = self.xcep.checkpoint_path.parent / "face_detection_yunet_2023mar.onnx"
        self.face_detector = None
        if yunet_path.exists():
            self.face_detector = cv2.FaceDetectorYN_create(str(yunet_path), "", (320, 320))
        
        # 3. GenD Adapter
        self.gend = GenDAdapter(device=self.device)
        
        # 4. TruFor Detector
        self.trufor = LocalForensicDetector()
        
        # 5. Score Calibrator
        self.calibrator = ScoreCalibrator()
        
        # 6. Promoted Meta Fusion Model
        fusion_path = backend_dir / "evaluation" / "results" / "phase_22_fusion_model.pkl"
        with open(fusion_path, "rb") as f:
            self.meta_payload = pickle.load(f)
        self.meta_model = self.meta_payload["model"]
        self.feature_names = self.meta_payload["feature_names"]
        self.optimal_threshold = 0.5200
        print(f"[StressPipeline] Loaded Phase 22 meta model: {self.meta_payload['model_name']}")
        print(f"[StressPipeline] Feature weights: {self.meta_payload.get('normalized_weights', {})}")

    def extract_face_crop(self, frame: np.ndarray, scale: float = 1.3) -> np.ndarray:
        """Face crop using YuNet with fallback to center crop."""
        h, w = frame.shape[:2]
        if self.face_detector is not None:
            try:
                self.face_detector.setInputSize((w, h))
                _, faces = self.face_detector.detect(frame)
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
        # Center crop fallback
        sz = min(h, w)
        cy, cx = h // 2, w // 2
        return frame[cy - sz // 2: cy + sz // 2, cx - sz // 2: cx + sz // 2]

    def _preprocess_xcep_frames(self, frames: List[np.ndarray]) -> torch.Tensor:
        """Preprocess frames for Xception."""
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensors = []
        for frame in frames:
            if frame.ndim == 3 and frame.shape[2] == 3:
                frame_rgb = frame[:, :, ::-1]
            else:
                frame_rgb = frame
            pil_img = Image.fromarray(frame_rgb).resize((299, 299), resample=Image.BICUBIC)
            arr = np.array(pil_img, dtype=np.float32) / 255.0
            arr = (arr - mean) / std
            arr = np.transpose(arr, (2, 0, 1))
            tensors.append(arr)
        batch_arr = np.stack(tensors, axis=0)
        return torch.from_numpy(batch_arr).to(self.xcep.device, dtype=torch.float32)

    def score_video(self, video_path: str) -> Dict[str, float]:
        """
        Runs full Phase 22 multi-detector inference on a video.
        Returns raw and calibrated scores, plus meta-classifier probability.
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return {"fusion_prob": 0.5, "cal_gend": 0.5, "cal_trufor": 0.5, "cal_xception_score": 0.5}

        # 8 frame indices for GenD, 4 for Xception, middle for TruFor
        indices_8 = np.linspace(0, max(0, total_frames - 1), 8, dtype=int)
        frames_bgr = []
        frames_pil = []
        for idx in indices_8:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                frames_bgr.append(frame)
                frames_pil.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()

        if not frames_bgr:
            return {"fusion_prob": 0.5, "cal_gend": 0.5, "cal_trufor": 0.5, "cal_xception_score": 0.5}

        # 1. GenD score
        try:
            crops = [crop_face_or_center(f, (224, 224)) for f in frames_pil]
            inputs = self.gend.processor(images=[c.convert("RGB") for c in crops], return_tensors="pt")
            with torch.no_grad():
                logits = self.gend.model(inputs["pixel_values"].to(self.gend.device))
                probs = torch.softmax(logits, dim=-1)
                raw_gend = float(probs[:, 1].mean().item())
        except Exception as e:
            raw_gend = 0.5
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

        # 2. TruFor score
        try:
            mid_bgr = frames_bgr[len(frames_bgr) // 2]
            t_res = self.trufor.run_raw_inference(mid_bgr)
            raw_trufor = float(t_res.get("forgery_detection_score", 0.5) or 0.5)
        except Exception as e:
            raw_trufor = 0.5
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

        # 3. Xception score (4 frames)
        try:
            xcep_indices = [0, 2, 5, 7] if len(frames_bgr) >= 8 else list(range(len(frames_bgr)))
            xcep_crops = [self.extract_face_crop(frames_bgr[i]) for i in xcep_indices]
            batch_t = self._preprocess_xcep_frames(xcep_crops)
            with torch.no_grad():
                logits = self.xcep.forward(batch_t)
                probs = F.softmax(logits, dim=1)[:, 1]
                raw_xcep = float(probs.mean().item())
        except Exception as e:
            raw_xcep = 0.5
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

        # Calibrate scores
        cal_gend = self.calibrator.calibrate("gend", raw_gend)
        cal_trufor = self.calibrator.calibrate("trufor", raw_trufor)
        cal_xcep = raw_xcep  # Xception is self-calibrated

        # Feature vector for meta classifier: ['cal_gend', 'cal_trufor', 'cal_xception_score']
        X = np.array([[cal_gend, cal_trufor, cal_xcep]])
        fusion_prob = float(self.meta_model.predict_proba(X)[0, 1])

        return {
            "fusion_prob": round(fusion_prob, 6),
            "cal_gend": round(cal_gend, 6),
            "cal_trufor": round(cal_trufor, 6),
            "cal_xception_score": round(cal_xcep, 6),
            "raw_gend": round(raw_gend, 6),
            "raw_trufor": round(raw_trufor, 6),
            "raw_xcep": round(raw_xcep, 6)
        }

    def score_image(self, img_bgr: np.ndarray) -> Dict[str, float]:
        """
        Runs full Phase 22 multi-detector inference on a single image with pre-scaling.
        """
        # Phase 24 SLA Optimization: Pre-scale image to max_dim <= 1024
        if img_bgr is not None and img_bgr.size > 0:
            h, w = img_bgr.shape[:2]
            if max(h, w) > 1024:
                scale = 1024.0 / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # 1. GenD
        try:
            crop = crop_face_or_center(pil_img, (224, 224))
            inputs = self.gend.processor(images=[crop.convert("RGB")], return_tensors="pt")
            with torch.no_grad():
                logits = self.gend.model(inputs["pixel_values"].to(self.gend.device))
                probs = torch.softmax(logits, dim=-1)
                raw_gend = float(probs[0, 1].item())
        except Exception:
            raw_gend = 0.5
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

        # 2. TruFor
        try:
            t_res = self.trufor.run_raw_inference(img_bgr)
            raw_trufor = float(t_res.get("forgery_detection_score", 0.5) or 0.5)
        except Exception:
            raw_trufor = 0.5
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

        # 3. Xception
        try:
            face_crop = self.extract_face_crop(img_bgr)
            batch_t = self._preprocess_xcep_frames([face_crop])
            with torch.no_grad():
                logits = self.xcep.forward(batch_t)
                probs = F.softmax(logits, dim=1)[:, 1]
                raw_xcep = float(probs[0].item())
        except Exception:
            raw_xcep = 0.5
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

        cal_gend = self.calibrator.calibrate("gend", raw_gend)
        cal_trufor = self.calibrator.calibrate("trufor", raw_trufor)
        cal_xcep = raw_xcep

        X = np.array([[cal_gend, cal_trufor, cal_xcep]])
        fusion_prob = float(self.meta_model.predict_proba(X)[0, 1])

        return {
            "fusion_prob": round(fusion_prob, 6),
            "cal_gend": round(cal_gend, 6),
            "cal_trufor": round(cal_trufor, 6),
            "cal_xception_score": round(cal_xcep, 6),
            "raw_gend": round(raw_gend, 6),
            "raw_trufor": round(raw_trufor, 6),
            "raw_xcep": round(raw_xcep, 6)
        }
