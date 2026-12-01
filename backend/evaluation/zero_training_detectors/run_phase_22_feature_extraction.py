import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from app.models.xception_detector import XceptionDetector


def extract_face_crop(frame: np.ndarray, face_detector, scale: float = 1.3) -> np.ndarray:
    """
    Quadratic face crop using YuNet with scale=1.3.
    Falls back to center crop if no face detected.
    """
    h, w = frame.shape[:2]
    if face_detector is not None:
        try:
            face_detector.setInputSize((w, h))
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

    # Center crop fallback
    sz = min(h, w)
    cy, cx = h // 2, w // 2
    return frame[cy - sz // 2: cy + sz // 2, cx - sz // 2: cx + sz // 2]


def preprocess_batch(frames: List[np.ndarray], target_size=(299, 299), device="cuda") -> torch.Tensor:
    """
    Preprocess list of frames to batch tensor (B, 3, 299, 299).
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    tensors = []
    for frame in frames:
        # BGR -> RGB
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame_rgb = frame[:, :, ::-1]
        else:
            frame_rgb = frame
        pil_img = Image.fromarray(frame_rgb).resize(target_size, resample=Image.BICUBIC)
        arr = np.array(pil_img, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))
        tensors.append(arr)

    batch_arr = np.stack(tensors, axis=0)
    batch_t = torch.from_numpy(batch_arr).to(device, dtype=torch.float32)
    return batch_t


def score_video(video_path: str, detector: XceptionDetector, face_detector, num_frames: int = 4) -> float:
    """
    Samples 4 frames from video, crops faces, and averages P(Fake).
    If input is an image (e.g. Celeb-DF crops), processes the single image directly.
    """
    ext = os.path.splitext(video_path)[1].lower()
    if ext in [".jpg", ".jpeg", ".png"]:
        img = cv2.imread(video_path)
        if img is None:
            return 0.5
        face = extract_face_crop(img, face_detector)
        return detector.predict_proba(face, crop_face=False)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return 0.5

    indices = np.linspace(0, max(0, total_frames - 1), num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            face = extract_face_crop(frame, face_detector)
            frames.append(face)
    cap.release()

    if not frames:
        return 0.5

    batch_t = preprocess_batch(frames, device=detector.device)
    with torch.no_grad():
        logits = detector.forward(batch_t)
        probs = F.softmax(logits, dim=1)[:, 1]
        score = float(probs.mean().item())
    return score


def extract_features(
    items: List[Tuple[str, str]], # [(sample_id, file_path)]
    checkpoint_json: Path,
    detector: XceptionDetector,
    face_detector,
    split_name: str
) -> Dict[str, float]:
    """
    Extracts cal_xception_score for a list of (video_id, path) pairs with JSON checkpointing.
    """
    results: Dict[str, float] = {}
    if checkpoint_json.exists():
        try:
            with open(checkpoint_json, "r", encoding="utf-8") as f:
                results = json.load(f)
            print(f"[{split_name}] Resuming from checkpoint: {len(results)}/{len(items)} already extracted.")
        except Exception as e:
            print(f"[{split_name}] Could not load checkpoint {checkpoint_json}: {e}")

    total = len(items)
    t0 = time.time()
    checkpoint_interval = 50

    for idx, (vid, fp) in enumerate(items, 1):
        if vid in results:
            continue

        try:
            score = score_video(fp, detector, face_detector, num_frames=4)
        except Exception as e:
            print(f"[{split_name}] Error on {vid} ({fp}): {e}. Defaulting to 0.5.")
            score = 0.5

        results[vid] = score

        if idx % checkpoint_interval == 0 or idx == total:
            with open(checkpoint_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            elapsed = time.time() - t0
            rate = idx / elapsed if elapsed > 0 else 0
            eta = (total - idx) / rate if rate > 0 else 0
            print(f"[{split_name}] Progress: {idx}/{total} ({idx/total*100:.1f}%) | "
                  f"Rate: {rate:.1f} vids/s | ETA: {eta:.0f}s")
            if detector.device == "cuda":
                torch.cuda.empty_cache()

    return results


def run_feature_extraction():
    print("=" * 70)
    print("PHASE 22: PRIORITY 4 — FULL FEATURE EXTRACTION")
    print("=" * 70)

    results_dir = backend_dir / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize detector & face detector
    detector = XceptionDetector()
    detector.load_model()
    print(f"Xception detector initialized. Device: {detector.device}")

    yunet_path = detector.checkpoint_path.parent / "face_detection_yunet_2023mar.onnx"
    face_detector = None
    if yunet_path.exists():
        face_detector = cv2.FaceDetectorYN_create(str(yunet_path), "", (320, 320))
        print("YuNet face detector initialized.")
    else:
        print("WARNING: YuNet model not found, falling back to center crop.")

    # 2. Prepare Phase 20 training items (1,556 samples)
    p20_train_csv = results_dir / "phase_20_features_train_combined.csv"
    train_df = pd.read_csv(p20_train_csv)
    print(f"Loaded Phase 20 combined train set: {len(train_df)} rows.")

    with open(backend_dir / "evaluation" / "manifests" / "phase_19_train.json", "r") as f:
        m19_train = json.load(f)
    train_paths = {e["sample_id"]: e["file_path"] for e in m19_train["entries"]}

    with open(backend_dir / "evaluation" / "manifests" / "phase_20_ffpp_unused_manifest.json", "r") as f:
        m20_unused = json.load(f)
    train_paths.update({e["sample_id"]: e["file_path"] for e in m20_unused["entries"]})

    train_items = []
    for vid in train_df["video_id"]:
        assert vid in train_paths, f"Missing path for train video {vid}"
        train_items.append((vid, train_paths[vid]))

    # 3. Prepare FF++ C23 test items (200 samples)
    with open(backend_dir / "evaluation" / "manifests" / "phase_19_test.json", "r") as f:
        m_test = json.load(f)
    test_items = [(e["sample_id"], e["file_path"]) for e in m_test["entries"]]

    # 4. Prepare Celeb-DF v2 test items (200 samples)
    with open(backend_dir / "evaluation" / "zero_training_detectors" / "phase_10_11_celebdf_manifest.json", "r") as f:
        m_celeb = json.load(f)
    celeb_items = [(e["sample_id"], e["file_path"]) for e in m_celeb["entries"]]

    print(f"Total datasets to extract:")
    print(f"  Train:    {len(train_items)} samples")
    print(f"  FF++ Test: {len(test_items)} samples")
    print(f"  Celeb-DF: {len(celeb_items)} samples")

    # 5. Extract FF++ Test first
    print("\n--- Extracting FF++ Test Set (N=200) ---")
    test_scores = extract_features(
        test_items,
        results_dir / "phase_22_raw_features_test.json",
        detector,
        face_detector,
        "FF++ Test"
    )
    df_test = pd.DataFrame([
        {"video_id": vid, "cal_xception_score": test_scores[vid]}
        for vid, _ in test_items
    ])
    test_csv_path = results_dir / "phase_22_features_xception_test.csv"
    df_test.to_csv(test_csv_path, index=False)
    print(f"Saved: {test_csv_path} ({len(df_test)} rows)")

    # 6. Extract Celeb-DF Test
    print("\n--- Extracting Celeb-DF Test Set (N=200) ---")
    celeb_scores = extract_features(
        celeb_items,
        results_dir / "phase_22_raw_features_celebdf.json",
        detector,
        face_detector,
        "Celeb-DF Test"
    )
    df_celeb = pd.DataFrame([
        {"video_id": vid, "cal_xception_score": celeb_scores[vid]}
        for vid, _ in celeb_items
    ])
    celeb_csv_path = results_dir / "phase_22_features_xception_celebdf.csv"
    df_celeb.to_csv(celeb_csv_path, index=False)
    print(f"Saved: {celeb_csv_path} ({len(df_celeb)} rows)")

    # 7. Extract Train Set (N=1,556)
    print("\n--- Extracting Train Set (N=1,556) ---")
    train_scores = extract_features(
        train_items,
        results_dir / "phase_22_raw_features_train.json",
        detector,
        face_detector,
        "Train Set"
    )
    df_train = pd.DataFrame([
        {"video_id": vid, "cal_xception_score": train_scores[vid]}
        for vid, _ in train_items
    ])
    train_csv_path = results_dir / "phase_22_features_xception.csv"
    df_train.to_csv(train_csv_path, index=False)
    print(f"Saved: {train_csv_path} ({len(df_train)} rows)")

    # 8. Assertions & Distribution Sanity (Priority 4.4)
    print("\n" + "=" * 70)
    print("DISTRIBUTION SANITY AUDIT (Priority 4.4)")
    print("=" * 70)

    for name, df in [("Train", df_train), ("FF++ Test", df_test), ("Celeb-DF", df_celeb)]:
        assert df["cal_xception_score"].isna().sum() == 0, f"NaNs found in {name}"
        std_val = float(df["cal_xception_score"].std())
        mean_val = float(df["cal_xception_score"].mean())
        min_val = float(df["cal_xception_score"].min())
        max_val = float(df["cal_xception_score"].max())
        print(f"  {name:10s} (N={len(df)}): mean={mean_val:.4f}, std={std_val:.4f}, min={min_val:.4f}, max={max_val:.4f}")
        assert std_val > 0.05, f"Distribution sanity failed for {name}: std={std_val:.4f} <= 0.05"

    print(">> All feature extraction assertions passed (0 NaNs, std > 0.05 across all 3 sets).")


if __name__ == "__main__":
    run_feature_extraction()
