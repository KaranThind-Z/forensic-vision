"""
Phase 20: Feature Extraction for FaceForensics++ Unused Actor Partition.

Extracts calibrated GenD and TruFor features over the 556 actor-disjoint samples
(278 authentic, 278 manipulated) defined in phase_20_ffpp_unused_manifest.json.

Safety:
- Sequential inference with torch.cuda.empty_cache() after each sample.
- Per-sample CPU fallback on any CUDA OOM.
- Incremental checkpointing every 50 samples.
- Asserts zero NaNs and feature std > 0.01.
"""

import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from PIL import Image

_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.config import settings
settings.DEVICE = "cuda"

import torch
from image.gend_adapter import GenDAdapter, crop_face_or_center
from app.models.local_forensics import LocalForensicDetector
from app.fusion.score_calibrators import ScoreCalibrator

CPU_FALLBACKS: List[Dict[str, str]] = []


def extract_video_frames_rgb(video_path: str, num_frames: int = 8) -> Tuple[List[np.ndarray], List[Image.Image]]:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return [], []

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames_bgr = []
    frames_pil = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames_bgr.append(frame)
            frames_pil.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    cap.release()
    return frames_bgr, frames_pil


def main():
    print("==================================================================")
    print("PHASE 20: FEATURE EXTRACTION ON FF++ UNUSED ACTOR PARTITION")
    print("==================================================================")

    manifest_path = os.path.join(_eval_dir, "manifests", "phase_20_ffpp_unused_manifest.json")
    results_dir = os.path.join(_eval_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    checkpoint_path = os.path.join(results_dir, "phase_20_raw_features_ffpp_unused.json")
    csv_out_path = os.path.join(results_dir, "phase_20_features_ffpp_unused.csv")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    entries = manifest_data["entries"]
    total = len(entries)
    print(f"Loaded manifest with {total} entries.")

    raw_scores: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                raw_scores = json.load(f)
            print(f"Loaded {len(raw_scores)} pre-extracted raw records from {checkpoint_path}")
        except Exception as e:
            print(f"Could not read raw checkpoint {checkpoint_path}: {e}")

    # Initialize models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing models on device: {device}")
    gend = GenDAdapter(device=device)
    LocalForensicDetector.reset_instance()
    trufor = LocalForensicDetector(device=device)
    trufor.load_model()
    calibrator = ScoreCalibrator()

    checkpoint_step = 50
    t0_start = time.time()
    extracted_new_count = 0

    rows = []
    for idx, entry in enumerate(entries, 1):
        sid = entry["video_id"]
        fp = entry["file_path"]
        gt = entry["ground_truth"]
        actor_id = entry["actor_id"]
        is_auth = 1 if gt == "AUTHENTIC" else 0
        label = 1 if is_auth == 0 else 0

        if sid in raw_scores:
            item = raw_scores[sid]
            g_raw = item["raw_gend"]
            t_raw = item["raw_trufor"]
        else:
            bgr_frames, pil_frames = extract_video_frames_rgb(fp, num_frames=8)
            if not pil_frames:
                g_raw, t_raw = 0.5, 0.5
            else:
                # 1. GenD with OOM protection & per-sample cache cleanup
                try:
                    crops = [crop_face_or_center(f, (224, 224)) for f in pil_frames]
                    inputs = gend.processor(images=[c.convert("RGB") for c in crops], return_tensors="pt")
                    with torch.no_grad():
                        logits = gend.model(inputs["pixel_values"].to(device))
                        probs = torch.softmax(logits, dim=-1)
                        g_raw = float(probs[:, 1].mean().item())
                except (torch.AcceleratorError, RuntimeError, torch.cuda.OutOfMemoryError) as oom_err:
                    print(f"[OOM Fallback] Sample {sid}: GenD CUDA OOM ({oom_err}). Retrying on CPU.")
                    CPU_FALLBACKS.append({"sample_id": sid, "model": "gend", "error": str(oom_err)})
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    inputs_cpu = gend.processor(images=[c.convert("RGB") for c in crops], return_tensors="pt")
                    with torch.no_grad():
                        logits_cpu = gend.model.to("cpu")(inputs_cpu["pixel_values"])
                        probs_cpu = torch.softmax(logits_cpu, dim=-1)
                        g_raw = float(probs_cpu[:, 1].mean().item())
                    if device == "cuda" and torch.cuda.is_available():
                        gend.model.to(device)
                finally:
                    if "inputs" in locals():
                        del inputs
                    if "logits" in locals():
                        del logits
                    if "probs" in locals():
                        del probs
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # 2. TruFor with OOM protection & per-sample cache cleanup
                try:
                    mid_bgr = bgr_frames[len(bgr_frames) // 2]
                    t_res = trufor.run_raw_inference(mid_bgr)
                    if not t_res.get("success", True) and "out of memory" in str(t_res.get("error", "")).lower():
                        raise torch.cuda.OutOfMemoryError(str(t_res.get("error")))
                    t_raw = float(t_res.get("forgery_detection_score", 0.5) or 0.5)
                except (torch.AcceleratorError, RuntimeError, torch.cuda.OutOfMemoryError) as oom_err:
                    print(f"[OOM Fallback] Sample {sid}: TruFor CUDA OOM ({oom_err}). Retrying on CPU.")
                    CPU_FALLBACKS.append({"sample_id": sid, "model": "trufor", "error": str(oom_err)})
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if trufor._model is not None:
                        trufor._model.to("cpu")
                        trufor.device = "cpu"
                    t_res_cpu = trufor.run_raw_inference(mid_bgr)
                    t_raw = float(t_res_cpu.get("forgery_detection_score", 0.5) or 0.5)
                    if trufor._model is not None and device == "cuda" and torch.cuda.is_available():
                        trufor._model.to(device)
                        trufor.device = device
                finally:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            raw_scores[sid] = {
                "sample_id": sid,
                "actor_id": actor_id,
                "label": label,
                "is_authentic": is_auth,
                "raw_gend": round(g_raw, 6),
                "raw_trufor": round(t_raw, 6),
            }
            extracted_new_count += 1

            if idx % checkpoint_step == 0 or idx == total:
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(raw_scores, f, indent=2)
                elapsed = time.time() - t0_start
                rate = idx / elapsed if elapsed > 0 else 0
                eta = (total - idx) / rate if rate > 0 else 0
                print(f"[{idx}/{total}] Extracted {sid} ({rate:.2f} vid/s, ETA: {eta/60:.1f} min)")

        g_cal = calibrator.calibrate("gend", g_raw)
        t_cal = calibrator.calibrate("trufor", t_raw)

        rows.append({
            "video_id": sid,
            "actor_id": actor_id,
            "label": label,
            "cal_gend": round(g_cal, 6),
            "cal_trufor": round(t_cal, 6),
            "is_authentic": is_auth
        })

    # Save final raw checkpoint
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(raw_scores, f, indent=2)

    # Save CSV
    fieldnames = ["video_id", "actor_id", "label", "cal_gend", "cal_trufor", "is_authentic"]
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"\n[OK] Saved {len(rows)} feature rows to: {csv_out_path}")
    print(f"CPU Fallbacks triggered: {len(CPU_FALLBACKS)}")

    # Sanity checks
    print("\n--- Feature Sanity Verification ---")
    gends = np.array([r["cal_gend"] for r in rows])
    trufors = np.array([r["cal_trufor"] for r in rows])

    assert not np.isnan(gends).any(), "NaN found in cal_gend!"
    assert not np.isnan(trufors).any(), "NaN found in cal_trufor!"
    print(f"cal_gend   : mean={np.mean(gends):.4f}, std={np.std(gends):.4f}, min={np.min(gends):.4f}, max={np.max(gends):.4f}")
    print(f"cal_trufor : mean={np.mean(trufors):.4f}, std={np.std(trufors):.4f}, min={np.min(trufors):.4f}, max={np.max(trufors):.4f}")

    assert np.std(gends) > 0.01, f"Degenerate cal_gend feature std: {np.std(gends):.4f} <= 0.01"
    assert np.std(trufors) > 0.01, f"Degenerate cal_trufor feature std: {np.std(trufors):.4f} <= 0.01"

    print("[PASS] Feature extraction sanity checks completed with zero NaNs and std > 0.01.")


if __name__ == "__main__":
    main()
