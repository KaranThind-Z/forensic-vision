"""
Phase 21: Zero-Training Compression-Robust DCT Feature Extractor.

Extracts frequency-domain discrete cosine transform (DCT) statistical features
from video frames. Requires NO neural network weights, zero training. Pure mathematical physics.

For each frame:
1. Converts to YCbCr, extracts the Y (luminance) channel.
2. Divides into non-overlapping 8x8 blocks.
3. For each 8x8 block computes:
   - high_freq_ratio: sum(|coef| for u+v > 4) / sum(|coef| all)
   - spectral_flatness: geometric_mean(|coef|) / arithmetic_mean(|coef|)
   - dc_energy_ratio: coef[0,0]^2 / sum(coef^2)
4. Aggregates across blocks per frame: mean, std, max, 90th percentile.
5. Aggregates frame-level stats over time to produce a 12-dimensional feature vector:
   [dct_f0 .. dct_f11].
"""

import os
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image

DCT_FEATURE_NAMES = [f"dct_f{i}" for i in range(12)]


def extract_video_frames_for_dct(video_path: str, num_frames: int = 16) -> List[np.ndarray]:
    """Extracts equidistant BGR frames from video."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames), dtype=int)
    frames_bgr = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames_bgr.append(frame)
    cap.release()
    return frames_bgr


def compute_frame_dct_block_stats(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Computes DCT block statistics for a single frame.
    Returns 12 values: (mean, std, max, p90) for each of:
    [high_freq_ratio, spectral_flatness, dc_energy_ratio].
    """
    # 1. Convert to YCbCr, extract Y channel
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    y_channel = ycrcb[:, :, 0].astype(np.float32)

    h, w = y_channel.shape
    h_blocks = h // 8
    w_blocks = w // 8

    if h_blocks == 0 or w_blocks == 0:
        return np.zeros(12, dtype=np.float32)

    # Crop to multiple of 8
    y_crop = y_channel[:h_blocks * 8, :w_blocks * 8]

    # Precompute (u + v > 4) mask for 8x8 block
    u_idx, v_idx = np.meshgrid(np.arange(8), np.arange(8), indexing='ij')
    high_freq_mask = (u_idx + v_idx) > 4

    high_freq_ratios = []
    spectral_flatnesses = []
    dc_energy_ratios = []

    # Iterate over non-overlapping 8x8 blocks
    for bi in range(h_blocks):
        for bj in range(w_blocks):
            block = y_crop[bi * 8:(bi + 1) * 8, bj * 8:(bj + 1) * 8]
            # 2D DCT
            dct_block = cv2.dct(block)
            abs_coef = np.abs(dct_block)
            coef_sq = dct_block ** 2

            # Metric 1: high_freq_ratio
            total_abs = float(np.sum(abs_coef)) + 1e-8
            high_freq_abs = float(np.sum(abs_coef[high_freq_mask]))
            hfr = high_freq_abs / total_abs

            # Metric 2: spectral_flatness = geometric_mean / arithmetic_mean
            # eps added to avoid log(0)
            log_coef = np.log(abs_coef + 1e-8)
            geo_mean = np.exp(np.mean(log_coef))
            ari_mean = np.mean(abs_coef) + 1e-8
            sf = float(geo_mean / ari_mean)

            # Metric 3: dc_energy_ratio = coef[0,0]^2 / sum(coef^2)
            total_energy = float(np.sum(coef_sq)) + 1e-8
            dc_energy = float(coef_sq[0, 0])
            dce = dc_energy / total_energy

            high_freq_ratios.append(hfr)
            spectral_flatnesses.append(sf)
            dc_energy_ratios.append(dce)

    hfr_arr = np.array(high_freq_ratios, dtype=np.float32)
    sf_arr = np.array(spectral_flatnesses, dtype=np.float32)
    dce_arr = np.array(dc_energy_ratios, dtype=np.float32)

    # 4 stats per metric: mean, std, max, 90th percentile
    def get_stats(arr: np.ndarray) -> List[float]:
        return [
            float(np.mean(arr)),
            float(np.std(arr)),
            float(np.max(arr)),
            float(np.percentile(arr, 90))
        ]

    stats = get_stats(hfr_arr) + get_stats(sf_arr) + get_stats(dce_arr)
    return np.array(stats, dtype=np.float32)


def compute_video_dct_features(video_path: str, num_frames: int = 16) -> np.ndarray:
    """
    Computes 12-dimensional video-level DCT feature vector by aggregating
    frame-level block statistics over time.
    """
    frames = extract_video_frames_for_dct(video_path, num_frames=num_frames)
    if not frames:
        return np.zeros(12, dtype=np.float32)

    frame_stats = []
    for f in frames:
        fs = compute_frame_dct_block_stats(f)
        frame_stats.append(fs)

    frame_stats = np.array(frame_stats, dtype=np.float32) # (T, 12)
    # Temporal aggregation: mean across frames
    video_features = np.mean(frame_stats, axis=0) # (12,)
    return video_features
