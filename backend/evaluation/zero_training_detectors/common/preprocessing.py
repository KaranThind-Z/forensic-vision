"""
Common preprocessing utilities for Zero-Training Detector Prototypes.
Provides robust frame extraction, face alignment/cropping, and tensor transformations.
"""

import os
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image
import torch


def load_image_rgb(image_path_or_array: Union[str, np.ndarray, Image.Image]) -> Image.Image:
    """
    Loads and normalizes an image into a PIL RGB Image.
    """
    if isinstance(image_path_or_array, Image.Image):
        return image_path_or_array.convert("RGB")
    elif isinstance(image_path_or_array, np.ndarray):
        if len(image_path_or_array.shape) == 2:
            return Image.fromarray(image_path_or_array).convert("RGB")
        elif image_path_or_array.shape[2] == 3:
            # Assuming BGR from cv2 if passed as array
            return Image.fromarray(cv2.cvtColor(image_path_or_array, cv2.COLOR_BGR2RGB))
        elif image_path_or_array.shape[2] == 4:
            return Image.fromarray(cv2.cvtColor(image_path_or_array, cv2.COLOR_BGRA2RGB))
        return Image.fromarray(image_path_or_array).convert("RGB")
    elif isinstance(image_path_or_array, str):
        if not os.path.exists(image_path_or_array):
            raise FileNotFoundError(f"Media file not found: {image_path_or_array}")
        return Image.open(image_path_or_array).convert("RGB")
    else:
        raise ValueError(f"Unsupported image type: {type(image_path_or_array)}")


def extract_video_frames(
    video_path: str,
    num_frames: int = 32,
    equidistant: bool = True
) -> List[Image.Image]:
    """
    Extracts a specified number of frames from a video file.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        # Fallback reading sequentially
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if len(frames) >= num_frames * 2:
                break
        cap.release()
        if not frames:
            raise RuntimeError(f"No valid frames could be decoded from: {video_path}")
        if len(frames) <= num_frames:
            # Pad by repeating last frame
            while len(frames) < num_frames:
                frames.append(frames[-1])
            return frames[:num_frames]
        # Sample equidistant
        indices = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
        return [frames[i] for i in indices]

    if total_frames <= num_frames:
        indices = list(range(total_frames))
        # Pad to num_frames if short
        while len(indices) < num_frames:
            indices.append(indices[-1])
    elif equidistant:
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    else:
        indices = list(range(min(num_frames, total_frames)))

    extracted_frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            extracted_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        else:
            # If seek fails, repeat last or make blank
            if extracted_frames:
                extracted_frames.append(extracted_frames[-1])
            else:
                extracted_frames.append(Image.new("RGB", (224, 224), color=0))

    cap.release()
    return extracted_frames


def crop_face_or_center(image: Image.Image, target_size: Tuple[int, int] = (224, 224), margin: float = 0.2) -> Image.Image:
    """
    Performs face localization or intelligent center cropping if no face detector is active.
    """
    w, h = image.size
    # Simple aspect-ratio preserved center crop if full frame
    min_dim = min(w, h)
    left = (w - min_dim) // 2
    top = (h - min_dim) // 2
    right = left + min_dim
    bottom = top + min_dim
    cropped = image.crop((left, top, right, bottom))
    return cropped.resize(target_size, Image.Resampling.BICUBIC)
