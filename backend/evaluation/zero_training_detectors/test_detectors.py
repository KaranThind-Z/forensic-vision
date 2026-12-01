"""
Unit & Functional Verification Test Harness for Zero-Training Detector Adapters.
Runs quick validation on synthetic test media to ensure all adapters load weights and execute inference cleanly.
"""

import os
import sys
import numpy as np
from PIL import Image
import cv2

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from common.results import DetectorResult
from image.npr_adapter import NPRAdapter
from image.gend_adapter import GenDAdapter
from video.ftcn_adapter import FTCNAdapter


def create_mock_media(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    img_path = os.path.join(output_dir, "mock_test_image.jpg")
    vid_path = os.path.join(output_dir, "mock_test_video.mp4")

    # 1. Mock Image (224x224 RGB)
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    # 2. Mock Video (32 frames, 224x224, 15fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(vid_path, fourcc, 15.0, (224, 224))
    for i in range(32):
        f = np.ones((224, 224, 3), dtype=np.uint8) * ((i * 7) % 255)
        out.write(f)
    out.release()

    return img_path, vid_path


def main():
    print("=== Testing Zero-Training Detector Adapters ===")
    mock_dir = os.path.join(CURRENT_DIR, "mock_data")
    img_path, vid_path = create_mock_media(mock_dir)

    # 1. Test NPR
    print("\n--- 1. Testing NPR Adapter ---")
    npr = NPRAdapter()
    res_img = npr.predict(img_path)
    print(f"NPR Image Result: Score={res_img.prediction_score:.4f}, Label={res_img.prediction_label}, Time={res_img.inference_time_ms:.1f}ms")
    assert 0.0 <= res_img.prediction_score <= 1.0, "NPR score out of bounds"
    assert res_img.error is None, f"NPR error: {res_img.error}"

    res_vid = npr.predict(vid_path)
    print(f"NPR Video Result: Score={res_vid.prediction_score:.4f}, Label={res_vid.prediction_label}, Time={res_vid.inference_time_ms:.1f}ms")
    assert 0.0 <= res_vid.prediction_score <= 1.0, "NPR video score out of bounds"
    print(">>> NPR Adapter: PASSED")

    # 2. Test GenD
    print("\n--- 2. Testing GenD (CLIP ViT-L/14) Adapter ---")
    gend = GenDAdapter()
    res_gend_img = gend.predict(img_path)
    print(f"GenD Image Result: Score={res_gend_img.prediction_score:.4f}, Label={res_gend_img.prediction_label}, Time={res_gend_img.inference_time_ms:.1f}ms")
    assert 0.0 <= res_gend_img.prediction_score <= 1.0, "GenD score out of bounds"
    assert res_gend_img.error is None, f"GenD error: {res_gend_img.error}"

    res_gend_vid = gend.predict(vid_path)
    print(f"GenD Video Result: Score={res_gend_vid.prediction_score:.4f}, Label={res_gend_vid.prediction_label}, Time={res_gend_vid.inference_time_ms:.1f}ms")
    assert 0.0 <= res_gend_vid.prediction_score <= 1.0, "GenD video score out of bounds"
    print(">>> GenD Adapter: PASSED")

    # 3. Test FTCN
    print("\n--- 3. Testing FTCN Adapter ---")
    ftcn = FTCNAdapter()
    res_ftcn = ftcn.predict(vid_path)
    print(f"FTCN Video Result: Score={res_ftcn.prediction_score:.4f}, Label={res_ftcn.prediction_label}, Time={res_ftcn.inference_time_ms:.1f}ms")
    assert 0.0 <= res_ftcn.prediction_score <= 1.0, "FTCN score out of bounds"
    assert res_ftcn.error is None, f"FTCN error: {res_ftcn.error}"
    print(">>> FTCN Adapter: PASSED")

    print("\n=======================================================")
    print(">>> ALL ZERO-TRAINING DETECTOR ADAPTERS OPERATIONAL! <<<")
    print("=======================================================")


if __name__ == "__main__":
    main()
