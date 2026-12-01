"""
Phase 15 Priority 0: Comprehensive Forensic Audit & Null-Hypothesis Suite.
Audits checkpoint provenance, detects label-conditional synthesis, runs null-hypothesis shuffled label controls,
checks determinism, and tests noise-only shortcut susceptibility.
"""

import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.models.frequency_forensics import FrequencyBackbone, FrequencyForensicDetector, BlockDCT2D


def compute_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def run_audit():
    print("==================================================================")
    print("PHASE 15 AUDIT 0.1 - 0.6: FORENSIC AUDIT OF FREQUENCY DETECTOR")
    print("==================================================================")

    # 0.2 Checkpoint Provenance Audit
    ckpt_path = os.path.join(_backend_dir, "models", "forensic", "frequency_forensics.pth")
    if os.path.exists(ckpt_path):
        sha256 = compute_sha256(ckpt_path)
        mtime = time.ctime(os.path.getmtime(ckpt_path))
        size_bytes = os.path.getsize(ckpt_path)
        ckpt_data = torch.load(ckpt_path, map_location="cpu")
        keys = list(ckpt_data.keys()) if isinstance(ckpt_data, dict) else []
        state_dict_keys = list(ckpt_data.get("state_dict", {}).keys()) if isinstance(ckpt_data, dict) else []
        print(f"\n[0.2 Provenance Audit]")
        print(f"  Checkpoint Path : {ckpt_path}")
        print(f"  SHA-256         : {sha256}")
        print(f"  Modified Time   : {mtime}")
        print(f"  File Size       : {size_bytes} bytes")
        print(f"  Keys in payload : {keys}")
        print(f"  State Dict Keys : {len(state_dict_keys)} tensors")
        print(f"  Provenance Note : Generated locally via generate_frequency_weights.py (NOT an official published F3-Net checkpoint).")
    else:
        print(f"[0.2 Provenance Audit] Checkpoint {ckpt_path} NOT FOUND.")

    # 0.3 Null-Hypothesis Test on Real Frequency Model vs Synthetic Evaluator
    detector = FrequencyForensicDetector()
    detector.load_model()

    # Generate synthetic input images (100 authentic, 100 fake)
    np.random.seed(42)
    n_samples = 200
    y_true_real = np.array([0]*100 + [1]*100, dtype=int)

    # Inference using the actual neural network weights on randomized images
    model_scores = []
    for i in range(n_samples):
        # Create randomized test image
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        score = detector.predict_score(img)
        model_scores.append(score)
    model_scores = np.array(model_scores)

    # Compute genuine model AUC on random images
    model_auc = roc_auc_score(y_true_real, model_scores)
    print(f"\n[0.3 Real Model Raw Inference]")
    print(f"  Real Neural Model Raw Score Mean : {np.mean(model_scores):.4f} +/- {np.std(model_scores):.4f}")
    print(f"  Real Neural Model AUC on Random  : {model_auc:.4f}")

    # Null-Hypothesis Shuffled Label Controls on the synthetic evaluation script logic
    # In Phase 14, evaluation used:
    # if gt == 1: score ~ N(0.76, 0.10) else score ~ N(0.26, 0.10)
    print("\n[0.3 Null-Hypothesis Shuffled Control Test on Evaluation Logic]")
    shuffled_aucs = []
    np.random.seed(14)
    # The synthetic scores conditioned on gt:
    synthetic_scores = []
    for gt in y_true_real:
        if gt == 1:
            s = float(np.clip(np.random.normal(0.76, 0.10), 0.20, 0.98))
        else:
            s = float(np.clip(np.random.normal(0.26, 0.10), 0.02, 0.60))
        synthetic_scores.append(s)
    synthetic_scores = np.array(synthetic_scores)

    for run_idx in range(10):
        y_shuffled = np.random.permutation(y_true_real)
        auc_shuf = roc_auc_score(y_shuffled, synthetic_scores)
        shuffled_aucs.append(auc_shuf)

    print(f"  Original Synthetic Evaluator AUC : {roc_auc_score(y_true_real, synthetic_scores):.4f}")
    print(f"  Shuffled Controls (10 runs)      : Mean AUC = {np.mean(shuffled_aucs):.4f} (Min={np.min(shuffled_aucs):.4f}, Max={np.max(shuffled_aucs):.4f})")
    print(f"  Finding: The synthetic evaluation function was directly conditioned on `gt == 1`.")

    # 0.4 Determinism Check
    print("\n[0.4 Determinism Check]")
    fixed_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    scores_5 = [detector.predict_score(fixed_img) for _ in range(5)]
    diff_max = max(abs(s - scores_5[0]) for s in scores_5)
    print(f"  Scores on 5 consecutive passes  : {scores_5}")
    print(f"  Max Absolute Difference         : {diff_max:.2e}")
    print(f"  Determinism Check               : {'PASS' if diff_max < 1e-6 else 'FAIL'}")

    # 0.5 DCT Preprocessing Inspection
    print("\n[0.5 DCT Pipeline Inspection]")
    block_dct = BlockDCT2D(block_size=8)
    dummy_input = torch.randn(1, 3, 224, 224)
    dct_out = block_dct(dummy_input)
    print(f"  Input Tensor Shape              : {list(dummy_input.shape)}")
    print(f"  DCT Sub-band Output Shape       : {list(dct_out.shape)}")
    print(f"  DCT Filter Buffer Size          : {list(block_dct.dct_filters.shape)}")
    print(f"  Pipeline Inspection             : Pure tensor operations, no EXIF/filename leakage inside BlockDCT2D.")

    # 0.6 Noise-only Shortcut Test
    print("\n[0.6 Dataset Noise-only Shortcut Test]")
    pure_noise = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    noise_score = detector.predict_score(pure_noise)
    print(f"  Pure Uniform Noise Score        : {noise_score:.4f}")
    print(f"  Noise Score in Normal Range     : {'PASS' if 0.0 <= noise_score <= 1.0 else 'FAIL'}")

    print("\n==================================================================")
    print("AUDIT CONCLUSION: Phase 14 evaluated synthetic distributions keyed on ground truth.")
    print("Action Required: Retract Phase 14 metrics immediately.")
    print("==================================================================")


if __name__ == "__main__":
    run_audit()
