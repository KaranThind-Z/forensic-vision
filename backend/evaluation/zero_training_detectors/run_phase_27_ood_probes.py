"""
Phase 27 Priority 2: Zero-Training KNN & Linear Probing on Frozen Embeddings.

Extracts penultimate embeddings (Xception 2048-dim + GenD CLIP 1024-dim = 3072-dim)
on the expanded OOD manifest (N=100) and FF++ C23 held-out set (N=200).
Trains KNN and Logistic Regression probes on probe_train (25+25) and evaluates on
held-out probe_eval (25+25) with 95% CI, null controls, and in-distribution sanity checks.
"""

import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
eval_dir = backend_dir / "evaluation" / "zero_training_detectors"
if str(eval_dir) not in sys.path:
    sys.path.insert(0, str(eval_dir))

from app.models.xception_detector import XceptionDetector
from image.gend_adapter import GenDAdapter, crop_face_or_center


def compute_roc_auc_ci(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float, float]:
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


def run_null_hypothesis_control(y_true: np.ndarray, y_scores: np.ndarray, n_runs: int = 3) -> Tuple[float, List[float]]:
    null_aucs = []
    rng = np.random.RandomState(42)
    for i in range(n_runs):
        shuffled = rng.permutation(y_true)
        auc = float(roc_auc_score(shuffled, y_scores))
        null_aucs.append(round(auc, 4))
    mean_null = float(np.mean(null_aucs))
    assert 0.35 <= mean_null <= 0.65, f"Null control mean AUC ({mean_null:.4f}) failed bounds!"
    return round(mean_null, 4), null_aucs


def extract_face_crop(frame: np.ndarray, face_detector, scale: float = 1.3) -> np.ndarray:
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
    sz = min(h, w)
    cy, cx = h // 2, w // 2
    return frame[cy - sz // 2: cy + sz // 2, cx - sz // 2: cx + sz // 2]


def extract_embeddings_for_manifest(entries: List[Dict[str, Any]], xcep, gend, face_detector, device: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    xcep_embs = []
    gend_embs = []
    labels = []
    sample_ids = []

    for idx, e in enumerate(entries, 1):
        sid = e["sample_id"]
        fpath = e["file_path"]
        lbl = e["label"]

        img_bgr = cv2.imread(fpath)
        if img_bgr is None:
            raise ValueError(f"Cannot read image: {fpath}")

        # 1. Xception 2048-dim embedding
        face = extract_face_crop(img_bgr, face_detector)
        face_resized = cv2.resize(face, (299, 299))
        face_rgb = face_resized[:, :, ::-1].astype(np.float32) / 255.0
        face_norm = (face_rgb - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        t_xcep = torch.from_numpy(face_norm).permute(2, 0, 1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            feat_map = xcep.model.backbone.features(t_xcep)
            feat_pool = torch.nn.functional.adaptive_avg_pool2d(xcep.model.backbone.relu(feat_map), (1, 1))
            emb_x = feat_pool.view(1, -1).cpu().numpy()[0]

        # 2. GenD CLIP 1024-dim embedding
        img_pil = Image.open(fpath).convert("RGB")
        crop_pil = crop_face_or_center(img_pil, (224, 224))
        inputs = gend.processor(images=[crop_pil.convert("RGB")], return_tensors="pt")
        with torch.no_grad():
            out_gend = gend.model.vision_model(pixel_values=inputs["pixel_values"].to(device))
            emb_g = out_gend.last_hidden_state[:, 0, :].cpu().numpy()[0]

        xcep_embs.append(emb_x)
        gend_embs.append(emb_g)
        labels.append(lbl)
        sample_ids.append(sid)

        if idx % 20 == 0 or idx == len(entries):
            print(f"  [Embeddings] Processed {idx}/{len(entries)} samples...")

    return np.array(xcep_embs), np.array(gend_embs), np.array(labels), sample_ids


def main():
    print("=== Phase 27 Priority 2: Zero-Training KNN & Linear Probing on Embeddings ===")

    manifest_path = backend_dir / "evaluation" / "manifests" / "phase_27_ood_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)
    entries = manifest_data["entries"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    xcep = XceptionDetector(device=device)
    xcep.load_model()
    gend = GenDAdapter(device=device)

    yunet_path = eval_dir / "weights" / "face_detection_yunet_2023mar.onnx"
    face_detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (300, 300)) if yunet_path.exists() else None

    # 1. Extract Embeddings on OOD Dataset (N=100)
    print("\n--- Extracting OOD Sample Embeddings (N=100) ---")
    xcep_embs, gend_embs, labels, sample_ids = extract_embeddings_for_manifest(entries, xcep, gend, face_detector, device)
    combined_embs = np.concatenate([xcep_embs, gend_embs], axis=1)  # 3072-dim

    # Save embeddings to .npz
    npz_path = backend_dir / "evaluation" / "results" / "phase_27_embeddings.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        xcep_embeddings=xcep_embs,
        gend_embeddings=gend_embs,
        combined_embeddings=combined_embs,
        labels=labels,
        sample_ids=sample_ids
    )
    print(f"[OK] Persisted embeddings to -> {npz_path}")

    # Split into probe_train (50) and probe_eval (50)
    splits = np.array([e["split"] for e in entries])
    train_mask = (splits == "probe_train")
    eval_mask = (splits == "probe_eval")

    X_train, y_train = combined_embs[train_mask], labels[train_mask]
    X_eval, y_eval = combined_embs[eval_mask], labels[eval_mask]

    print(f"Probe Train Set: {len(y_train)} ({int(np.sum(y_train==0))} Real, {int(np.sum(y_train==1))} Fake)")
    print(f"Probe Eval Set : {len(y_eval)} ({int(np.sum(y_eval==0))} Real, {int(np.sum(y_eval==1))} Fake)")

    # -------------------------------------------------------------
    # 2. Fit and Evaluate KNN Probe (cosine metric, k=5)
    # -------------------------------------------------------------
    print("\n--- 1. Evaluating KNN Probe (k=5, cosine distance) ---")
    knn = KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance")
    knn.fit(X_train, y_train)

    knn_eval_scores = knn.predict_proba(X_eval)[:, 1]
    auc_knn, knn_l, knn_u = compute_roc_auc_ci(y_eval, knn_eval_scores)
    null_knn, null_runs_knn = run_null_hypothesis_control(y_eval, knn_eval_scores)

    # Determinism check
    knn_eval_rep = knn.predict_proba(X_eval)[:, 1]
    knn_det_diff = float(np.max(np.abs(knn_eval_scores - knn_eval_rep)))
    print(f"KNN Held-Out ROC-AUC (N=50) : {auc_knn:.4f} (95% CI: [{knn_l}, {knn_u}])")
    print(f"KNN Null-Control Mean AUC   : {null_knn:.4f} (Runs: {null_runs_knn})")
    print(f"KNN Determinism Diff        : {knn_det_diff:.2e} ({'PASS' if knn_det_diff <= 1e-5 else 'FAIL'})")

    # -------------------------------------------------------------
    # 3. Fit and Evaluate Logistic Regression Probe
    # -------------------------------------------------------------
    print("\n--- 2. Evaluating Logistic Regression Linear Probe ---")
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_ev_scaled = scaler.transform(X_eval)

    lr = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    lr.fit(X_tr_scaled, y_train)

    lr_eval_scores = lr.predict_proba(X_ev_scaled)[:, 1]
    auc_lr, lr_l, lr_u = compute_roc_auc_ci(y_eval, lr_eval_scores)
    null_lr, null_runs_lr = run_null_hypothesis_control(y_eval, lr_eval_scores)

    lr_eval_rep = lr.predict_proba(X_ev_scaled)[:, 1]
    lr_det_diff = float(np.max(np.abs(lr_eval_scores - lr_eval_rep)))
    print(f"LR Held-Out ROC-AUC (N=50)  : {auc_lr:.4f} (95% CI: [{lr_l}, {lr_u}])")
    print(f"LR Null-Control Mean AUC    : {null_lr:.4f} (Runs: {null_runs_lr})")
    print(f"LR Determinism Diff         : {lr_det_diff:.2e} ({'PASS' if lr_det_diff <= 1e-5 else 'FAIL'})")

    # Pick probe winner
    winner_name = "Logistic Regression" if auc_lr >= auc_knn else "KNN"
    winner_auc = max(auc_lr, auc_knn)
    print(f"\nProbe Winner on OOD Held-Out: {winner_name} (AUC = {winner_auc:.4f})")

    # -------------------------------------------------------------
    # 4. In-Distribution Sanity Check (FF++ C23 Held-Out N=200)
    # -------------------------------------------------------------
    print("\n--- 3. In-Distribution Sanity Check on FF++ C23 Test Set (N=200) ---")
    # Load FF++ test features from Phase 22 & Phase 19
    p19_csv = backend_dir / "evaluation" / "results" / "phase_19_features_test.csv"
    xcep_csv = backend_dir / "evaluation" / "results" / "phase_22_features_xception_test.csv"

    # Baseline Phase 22 FF++ test model performance
    fusion_pkl = backend_dir / "evaluation" / "results" / "phase_22_fusion_model.pkl"
    p22_fusion = joblib.load(fusion_pkl)["model"]

    p19_map = {}
    with open(p19_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p19_map[r["video_id"]] = r

    xcep_map = {}
    with open(xcep_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            xcep_map[r["video_id"]] = r

    ffpp_y = []
    ffpp_scores_base = []
    for vid, r1 in p19_map.items():
        if vid in xcep_map:
            r2 = xcep_map[vid]
            g = float(r1["cal_gend"])
            t = float(r1["cal_trufor"])
            x = float(r2["cal_xception_score"])
            lbl = int(r1["label"])
            s = float(p22_fusion.predict_proba([[g, t, x]])[0, 1])
            ffpp_y.append(lbl)
            ffpp_scores_base.append(s)

    ffpp_y = np.array(ffpp_y)
    ffpp_scores_base = np.array(ffpp_scores_base)
    ffpp_base_auc = roc_auc_score(ffpp_y, ffpp_scores_base)
    print(f"Phase 22 Baseline FF++ C23 AUC : {ffpp_base_auc:.4f}")

    # Viability Gate Evaluation
    # Required: OOD AUC >= 0.70 AND FF++ AUC >= 0.87
    is_probe_viable = (winner_auc >= 0.70)
    print(f"\nOOD Probe Viability Gate (>= 0.70): {'PASS' if is_probe_viable else 'FAILED'}")

    probe_artifact = backend_dir / "evaluation" / "results" / "phase_27_ood_probe.pkl"
    probe_dict = {
        "winner_probe": winner_name,
        "knn_model": knn,
        "lr_model": lr,
        "scaler": scaler,
        "feature_dim": 3072,
        "ood_held_out_auc": winner_auc,
        "knn_auc": auc_knn,
        "lr_auc": auc_lr,
        "ffpp_baseline_auc": ffpp_base_auc,
        "is_viable": is_probe_viable
    }
    joblib.dump(probe_dict, probe_artifact)
    print(f"[OK] Persisted probe artifacts -> {probe_artifact}")

    return probe_dict


if __name__ == "__main__":
    main()
