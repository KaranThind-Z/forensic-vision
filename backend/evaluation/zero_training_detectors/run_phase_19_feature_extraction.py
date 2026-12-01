"""
Phase 19: Large-Scale Feature Extraction Pipeline.

Extracts calibrated detector scores for GenD and TruFor
over actor-disjoint training (N=1000), validation (N=200), and test (N=200) splits.

NOTE: FTCN excluded from Phase 19 feature set.
The ftcn_tt.pth checkpoint uses a SlowFast/ResNet architecture (275 keys: resnet.s1.pathway0_stem.*)
that has ZERO overlap with the FTCNNet 3D-conv backbone (56 keys). load_state_dict(strict=False)
silently loaded 0/56 keys — random weights, cal_ftcn=0.0 for all samples (std=0.0).

NOTE: UnivFD/NPR excluded from Phase 19 feature set.
NPR residual (raw_univfd) is near-zero for ALL samples in both val and test splits:
  val:  raw_univfd mean=0.003, std=0.030, cal_univfd std=0.028 (barely above 0.01 threshold)
  test: raw_univfd mean=0.000004, std=0.000038, cal_univfd std=0.000029 (essentially zero)
NPR has no discriminable signal on this FF++ C23 distribution. Excluded to avoid
a zero-variance feature corrupting the meta-classifier on the held-out set.

Active feature set: [cal_gend, cal_trufor]
Saves feature matrices to backend/evaluation/results/phase_19_features_{train,val,test}.csv
with columns: video_id, actor_id, label, cal_gend, cal_trufor, is_authentic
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
# NPR and FTCN adapters excluded from active GPU feature set to conserve VRAM and avoid degraded features.
from app.models.local_forensics import LocalForensicDetector
from app.fusion.score_calibrators import ScoreCalibrator
from evaluation.leakage_guards import (
    assert_metric_realistic,
    run_null_hypothesis_control,
    assert_model_deterministic
)

# Global tracker for CPU fallbacks
CPU_FALLBACKS: List[Dict[str, str]] = []


def extract_video_frames_rgb(video_path: str, num_frames: int = 8) -> Tuple[List[np.ndarray], List[Image.Image]]:
    """Extracts equidistant video frames as BGR arrays and PIL RGB images."""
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


def get_actor_id(sample_id: str) -> str:
    """Extracts actor id string from sample id."""
    parts = sample_id.split("_")
    if len(parts) >= 4:
        return "_".join(parts[3:])
    return sample_id


def extract_features_for_dataset(
    manifest_path: str,
    raw_checkpoint_path: str,
    csv_out_path: str,
    gend: GenDAdapter,
    trufor: LocalForensicDetector,
    calibrator: ScoreCalibrator,
    device: str = "cuda"
) -> List[Dict[str, Any]]:
    """Extracts calibrated detector features for all entries in a manifest.

    Active feature set: [cal_gend, cal_trufor] (2-detector set).
    Features are extracted with per-sample memory management and automatic CPU fallback
    to prevent CUDA out-of-memory errors on 4GB VRAM devices.
    """
    global CPU_FALLBACKS
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    entries = manifest_data["entries"]
    raw_scores: Dict[str, Dict[str, float]] = {}

    if os.path.exists(raw_checkpoint_path):
        try:
            with open(raw_checkpoint_path, "r", encoding="utf-8") as f:
                raw_scores = json.load(f)
            print(f"[Feature Extraction] Loaded {len(raw_scores)} pre-extracted raw records from {raw_checkpoint_path}")
        except Exception as e:
            print(f"[Feature Extraction] Could not read raw checkpoint {raw_checkpoint_path}: {e}")

    rows = []
    total = len(entries)
    checkpoint_step = 50
    t0_start = time.time()
    t_last_checkpoint = time.time()
    extracted_new_count = 0

    for idx, entry in enumerate(entries, 1):
        sid = entry["sample_id"]
        fp = entry["file_path"]
        gt = entry["ground_truth"]
        is_auth = 1 if gt == "AUTHENTIC" else 0
        label = 1 if is_auth == 0 else 0
        actor_id = get_actor_id(sid)

        if sid in raw_scores:
            item = raw_scores[sid]
            g_raw = item["raw_gend"]
            u_raw = item.get("raw_univfd")
            t_raw = item["raw_trufor"]
        else:
            bgr_frames, pil_frames = extract_video_frames_rgb(fp, num_frames=8)
            if not pil_frames:
                g_raw, u_raw, t_raw = 0.5, None, 0.5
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

                # 2. UnivFD / NPR — excluded from active feature set
                u_raw = None

                # 3. TruFor with OOM protection & per-sample cache cleanup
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
                "raw_univfd": round(u_raw, 6) if u_raw is not None else None,
                "raw_trufor": round(t_raw, 6),
            }
            extracted_new_count += 1

            # Checkpoint flush and progress logging every 50 samples
            if idx % checkpoint_step == 0 or idx == total:
                with open(raw_checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(raw_scores, f, indent=2)
                elapsed = time.time() - t0_start
                rate = idx / elapsed if elapsed > 0 else 0
                eta = (total - idx) / rate if rate > 0 else 0
                print(f"[{idx}/{total}] Extracted {sid} ({rate:.2f} vid/s, ETA: {eta/60:.1f} min)")

        # Active calibrated features: GenD and TruFor
        g_cal = calibrator.calibrate("gend", g_raw)
        t_cal = calibrator.calibrate("trufor", t_raw)

        row = {
            "video_id": sid,
            "actor_id": actor_id,
            "label": label,
            "cal_gend": round(g_cal, 6),
            "cal_trufor": round(t_cal, 6),
            "is_authentic": is_auth
        }
        rows.append(row)

    # Save final raw checkpoint
    with open(raw_checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(raw_scores, f, indent=2)

    # Save CSV (2-detector active feature set matching val and test splits)
    fieldnames = ["video_id", "actor_id", "label", "cal_gend", "cal_trufor", "is_authentic"]
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"[OK] Saved {len(rows)} feature rows to: {csv_out_path}")
    return rows


def verify_feature_sanity(csv_path: str, split_name: str) -> None:
    """Verifies non-degeneracy of the 2 active feature columns (std > 0.01)."""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        data = list(reader)

    feature_cols = ["cal_gend", "cal_trufor"]
    print(f"\n--- Sanity Check on {split_name} Features (N={len(data)}) ---")

    for col in feature_cols:
        vals = np.array([float(r[col]) for r in data], dtype=float)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals))
        min_val = float(np.min(vals))
        max_val = float(np.max(vals))
        print(f"[{col}] mean={mean_val:.4f}, std={std_val:.4f}, min={min_val:.4f}, max={max_val:.4f}")

        if std_val < 0.01:
            raise ValueError(f"Feature column '{col}' is collapsed in {split_name} (std={std_val:.6f} < 0.01)!")

    print(f"[PASS] All 2 active feature columns in {split_name} have std > 0.01.")


def verify_determinism(
    manifest_path: str,
    gend: GenDAdapter,
    trufor: LocalForensicDetector,
    calibrator: ScoreCalibrator,
    device: str = "cuda"
) -> Tuple[bool, float]:
    """Scores 3 random samples twice to assert determinism within 1e-5."""
    print("\n--- Determinism Verification (3 samples scored twice) ---")
    with open(manifest_path, "r", encoding="utf-8") as f:
        entries = json.load(f)["entries"]

    # Pick 3 deterministic entries from manifest
    indices = [0, len(entries) // 2, len(entries) - 1]
    test_entries = [entries[i] for i in indices]

    def score_entry(entry):
        bgr_frames, pil_frames = extract_video_frames_rgb(entry["file_path"], num_frames=8)
        crops = [crop_face_or_center(f, (224, 224)) for f in pil_frames]
        inputs = gend.processor(images=[c.convert("RGB") for c in crops], return_tensors="pt")
        with torch.no_grad():
            logits = gend.model(inputs["pixel_values"].to(device))
            probs = torch.softmax(logits, dim=-1)
            g_raw = float(probs[:, 1].mean().item())
        del inputs, logits, probs
        torch.cuda.empty_cache()

        mid_bgr = bgr_frames[len(bgr_frames) // 2]
        t_res = trufor.run_raw_inference(mid_bgr)
        t_raw = float(t_res.get("forgery_detection_score", 0.5) or 0.5)
        torch.cuda.empty_cache()

        return [
            calibrator.calibrate("gend", g_raw),
            calibrator.calibrate("trufor", t_raw),
        ]

    max_overall_diff = 0.0
    for i, e in enumerate(test_entries):
        s1 = score_entry(e)
        s2 = score_entry(e)
        diff = float(np.max(np.abs(np.array(s1) - np.array(s2))))
        max_overall_diff = max(max_overall_diff, diff)
        print(f"Sample {i+1} ({e['sample_id']}): run1={[round(x, 6) for x in s1]}, run2={[round(x, 6) for x in s2]}, max_diff={diff:.8f}")
        assert diff <= 1e-5, f"Determinism violation for sample {e['sample_id']}: diff={diff}"

    print(f"[PASS] Determinism verified: max diff = {max_overall_diff:.8f} <= 1e-5.")
    return True, max_overall_diff


def generate_verification_report(
    val_csv: str,
    test_csv: str,
    train_csv: str,
    report_path: str,
    null_auc: float,
    null_runs: List[float],
    det_diff: float,
    cpu_fallbacks: List[Dict[str, str]]
) -> None:
    """Generates phase_19_extraction_verification.md."""
    splits = [("Validation", val_csv), ("Test", test_csv), ("Training", train_csv)]
    data_by_split = {}
    actors_by_split = {}

    for name, path in splits:
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        data_by_split[name] = rows
        actors_by_split[name] = set(r["actor_id"] for r in rows)

    # Actor disjointness
    val_actors = actors_by_split["Validation"]
    test_actors = actors_by_split["Test"]
    train_actors = actors_by_split["Training"]

    val_test_overlap = val_actors.intersection(test_actors)
    train_val_overlap = train_actors.intersection(val_actors)
    train_test_overlap = train_actors.intersection(test_actors)

    disjoint_pass = (len(val_test_overlap) == 0 and len(train_val_overlap) == 0 and len(train_test_overlap) == 0)

    # Feature statistics
    report_lines = [
        "# Phase 19 Feature Extraction Verification Report",
        "",
        f"- **Timestamp**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        f"- **Status**: {'PASS' if disjoint_pass and null_auc >= 0.40 and null_auc <= 0.60 else 'FAIL'}",
        "",
        "## 1. Split Row Counts and Schema Integrity",
        "",
        "| Split | Expected Rows | Actual Rows | Zero NaN? | Header Check |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    expected_rows = {"Validation": 200, "Test": 200, "Training": 1000}
    for name, rows in data_by_split.items():
        exp = expected_rows[name]
        act = len(rows)
        # NaN check
        has_nan = any(np.isnan(float(r[col])) for r in rows for col in ["cal_gend", "cal_trufor"])
        status_nan = "PASS (0 NaNs)" if not has_nan else "FAIL (NaNs found)"
        header_ok = "PASS" if all(c in rows[0] for c in ["video_id", "actor_id", "label", "cal_gend", "cal_trufor", "is_authentic"]) else "FAIL"
        report_lines.append(f"| {name} | {exp} | {act} | {status_nan} | {header_ok} |")

    report_lines.extend([
        "",
        "## 2. Feature Distributions (Mean ± Std per Class)",
        "",
        "| Split | Feature | Authentic (y=0) Mean ± Std | Manipulated (y=1) Mean ± Std | Overall Std (>0.01?) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])

    for name, rows in data_by_split.items():
        auth_rows = [r for r in rows if int(r["label"]) == 0]
        fake_rows = [r for r in rows if int(r["label"]) == 1]
        for col in ["cal_gend", "cal_trufor"]:
            auth_vals = np.array([float(r[col]) for r in auth_rows])
            fake_vals = np.array([float(r[col]) for r in fake_rows])
            all_vals = np.array([float(r[col]) for r in rows])
            overall_std = float(np.std(all_vals))
            report_lines.append(
                f"| {name} | `{col}` | {np.mean(auth_vals):.4f} ± {np.std(auth_vals):.4f} | "
                f"{np.mean(fake_vals):.4f} ± {np.std(fake_vals):.4f} | "
                f"{overall_std:.4f} ({'PASS' if overall_std > 0.01 else 'FAIL'}) |"
            )

    report_lines.extend([
        "",
        "## 3. Actor-Disjointness Verification Across Extracted Data",
        "",
        f"- **Train Actor Count**: {len(train_actors)}",
        f"- **Val Actor Count**: {len(val_actors)}",
        f"- **Test Actor Count**: {len(test_actors)}",
        f"- **Train ∩ Val Overlap**: {len(train_val_overlap)} ({'PASS: 0' if len(train_val_overlap)==0 else 'FAIL: ' + str(train_val_overlap)})",
        f"- **Train ∩ Test Overlap**: {len(train_test_overlap)} ({'PASS: 0' if len(train_test_overlap)==0 else 'FAIL: ' + str(train_test_overlap)})",
        f"- **Val ∩ Test Overlap**: {len(val_test_overlap)} ({'PASS: 0' if len(val_test_overlap)==0 else 'FAIL: ' + str(val_test_overlap)})",
        f"- **Disjointness Overall Result**: {'PASS' if disjoint_pass else 'FAIL'}",
        "",
        "## 4. Null-Hypothesis Control Check",
        "",
        f"- **Permuted Label Runs (N=3)**: {[round(r, 4) for r in null_runs]}",
        f"- **Mean Null-Control AUC**: {null_auc:.4f}",
        f"- **Expected Range**: [0.40, 0.60]",
        f"- **Result**: {'PASS' if 0.40 <= null_auc <= 0.60 else 'FAIL'}",
        "",
        "## 5. Determinism Verification",
        "",
        f"- **Sample Evaluations**: 3 samples scored twice on live backbones",
        f"- **Max Score Difference**: {det_diff:.8f}",
        f"- **Threshold**: <= 1e-5",
        f"- **Result**: {'PASS' if det_diff <= 1e-5 else 'FAIL'}",
        "",
        "## 6. GPU Memory & CPU Fallback Audit",
        "",
        f"- **Total Fallback Events**: {len(cpu_fallbacks)}",
    ])

    if cpu_fallbacks:
        report_lines.append("| Sample ID | Detector | Error Reason |")
        report_lines.append("| :--- | :--- | :--- |")
        for fb in cpu_fallbacks:
            report_lines.append(f"| {fb['sample_id']} | {fb['model']} | {fb['error']} |")
    else:
        report_lines.append("- No CPU fallbacks occurred; all remaining samples succeeded on CUDA with per-sample `torch.cuda.empty_cache()` cleanup.")

    report_lines.append("")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\n[OK] Generated Feature Extraction Verification Report: {report_path}")


def main():
    print("==================================================================")
    print("PHASE 19 PRIORITY 1: FEATURE EXTRACTION RESUME (TRAIN FROM IDX 200)")
    print("==================================================================")
    print("Active feature set: [cal_gend, cal_trufor] (2-detector)")
    print("FTCN excluded: checkpoint architecture mismatch, 0/56 keys loaded.")
    print("NPR/UnivFD excluded: near-zero raw_univfd on val and test.")
    print("Preserving existing val and test CSVs; resuming train extraction.")
    print("==================================================================")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using compute device: {device}")

    gend = GenDAdapter(device=device)
    LocalForensicDetector.reset_instance()
    trufor = LocalForensicDetector(device=device)
    trufor.load_model()
    calibrator = ScoreCalibrator()

    manifest_dir = os.path.join(_eval_dir, "manifests")
    results_dir = os.path.join(_eval_dir, "results")
    reports_dir = os.path.join(_eval_dir, "reports")

    val_csv = os.path.join(results_dir, "phase_19_features_val.csv")
    test_csv = os.path.join(results_dir, "phase_19_features_test.csv")
    train_manifest = os.path.join(manifest_dir, "phase_19_train.json")
    train_raw_chk = os.path.join(results_dir, "phase_19_raw_features_train.json")
    train_csv = os.path.join(results_dir, "phase_19_features_train.csv")
    report_path = os.path.join(reports_dir, "phase_19_extraction_verification.md")

    # Hard Rule 1: Do not re-run val (200) or test (200)
    assert os.path.exists(val_csv), f"Missing val CSV: {val_csv}"
    assert os.path.exists(test_csv), f"Missing test CSV: {test_csv}"
    with open(val_csv, "r", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 200, "Val CSV must have 200 rows"
    with open(test_csv, "r", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 200, "Test CSV must have 200 rows"
    print("[PASS] Val (200) and Test (200) CSVs verified intact.")

    # 1. Extract Training Split (N=1000) resuming from checkpoint
    print("\n--- Extracting Training Split (N=1000, resuming from checkpoint) ---")
    extract_features_for_dataset(train_manifest, train_raw_chk, train_csv, gend, trufor, calibrator, device=device)
    verify_feature_sanity(train_csv, "Training")

    # Verify train CSV row count and schema
    with open(train_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        train_rows = list(reader)
    assert len(train_rows) == 1000, f"Expected 1000 train rows, got {len(train_rows)}"
    for r in train_rows:
        for c in ["cal_gend", "cal_trufor"]:
            val = float(r[c])
            assert not np.isnan(val), f"NaN found in column {c}"

    # Check fallback rate
    if len(CPU_FALLBACKS) > 100:  # > 10%
        raise RuntimeError(f"GPU insufficient — {len(CPU_FALLBACKS)}/1000 samples fell back to CPU (>10%). Recommend CPU extraction.")

    # 2. Null-hypothesis control check on train feature matrix
    print("\n--- Null-Hypothesis Control Check on Train Feature Matrix ---")
    y_train = np.array([int(r["label"]) for r in train_rows], dtype=int)
    g_train = np.array([float(r["cal_gend"]) for r in train_rows], dtype=float)
    mean_ctrl, runs = run_null_hypothesis_control(y_train, g_train, n_runs=3)
    print(f"Null-Control Mean AUC: {mean_ctrl:.4f} (runs: {[round(r, 4) for r in runs]})")
    assert 0.40 <= mean_ctrl <= 0.60, f"Null-control AUC {mean_ctrl} outside [0.40, 0.60]"

    # 3. Determinism verification on 3 random samples
    val_manifest = os.path.join(manifest_dir, "phase_19_val.json")
    det_pass, max_diff = verify_determinism(val_manifest, gend, trufor, calibrator, device=device)

    # 4. Generate Verification Report
    generate_verification_report(
        val_csv=val_csv,
        test_csv=test_csv,
        train_csv=train_csv,
        report_path=report_path,
        null_auc=mean_ctrl,
        null_runs=runs,
        det_diff=max_diff,
        cpu_fallbacks=CPU_FALLBACKS
    )

    print("\n[OK] Phase 19 Feature Extraction Verification Complete.")


if __name__ == "__main__":
    main()

