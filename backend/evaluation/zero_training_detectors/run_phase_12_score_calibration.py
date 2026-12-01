"""
Fits Platt scaling score calibrators on the N=100 Calibration Split and saves parameters.
"""

import json
import os
import sys
import numpy as np

# Ensure path
_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))
_backend_dir = os.path.abspath(os.path.join(_eval_dir, ".."))
for p in [_backend_dir, _eval_dir, _base_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.fusion.score_calibrators import fit_platt_scaling


def main():
    results_dir = os.path.join(_base_dir, "..", "results")
    manifest_dir = os.path.join(_base_dir, "..", "manifests")

    tuning_manifest_path = os.path.join(manifest_dir, "faceforensics_c23_tuning_manifest.json")
    with open(tuning_manifest_path, "r", encoding="utf-8") as f:
        tuning_entries = json.load(f)["entries"]

    with open(os.path.join(results_dir, "tuning_raw_features_checkpoint.json"), "r", encoding="utf-8") as f:
        tuning_features = json.load(f)

    with open(os.path.join(results_dir, "zero_training_tuning_gend_checkpoint.json"), "r", encoding="utf-8") as f:
        tuning_gend = json.load(f)

    y_true = np.array([0 if e["ground_truth"] == "AUTHENTIC" else 1 for e in tuning_entries], dtype=int)
    
    gend_scores = np.array([float(tuning_gend.get(e["sample_id"], 0.0)) for e in tuning_entries], dtype=float)
    univfd_scores = np.array([float(tuning_features.get(e["sample_id"], {}).get("univfd_synthetic_probability", 0.0) or 0.0) for e in tuning_entries], dtype=float)
    trufor_scores = np.array([float(tuning_features.get(e["sample_id"], {}).get("trufor_forgery_score", 0.0) or 0.0) for e in tuning_entries], dtype=float)

    print("==================================================================")
    print("PHASE 12 — PRIORITY 0: BASE DETECTOR SCORE CALIBRATION (PLATT SCALING)")
    print("==================================================================")

    detectors = {
        "gend": gend_scores,
        "univfd": univfd_scores,
        "trufor": trufor_scores
    }

    calibrator_params = {}
    diagnostics = {}

    for det_name, raw_s in detectors.items():
        a, b, diag = fit_platt_scaling(raw_s, y_true, det_name)
        calibrator_params[det_name] = {
            "a": round(a, 4),
            "b": round(b, 4),
            "enabled": True
        }
        diagnostics[det_name] = diag
        print(f"[{det_name.upper()}] a={a:.4f}, b={b:.4f} | Brier: {diag['brier_before']:.4f} -> {diag['brier_after']:.4f} (diff={diag.get('brier_improvement', 0.0):+.4f}) | AUC: {diag['auc_before']:.4f} -> {diag['auc_after']:.4f}")

    # Add FTCN as linear min-max passthrough in parameters
    calibrator_params["ftcn"] = {
        "a": 1.0,
        "b": 0.0,
        "enabled": False,
        "note": "FTCN already calibrated via min-max mapping in P3"
    }

    output_payload = {
        "version": "12.0.0",
        "sample_count": len(tuning_entries),
        "calibrators": calibrator_params,
        "diagnostics": diagnostics
    }

    params_out = os.path.join(_base_dir, "phase_12_calibration_params.json")
    with open(params_out, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\n[OK] Saved Platt calibration parameters to: {params_out}")


if __name__ == "__main__":
    main()
