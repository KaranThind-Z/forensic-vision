"""
Extracts the new feature set for the 227-sample dataset:
Features:
  - efficientnet_score (Spatial EfficientNet-B2 probability)
  - wavelet_high_freq_ratio (2D Haar Wavelet energy ratio)
  - gend_score (CLIP ViT-L/14 linear probe score)
  - trufor_peak (Peak local forgery evidence from TruFor)
  - compression_tier (0: Pristine, 1: Mild, 2: Heavy)
  - label (0: Authentic, 1: Manipulated/AI)

Saves to:
  - backend/data/real_world/combined_227_features_v2.csv
  - combined_227_features_v2.csv
"""

import sys
import time
from pathlib import Path
import cv2
import pandas as pd
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.global_forensics import GlobalForensicDetector


def main():
    print("==================================================================")
    print("   PRIORITY 0: RE-EXTRACTING NEW 5-FEATURE SPACE FOR 227 SAMPLES  ")
    print("==================================================================")
    t0 = time.time()

    orig_csv = BACKEND_DIR / "data" / "real_world" / "combined_227_features.csv"
    if not orig_csv.exists():
        raise FileNotFoundError(f"Missing original dataset at {orig_csv}")

    df_orig = pd.read_csv(orig_csv)
    print(f"Loaded {len(df_orig)} original dataset records.")

    user_real_dir = BACKEND_DIR / "data" / "real_world" / "real"
    user_fake_dir = BACKEND_DIR / "data" / "real_world" / "fake"
    ff_base = Path(r"D:\AutoCAD 2022\archive\FaceForensics++_C23")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing GlobalForensicDetector (EfficientNet-B2 + Wavelet) on {device}...")
    gfd = GlobalForensicDetector(device=device)
    gfd.load_model()
    print("Detector loaded successfully.")

    def get_sample_frame(sid: str):
        if (user_real_dir / sid).exists():
            return cv2.imread(str(user_real_dir / sid))
        elif (user_fake_dir / sid).exists():
            return cv2.imread(str(user_fake_dir / sid))
        elif sid.startswith("ffpp_"):
            parts = sid.split("_")
            fam = parts[1]
            vid_stem = "_".join(parts[2:])
            if fam == "camera":
                vpath = ff_base / "original" / f"{parts[-1]}.mp4"
            else:
                fam_dir_map = {
                    "deepfakes": ff_base / "Deepfakes",
                    "face2face": ff_base / "Face2Face",
                    "faceswap": ff_base / "FaceSwap",
                    "neuraltextures": ff_base / "NeuralTextures",
                    "faceshifter": ff_base / "FaceShifter",
                }
                vpath = fam_dir_map[fam] / f"{vid_stem}.mp4"
            
            if not vpath.exists():
                raise FileNotFoundError(f"Video not found: {vpath}")
            
            cap = cv2.VideoCapture(str(vpath))
            cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None or frame.size == 0:
                raise RuntimeError(f"Could not read frame 30 from {vpath}")
            return frame
        else:
            raise FileNotFoundError(f"Could not locate media for sample: {sid}")

    records = []
    total = len(df_orig)

    for idx, row in df_orig.iterrows():
        sid = row["sample_id"]
        label = int(row["label"])
        gend_score = float(row["gend_score"])
        trufor_peak = float(row["trufor_peak"])
        comp_tier = int(row["compression_tier"])

        frame = get_sample_frame(sid)
        res = gfd.analyze(frame)

        eff_score = float(res.details.get("spatial_probability", res.synthetic_probability))
        wav_ratio = float(res.details.get("wavelet_metrics", {}).get("energy_ratio", 1.0))

        records.append({
            "sample_id": sid,
            "efficientnet_score": round(eff_score, 6),
            "wavelet_high_freq_ratio": round(wav_ratio, 6),
            "gend_score": round(gend_score, 6),
            "trufor_peak": round(trufor_peak, 6),
            "compression_tier": comp_tier,
            "label": label,
        })

        if (idx + 1) % 25 == 0 or (idx + 1) == total:
            elapsed = time.time() - t0
            print(f"[{idx + 1:03d}/{total}] {sid[:30]:<30} | Label={label} | Eff={eff_score:.4f} | Wav={wav_ratio:.4f} | GenD={gend_score:.4f} | TruFor={trufor_peak:.4f} ({elapsed:.1f}s)")

    df_v2 = pd.DataFrame(records)

    out_csv1 = BACKEND_DIR / "data" / "real_world" / "combined_227_features_v2.csv"
    out_csv2 = WORKSPACE_DIR / "combined_227_features_v2.csv"

    df_v2.to_csv(out_csv1, index=False)
    df_v2.to_csv(out_csv2, index=False)

    print(f"\n[SUCCESS] Saved {len(df_v2)} rows to:")
    print(f"  - {out_csv1}")
    print(f"  - {out_csv2}")
    print(f"Columns: {list(df_v2.columns)}")
    print(f"Real (label=0): {(df_v2['label'] == 0).sum()}, Fake (label=1): {(df_v2['label'] == 1).sum()}")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
