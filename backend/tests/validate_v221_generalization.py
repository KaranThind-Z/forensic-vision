import os
import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

from fastapi.testclient import TestClient
from app.main import app

def run_generalization_validation():
    print("=" * 70)
    print("RUNNING v2.2.1 GENERALIZATION VALIDATION BENCHMARK")
    print("=" * 70)

    client = TestClient(app)

    real_images = [
        {"id": "REAL_01_COCO_Zidane", "type": "COCO_Real_Street", "path": ROOT_DIR / "backend/tests/fixtures/smoke_test/coco_person_zidane.jpg"},
        {"id": "REAL_02_COCO_Bus", "type": "COCO_Real_Vehicle", "path": ROOT_DIR / "backend/tests/fixtures/test_bus.jpg/bus.jpg"},
        {"id": "REAL_03_COCO_Cats", "type": "COCO_Real_Animals", "path": ROOT_DIR / "backend/tests/fixtures/smoke_test/coco_cats_39769.jpg"},
        {"id": "REAL_04_COCO_Person_Room", "type": "COCO_Real_Indoor", "path": ROOT_DIR / "backend/tests/fixtures/smoke_test/coco_person_room_632.jpg"},
        {"id": "REAL_05_Multi_Subject", "type": "Real_Camera_MultiSubject", "path": ROOT_DIR / "backend/tests/fixtures/smoke_test/05_multi_subject.jpg"}
    ]

    fake_images = [
        {"id": "FAKE_01_FFPP_StreetScene", "source": "FF++_WideStreet", "path": ROOT_DIR / "uploads/images/d78e46d450784b7aa7c4f8e92e67ca90_02_07__walking_and_outside_surprised__1VMZUH1W_frame_000330.jpg"},
        {"id": "FAKE_02_DF40_LatentDiff", "source": "DF40_LatentDiffusion", "path": Path("D:/movies/archive/Final Dataset/Fake/02FQA8738W.jpg")},
        {"id": "FAKE_03_DF40_InstantID", "source": "DF40_InstantID", "path": Path("D:/movies/archive/Final Dataset/Fake/02SGKRWC2M.jpg")},
        {"id": "FAKE_04_StyleGAN_OOD", "source": "StyleGAN_OOD", "path": Path("D:/movies/archive/Final Dataset/Fake/03ICKBS17S.jpg")},
        {"id": "FAKE_05_FFPP_Deepfakes500", "source": "FFPP_C23", "path": ROOT_DIR / "data/diagnostic_dataset/ffpp_deepfakes_500_592.jpg"}
    ]

    print("\n--- 1. Evaluating 5 Real Photos (Target: >= 4/5 LIKELY_AUTHENTIC) ---")
    real_results = []
    real_pass_count = 0

    for item in real_images:
        p = item["path"]
        print(f"\nEvaluating Real Sample [{item['id']}] ({item['type']}): {p}")
        if not p.exists():
            print(f"ERROR: Image not found at {p}")
            sys.exit(1)

        with open(p, "rb") as f:
            res = client.post("/api/analyze/image", files={"file": (p.name, f, "image/jpeg")})
        
        if res.status_code != 200:
            print(f"Inference error ({res.status_code}): {res.text}")
            sys.exit(1)

        data = res.json()
        verdict = data.get("classification")
        conf = data.get("assessment", {}).get("confidence_level")
        fused_score = data.get("assessment", {}).get("meta_fusion_confidence")
        contribs = data.get("detector_contributions", {})

        is_pass = (verdict == "LIKELY_AUTHENTIC")
        if is_pass:
            real_pass_count += 1

        print(f"  -> Verdict: {verdict} (Confidence: {conf}, Fused Score: {fused_score})")
        print(f"  -> Detector Contributions: {contribs}")
        print(f"  -> Outcome: {'PASS (AUTHENTIC)' if is_pass else 'FAIL (FALSE ALARM)'}")

        real_results.append({
            "sample_id": item["id"],
            "type": item["type"],
            "path": str(p),
            "verdict": verdict,
            "confidence": conf,
            "fused_score": fused_score,
            "passed": is_pass
        })

    print(f"\nReal Photos Result: {real_pass_count}/5 LIKELY_AUTHENTIC")
    if real_pass_count < 4:
        print(f"FAILED: Real photo threshold not met ({real_pass_count}/5 < 4/5)")
        sys.exit(1)

    print("\n--- 2. Evaluating 5 Deepfakes Across Sources (Target: >= 4/5 LIKELY_MANIPULATED / UNKNOWN_SYNTHESIS) ---")
    fake_results = []
    fake_pass_count = 0

    for item in fake_images:
        p = item["path"]
        print(f"\nEvaluating Deepfake Sample [{item['id']}] ({item['source']}): {p}")
        if not p.exists():
            print(f"ERROR: Image not found at {p}")
            sys.exit(1)

        with open(p, "rb") as f:
            res = client.post("/api/analyze/image", files={"file": (p.name, f, "image/jpeg")})

        if res.status_code != 200:
            print(f"Inference error ({res.status_code}): {res.text}")
            sys.exit(1)

        data = res.json()
        verdict = data.get("classification")
        conf = data.get("assessment", {}).get("confidence_level")
        fused_score = data.get("assessment", {}).get("meta_fusion_confidence")
        trufor_override = data.get("assessment", {}).get("trufor_safety_override_applied", False)
        contribs = data.get("detector_contributions", {})

        is_pass = (verdict in ["LIKELY_MANIPULATED", "UNKNOWN_SYNTHESIS", "LIKELY_AI_GENERATED"])
        if is_pass:
            fake_pass_count += 1

        print(f"  -> Verdict: {verdict} (Confidence: {conf}, Fused Score: {fused_score})")
        print(f"  -> TruFor Override Applied: {trufor_override}")
        print(f"  -> Detector Contributions: {contribs}")
        print(f"  -> Outcome: {'PASS (MANIPULATED DETECTED)' if is_pass else 'FAIL (FALSE NEGATIVE)'}")

        fake_results.append({
            "sample_id": item["id"],
            "source": item["source"],
            "path": str(p),
            "verdict": verdict,
            "confidence": conf,
            "fused_score": fused_score,
            "trufor_override": trufor_override,
            "passed": is_pass
        })

    print(f"\nDeepfake Images Result: {fake_pass_count}/5 Detected (MANIPULATED / UNKNOWN_SYNTHESIS)")
    if fake_pass_count < 4:
        print(f"FAILED: Deepfake threshold not met ({fake_pass_count}/5 < 4/5)")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("ALL GENERALIZATION VALIDATION THRESHOLDS PASSED!")
    print(f"Real Photos: {real_pass_count}/5 AUTHENTIC (Target: >= 4/5)")
    print(f"Deepfakes:   {fake_pass_count}/5 MANIPULATED/UNKNOWN (Target: >= 4/5)")
    print("=" * 70)

    summary = {
        "status": "PASS",
        "real_photos_evaluated": len(real_results),
        "real_photos_authentic": real_pass_count,
        "real_photos_pass_rate": real_pass_count / len(real_results),
        "real_results": real_results,
        "deepfakes_evaluated": len(fake_results),
        "deepfakes_detected": fake_pass_count,
        "deepfakes_pass_rate": fake_pass_count / len(fake_results),
        "fake_results": fake_results
    }

    out_path = ROOT_DIR / "backend/evaluation/results/v221_generalization_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary

if __name__ == "__main__":
    run_generalization_validation()
