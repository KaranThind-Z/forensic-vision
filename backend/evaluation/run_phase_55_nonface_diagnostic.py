import os
import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

from fastapi.testclient import TestClient
from app.main import app

def run_phase_55_diagnostic():
    print("=" * 75)
    print("PHASE 55: TARGETED GENERALIZATION TEST ON NON-FACE AI MEDIA")
    print("=" * 75)

    client = TestClient(app)

    samples = [
        # Category 1: AI-generated portraits with faces
        {
            "category": "face_ai",
            "id": "FACE_AI_01",
            "description": "Midjourney Face Portrait (DF40)",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path("D:/movies/archive/Final Dataset/Fake/001DDU0NI4.jpg")
        },
        {
            "category": "face_ai",
            "id": "FACE_AI_02",
            "description": "DALL-E 3 Face Portrait (DF40)",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path("D:/movies/archive/Final Dataset/Fake/00NVFY3Y64.jpg")
        },
        {
            "category": "face_ai",
            "id": "FACE_AI_03",
            "description": "Stable Diffusion Face Portrait (DF40)",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path("D:/movies/archive/Final Dataset/Fake/01I9EL2G0I.jpg")
        },

        # Category 2: AI-generated landscapes WITHOUT faces
        {
            "category": "landscape_ai",
            "id": "LANDSCAPE_AI_01",
            "description": "Photorealistic Alpine Mountain & Lake",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_landscape_mountain_1791615456542.jpg")
        },
        {
            "category": "landscape_ai",
            "id": "LANDSCAPE_AI_02",
            "description": "Undulating Sahara Desert Dunes Twilight",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_landscape_desert_1791615479386.jpg")
        },
        {
            "category": "landscape_ai",
            "id": "LANDSCAPE_AI_03",
            "description": "Lush Misty Redwood Forest God-Rays",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_landscape_forest_1791615506848.jpg")
        },

        # Category 3: AI-generated animals WITHOUT humans
        {
            "category": "animal_ai",
            "id": "ANIMAL_AI_01",
            "description": "Bengal Tiger Close-up in Bamboo",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_animal_tiger_1791615536348.jpg")
        },
        {
            "category": "animal_ai",
            "id": "ANIMAL_AI_02",
            "description": "Barn Owl Wildlife Perch Full Moon",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_animal_owl_1791615569707.jpg")
        },
        {
            "category": "animal_ai",
            "id": "ANIMAL_AI_03",
            "description": "Humpback Whale Breaching Underwater",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_animal_whale_1791615604660.jpg")
        },

        # Category 4: AI-generated objects or abstract art
        {
            "category": "object_ai",
            "id": "OBJECT_AI_01",
            "description": "Luxury Skeleton Tourbillon Wristwatch",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_object_watch_1791615637079.jpg")
        },
        {
            "category": "object_ai",
            "id": "OBJECT_AI_02",
            "description": "1960s Red Vintage Sports Car Studio",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_object_vintage_car_1791615683528.jpg")
        },
        {
            "category": "object_ai",
            "id": "OBJECT_AI_03",
            "description": "3D Chromatic Geometric Abstract Sculpture",
            "ground_truth": "AI_SYNTHETIC",
            "path": Path(r"C:\Users\karan\.gemini\antigravity-ide\brain\46069106-7bdc-41c5-bb3d-7919cc79e2d7\ai_abstract_geometric_1791615718049.jpg")
        },

        # Category 5: Real photos baseline
        {
            "category": "real_baseline",
            "id": "REAL_01",
            "description": "COCO Real Street / People (Zidane)",
            "ground_truth": "REAL_AUTHENTIC",
            "path": ROOT_DIR / "backend/tests/fixtures/smoke_test/coco_person_zidane.jpg"
        },
        {
            "category": "real_baseline",
            "id": "REAL_02",
            "description": "COCO Real Urban Bus",
            "ground_truth": "REAL_AUTHENTIC",
            "path": ROOT_DIR / "backend/tests/fixtures/test_bus.jpg/bus.jpg"
        },
        {
            "category": "real_baseline",
            "id": "REAL_03",
            "description": "COCO Real Animals (Domestic Cats)",
            "ground_truth": "REAL_AUTHENTIC",
            "path": ROOT_DIR / "backend/tests/fixtures/smoke_test/coco_cats_39769.jpg"
        }
    ]

    results = []

    for item in samples:
        p = item["path"]
        print(f"\nProcessing [{item['id']}] ({item['category']}): {item['description']}")
        if not p.exists():
            print(f"ERROR: File not found at {p}")
            sys.exit(1)

        with open(p, "rb") as f:
            res = client.post("/api/analyze/image", files={"file": (p.name, f, "image/jpeg")})

        if res.status_code != 200:
            print(f"API Error {res.status_code}: {res.text}")
            sys.exit(1)

        data = res.json()
        assessment = data.get("assessment", {})
        verdict = data.get("classification")
        confidence = assessment.get("confidence_level")
        fused_score = assessment.get("meta_fusion_confidence")
        
        # Extract individual model signals
        global_evidence = assessment.get("global_evidence", {})
        local_evidence = assessment.get("local_evidence", {})
        
        univfd_score = global_evidence.get("synthetic_score")
        trufor_peak = local_evidence.get("peak_local_evidence")
        trufor_override = assessment.get("trufor_safety_override_applied", False)
        
        # Extract GenD score and suppression status from decision factors / explanations
        gend_score = None
        gend_suppressed = False
        gend_suppression_reason = None
        
        for factor in assessment.get("decision_factors", []):
            finding = factor.get("finding", "")
            if "GenD" in factor.get("source", "") or "GenD" in finding:
                if "score:" in finding:
                    try:
                        gend_score = float(finding.split("score:")[1].split()[0])
                    except Exception:
                        pass
                if "suppressed" in finding.lower():
                    gend_suppressed = True
                    gend_suppression_reason = finding

        for exp in assessment.get("explanation", []):
            if "GenD" in exp and "suppress" in exp.lower():
                gend_suppressed = True
                if not gend_suppression_reason:
                    gend_suppression_reason = exp
            if "Evaluated models:" in exp and "GenD (" in exp:
                try:
                    gend_str = exp.split("GenD (")[1].split(")")[0]
                    if "," in gend_str:
                        gend_str = gend_str.split(",")[0]
                    gend_score = float(gend_str)
                except Exception:
                    pass

        warnings = assessment.get("warnings", [])

        # Evaluate correctness
        is_ai = (item["ground_truth"] == "AI_SYNTHETIC")
        if is_ai:
            # For AI images, ideal is LIKELY_MANIPULATED / LIKELY_AI_GENERATED; acceptable is UNKNOWN_SYNTHESIS
            is_correct = verdict in ["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED", "UNKNOWN_SYNTHESIS"]
            is_ideal = verdict in ["LIKELY_MANIPULATED", "LIKELY_AI_GENERATED"]
        else:
            # For Real images, correct is LIKELY_AUTHENTIC
            is_correct = (verdict == "LIKELY_AUTHENTIC")
            is_ideal = is_correct

        print(f"  -> Verdict: {verdict} ({confidence})")
        print(f"  -> Fused: {fused_score}, UniVFD: {univfd_score}, GenD: {gend_score} (Suppressed: {gend_suppressed})")
        print(f"  -> TruFor Peak: {trufor_peak} (Override: {trufor_override})")
        print(f"  -> Result: {'CORRECT' if is_correct else 'INCORRECT'} ({'IDEAL' if is_ideal else 'NON-IDEAL'})")

        results.append({
            "sample_id": item["id"],
            "category": item["category"],
            "description": item["description"],
            "ground_truth": item["ground_truth"],
            "path": str(p),
            "verdict": verdict,
            "confidence": confidence,
            "fused_score": fused_score,
            "univfd_score": univfd_score,
            "gend_score": gend_score,
            "gend_suppressed": gend_suppressed,
            "gend_suppression_reason": gend_suppression_reason,
            "trufor_peak": trufor_peak,
            "trufor_override": trufor_override,
            "warnings": warnings,
            "is_correct": is_correct,
            "is_ideal": is_ideal
        })

    # Summary calculations
    categories = ["face_ai", "landscape_ai", "animal_ai", "object_ai", "real_baseline"]
    cat_summary = {}

    print("\n" + "=" * 75)
    print("CATEGORY ACCURACY BREAKDOWN")
    print("=" * 75)

    for cat in categories:
        cat_items = [r for r in results if r["category"] == cat]
        correct_count = sum(1 for r in cat_items if r["is_correct"])
        acc = correct_count / len(cat_items) if cat_items else 0.0
        cat_summary[cat] = {
            "total": len(cat_items),
            "correct": correct_count,
            "accuracy": acc
        }
        print(f"{cat.upper():16}: {correct_count}/{len(cat_items)} ({acc * 100:.1f}%)")

    nonface_items = [r for r in results if r["category"] in ["landscape_ai", "animal_ai", "object_ai"]]
    nonface_correct = sum(1 for r in nonface_items if r["is_correct"])
    nonface_acc = nonface_correct / len(nonface_items) if nonface_items else 0.0

    print(f"\nOVERALL NON-FACE AI ACCURACY: {nonface_correct}/{len(nonface_items)} ({nonface_acc * 100:.1f}%)")

    # Output detailed JSON
    out_json = {
        "face_ai_accuracy": cat_summary["face_ai"]["accuracy"],
        "landscape_ai_accuracy": cat_summary["landscape_ai"]["accuracy"],
        "animal_ai_accuracy": cat_summary["animal_ai"]["accuracy"],
        "object_ai_accuracy": cat_summary["object_ai"]["accuracy"],
        "real_photo_accuracy": cat_summary["real_baseline"]["accuracy"],
        "nonface_ai_accuracy": nonface_acc,
        "generalizes_to_nonface": (nonface_acc >= 0.70),
        "recommendation": "SHIP" if nonface_acc >= 0.70 else ("FIX" if nonface_acc < 0.50 else "DOCUMENT_LIMITATION"),
        "samples": results
    }

    out_json_path = ROOT_DIR / "phase_55_summary.json"
    with open(out_json_path, "w") as f:
        json.dump(out_json, f, indent=2)

    print(f"\nSaved summary to {out_json_path}")
    return out_json

if __name__ == "__main__":
    run_phase_55_diagnostic()
