import requests
import json
import sys
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
img_path = ROOT_DIR / "uploads" / "images" / "d78e46d450784b7aa7c4f8e92e67ca90_02_07__walking_and_outside_surprised__1VMZUH1W_frame_000330.jpg"
url = "http://127.0.0.1:8000/api/analyze/image"

print(f"Testing street scene deepfake: {img_path}")

try:
    with open(img_path, "rb") as f:
        files = {"file": ("street_deepfake.jpg", f, "image/jpeg")}
        res = requests.post(url, files=files, timeout=5)
except Exception:
    # Direct FastAPI TestClient execution if uvicorn is not running
    sys.path.insert(0, str(ROOT_DIR / "backend"))
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    with open(img_path, "rb") as f:
        res = client.post("/api/analyze/image", files={"file": ("street_deepfake.jpg", f, "image/jpeg")})

print(f"Status: {res.status_code}")
if res.status_code != 200:
    print(res.text)
    sys.exit(1)

data = res.json()
print("Classification:", data.get("classification"))
print("Assessment Verdict:", data.get("assessment", {}).get("final_assessment"))
print("Confidence Level:", data.get("assessment", {}).get("confidence_level"))
print("TruFor Safety Override Applied (root):", data.get("trufor_safety_override_applied"))
print("TruFor Safety Override Applied (assessment):", data.get("assessment", {}).get("trufor_safety_override_applied"))
print("Detector Contributions:", data.get("detector_contributions"))

print("\n--- Decision Factors ---")
for df in data.get("assessment", {}).get("decision_factors", []):
    print(f"[{df.get('source')}] {df.get('finding')} ({df.get('influence')})")

print("\n--- Warnings ---")
for w in data.get("assessment", {}).get("warnings", []):
    print("WARN:", w)

assert data.get("classification") == "LIKELY_MANIPULATED", f"Expected LIKELY_MANIPULATED, got {data.get('classification')}"
assert data.get("assessment", {}).get("final_assessment") == "LIKELY_MANIPULATED"
assert data.get("assessment", {}).get("confidence_level") == "MEDIUM"
assert data.get("trufor_safety_override_applied") is True
assert data.get("assessment", {}).get("trufor_safety_override_applied") is True
assert any("TruFor Forensic Override" in df.get("source", "") for df in data.get("assessment", {}).get("decision_factors", []))
assert data.get("detector_contributions", {}).get("gend", 0.0) > 0.0, "GenD was completely suppressed"
print("\n>>> PRIORITY 5 VERIFICATION SUCCESSFUL! <<<")
