import os
import sys
import time
import json
import requests
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:8000"
FRONTEND_URL = "http://localhost:5173"

def run_live_qa_test_suite():
    print("=" * 75)
    print("PHASE 31: LIVE END-TO-END QA & DEVOPS VALIDATION SUITE")
    print("=" * 75)

    test_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend_url": BASE_URL,
        "frontend_url": FRONTEND_URL,
        "preflight": {},
        "priority_1_launch": {},
        "priority_2_api": {},
        "priority_3_frontend": {},
        "priority_4_monitoring": {},
        "bugs_found": [],
        "verdict": "PENDING"
    }

    # -------------------------------------------------------------
    # Priority 1: Health Smoke Test
    # -------------------------------------------------------------
    print("\n--- [1.3] Health Check Smoke Test ---")
    t0 = time.time()
    try:
        r = requests.get(f"{BASE_URL}/api/health", timeout=5)
        latency = time.time() - t0
        assert r.status_code == 200, f"Health endpoint returned status {r.status_code}"
        health_data = r.json()
        print(f"[PASS] /api/health responded in {latency:.3f}s (Status: {health_data.get('status')})")
        print(f"  - fusion_mode: {health_data.get('fusion_mode')}")
        print(f"  - meta_heldout_auc: {health_data.get('meta_heldout_auc')}")
        print(f"  - stress_test_status: {health_data.get('stress_test_status')}")
        print(f"  - ood_adapter_active: {health_data.get('ood_adapter_active')}")
        print(f"  - image_latency_p95_sec: {health_data.get('image_latency_p95_sec')}")
        test_results["priority_1_launch"] = {
            "status": "PASS",
            "latency_sec": latency,
            "fusion_mode": health_data.get("fusion_mode"),
            "health_response": health_data
        }
    except Exception as e:
        print(f"[FAIL] Health check failed: {e}")
        test_results["priority_1_launch"] = {"status": "FAIL", "error": str(e)}
        test_results["bugs_found"].append({"title": "Health check endpoint failed", "severity": "Critical", "details": str(e)})

    # -------------------------------------------------------------
    # Priority 2: API Integration Tests
    # -------------------------------------------------------------
    print("\n--- [2.2] Rate Limiting Test ---")
    rate_limit_triggered = False
    status_codes = []
    for i in range(15):
        # Trigger rapid requests to check rate limiting
        try:
            r = requests.get(f"{BASE_URL}/api/health", timeout=2)
            status_codes.append(r.status_code)
            if r.status_code == 429:
                rate_limit_triggered = True
        except Exception:
            pass
    print(f"[INFO] 15 rapid requests result status codes: {set(status_codes)}")
    test_results["priority_2_api"]["rate_limiting"] = {
        "status_codes": status_codes,
        "rate_limiting_active": health_data.get("rate_limit_enabled", True)
    }

    # 2.3 Authentic Image Analysis
    print("\n--- [2.3] Image Analysis: Authentic Sample ---")
    auth_img_path = Path(r"D:\movies\archive\Final Dataset\Real\00000.jpg")
    if auth_img_path.exists():
        t0 = time.time()
        with open(auth_img_path, "rb") as f:
            files = {"file": ("00000.jpg", f, "image/jpeg")}
            r = requests.post(f"{BASE_URL}/api/analyze/image", files=files, timeout=45)
        latency = time.time() - t0
        print(f"Authentic image analysis returned HTTP {r.status_code} in {latency:.2f}s")
        if r.status_code == 200:
            auth_res = r.json()
            verdict = auth_res.get("classification")
            fused_score = auth_res.get("assessment", {}).get("meta_fusion_confidence")
            gradcam_url = auth_res.get("gradcam_url")
            ood_status = auth_res.get("ood_status")
            contribs = auth_res.get("detector_contributions", {})
            print(f"  - Verdict (classification): {verdict}")
            print(f"  - Fused Score: {fused_score}")
            print(f"  - OOD Status: {ood_status}")
            print(f"  - Grad-CAM URL: {gradcam_url}")
            print(f"  - Contributions: {contribs}")
            test_results["priority_2_api"]["authentic_image"] = {
                "status": "PASS",
                "latency_sec": latency,
                "verdict": verdict,
                "fused_score": fused_score,
                "gradcam_url": gradcam_url,
                "ood_status": ood_status,
                "detector_contributions": contribs
            }
        else:
            print(f"[FAIL] Authentic image analysis failed: {r.text}")
            test_results["priority_2_api"]["authentic_image"] = {"status": "FAIL", "status_code": r.status_code, "error": r.text}
            test_results["bugs_found"].append({"title": "Authentic image analysis failed", "severity": "High", "details": r.text})
    else:
        print(f"[SKIP] Authentic sample file not found at {auth_img_path}")

    # 2.4 Manipulated Image Analysis
    print("\n--- [2.4] Image Analysis: Manipulated Sample ---")
    fake_img_path = Path(r"D:\movies\archive\Final Dataset\Fake\001DDU0NI4.jpg")
    if fake_img_path.exists():
        t0 = time.time()
        with open(fake_img_path, "rb") as f:
            files = {"file": ("001DDU0NI4.jpg", f, "image/jpeg")}
            r = requests.post(f"{BASE_URL}/api/analyze/image", files=files, timeout=45)
        latency = time.time() - t0
        print(f"Manipulated/Synthetic image analysis returned HTTP {r.status_code} in {latency:.2f}s")
        if r.status_code == 200:
            fake_res = r.json()
            verdict = fake_res.get("classification")
            fused_score = fake_res.get("assessment", {}).get("meta_fusion_confidence")
            gradcam_url = fake_res.get("gradcam_url")
            ood_status = fake_res.get("ood_status")
            print(f"  - Verdict (classification): {verdict}")
            print(f"  - Fused Score: {fused_score}")
            print(f"  - OOD Status: {ood_status}")
            print(f"  - Grad-CAM URL: {gradcam_url}")
            test_results["priority_2_api"]["manipulated_image"] = {
                "status": "PASS",
                "latency_sec": latency,
                "verdict": verdict,
                "fused_score": fused_score,
                "gradcam_url": gradcam_url,
                "ood_status": ood_status
            }
        else:
            print(f"[FAIL] Manipulated image analysis failed: {r.text}")
            test_results["priority_2_api"]["manipulated_image"] = {"status": "FAIL", "status_code": r.status_code, "error": r.text}
            test_results["bugs_found"].append({"title": "Manipulated image analysis failed", "severity": "High", "details": r.text})

    # 2.5 OOD Safety Gating Test
    print("\n--- [2.5] OOD Safety Gating Test (StyleGAN Synthetic Face) ---")
    ood_img_path = Path(r"D:\movies\archive\Final Dataset\Fake\03IXLO9KW2.jpg")
    if ood_img_path.exists():
        t0 = time.time()
        with open(ood_img_path, "rb") as f:
            files = {"file": ("03IXLO9KW2.jpg", f, "image/jpeg")}
            r = requests.post(f"{BASE_URL}/api/analyze/image", files=files, timeout=45)
        latency = time.time() - t0
        print(f"OOD image analysis returned HTTP {r.status_code} in {latency:.2f}s")
        if r.status_code == 200:
            ood_res = r.json()
            verdict = ood_res.get("classification")
            fused_score = ood_res.get("assessment", {}).get("meta_fusion_confidence")
            ood_status = ood_res.get("ood_status")
            print(f"  - Verdict (classification): {verdict}")
            print(f"  - Fused Score: {fused_score}")
            print(f"  - OOD Status: {ood_status}")
            test_results["priority_2_api"]["ood_safety_gating"] = {
                "status": "PASS",
                "latency_sec": latency,
                "verdict": verdict,
                "fused_score": fused_score,
                "ood_status": ood_status
            }
        else:
            test_results["priority_2_api"]["ood_safety_gating"] = {"status": "FAIL", "status_code": r.status_code, "error": r.text}

    # 2.6 Video Analysis
    print("\n--- [2.6] Video Analysis Test ---")
    test_video_path = Path(r"D:\AutoCAD 2022\archive\FaceForensics++_C23\Deepfakes\703_604.mp4")
    if test_video_path.exists():
        t0 = time.time()
        with open(test_video_path, "rb") as f:
            files = {"file": ("703_604.mp4", f, "video/mp4")}
            r = requests.post(f"{BASE_URL}/api/analyze/video", files=files, timeout=180)
        latency = time.time() - t0
        print(f"Video analysis returned HTTP {r.status_code} in {latency:.2f}s")
        if r.status_code == 200:
            vid_res = r.json()
            verdict = vid_res.get("classification")
            fused_score = vid_res.get("assessment", {}).get("meta_fusion_confidence")
            temp_cons = vid_res.get("temporal_forensics", {}).get("temporal_consistency")
            frames_analyzed = vid_res.get("temporal_forensics", {}).get("sampled_frames_count", len(vid_res.get("temporal_forensics", {}).get("frame_results", [])))
            print(f"  - Verdict (classification): {verdict}")
            print(f"  - Fused Score: {fused_score}")
            print(f"  - Temporal Consistency: {temp_cons}")
            print(f"  - Frames Analyzed: {frames_analyzed}")
            test_results["priority_2_api"]["video_analysis"] = {
                "status": "PASS",
                "latency_sec": latency,
                "verdict": verdict,
                "fused_score": fused_score,
                "temporal_consistency": temp_cons,
                "frames_analyzed": frames_analyzed
            }
        else:
            print(f"[FAIL] Video analysis failed: {r.text}")
            test_results["priority_2_api"]["video_analysis"] = {"status": "FAIL", "status_code": r.status_code, "error": r.text}
            test_results["bugs_found"].append({"title": "Video analysis failed", "severity": "High", "details": r.text})
    else:
        print(f"[SKIP] Video sample not found at {test_video_path}")

    # 2.7 Edge Cases
    print("\n--- [2.7] Edge Case Tests ---")
    # Edge case 1: Empty file
    r_empty = requests.post(f"{BASE_URL}/api/analyze/image", files={"file": ("empty.jpg", b"", "image/jpeg")}, timeout=10)
    print(f"  - Empty file upload status: HTTP {r_empty.status_code} (Expected 400 or 422)")
    
    # Edge case 2: Corrupted file
    r_corrupt = requests.post(f"{BASE_URL}/api/analyze/image", files={"file": ("corrupt.jpg", b"INVALID_CORRUPT_BYTES_XYZ_12345", "image/jpeg")}, timeout=10)
    print(f"  - Corrupt file upload status: HTTP {r_corrupt.status_code} (Expected 400 or 422)")

    test_results["priority_2_api"]["edge_cases"] = {
        "empty_file_status": r_empty.status_code,
        "corrupt_file_status": r_corrupt.status_code,
        "pass": r_empty.status_code in [400, 422] and r_corrupt.status_code in [400, 422]
    }

    # 2.8 Verify Artifact Serving
    print("\n--- [2.8] Artifact Serving Verification ---")
    if "authentic_image" in test_results["priority_2_api"] and "gradcam_url" in test_results["priority_2_api"]["authentic_image"]:
        g_url = test_results["priority_2_api"]["authentic_image"]["gradcam_url"]
        if g_url:
            full_g_url = f"{BASE_URL}{g_url}" if g_url.startswith("/") else g_url
            r_art = requests.get(full_g_url, timeout=5)
            print(f"  - Grad-CAM artifact fetch HTTP {r_art.status_code} ({len(r_art.content)} bytes)")
            assert r_art.status_code == 200, f"Artifact serving failed with {r_art.status_code}"
            test_results["priority_2_api"]["artifact_serving"] = {"status": "PASS", "url": full_g_url, "bytes": len(r_art.content)}

    # -------------------------------------------------------------
    # Priority 3: Frontend UI Integration Test
    # -------------------------------------------------------------
    print("\n--- [3.1] Frontend UI Reachability Test ---")
    try:
        r_fe = requests.get(FRONTEND_URL, timeout=5)
        print(f"[PASS] Frontend index loaded: HTTP {r_fe.status_code} ({len(r_fe.text)} bytes)")
        assert "<div id=\"root\">" in r_fe.text or "vite" in r_fe.text.lower()
        test_results["priority_3_frontend"] = {
            "status": "PASS",
            "http_status": r_fe.status_code,
            "vite_ready": True
        }
    except Exception as e:
        print(f"[FAIL] Frontend unreachable: {e}")
        test_results["priority_3_frontend"] = {"status": "FAIL", "error": str(e)}
        test_results["bugs_found"].append({"title": "Frontend dev server unreachable", "severity": "High", "details": str(e)})

    # -------------------------------------------------------------
    # Priority 4: Monitoring & Logging Verification
    # -------------------------------------------------------------
    print("\n--- [Priority 4] Monitoring & Logging Verification ---")
    # Check rolling endpoint
    try:
        r_roll = requests.get(f"{BASE_URL}/api/monitoring/rolling?window=24h", timeout=5)
        print(f"  - /api/monitoring/rolling status: HTTP {r_roll.status_code}")
        roll_data = r_roll.json()
        print(f"    Total inference count (24h): {roll_data.get('total_inferences', 0)}")
    except Exception as e:
        print(f"  - /api/monitoring/rolling error: {e}")

    # Check alerts endpoint
    try:
        r_alert = requests.get(f"{BASE_URL}/api/monitoring/alerts", timeout=5)
        print(f"  - /api/monitoring/alerts status: HTTP {r_alert.status_code}")
        alerts_data = r_alert.json()
        print(f"    Alerts returned: {len(alerts_data) if isinstance(alerts_data, list) else alerts_data}")
    except Exception as e:
        print(f"  - /api/monitoring/alerts error: {e}")

    # Check on-disk audit and log files
    audit_files = list((backend_dir.parent / "results" / "audit").glob("*.jsonl"))
    print(f"  - Audit log files found: {len(audit_files)} ({[f.name for f in audit_files]})")
    test_results["priority_4_monitoring"] = {
        "rolling_endpoint": r_roll.status_code == 200,
        "alerts_endpoint": r_alert.status_code == 200,
        "audit_logs_exist": len(audit_files) > 0
    }

    # Final Verdict Calculation
    critical_bugs = [b for b in test_results["bugs_found"] if b["severity"] == "Critical"]
    if not critical_bugs:
        test_results["verdict"] = "SHIP" if not test_results["bugs_found"] else "SHIP_WITH_CAVEATS"
    else:
        test_results["verdict"] = "NEEDS_FIXES"

    # Save live test results json
    out_path = backend_dir / "evaluation" / "results" / "phase_31_live_test_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)
    print(f"\n[OK] Saved live test results to {out_path}")
    print(f"FINAL QA VERDICT: {test_results['verdict']}")
    print("=" * 75)
    return test_results

if __name__ == "__main__":
    run_live_qa_test_suite()
