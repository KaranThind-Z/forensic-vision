import asyncio
import time
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.services.video_service import VideoService
from app.core.config import settings

REAL_VIDEOS = [
    {"id": "REAL_VID_000", "path": Path("D:/AutoCAD 2022/archive/FaceForensics++_C23/original/000.mp4"), "expected": "LIKELY_AUTHENTIC"},
    {"id": "REAL_VID_001", "path": Path("D:/AutoCAD 2022/archive/FaceForensics++_C23/original/001.mp4"), "expected": "LIKELY_AUTHENTIC"},
    {"id": "REAL_VID_002", "path": Path("D:/AutoCAD 2022/archive/FaceForensics++_C23/original/002.mp4"), "expected": "LIKELY_AUTHENTIC"},
]

FAKE_VIDEOS = [
    {"id": "FAKE_VID_DF_000_003", "path": Path("D:/AutoCAD 2022/archive/FaceForensics++_C23/Deepfakes/000_003.mp4"), "expected": "LIKELY_MANIPULATED"},
    {"id": "FAKE_VID_DF_001_870", "path": Path("D:/AutoCAD 2022/archive/FaceForensics++_C23/Deepfakes/001_870.mp4"), "expected": "LIKELY_MANIPULATED"},
    {"id": "FAKE_VID_FS_002_006", "path": Path("D:/AutoCAD 2022/archive/FaceForensics++_C23/FaceSwap/002_006.mp4"), "expected": "LIKELY_MANIPULATED"},
]

async def test_video(item):
    p = item["path"]
    vid_id = item["id"]
    expected = item["expected"]
    print(f"\n[{vid_id}] Processing {p.name} (Expected: {expected})...")
    
    if not p.exists():
        print(f"ERROR: Video file not found at {p}")
        return None
        
    file_bytes = p.read_bytes()
    t0 = time.time()
    res = await VideoService.process_video_upload(file_bytes, p.name)
    elapsed = time.time() - t0
    
    verdict = res.classification.value if res.classification else "UNKNOWN"
    conf = res.assessment.confidence_level.value if res.assessment and res.assessment.confidence_level else "UNKNOWN"
    fused_score = res.assessment.meta_fusion_confidence if res.assessment else None
    analyzed_frames = res.temporal_forensics.analyzed_frames if res.temporal_forensics else 0
    
    # Check cascade skips
    skipped_frames = 0
    if res.temporal_forensics and res.temporal_forensics.frames:
        for f in res.temporal_forensics.frames:
            if f.local_forensics and f.local_forensics.status == "SKIPPED_FAST_FILTER":
                skipped_frames += 1
                
    passed = (verdict == expected) and (elapsed < 90.0)
    print(f"  -> Time: {elapsed:.2f}s (Threshold: < 90s, Target: < 60s)")
    print(f"  -> Verdict: {verdict} (Expected: {expected})")
    print(f"  -> Confidence: {conf} (Fused Score: {fused_score})")
    print(f"  -> Sampled Frames: {analyzed_frames}, Skipped TruFor: {skipped_frames}")
    print(f"  -> Status: {'PASS' if passed else 'FAIL'}")
    
    return {
        "id": vid_id,
        "name": p.name,
        "expected": expected,
        "verdict": verdict,
        "confidence": conf,
        "fused_score": fused_score,
        "elapsed_sec": round(elapsed, 2),
        "analyzed_frames": analyzed_frames,
        "skipped_trufor_frames": skipped_frames,
        "passed": passed
    }

async def main():
    print("=" * 70)
    print("PHASE 56: VIDEO PROCESSING SPEED & ACCURACY VERIFICATION")
    print(f"Fast Mode: {settings.VIDEO_FAST_MODE}")
    print(f"Cascade Skip Threshold: {settings.VIDEO_CASCADE_TRUFOR_SKIP_THRESHOLD}")
    print("=" * 70)
    
    results = []
    
    print("\n--- 1. Evaluating 3 Real Videos ---")
    for v in REAL_VIDEOS:
        r = await test_video(v)
        if r:
            results.append(r)
            
    print("\n--- 2. Evaluating 3 Deepfake Videos ---")
    for v in FAKE_VIDEOS:
        r = await test_video(v)
        if r:
            results.append(r)
            
    import json
    out_path = ROOT_DIR / "backend/evaluation/results/phase_56_video_benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
        
    print("\n" + "=" * 70)
    all_passed = all(r["passed"] for r in results)
    avg_time = sum(r["elapsed_sec"] for r in results) / len(results) if results else 0.0
    print(f"ALL VIDEOS TESTED: {len(results)}/6")
    print(f"ALL PASSED: {all_passed}")
    print(f"AVERAGE PROCESSING TIME: {avg_time:.2f}s (Target < 60s)")
    print("=" * 70)

if __name__ == "__main__":
    asyncio.run(main())
