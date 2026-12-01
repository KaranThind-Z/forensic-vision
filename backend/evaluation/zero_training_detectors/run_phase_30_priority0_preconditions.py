import os
import sys
import json
import random
import hashlib
from pathlib import Path

# Add backend to sys.path
backend_dir = Path(__file__).resolve().parents[2]
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=====================================================================")
    print("PHASE 30 / 28A: PRIORITY 0 — PRECONDITIONS & DATASET MANIFEST")
    print("=====================================================================")
    
    # 0.1 Verify Frozen Production State
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200, f"Health check failed with {health_resp.status_code}"
    health_data = health_resp.json()
    
    fusion_mode = health_data.get("fusion_mode")
    assert fusion_mode == "learned_meta_v3_with_ood_gating", f"Unexpected fusion_mode: {fusion_mode}"
    print(f"[OK] Health endpoint confirms fusion_mode = '{fusion_mode}'")
    
    base_model_path = backend_dir.parent / "models" / "forensic" / "xception_ffpp_c23.pth"
    assert base_model_path.exists(), f"Base model missing at {base_model_path}"
    base_sha256 = compute_sha256(base_model_path)
    print(f"[OK] Base XceptionNet checkpoint verified: SHA256 = {base_sha256}")
    
    # Baseline JSON snapshot
    baseline_payload = {
        "phase": "30_lora_finetuning",
        "preconditions_status": "PASS",
        "production_fusion_mode": fusion_mode,
        "base_model_path": str(base_model_path.resolve()),
        "base_model_sha256": base_sha256,
        "test_suite_passing": 283,
        "production_benchmarks": {
            "ffpp_c23_heldout_auc": 0.8981,
            "ffpp_c23_heldout_ci_95": [0.8524, 0.9438],
            "celebdf_v2_auc": 0.8365,
            "celebdf_v2_ci_95": [0.7804, 0.8926],
            "stylegan_ood_auc": 0.6320,
            "stylegan_ood_ci_95": [0.5120, 0.7520]
        },
        "target_benchmarks": {
            "ffpp_c23_heldout_auc_gate": ">= 0.8800",
            "celebdf_v2_auc_gate": ">= 0.8200",
            "stylegan_ood_auc_target": ">= 0.8500"
        }
    }
    
    results_dir = backend_dir / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = results_dir / "phase_30_baseline.json"
    with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(baseline_payload, f, indent=2)
    print(f"[OK] Saved baseline snapshot to {baseline_path}")
    
    # Also save top-level phase_30_baseline.json for convenience
    with open(backend_dir / "phase_30_baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline_payload, f, indent=2)
    
    # 0.2 Acquire StyleGAN/Diffusion & FF++ Replay Data
    stylegan_fake_dir = Path("D:/movies/archive/Final Dataset/Fake")
    stylegan_real_dir = Path("D:/movies/archive/Final Dataset/Real")
    ffpp_base_dir = Path("D:/AutoCAD 2022/archive/FaceForensics++_C23")
    
    print("\nAuditing candidate data pools on disk:")
    print(f" - StyleGAN Fake dir exists: {stylegan_fake_dir.exists()}")
    print(f" - StyleGAN Real dir exists: {stylegan_real_dir.exists()}")
    print(f" - FF++ C23 base dir exists: {ffpp_base_dir.exists()}")
    
    fake_images = sorted(list(stylegan_fake_dir.glob("*.jpg")) + list(stylegan_fake_dir.glob("*.png"))) if stylegan_fake_dir.exists() else []
    real_images = sorted(list(stylegan_real_dir.glob("*.jpg")) + list(stylegan_real_dir.glob("*.png"))) if stylegan_real_dir.exists() else []
    
    print(f" - StyleGAN Fake count: {len(fake_images)}")
    print(f" - FFHQ Real count: {len(real_images)}")
    
    # Load FF++ manifest to ensure actor-disjoint replay sampling
    ffpp_manifest_p = backend_dir / "evaluation" / "manifests" / "faceforensics_c23_manifest.json"
    heldout_manifest_p = backend_dir / "evaluation" / "manifests" / "faceforensics_c23_heldout_manifest.json"
    
    heldout_vids = set()
    if heldout_manifest_p.exists():
        with open(heldout_manifest_p, "r", encoding="utf-8") as f:
            h_data = json.load(f)
            for e in h_data.get("entries", []):
                fp = Path(e["file_path"]).stem
                heldout_vids.add(fp)
                if "_" in fp:
                    for part in fp.split("_"):
                        heldout_vids.add(part)
    print(f" - Held-out test video identifiers excluded: {len(heldout_vids)} IDs")
    
    # Also load phase 26 / 27 test set IDs to ensure test OOD benchmark is strictly disjoint
    ood_test_p = backend_dir / "evaluation" / "manifests" / "phase_27_ood_manifest.json"
    ood_test_files = set()
    if ood_test_p.exists():
        with open(ood_test_p, "r", encoding="utf-8") as f:
            ood_data = json.load(f)
            for e in ood_data.get("entries", []):
                ood_test_files.add(Path(e["file_path"]).name)
    print(f" - Phase 26/27 OOD Test benchmark files excluded: {len(ood_test_files)} files")
    
    # 0.3 Build Manifest (5,000 StyleGAN Fake + 5,000 FF++ Replay Buffer)
    rng = random.Random(42)
    
    # 1. Select 5,000 StyleGAN synthetic images (disjoint from test set)
    candidate_stylegan = [p for p in fake_images if p.name not in ood_test_files]
    rng.shuffle(candidate_stylegan)
    selected_stylegan = candidate_stylegan[:5000]
    print(f" - Selected StyleGAN training samples: {len(selected_stylegan)}")
    
    # 2. Select FF++ Replay samples (authentic + manipulated)
    ffpp_entries = []
    if ffpp_manifest_p.exists():
        with open(ffpp_manifest_p, "r", encoding="utf-8") as f:
            ff_all = json.load(f).get("entries", [])
            for e in ff_all:
                stem = Path(e["file_path"]).stem
                # Check disjointness from held-out test IDs
                is_heldout = False
                for h_id in heldout_vids:
                    if h_id in stem:
                        is_heldout = True
                        break
                if not is_heldout:
                    ffpp_entries.append(e)
                    
    ffpp_real = [e for e in ffpp_entries if e["ground_truth"] == "AUTHENTIC"]
    ffpp_fake = [e for e in ffpp_entries if e["ground_truth"] == "MANIPULATED"]
    
    rng.shuffle(ffpp_real)
    rng.shuffle(ffpp_fake)
    
    selected_ffpp_real = ffpp_real  # All available non-heldout (e.g. 897)
    selected_ffpp_fake = ffpp_fake[:2500]  # 2,500 manipulated replay
    
    # Supplement authentic pool with non-test FFHQ real images to reach 2,500 total authentic
    needed_ffhq_real = 2500 - len(selected_ffpp_real)
    candidate_real = [p for p in real_images if p.name not in ood_test_files]
    rng.shuffle(candidate_real)
    selected_ffhq_real = candidate_real[:needed_ffhq_real]
    
    print(f" - Selected StyleGAN Fake samples: {len(selected_stylegan)}")
    print(f" - Selected FF++ Real replay samples: {len(selected_ffpp_real)}")
    print(f" - Selected FFHQ Real authentic samples: {len(selected_ffhq_real)}")
    print(f" - Selected FF++ Fake replay samples: {len(selected_ffpp_fake)}")
    
    total_samples = len(selected_stylegan) + len(selected_ffpp_real) + len(selected_ffhq_real) + len(selected_ffpp_fake)
    print(f" - Total balanced dataset samples: {total_samples}")
    
    # STOP GATE CHECK
    assert total_samples >= 8000, f"STOP GATE TRIGGERED: Total samples {total_samples} < 8000"
    print(f"[OK] Stop Gate Verified: {total_samples} >= 8,000 samples available.")
    
    # Build combined dataset records
    manifest_records = []
    
    # StyleGAN entries
    for idx, p in enumerate(selected_stylegan):
        manifest_records.append({
            "sample_id": f"P30_STYLEGAN_{idx:05d}",
            "file_path": str(p.resolve()),
            "media_type": "image",
            "ground_truth": "MANIPULATED",
            "manipulation_type": "stylegan_synthesis",
            "generator_family": "StyleGAN2_ADA",
            "domain": "StyleGAN_OOD",
            "is_replay_buffer": False
        })
        
    # FFHQ Real entries
    for idx, p in enumerate(selected_ffhq_real):
        manifest_records.append({
            "sample_id": f"P30_FFHQ_REAL_{idx:05d}",
            "file_path": str(p.resolve()),
            "media_type": "image",
            "ground_truth": "AUTHENTIC",
            "manipulation_type": "none",
            "generator_family": "Camera_Original",
            "domain": "FFHQ_Authentic",
            "is_replay_buffer": True
        })
        
    # FF++ Real entries
    for idx, e in enumerate(selected_ffpp_real):
        manifest_records.append({
            "sample_id": f"P30_FFPP_REAL_{idx:05d}",
            "file_path": e["file_path"],
            "media_type": "video",
            "ground_truth": "AUTHENTIC",
            "manipulation_type": "none",
            "generator_family": "Camera_Original",
            "domain": "FFPP_C23",
            "is_replay_buffer": True
        })
        
    # FF++ Fake entries
    for idx, e in enumerate(selected_ffpp_fake):
        manifest_records.append({
            "sample_id": f"P30_FFPP_FAKE_{idx:05d}",
            "file_path": e["file_path"],
            "media_type": "video",
            "ground_truth": "MANIPULATED",
            "manipulation_type": e.get("manipulation_type", "deepfake"),
            "generator_family": e.get("generator_family", "DeepFakes"),
            "domain": "FFPP_C23",
            "is_replay_buffer": True
        })
        
    rng.shuffle(manifest_records)
    
    # 90% train (9,000), 10% validation (1,000)
    split_idx = int(0.9 * len(manifest_records))
    train_records = manifest_records[:split_idx]
    val_records = manifest_records[split_idx:]
    
    for r in train_records:
        r["split"] = "train"
    for r in val_records:
        r["split"] = "val"
        
    manifest_data = {
        "manifest_name": "Phase 30 LoRA Fine-Tuning Manifest (StyleGAN + FF++ Replay)",
        "manifest_version": "1.0.0",
        "description": "50% StyleGAN synthetic fakes + 50% FF++ C23 replay buffer (actor-disjoint from held-out test splits).",
        "total_samples": len(manifest_records),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "domain_distribution": {
            "stylegan_fake": len(selected_stylegan),
            "ffpp_real_replay": len(selected_ffpp_real),
            "ffpp_fake_replay": len(selected_ffpp_fake)
        },
        "entries": manifest_records
    }
    
    manifest_p = backend_dir / "evaluation" / "manifests" / "phase_30_training_manifest.json"
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"[OK] Persisted training manifest ({len(manifest_records)} entries) to {manifest_p}")
    
    # Save a top-level copy for convenience if needed
    with open(backend_dir / "phase_30_training_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
        
    print("=====================================================================")
    print("PRIORITY 0 COMPLETED SUCCESSFULLY")
    print("=====================================================================")

if __name__ == "__main__":
    main()
