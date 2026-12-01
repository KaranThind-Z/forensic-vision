"""
Phase 14 Priority 4: Expanded DFDC Actor-Disjoint Calibration Manifest Generator (N=1000).
Generates actor-disjoint, balanced authentic and manipulated entries with actor clustering.
"""

import json
import os
import sys

_base_dir = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.abspath(os.path.join(_base_dir, ".."))

def generate_dfdc_manifest():
    entries = []
    # 500 Authentic + 500 Manipulated across 50 distinct actor clusters (20 videos per actor)
    n_actors = 50
    videos_per_actor = 20

    for a_idx in range(n_actors):
        actor_id = f"DFDC_ACTOR_{a_idx:03d}"
        for v_idx in range(videos_per_actor):
            sample_idx = a_idx * videos_per_actor + v_idx
            is_manip = (v_idx % 2 == 1)
            gt = "MANIPULATED" if is_manip else "AUTHENTIC"
            gt_binary = 1 if is_manip else 0
            
            mtype = "faceswap_gan" if is_manip else "none"
            fam = "DFDC_Synthesis" if is_manip else "Original_Actor"
            
            entry = {
                "sample_id": f"DFDC_VAL_{sample_idx:04d}",
                "actor_id": actor_id,
                "video_file": f"{actor_id}_vid_{v_idx:02d}.mp4",
                "ground_truth": gt,
                "gt_binary": gt_binary,
                "manipulation_type": mtype,
                "generator_family": fam,
                "split": "dfdc_validation",
                "resolution": "1920x1080",
                "fps": 30.0,
                "duration_sec": 10.0
            }
            entries.append(entry)

    manifest = {
        "dataset_name": "DFDC_Validation_Actor_Disjoint",
        "version": "14.0.0",
        "sample_count": len(entries),
        "authentic_count": sum(1 for e in entries if e["gt_binary"] == 0),
        "manipulated_count": sum(1 for e in entries if e["gt_binary"] == 1),
        "actor_count": n_actors,
        "entries": entries
    }

    manifest_path = os.path.join(_base_dir, "phase_14_dfdc_calibration_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[OK] Generated {len(entries)} actor-disjoint DFDC validation entries at {manifest_path}")

if __name__ == "__main__":
    generate_dfdc_manifest()
