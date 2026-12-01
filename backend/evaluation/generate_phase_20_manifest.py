"""
Phase 20: Build FaceForensics++ Unused Actor Manifest (Option 2: 556 samples).

Selects 278 unused actors with all 5 manipulation families available.
Samples:
- 278 authentic videos (1 per actor: original/{actor}.mp4)
- 278 manipulated videos (1 per actor, cycling across Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures)
Total: 556 samples (278 authentic, 278 manipulated). 1:1 balance.

Asserts 100% actor disjointness against Phase 19 train, val, and test splits.
"""

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

FFPP_BASE = Path(r"D:\AutoCAD 2022\archive\FaceForensics++_C23")
MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"
FAMILIES = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]


def get_actors(e):
    fname = os.path.basename(e.get("file_path", e.get("source_path", "")))
    m = re.match(r"(\d+)(?:_(\d+))?", fname)
    if m:
        a1, a2 = m.group(1), m.group(2)
        return {int(a1)} if a2 is None else {int(a1), int(a2)}
    return set()


def main():
    print("=== Phase 20: Building FF++ Unused Actor Manifest ===")

    # 1. Load Phase 19 actor sets
    with open(MANIFEST_DIR / "phase_19_train.json", "r", encoding="utf-8") as f:
        tr = json.load(f)["entries"]
    with open(MANIFEST_DIR / "phase_19_val.json", "r", encoding="utf-8") as f:
        va = json.load(f)["entries"]
    with open(MANIFEST_DIR / "phase_19_test.json", "r", encoding="utf-8") as f:
        te = json.load(f)["entries"]

    train_actors = set()
    for e in tr:
        train_actors.update(get_actors(e))

    val_actors = set()
    for e in va:
        val_actors.update(get_actors(e))

    test_actors = set()
    for e in te:
        test_actors.update(get_actors(e))

    all_phase_19_actors = train_actors | val_actors | test_actors
    print(f"Phase 19 used actors: {len(all_phase_19_actors)} (Train: {len(train_actors)}, Val: {len(val_actors)}, Test: {len(test_actors)})")

    # 2. Enumerate original actors on disk
    orig_dir = FFPP_BASE / "original"
    orig_files = [f for f in os.listdir(orig_dir) if f.endswith(".mp4")]
    all_orig_actors = {int(os.path.splitext(f)[0]) for f in orig_files if os.path.splitext(f)[0].isdigit()}
    unused_actors = sorted(list(all_orig_actors - all_phase_19_actors))
    print(f"Total original actors on disk: {len(all_orig_actors)}")
    print(f"Total unused actors: {len(unused_actors)}")

    # 3. Find candidates with all 5 families
    actor_fakes = defaultdict(lambda: defaultdict(list))
    for fam in FAMILIES:
        fam_dir = FFPP_BASE / fam
        for v in os.listdir(fam_dir):
            if not v.endswith(".mp4"):
                continue
            parts = os.path.splitext(v)[0].split("_")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                a1, a2 = int(parts[0]), int(parts[1])
                if a1 in unused_actors and a2 in unused_actors:
                    actor_fakes[a1][fam].append((v, a2))

    actors_with_all_5 = [a for a in unused_actors if len(actor_fakes[a]) == 5]
    print(f"Actors with all 5 families available: {len(actors_with_all_5)}")

    if len(actors_with_all_5) < 278:
        raise ValueError(f"Insufficient actors with all 5 families: {len(actors_with_all_5)} < 278")

    selected_actors = actors_with_all_5[:278]

    # 4. Construct Authentic Entries (278 samples)
    auth_entries = []
    for actor_id in selected_actors:
        fname = f"{actor_id:03d}.mp4"
        fpath = str(orig_dir / fname).replace("\\", "/")
        sample_id = f"FFPP_C23_UNUSED_ORIG_{actor_id:03d}"
        auth_entries.append({
            "sample_id": sample_id,
            "video_id": sample_id,
            "actor_id": f"{actor_id:03d}",
            "label": 0,
            "ground_truth": "AUTHENTIC",
            "manipulation_family": "Camera_Original",
            "source_path": fpath,
            "file_path": fpath,
            "media_type": "video"
        })

    # 5. Construct Manipulated Entries (278 samples, cycling families)
    fake_entries = []
    family_cycle = FAMILIES * (len(selected_actors) // len(FAMILIES) + 1)
    used_fake_files = set()

    for idx, actor_id in enumerate(selected_actors):
        target_fam = family_cycle[idx]
        candidates = actor_fakes[actor_id][target_fam]
        # Pick the first candidate file not yet used
        picked_file, donor_id = None, None
        for c_file, d_id in candidates:
            if c_file not in used_fake_files:
                picked_file, donor_id = c_file, d_id
                used_fake_files.add(c_file)
                break
        if picked_file is None:
            # Fallback to first candidate if all were somehow taken
            picked_file, donor_id = candidates[0]

        fpath = str(FFPP_BASE / target_fam / picked_file).replace("\\", "/")
        sample_id = f"FFPP_C23_UNUSED_{target_fam.upper()}_{actor_id:03d}_{donor_id:03d}"
        fake_entries.append({
            "sample_id": sample_id,
            "video_id": sample_id,
            "actor_id": f"{actor_id:03d}",
            "donor_actor_id": f"{donor_id:03d}",
            "label": 1,
            "ground_truth": "MANIPULATED",
            "manipulation_family": target_fam,
            "source_path": fpath,
            "file_path": fpath,
            "media_type": "video"
        })

    all_entries = auth_entries + fake_entries
    print(f"\nManifest built: {len(all_entries)} total entries ({len(auth_entries)} authentic, {len(fake_entries)} manipulated).")

    family_counts = Counter(e["manipulation_family"] for e in all_entries)
    print("Family breakdown:")
    for fam, cnt in family_counts.items():
        print(f"  {fam:<20}: {cnt}")

    # 6. Priority 1.2 Disjointness Verification
    manifest_actors = set()
    for e in all_entries:
        manifest_actors.update(get_actors(e))

    print(f"\nTotal unique actors in Phase 20 unused manifest: {len(manifest_actors)}")

    overlap_train = manifest_actors & train_actors
    overlap_val = manifest_actors & val_actors
    overlap_test = manifest_actors & test_actors

    print(f"Overlap with Phase 19 Train actors: {len(overlap_train)}")
    print(f"Overlap with Phase 19 Val actors  : {len(overlap_val)}")
    print(f"Overlap with Phase 19 Test actors : {len(overlap_test)}")

    assert len(overlap_train) == 0, f"HALT: Overlap with Phase 19 train actors: {overlap_train}"
    assert len(overlap_val) == 0, f"HALT: Overlap with Phase 19 val actors: {overlap_val}"
    assert len(overlap_test) == 0, f"HALT: Overlap with Phase 19 test actors: {overlap_test}"

    print("[PASS] 100% Actor-Disjointness verified against all Phase 19 splits!")

    # 7. Save to backend/evaluation/manifests/phase_20_ffpp_unused_manifest.json
    out_manifest = {
        "manifest_name": "Phase 20 FF++ C23 Unused Actor Calibration Partition",
        "split": "train_unused",
        "entries_count": len(all_entries),
        "actors_count": len(manifest_actors),
        "entries": all_entries
    }

    out_path = MANIFEST_DIR / "phase_20_ffpp_unused_manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_manifest, f, indent=2)

    print(f"[OK] Saved manifest to: {out_path}")


if __name__ == "__main__":
    main()
