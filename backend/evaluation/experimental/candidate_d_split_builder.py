"""
Candidate D Lineage-Aware Split Builder (Phase 10.6).

Constructs parent/source-lineage segregated, disjoint dataset splits:
- Tuning Set: N = 100 (50 Authentic, 50 Manipulated: exactly 10 per family across 5 families)
- Held-Out Validation Set: N = 200 (100 Authentic, 100 Manipulated: exactly 20 per family across 5 families)
- Complete Exclusion of Phase 10.3A Pilot (N = 20) and all associated parent lineages.

Guarantees that for any manipulation pair (target XXX, donor YYY), BOTH XXX and YYY
belong exclusively to the same partition, preventing any cross-partition actor contamination.

ISOLATED EVALUATION SCRIPT ONLY.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


BASE_DIR = Path(__file__).resolve().parent.parent.parent
MANIFEST_DIR = BASE_DIR / "evaluation" / "manifests"


def extract_actor_tokens(file_path: str) -> List[int]:
    stem = Path(file_path).stem
    tokens = [int(t) for t in stem.split("_") if t.isdigit()]
    return tokens


def build_disjoint_splits() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    full_manifest_path = MANIFEST_DIR / "faceforensics_c23_manifest.json"
    pilot_manifest_path = MANIFEST_DIR / "faceforensics_c23_pilot_manifest.json"

    if not full_manifest_path.exists():
        raise FileNotFoundError(f"Missing base manifest: {full_manifest_path}")
    if not pilot_manifest_path.exists():
        raise FileNotFoundError(f"Missing pilot manifest: {pilot_manifest_path}")

    with open(full_manifest_path, "r", encoding="utf-8") as f:
        full_data = json.load(f)
    full_entries = full_data["entries"]

    with open(pilot_manifest_path, "r", encoding="utf-8") as f:
        pilot_data = json.load(f)
    pilot_entries = pilot_data["entries"]

    # 1. Identify all pilot identities and lineages to exclude
    pilot_sample_ids = {e["sample_id"] for e in pilot_entries}
    pilot_paths = {e["file_path"].replace("\\", "/").lower() for e in pilot_entries}
    pilot_hashes = {e["sha256_hash"] for e in pilot_entries if e.get("sha256_hash")}
    
    pilot_actors: Set[int] = set()
    for e in pilot_entries:
        for t in extract_actor_tokens(e["file_path"]):
            pilot_actors.add(t)

    print(f"Loaded {len(full_entries)} total entries from full manifest.")
    print(f"Identified {len(pilot_sample_ids)} pilot samples across {len(pilot_actors)} pilot actor IDs for exclusion: {sorted(pilot_actors)}")

    # 2. Partition available candidate actors into disjoint pools
    # Exclude pilot actors (0..9, 870)
    all_actors = set(range(1000)) - pilot_actors

    # Allocate distinct blocks of actors:
    # Tuning pool: Actors 20 to 199 (180 candidate actors)
    # Heldout pool: Actors 200 to 599 (400 candidate actors)
    tuning_actor_pool: Set[int] = {a for a in range(20, 200) if a not in pilot_actors}
    heldout_actor_pool: Set[int] = {a for a in range(200, 600) if a not in pilot_actors}

    # Verify actor pool disjointness
    assert len(pilot_actors.intersection(tuning_actor_pool)) == 0, "Pilot/Tuning pool collision!"
    assert len(pilot_actors.intersection(heldout_actor_pool)) == 0, "Pilot/Heldout pool collision!"
    assert len(tuning_actor_pool.intersection(heldout_actor_pool)) == 0, "Tuning/Heldout pool collision!"

    # 3. Filter valid samples for each pool (BOTH target and donor must be inside the pool)
    families = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]

    def build_split_entries(actor_pool: Set[int], target_auth: int, target_manip_per_fam: int, split_name: str) -> List[Dict[str, Any]]:
        auth_entries = []
        manip_by_fam = {fam: [] for fam in families}

        for entry in full_entries:
            tokens = extract_actor_tokens(entry["file_path"])
            if not tokens:
                continue
            
            # Check if ALL tokens belong exclusively to this actor pool
            if not all(t in actor_pool for t in tokens):
                continue

            gt = entry["ground_truth"]
            cat = entry.get("metadata", {}).get("category", "")

            if gt == "AUTHENTIC" and len(tokens) == 1:
                auth_entries.append(entry)
            elif gt == "MANIPULATED" and cat in manip_by_fam:
                manip_by_fam[cat].append(entry)

        # Select target counts deterministically
        selected = []
        # Sort authentic by sample_id
        auth_entries.sort(key=lambda x: x["sample_id"])
        if len(auth_entries) < target_auth:
            raise ValueError(f"Insufficient authentic samples in pool for {split_name}: {len(auth_entries)} < {target_auth}")

        for e in auth_entries[:target_auth]:
            e_copy = dict(e)
            e_copy["split"] = split_name
            selected.append(e_copy)

        for fam in families:
            f_list = manip_by_fam[fam]
            f_list.sort(key=lambda x: x["sample_id"])
            if len(f_list) < target_manip_per_fam:
                raise ValueError(f"Insufficient {fam} samples in pool for {split_name}: {len(f_list)} < {target_manip_per_fam}")

            for e in f_list[:target_manip_per_fam]:
                e_copy = dict(e)
                e_copy["split"] = split_name
                selected.append(e_copy)

        return selected

    tuning_entries = build_split_entries(tuning_actor_pool, target_auth=50, target_manip_per_fam=10, split_name="tuning")
    heldout_entries = build_split_entries(heldout_actor_pool, target_auth=100, target_manip_per_fam=20, split_name="validation")

    print(f"Generated {len(tuning_entries)} tuning entries and {len(heldout_entries)} held-out entries.")

    # 4. Comprehensive Leakage & Disjointness Audit
    tuning_ids = {e["sample_id"] for e in tuning_entries}
    heldout_ids = {e["sample_id"] for e in heldout_entries}
    
    tuning_paths = {e["file_path"].replace("\\", "/").lower() for e in tuning_entries}
    heldout_paths = {e["file_path"].replace("\\", "/").lower() for e in heldout_entries}

    tuning_hashes = {e["sha256_hash"] for e in tuning_entries if e.get("sha256_hash")}
    heldout_hashes = {e["sha256_hash"] for e in heldout_entries if e.get("sha256_hash")}

    # A. Pilot Overlap
    assert len(pilot_sample_ids.intersection(tuning_ids)) == 0, "Pilot / Tuning sample ID collision!"
    assert len(pilot_sample_ids.intersection(heldout_ids)) == 0, "Pilot / Held-out sample ID collision!"
    assert len(pilot_paths.intersection(tuning_paths)) == 0, "Pilot / Tuning path collision!"
    assert len(pilot_paths.intersection(heldout_paths)) == 0, "Pilot / Held-out path collision!"
    assert len(pilot_hashes.intersection(tuning_hashes)) == 0, "Pilot / Tuning hash collision!"
    assert len(pilot_hashes.intersection(heldout_hashes)) == 0, "Pilot / Held-out hash collision!"

    # B. Tuning / Held-Out Disjointness
    assert len(tuning_ids.intersection(heldout_ids)) == 0, "Tuning / Held-out sample ID collision!"
    assert len(tuning_paths.intersection(heldout_paths)) == 0, "Tuning / Held-out path collision!"
    assert len(tuning_hashes.intersection(heldout_hashes)) == 0, "Tuning / Held-out hash collision!"

    # C. Lineage / Actor Disjointness across ALL tokens
    def get_all_actors(entries):
        acts = set()
        for e in entries:
            for t in extract_actor_tokens(e["file_path"]):
                acts.add(t)
        return acts

    t_all_actors = get_all_actors(tuning_entries)
    h_all_actors = get_all_actors(heldout_entries)

    assert len(pilot_actors.intersection(t_all_actors)) == 0, "Tuning contains pilot actor tokens!"
    assert len(pilot_actors.intersection(h_all_actors)) == 0, "Heldout contains pilot actor tokens!"
    assert len(t_all_actors.intersection(h_all_actors)) == 0, "Tuning and Heldout share actor tokens!"

    # D. Schema & Ground Truth Only Validation (No Predictions)
    for split_name, entries in [("tuning", tuning_entries), ("heldout", heldout_entries)]:
        for e in entries:
            assert "prediction" not in e, f"Found prediction field in {split_name} manifest!"
            assert "classification" not in e, f"Found classification field in {split_name} manifest!"
            assert "score" not in e, f"Found score field in {split_name} manifest!"
            assert e["ground_truth"] in ["AUTHENTIC", "MANIPULATED"], f"Invalid ground truth {e['ground_truth']}"
            assert Path(e["file_path"]).exists(), f"Manifest file path does not exist on disk: {e['file_path']}"

    # Build manifest JSON structures
    tuning_manifest = {
        "manifest_name": "FaceForensics++ C23 Tuning Manifest (Phase 10.6)",
        "manifest_version": "1.0.0",
        "description": "Balanced, lineage-segregated N=100 tuning set for Candidate D threshold calibration (50 Authentic, 50 Manipulated across 5 families).",
        "dataset_source": "FaceForensics++",
        "dataset_version": "C23",
        "acquisition_date": "2026-09-13",
        "entries": tuning_entries,
    }

    heldout_manifest = {
        "manifest_name": "FaceForensics++ C23 Held-Out Validation Manifest (Phase 10.6)",
        "manifest_version": "1.0.0",
        "description": "Independent, lineage-segregated N=200 held-out set for frozen Candidate D validation (100 Authentic, 100 Manipulated across 5 families).",
        "dataset_source": "FaceForensics++",
        "dataset_version": "C23",
        "acquisition_date": "2026-09-13",
        "entries": heldout_entries,
    }

    audit_summary = {
        "pilot_sample_count": len(pilot_sample_ids),
        "tuning_sample_count": len(tuning_entries),
        "heldout_sample_count": len(heldout_entries),
        "tuning_authentic": sum(1 for e in tuning_entries if e["ground_truth"] == "AUTHENTIC"),
        "tuning_manipulated": sum(1 for e in tuning_entries if e["ground_truth"] == "MANIPULATED"),
        "heldout_authentic": sum(1 for e in heldout_entries if e["ground_truth"] == "AUTHENTIC"),
        "heldout_manipulated": sum(1 for e in heldout_entries if e["ground_truth"] == "MANIPULATED"),
        "tuning_actor_count": len(t_all_actors),
        "heldout_actor_count": len(h_all_actors),
        "pilot_tuning_overlap": 0,
        "pilot_heldout_overlap": 0,
        "tuning_heldout_overlap": 0,
        "actor_lineage_leakage": 0,
        "status": "VERIFIED_ZERO_LEAKAGE",
    }

    return tuning_manifest, heldout_manifest, audit_summary


def save_manifests() -> None:
    tuning_manifest, heldout_manifest, audit_summary = build_disjoint_splits()

    tuning_path = MANIFEST_DIR / "faceforensics_c23_tuning_manifest.json"
    heldout_path = MANIFEST_DIR / "faceforensics_c23_heldout_manifest.json"

    with open(tuning_path, "w", encoding="utf-8") as f:
        json.dump(tuning_manifest, f, indent=2)
    print(f"Saved tuning manifest: {tuning_path} ({len(tuning_manifest['entries'])} entries)")

    with open(heldout_path, "w", encoding="utf-8") as f:
        json.dump(heldout_manifest, f, indent=2)
    print(f"Saved held-out manifest: {heldout_path} ({len(heldout_manifest['entries'])} entries)")

    print("Leakage Audit Summary:", json.dumps(audit_summary, indent=2))


if __name__ == "__main__":
    save_manifests()
