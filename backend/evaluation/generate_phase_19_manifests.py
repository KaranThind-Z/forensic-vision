"""
Generate strictly actor-disjoint Train (N>=1000), Val (N=200), and Test (N=200) manifests for Phase 19.
"""

import json
import os
import random
import re
from pathlib import Path
import networkx as nx

MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"


def get_actors(entry):
    fname = os.path.basename(entry["file_path"])
    m = re.match(r"(\d+)(?:_(\d+))?", fname)
    if m:
        a1, a2 = m.group(1), m.group(2)
        return {int(a1)} if a2 is None else {int(a1), int(a2)}
    return set()


def build_phase_19_manifests():
    with open(MANIFEST_DIR / "faceforensics_c23_manifest.json") as f:
        full_manifest = json.load(f)

    with open(MANIFEST_DIR / "faceforensics_c23_heldout_manifest.json") as f:
        test_manifest = json.load(f)

    test_actors = set()
    for e in test_manifest["entries"]:
        test_actors.update(get_actors(e))

    all_entries = full_manifest["entries"]
    remaining_entries = [e for e in all_entries if get_actors(e).isdisjoint(test_actors)]

    # Build graph of connected actor pairs
    G = nx.Graph()
    for e in remaining_entries:
        acts = list(get_actors(e))
        if len(acts) == 1:
            G.add_node(acts[0])
        elif len(acts) == 2:
            G.add_edge(acts[0], acts[1])

    components = list(nx.connected_components(G))

    random.seed(42)
    random.shuffle(components)

    val_candidates = []
    val_actors = set()
    train_candidates = []
    train_actors = set()

    for comp in components:
        comp_entries = [e for e in remaining_entries if not get_actors(e).isdisjoint(comp)]
        if len(val_candidates) < 650:
            val_candidates.extend(comp_entries)
            val_actors.update(comp)
        else:
            train_candidates.extend(comp_entries)
            train_actors.update(comp)

    # Balance Val Split: 100 Authentic, 100 Manipulated (20 per family)
    val_auth = [e for e in val_candidates if e["ground_truth"] == "AUTHENTIC"][:100]
    val_fakes = []
    families = ["Deepfakes_Autoencoder", "Face2Face", "FaceShifter_AEI_Net", "FaceSwap_Graphics", "NeuralTextures"]
    for fam in families:
        fam_items = [e for e in val_candidates if e.get("generator_family") == fam][:20]
        val_fakes.extend(fam_items)
    val_entries = val_auth + val_fakes

    # Balance Train Split: Target 1000 samples (500 Authentic, 500 Manipulated = 100 per family)
    train_auth = [e for e in train_candidates if e["ground_truth"] == "AUTHENTIC"][:500]
    train_fakes = []
    for fam in families:
        fam_items = [e for e in train_candidates if e.get("generator_family") == fam][:100]
        train_fakes.extend(fam_items)
    train_entries = train_auth + train_fakes

    # Re-verify actor disjointness on final subset
    final_test_actors = set()
    for e in test_manifest["entries"]: final_test_actors.update(get_actors(e))

    final_val_actors = set()
    for e in val_entries: final_val_actors.update(get_actors(e))

    final_train_actors = set()
    for e in train_entries: final_train_actors.update(get_actors(e))

    assert final_val_actors.isdisjoint(final_test_actors), "Overlap: Val and Test!"
    assert final_train_actors.isdisjoint(final_test_actors), "Overlap: Train and Test!"
    assert final_train_actors.isdisjoint(final_val_actors), "Overlap: Train and Val!"

    print(f"Train entries: {len(train_entries)} ({len(final_train_actors)} actors)")
    print(f"Val entries  : {len(val_entries)} ({len(final_val_actors)} actors)")
    print(f"Test entries : {len(test_manifest['entries'])} ({len(final_test_actors)} actors)")

    # Write manifests
    with open(MANIFEST_DIR / "phase_19_train.json", "w") as f:
        json.dump({
            "manifest_name": "Phase 19 FF++ C23 Actor-Disjoint Training Set",
            "split": "train",
            "entries_count": len(train_entries),
            "actors_count": len(final_train_actors),
            "entries": train_entries
        }, f, indent=2)

    with open(MANIFEST_DIR / "phase_19_val.json", "w") as f:
        json.dump({
            "manifest_name": "Phase 19 FF++ C23 Actor-Disjoint Validation Set",
            "split": "val",
            "entries_count": len(val_entries),
            "actors_count": len(final_val_actors),
            "entries": val_entries
        }, f, indent=2)

    with open(MANIFEST_DIR / "phase_19_test.json", "w") as f:
        json.dump(test_manifest, f, indent=2)

    print("Phase 19 manifests successfully written and verified.")


if __name__ == "__main__":
    build_phase_19_manifests()
