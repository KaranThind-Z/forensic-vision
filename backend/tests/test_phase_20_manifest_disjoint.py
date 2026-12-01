"""
Test suite for Phase 20 Unused Actor Manifest Disjointness.
Verifies that the 556 samples in phase_20_ffpp_unused_manifest.json:
1. Contain exactly 278 authentic and 278 manipulated samples (1:1 balance).
2. Share zero actor identities with Phase 19 train, val, or test splits.
"""

import json
import os
import re
from pathlib import Path
import pytest

MANIFEST_DIR = Path(__file__).resolve().parent.parent / "evaluation" / "manifests"


def get_actors(e):
    fname = os.path.basename(e.get("file_path", e.get("source_path", "")))
    m = re.match(r"(\d+)(?:_(\d+))?", fname)
    if m:
        a1, a2 = m.group(1), m.group(2)
        return {int(a1)} if a2 is None else {int(a1), int(a2)}
    return set()


def test_phase_20_manifest_integrity_and_balance():
    p20_path = MANIFEST_DIR / "phase_20_ffpp_unused_manifest.json"
    assert p20_path.exists(), f"Phase 20 manifest missing at {p20_path}"

    with open(p20_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries = data["entries"]
    assert len(entries) == 556, f"Expected 556 entries, found {len(entries)}"

    auth = [e for e in entries if e["ground_truth"] == "AUTHENTIC"]
    fake = [e for e in entries if e["ground_truth"] == "MANIPULATED"]

    assert len(auth) == 278, f"Expected 278 authentic entries, found {len(auth)}"
    assert len(fake) == 278, f"Expected 278 manipulated entries, found {len(fake)}"


def test_phase_20_manifest_actor_disjointness():
    with open(MANIFEST_DIR / "phase_19_train.json", "r", encoding="utf-8") as f:
        tr = json.load(f)["entries"]
    with open(MANIFEST_DIR / "phase_19_val.json", "r", encoding="utf-8") as f:
        va = json.load(f)["entries"]
    with open(MANIFEST_DIR / "phase_19_test.json", "r", encoding="utf-8") as f:
        te = json.load(f)["entries"]
    with open(MANIFEST_DIR / "phase_20_ffpp_unused_manifest.json", "r", encoding="utf-8") as f:
        p20 = json.load(f)["entries"]

    train_actors = set()
    for e in tr: train_actors.update(get_actors(e))

    val_actors = set()
    for e in va: val_actors.update(get_actors(e))

    test_actors = set()
    for e in te: test_actors.update(get_actors(e))

    p20_actors = set()
    for e in p20: p20_actors.update(get_actors(e))

    assert len(p20_actors) == 278, f"Expected 278 unique actors, found {len(p20_actors)}"

    # Strict disjointness assertions
    assert p20_actors.isdisjoint(train_actors), f"Overlap between Phase 20 and Phase 19 train actors: {p20_actors & train_actors}"
    assert p20_actors.isdisjoint(val_actors), f"Overlap between Phase 20 and Phase 19 val actors: {p20_actors & val_actors}"
    assert p20_actors.isdisjoint(test_actors), f"Overlap between Phase 20 and Phase 19 test actors: {p20_actors & test_actors}"
