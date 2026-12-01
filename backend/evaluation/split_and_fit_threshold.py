"""
Phase 42 Calibration/Test Split Builder and Threshold Fitter.
Actor-disjoint split on FFPP, stratified across all other domains.
- Calibration: N=200
- Test: N=300
"""

import json
import os
import random
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, roc_auc_score


def main():
    manifest_path = "backend/evaluation/manifests/phase_41_diagnostic_manifest.json"
    scores_path = "backend/evaluation/results/phase_41_diagnostic_scores.csv"

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    scores_df = pd.read_csv(scores_path)
    sample_to_score = scores_df.set_index("sample_id").to_dict("index")

    entries = manifest["entries"]
    ffpp = [e for e in entries if e["domain"] == "FFPP_Heldout"]
    df40 = [e for e in entries if e["domain"] == "DF40_Modern_AI"]
    stylegan = [e for e in entries if e["domain"] == "StyleGAN_OOD"]
    realworld = [e for e in entries if e["domain"] == "RealWorld_Photos"]
    social = [e for e in entries if e["domain"] == "SocialMedia_Compressed"]

    def get_actors(e):
        sm = e.get("source_media", "")
        if sm:
            base = os.path.basename(sm).split(".")[0]
            return base.split("_")
        sid = e["sample_id"]
        parts = sid.split("_")
        return [p for p in parts if p.isdigit() and len(p) == 3]

    G = nx.Graph()
    for e in ffpp:
        acts = get_actors(e)
        e["actors"] = acts
        if len(acts) == 2:
            G.add_edge(acts[0], acts[1])
        elif len(acts) == 1:
            G.add_node(acts[0])

    components = list(nx.connected_components(G))
    comp_entries = []
    for c in components:
        c_set = set(c)
        ents = [e for e in ffpp if any(a in c_set for a in e["actors"])]
        auth = sum(1 for e in ents if e["ground_truth"] == "AUTHENTIC")
        fake = sum(1 for e in ents if e["ground_truth"] == "MANIPULATED")
        comp_entries.append((c_set, ents, auth, fake))

    # Deterministic subset search for exactly 100 FFPP entries (60 auth, 40 fake)
    random.seed(42)
    best_subset = None
    for trial in range(10000):
        sample = []
        tot = 0
        shuffled = comp_entries.copy()
        random.shuffle(shuffled)
        for c, ents, a, f in shuffled:
            if tot + len(ents) <= 100:
                sample.append((c, ents, a, f))
                tot += len(ents)
            if tot == 100:
                break
        if tot == 100:
            tot_auth = sum(a for _, _, a, _ in sample)
            if tot_auth == 60:
                best_subset = sample
                break

    cal_ffpp = []
    for _, ents, _, _ in best_subset:
        cal_ffpp.extend(ents)
    cal_ffpp_ids = set(e["sample_id"] for e in cal_ffpp)
    test_ffpp = [e for e in ffpp if e["sample_id"] not in cal_ffpp_ids]

    def split_domain(domain_entries, n_cal, seed=42):
        rng = random.Random(seed)
        auth = [e for e in domain_entries if e["ground_truth"] == "AUTHENTIC"]
        fake = [e for e in domain_entries if e["ground_truth"] == "MANIPULATED"]
        rng.shuffle(auth)
        rng.shuffle(fake)
        n_auth_cal = int(round(len(auth) * (n_cal / len(domain_entries))))
        n_fake_cal = n_cal - n_auth_cal
        cal = auth[:n_auth_cal] + fake[:n_fake_cal]
        test = auth[n_auth_cal:] + fake[n_fake_cal:]
        return cal, test

    cal_df40, test_df40 = split_domain(df40, 40, seed=42)
    cal_style, test_style = split_domain(stylegan, 20, seed=42)
    cal_rw, test_rw = split_domain(realworld, 20, seed=42)
    cal_soc, test_soc = split_domain(social, 20, seed=42)

    calibration_entries = cal_ffpp + cal_df40 + cal_style + cal_rw + cal_soc
    test_entries = test_ffpp + test_df40 + test_style + test_rw + test_soc

    # Save manifests
    cal_manifest = {
        "manifest_name": "Phase 42 Calibration Manifest (Actor-Disjoint)",
        "version": "1.0.0",
        "total_samples": len(calibration_entries),
        "entries": calibration_entries
    }
    test_manifest = {
        "manifest_name": "Phase 42 Test Manifest (Actor-Disjoint Held-Out)",
        "version": "1.0.0",
        "total_samples": len(test_entries),
        "entries": test_entries
    }

    cal_path = "backend/evaluation/manifests/phase_42_calibration_manifest.json"
    test_path = "backend/evaluation/manifests/phase_42_test_manifest.json"

    with open(cal_path, "w") as f:
        json.dump(cal_manifest, f, indent=2)
    with open(test_path, "w") as f:
        json.dump(test_manifest, f, indent=2)

    print(f"Saved calibration manifest (N={len(calibration_entries)}) -> {cal_path}")
    print(f"Saved test manifest (N={len(test_entries)}) -> {test_path}")

    # Extract calibration scores
    cal_y = np.array([e["label"] for e in calibration_entries])
    cal_fused = np.array([
        (sample_to_score[e["sample_id"]]["univfd_score"] + sample_to_score[e["sample_id"]]["gend_score"]) / 2.0
        for e in calibration_entries
    ])

    # Fit threshold on calibration to maximize F1 subject to FPR <= 0.10
    best_thresh = 0.5
    best_f1 = -1.0
    best_fpr = 1.0
    best_acc = 0.0

    for t in np.linspace(0.10, 0.60, 5001):
        preds = (cal_fused >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(cal_y, preds).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        if fpr <= 0.10:
            f1 = f1_score(cal_y, preds, zero_division=0)
            acc = accuracy_score(cal_y, preds)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = t
                best_fpr = fpr
                best_acc = acc

    cal_auc = roc_auc_score(cal_y, cal_fused)

    print("\n" + "="*50)
    print("PHASE 42 THRESHOLD FITTING ON CALIBRATION SPLIT")
    print("="*50)
    print(f"Calibration Samples (N): {len(calibration_entries)}")
    print(f"Fitted Threshold: {best_thresh:.4f}")
    print(f"Calibration F1 Score: {best_f1:.4f}")
    print(f"Calibration FPR: {best_fpr:.4f} ({best_fpr*100:.2f}%)")
    print(f"Calibration Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"Calibration ROC-AUC: {cal_auc:.4f}")

    # Evaluate on held-out test split
    test_y = np.array([e["label"] for e in test_entries])
    test_fused = np.array([
        (sample_to_score[e["sample_id"]]["univfd_score"] + sample_to_score[e["sample_id"]]["gend_score"]) / 2.0
        for e in test_entries
    ])

    test_preds = (test_fused >= best_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_y, test_preds).ravel()
    test_fpr = fp / (fp + tn)
    test_f1 = f1_score(test_y, test_preds)
    test_acc = accuracy_score(test_y, test_preds)
    test_auc = roc_auc_score(test_y, test_fused)

    rw_test_idx = [i for i, e in enumerate(test_entries) if e["domain"] == "RealWorld_Photos"]
    rw_preds = test_preds[rw_test_idx]
    rw_fp = (rw_preds == 1).sum()
    rw_fpr = rw_fp / len(rw_test_idx)

    print("\n" + "="*50)
    print("PHASE 42 HELD-OUT TEST SPLIT EVALUATION (ACTOR-DISJOINT)")
    print("="*50)
    print(f"Test Samples (N): {len(test_entries)}")
    print(f"Test Threshold: {best_thresh:.4f}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Test F1 Score: {test_f1:.4f}")
    print(f"Test Overall FPR: {test_fpr:.4f} ({test_fpr*100:.2f}%) [FP={fp}, TN={tn}]")
    print(f"Test ROC-AUC: {test_auc:.4f}")
    print(f"Test Real-World FPR: {rw_fpr:.4f} ({rw_fp}/{len(rw_test_idx)} = {rw_fpr*100:.1f}%)")
    print("="*50)

    # Save summary dictionary
    results = {
        "fitted_threshold": round(float(best_thresh), 4),
        "calibration": {
            "n_samples": len(calibration_entries),
            "f1": round(float(best_f1), 4),
            "fpr": round(float(best_fpr), 4),
            "accuracy": round(float(best_acc), 4),
            "roc_auc": round(float(cal_auc), 4),
        },
        "heldout_test": {
            "n_samples": len(test_entries),
            "threshold": round(float(best_thresh), 4),
            "accuracy": round(float(test_acc), 4),
            "f1": round(float(test_f1), 4),
            "overall_fpr": round(float(test_fpr), 4),
            "roc_auc": round(float(test_auc), 4),
            "real_world_fpr": round(float(rw_fpr), 4),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
        }
    }
    with open("backend/evaluation/results/phase_42_split_fit_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    main()
