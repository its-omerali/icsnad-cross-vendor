"""Duplicate feature vectors in the ICS-NAD rotations and AP on distinct vectors.

This script measures, for the test set of every rotation,

* how many flows repeat a 46-statistic vector that occurs more than once,
* how many distinct vectors carry the benign and the attack flows, per category,
* how many vectors occur with both labels (label-conflicting vectors),
* how many test vectors also occur in the training set of the rotation,

and recomputes the test AP of the eight detectors (seed 0) after collapsing
identical (vector, label) pairs into one example. Every detector is a
deterministic function of the 46 statistics at inference time, so identical
vectors receive identical scores and the collapse is exact.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.duplicate_analysis
Writes results/icsnad/revision/duplicates.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts.icsnad.verify_claims import CATEGORY, DETECTORS, load_scores

CACHE = Path("data/icsnad_cache")
OUT = Path("results/icsnad/revision")
VENDORS = ("ABB", "Schneider", "Siemens")
CATEGORIES = ("Reconnaissance", "DoS/DDoS", "FDI", "MitM")


def load(vendor: str, split: str):
    d = np.load(CACHE / f"{vendor}_{split}.npz", allow_pickle=True)
    meta = pd.read_parquet(CACHE / f"{vendor}_{split}_meta.parquet")
    return d["X"].astype(np.float32), d["y_bin"].astype(int), meta


def vector_ids(*arrays: np.ndarray) -> list[np.ndarray]:
    """Integer id of every row's 46-statistic vector, shared across the arrays."""
    stacked = np.ascontiguousarray(np.vstack(arrays))
    view = stacked.view(np.dtype((np.void, stacked.dtype.itemsize * stacked.shape[1])))
    _, inverse = np.unique(view.ravel(), return_inverse=True)
    out, start = [], 0
    for a in arrays:
        out.append(inverse[start:start + len(a)])
        start += len(a)
    return out


def describe_test(vendor: str) -> dict:
    Xtr, ytr, _ = load(vendor, "train")
    Xte, yte, meta = load(vendor, "test")
    cat = meta["label"].map(CATEGORY).to_numpy()
    vid_tr, vid_te = vector_ids(Xtr, Xte)

    counts = pd.Series(vid_te).value_counts()
    repeated = counts.index[counts > 1]
    is_rep = np.isin(vid_te, repeated)
    frame = pd.DataFrame({"vid": vid_te, "y": yte, "cat": cat})
    labels_per_vid = frame.groupby("vid")["y"].nunique()
    conflict_vids = labels_per_vid.index[labels_per_vid > 1]
    in_conflict = np.isin(vid_te, conflict_vids)

    out = {
        "n_flows": int(len(yte)),
        "n_distinct_vectors": int(counts.size),
        "share_flows_in_repeated_vectors": float(is_rep.mean()),
        "benign": {"flows": int((yte == 0).sum()),
                   "distinct_vectors": int(frame.loc[frame.y == 0, "vid"].nunique()),
                   "share_in_repeated_vectors": float(is_rep[yte == 0].mean())},
        "attack": {"flows": int((yte == 1).sum()),
                   "distinct_vectors": int(frame.loc[frame.y == 1, "vid"].nunique()),
                   "share_in_repeated_vectors": float(is_rep[yte == 1].mean())},
        "label_conflicting_vectors": int(conflict_vids.size),
        "flows_in_label_conflicting_vectors": {
            "benign": int((in_conflict & (yte == 0)).sum()),
            "attack": int((in_conflict & (yte == 1)).sum())},
        "largest_vector": {"flows": int(counts.iloc[0]),
                           "attack_flows": int(frame.loc[frame.vid == counts.index[0], "y"].sum())},
        "per_category": {},
    }
    train_vids = set(vid_tr.tolist())
    train_attack_vids = set(vid_tr[ytr == 1].tolist())
    train_benign_vids = set(vid_tr[ytr == 0].tolist())
    seen = np.array([v in train_vids for v in vid_te])
    seen_attack = np.array([v in train_attack_vids for v in vid_te])
    seen_benign = np.array([v in train_benign_vids for v in vid_te])
    out["seen_in_training"] = {
        "benign_flows_with_benign_match": float(seen_benign[yte == 0].mean()),
        "benign_flows_with_attack_match": float(seen_attack[yte == 0].mean()),
        "attack_flows_with_attack_match": float(seen_attack[yte == 1].mean()),
        "attack_flows_with_benign_match": float(seen_benign[yte == 1].mean()),
        "flows_with_any_match": float(seen.mean()),
    }
    for c in CATEGORIES:
        m = cat == c
        if not m.any():
            continue
        out["per_category"][c] = {
            "flows": int(m.sum()),
            "distinct_vectors": int(frame.loc[m, "vid"].nunique()),
            "attack_flows_with_attack_match_in_training": float(seen_attack[m].mean()),
        }
    return out, vid_te, yte, cat


def distinct_ap(vid: np.ndarray, y: np.ndarray, s: np.ndarray, mask: np.ndarray | None = None) -> float:
    frame = pd.DataFrame({"vid": vid, "y": y, "s": s})
    if mask is not None:
        frame = frame[mask]
    first = frame.drop_duplicates(["vid", "y"])
    return float(average_precision_score(first["y"], first["s"]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for v in VENDORS:
        desc, vid, y, cat = describe_test(v)
        desc["AP"] = {}
        for det in DETECTORS:
            s, y_s = load_scores(v, det)
            assert np.array_equal(y_s, y), (v, det)
            # identical vectors must receive identical scores
            spread = pd.DataFrame({"vid": vid, "s": s}).groupby("vid")["s"].agg(np.ptp).max()
            row = {"all_flows": float(average_precision_score(y, s)),
                   "distinct_vectors": distinct_ap(vid, y, s),
                   "max_score_spread_within_vector": float(spread),
                   "per_category": {}}
            for c in CATEGORIES:
                m = (cat == c) | (cat == "Benign")
                if (cat == c).any():
                    row["per_category"][c] = {
                        "all_flows": float(average_precision_score(y[m], s[m])),
                        "distinct_vectors": distinct_ap(vid, y, s, m)}
            desc["AP"][det] = row
        report[v] = desc
        print(v, json.dumps({k: desc[k] for k in ("n_flows", "n_distinct_vectors",
                                                  "share_flows_in_repeated_vectors",
                                                  "label_conflicting_vectors")}), flush=True)
    (OUT / "duplicates.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
