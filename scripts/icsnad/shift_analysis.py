"""How far the test flows of each rotation lie from the training flows.


Usage:
    PYTHONPATH=. python -m scripts.icsnad.shift_analysis
Writes results/icsnad/revision/shift.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from scripts.icsnad.duplicate_analysis import load, vector_ids

OUT = Path("results/icsnad/revision")
VENDORS = ("ABB", "Schneider", "Siemens")
SAMPLE = 3000


def main() -> None:
    report = {}
    rng = np.random.default_rng(0)
    for v in VENDORS:
        Xtr, ytr, _ = load(v, "train")
        Xte, yte, _ = load(v, "test")
        vid_tr, vid_te = vector_ids(Xtr, Xte)
        any_tr = set(vid_tr.tolist())
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        nn = NearestNeighbors(n_neighbors=1).fit(Ztr)
        row = {}
        for name, label in (("benign", 0), ("attack", 1)):
            idx = np.where(yte == label)[0]
            pick = rng.choice(idx, size=min(SAMPLE, idx.size), replace=False)
            dist, _ = nn.kneighbors(Zte[pick])
            d = dist.ravel()
            row[name] = {
                "flows": int(idx.size),
                "share_vector_in_training": float(np.mean([t in any_tr for t in vid_te[idx]])),
                "nn_distance_median": float(np.median(d)),
                "nn_distance_q1": float(np.percentile(d, 25)),
                "nn_distance_q3": float(np.percentile(d, 75)),
                "share_nn_distance_zero": float(np.mean(d == 0)),
                "sample": int(pick.size),
            }
        report[v] = row
        print(v, json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shift.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
