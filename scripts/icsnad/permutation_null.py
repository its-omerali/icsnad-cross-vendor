"""Null distribution for the shuffled-label leakage audit.

run_leakage.py trains a smaller random forest (100 trees, depth 12) once on
permuted training labels (ABB held out, permutation seed 42) and obtains a test
AP of 0.300 against an attack share of 0.203. A single run cannot show whether
0.300 is unusual. This script repeats the audit with the random forest of the
main table and 20 permutations, and also draws two reference distributions that
need no training:

* flow-level null: an independent uniform score for every test flow;
* vector-level null: one uniform score per distinct 46-statistic vector, shared
  by all flows with that vector. This is the null that applies to any detector
  that is a function of the 46 statistics, because such a detector must give
  identical vectors identical scores.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.permutation_null --rotation ABB --permutations 20
Writes results/icsnad/revision/permutation_null_<vendor>.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from scripts.icsnad.duplicate_analysis import load, vector_ids

LEAK = Path("results/icsnad/leakage_audit.json")   # written by run_leakage.py

OUT = Path("results/icsnad/revision")


def summary(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std()),
            "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5)),
            "min": float(v.min()), "max": float(v.max()), "values": v.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation", default="ABB")
    parser.add_argument("--permutations", type=int, default=20)
    parser.add_argument("--random-draws", type=int, default=2000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    Xtr, ytr, _ = load(args.rotation, "train")
    Xte, yte, _ = load(args.rotation, "test")
    (vid,) = vector_ids(Xte)
    rng = np.random.default_rng(0)

    flow_null = [average_precision_score(yte, rng.random(len(yte))) for _ in range(args.random_draws)]
    vector_null = []
    for _ in range(args.random_draws):
        r = rng.random(vid.max() + 1)
        vector_null.append(average_precision_score(yte, r[vid]))

    permuted, seconds = [], []
    for k in range(args.permutations):
        y_perm = np.random.default_rng(1000 + k).permutation(ytr)
        rf = RandomForestClassifier(n_estimators=200, max_depth=24, min_samples_leaf=5,
                                    class_weight="balanced", n_jobs=1, random_state=0)
        t0 = time.time()
        rf.fit(Xtr, y_perm)
        seconds.append(time.time() - t0)
        ap = float(average_precision_score(yte, rf.predict_proba(Xte)[:, 1]))
        permuted.append(ap)
        print(f"{args.rotation} permutation {k}: AP {ap:.4f} ({seconds[-1]:.0f} s)", flush=True)

    report = {
        "rotation": args.rotation, "attack_share": float(yte.mean()),
        "n_test": int(len(yte)), "n_distinct_test_vectors": int(vid.max() + 1),
        "single_permutation_AP": (json.loads(LEAK.read_text())["shuffled_AP"]
                                  if args.rotation == "ABB" and LEAK.exists() else None),
        "flow_level_null": summary(flow_null),
        "vector_level_null": summary(vector_null),
        "permuted_label_random_forest": summary(permuted),
        "fit_seconds_mean": float(np.mean(seconds)),
    }
    (OUT / f"permutation_null_{args.rotation}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
