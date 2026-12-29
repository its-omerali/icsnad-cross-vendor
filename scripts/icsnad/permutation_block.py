"""Why the shuffled-label audit varies so much when ABB is held out.

Most ABB benign test flows have a receive-side TCP window (rWinTCP) above the
largest value in the training data. Such flows reach the same leaves in every
tree, so a forest trained on permuted labels gives them almost the same score.
This script retrains two of the permuted forests of permutation_null.py (the
runs with the highest and the lowest test AP) and records the score of that
block of benign flows relative to the attack flows.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.permutation_block
Writes results/icsnad/revision/permutation_block_ABB.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from scripts.icsnad.duplicate_analysis import load
from src.icsnad.data import NUMERIC_FEATURES

OUT = Path("results/icsnad/revision")


def main() -> None:
    i = NUMERIC_FEATURES.index("rWinTCP")
    Xtr, ytr, _ = load("ABB", "train")
    Xte, yte, _ = load("ABB", "test")
    limit = float(Xtr[:, i].max())
    shifted = (Xte[:, i] > limit) & (yte == 0)
    null = json.loads((OUT / "permutation_null_ABB.json").read_text())
    values = null["permuted_label_random_forest"]["values"]
    runs = {"highest": int(np.argmax(values)), "lowest": int(np.argmin(values))}
    report = {"training_max_rWinTCP": limit,
              "benign_test_flows": int((yte == 0).sum()),
              "benign_test_flows_above_training_max": int(shifted.sum()),
              "attack_test_flows_above_training_max": int(((Xte[:, i] > limit) & (yte == 1)).sum()),
              "runs": {}}
    for name, k in runs.items():
        y_perm = np.random.default_rng(1000 + k).permutation(ytr)
        rf = RandomForestClassifier(n_estimators=200, max_depth=24, min_samples_leaf=5,
                                    class_weight="balanced", n_jobs=1, random_state=0)
        s = rf.fit(Xtr, y_perm).predict_proba(Xte)[:, 1]
        block = s[shifted]
        report["runs"][name] = {
            "permutation": k, "test_AP": float(average_precision_score(yte, s)),
            "block_median": float(np.median(block)),
            "block_iqr": float(np.percentile(block, 75) - np.percentile(block, 25)),
            "attack_median": float(np.median(s[yte == 1])),
            "share_attack_above_block_median": float((s[yte == 1] > np.median(block)).mean()),
        }
        print(name, report["runs"][name], flush=True)
    (OUT / "permutation_block_ABB.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
