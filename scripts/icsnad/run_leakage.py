"""Record the leakage audit numbers to results/icsnad/leakage_audit.json."""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from src.icsnad.data import load_catalogue, assign_cross_vendor, CrossVendorConfig
from scripts.icsnad.run_benchmark import load_split_cached


def main():
    cat = load_catalogue("data/ics_nad/Dataset")
    parts = assign_cross_vendor(cat, CrossVendorConfig(held_out="ABB"))
    X_tr, y_tr, _, _ = load_split_cached(parts["train"], "ABB_train")
    X_te, y_te, _, _ = load_split_cached(parts["test"], "ABB_test")
    rng = np.random.default_rng(42)
    y_shuf = rng.permutation(y_tr)
    rf_shuf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=1, random_state=0)
    rf_shuf.fit(X_tr, y_shuf)
    scores_shuf = rf_shuf.predict_proba(X_te)[:, 1]
    rf_real = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=1, random_state=0)
    rf_real.fit(X_tr, y_tr)
    scores_real = rf_real.predict_proba(X_te)[:, 1]
    report = {
        "held_out": "ABB",
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "baseline_AP": float(y_te.mean()),
        "shuffled_AP": float(average_precision_score(y_te, scores_shuf)),
        "real_AP": float(average_precision_score(y_te, scores_real)),
    }
    print(json.dumps(report, indent=1))
    out = Path("results/icsnad/leakage_audit.json")
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
