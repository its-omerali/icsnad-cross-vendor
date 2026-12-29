"""Uniform optimiser and tuner study for the ICS-NAD cross-vendor.

The same design is applied to all three leave-one-vendor-out rotations:

1. Optimiser study. The MLP (hidden widths 128 and 64) and the dense
   autoencoder (46-32-46, trained on benign flows only) are trained with
   the three scikit-learn solvers (SGD, Adam, L-BFGS) at five initial
   learning rates (1e-4, 3e-4, 1e-3, 3e-3, 1e-2): fifteen configurations
   per model and rotation, seed 0, at most 40 epochs, batch size 256,
   early stopping on 10 % of the training data for SGD and Adam.
   scikit-learn ignores the learning rate when the solver is L-BFGS.

2. Tuner study. Random forest is tuned by grid search and by random
   sampling at the same budget of 27 trials. The grid is
   {100, 200, 400} trees x depth {8, 16, 24} x minimum leaf size
   {1, 5, 20}. The random sampler draws 27 configurations (seed 0) from
   {50, 100, 200, 300, 400} x {4, 8, 12, 16, 24} x {1, 2, 5, 10, 20}.
   Both tuners select the configuration with the highest validation AP;
   test AP is reported for the selected configuration.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.run_optsweep_full --rotation ABB
Writes results/icsnad/optsweep_full/optsweep_<rotation>.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CACHE = Path("data/icsnad_cache")
OUT = Path("results/icsnad/optsweep_full")
SOLVERS = ("adam", "sgd", "lbfgs")
LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
GRID = {"n_estimators": (100, 200, 400), "max_depth": (8, 16, 24),
        "min_samples_leaf": (1, 5, 20)}
RANDOM_SPACE = {"n_estimators": (50, 100, 200, 300, 400), "max_depth": (4, 8, 12, 16, 24),
                "min_samples_leaf": (1, 2, 5, 10, 20)}
BUDGET = 27


def _load(rotation: str, split: str):
    d = np.load(CACHE / f"{rotation}_{split}.npz", allow_pickle=True)
    return d["X"].astype(np.float64), d["y_bin"].astype(np.int64)


def _ap(y, s) -> float:
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def mlp_sweep(Xtr, ytr, Xva, yva, Xte, yte) -> list[dict]:
    rows = []
    for solver, lr in itertools.product(SOLVERS, LR_GRID):
        est = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver=solver,
                            learning_rate_init=lr, max_iter=40, batch_size=256,
                            early_stopping=(solver != "lbfgs"), validation_fraction=0.1,
                            n_iter_no_change=5, alpha=1e-4, random_state=0)
        t0 = time.perf_counter()
        est.fit(Xtr, ytr)
        fit = time.perf_counter() - t0
        rows.append({"solver": solver, "lr": lr, "fit_seconds": fit,
                     "val_AP": _ap(yva, est.predict_proba(Xva)[:, 1]),
                     "test_AP": _ap(yte, est.predict_proba(Xte)[:, 1])})
        print(f"  MLP {solver:5s} lr={lr:.0e} val {rows[-1]['val_AP']:.4f} "
              f"test {rows[-1]['test_AP']:.4f} ({fit:.1f}s)", flush=True)
    return rows


def ae_sweep(Xtr, ytr, Xva, yva, Xte, yte) -> list[dict]:
    rows = []
    Xben = Xtr[ytr == 0]
    for solver, lr in itertools.product(SOLVERS, LR_GRID):
        net = MLPRegressor(hidden_layer_sizes=(32,), activation="relu", solver=solver,
                           learning_rate_init=lr, max_iter=40, batch_size=256,
                           early_stopping=(solver != "lbfgs"), validation_fraction=0.1,
                           n_iter_no_change=5, random_state=0)
        t0 = time.perf_counter()
        net.fit(Xben, Xben)
        fit = time.perf_counter() - t0
        err_va = np.mean((net.predict(Xva) - Xva) ** 2, axis=1)
        err_te = np.mean((net.predict(Xte) - Xte) ** 2, axis=1)
        rows.append({"solver": solver, "lr": lr, "fit_seconds": fit,
                     "val_AP": _ap(yva, err_va), "test_AP": _ap(yte, err_te)})
        print(f"  AE  {solver:5s} lr={lr:.0e} val {rows[-1]['val_AP']:.4f} "
              f"test {rows[-1]['test_AP']:.4f} ({fit:.1f}s)", flush=True)
    return rows


def rf_tuner(Xtr, ytr, Xva, yva, Xte, yte) -> dict:
    grid = list(itertools.product(*GRID.values()))
    rng = np.random.default_rng(0)
    random_pts = [tuple(int(rng.choice(v)) for v in RANDOM_SPACE.values()) for _ in range(BUDGET)]
    out = {}
    for name, pts in (("grid", grid), ("random", random_pts)):
        trials = []
        for ne, md, msl in pts:
            est = RandomForestClassifier(n_estimators=int(ne), max_depth=int(md),
                                         min_samples_leaf=int(msl), class_weight="balanced",
                                         n_jobs=1, random_state=0)
            t0 = time.perf_counter()
            est.fit(Xtr, ytr)
            fit = time.perf_counter() - t0
            trials.append({"params": {"n_estimators": int(ne), "max_depth": int(md),
                                      "min_samples_leaf": int(msl)},
                           "fit_seconds": fit,
                           "val_AP": _ap(yva, est.predict_proba(Xva)[:, 1]),
                           "test_AP": _ap(yte, est.predict_proba(Xte)[:, 1])})
            print(f"  RF {name:6s} {trials[-1]['params']} val {trials[-1]['val_AP']:.4f} "
                  f"test {trials[-1]['test_AP']:.4f} ({fit:.1f}s)", flush=True)
        best = max(trials, key=lambda r: r["val_AP"])
        out[name] = {"trials": trials, "best": best,
                     "n_unique_configurations": len({tuple(t["params"].values()) for t in trials})}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", required=True, choices=("ABB", "Schneider", "Siemens"))
    ap.add_argument("--part", default="all", choices=("all", "mlp", "ae", "rf"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"optsweep_{args.rotation}.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    Xtr, ytr = _load(args.rotation, "train")
    Xva, yva = _load(args.rotation, "val")
    Xte, yte = _load(args.rotation, "test")
    scaler = StandardScaler().fit(Xtr)
    S = [scaler.transform(a) for a in (Xtr, Xva, Xte)]
    with threadpool_limits(limits=1):
        if args.part in ("all", "mlp"):
            result["mlp_sweep"] = mlp_sweep(S[0], ytr, S[1], yva, S[2], yte)
            path.write_text(json.dumps(result, indent=1))
        if args.part in ("all", "ae"):
            result["ae_sweep"] = ae_sweep(S[0], ytr, S[1], yva, S[2], yte)
            path.write_text(json.dumps(result, indent=1))
        if args.part in ("all", "rf"):
            result["rf_tuner"] = rf_tuner(Xtr, ytr, Xva, yva, Xte, yte)
            path.write_text(json.dumps(result, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
