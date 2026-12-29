"""Train and evaluate the FT-Transformer on the three ICS-NAD rotations.

Reads the cached splits written by run_benchmark.py, standardises the features
with training-set statistics, trains the FT-Transformer with three seeds per
rotation (five epochs, the epoch with the highest validation AP is kept) and
writes

* results/icsnad/ft_rotation_<vendor>.json   per-seed AP, ROC-AUC and F1,
* results/icsnad/ft_scores/<vendor>_seed<k>.npz   validation and test scores,
* results/icsnad/scores_<vendor>_ft_transformer_seed0.npz   seed-0 test scores
  in the format read by verify_claims.py and the figure script.

F1 is computed at the validation threshold that maximises F1, the same rule as
for the seven baselines in run_benchmark.py. The F1 at the threshold that
maximises Youden's J is kept in the JSON as ``test_F1_youden`` for reference.

With one CPU thread the training is deterministic for a given seed on a given
machine. Other CPUs or library builds can change the floating-point results
and, through them, the trained network, so a rerun elsewhere can differ slightly
from the score files in results/icsnad/ft_scores/.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.run_fttransformer --rotation ABB
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

from scripts.icsnad.run_benchmark import best_f1_threshold
from src.icsnad.ft_transformer import FTConfig, predict_proba, train_ft_transformer

CACHE = Path("data/icsnad_cache")
OUT = Path("results/icsnad")


def _load(split: str, vendor: str):
    d = np.load(CACHE / f"{vendor}_{split}.npz", allow_pickle=True)
    return d["X"].astype(np.float32), d["y_bin"].astype(np.int64), d["y_cat"]


def youden_threshold(val_scores: np.ndarray, val_y: np.ndarray) -> float:
    """Validation threshold that maximises Youden's J = TPR - FPR."""
    order = np.argsort(val_scores)[::-1]
    scores, y = val_scores[order], val_y[order]
    tpr = np.cumsum(y) / max(y.sum(), 1)
    fpr = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(scores[int(np.argmax(tpr - fpr))])


def run_rotation(rotation: str, seeds: tuple[int, ...], epochs: int) -> dict:
    print(f"\n=== FT-Transformer | held out = {rotation} ===", flush=True)
    X_tr, y_tr, _ = _load("train", rotation)
    X_va, y_va, _ = _load("val", rotation)
    X_te, y_te, y_te_cat = _load("test", rotation)
    scaler = StandardScaler().fit(X_tr)
    X_tr, X_va, X_te = (scaler.transform(a).astype(np.float32) for a in (X_tr, X_va, X_te))

    (OUT / "ft_scores").mkdir(parents=True, exist_ok=True)
    per_seed = []
    for seed in seeds:
        t0 = time.time()
        model, hist = train_ft_transformer(X_tr, y_tr, X_va, y_va, cfg=FTConfig(),
                                           epochs=epochs, batch_size=512, lr=2e-3, seed=seed)
        fit_s = time.time() - t0
        p_val = predict_proba(model, X_va)
        p_test = predict_proba(model, X_te)
        thr = best_f1_threshold(p_val, y_va)
        pred = (p_test >= thr).astype(np.int64)
        pred_youden = (p_test >= youden_threshold(p_val, y_va)).astype(np.int64)
        row = {
            "seed": seed,
            "val_AP": float(average_precision_score(y_va, p_val)),
            "test_AP": float(average_precision_score(y_te, p_test)),
            "test_AUC": float(roc_auc_score(y_te, p_test)),
            "test_F1": float(f1_score(y_te, pred, zero_division=0)),
            "test_precision": float(precision_score(y_te, pred, zero_division=0)),
            "test_recall": float(recall_score(y_te, pred, zero_division=0)),
            "test_F1_youden": float(f1_score(y_te, pred_youden, zero_division=0)),
            "threshold": thr,
            "fit_seconds": fit_s,
            "best_val_AP_hist": hist["best_val_AP"],
        }
        per_seed.append(row)
        np.savez_compressed(OUT / "ft_scores" / f"{rotation}_seed{seed}.npz",
                            scores_val=p_val, scores_test=p_test, y_val=y_va, y_test=y_te)
        if seed == 0:
            np.savez_compressed(OUT / f"scores_{rotation}_ft_transformer_seed0.npz",
                                scores=p_test.astype(np.float32), y=y_te.astype(np.int32),
                                y_cat=np.array(y_te_cat, dtype=object))
        print(f"  seed {seed}  fit {fit_s:6.1f}s  val AP {row['val_AP']:.4f}  "
              f"test AP {row['test_AP']:.4f}  F1 {row['test_F1']:.4f}", flush=True)

    agg = {}
    for k in ("val_AP", "test_AP", "test_AUC", "test_F1", "test_precision", "test_recall",
              "test_F1_youden", "fit_seconds"):
        vals = [row[k] for row in per_seed]
        agg[k] = {"mean": mean(vals), "std": pstdev(vals) if len(vals) > 1 else 0.0}
    out = {
        "rotation": rotation, "detector": "ft_transformer",
        "config": {"d_model": 24, "n_layers": 2, "n_heads": 4, "ff_dim": 48, "dropout": 0.1,
                   "epochs": epochs, "batch_size": 512, "lr": 2e-3, "optimiser": "adam",
                   "weight_decay": 1e-5, "use_group_embedding": True},
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "attack_rate_train": float(y_tr.mean()), "attack_rate_val": float(y_va.mean()),
        "attack_rate_test": float(y_te.mean()),
        "seeds": per_seed, "aggregate": agg,
    }
    (OUT / f"ft_rotation_{rotation}.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation", choices=["ABB", "Schneider", "Siemens"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    run_rotation(args.rotation, tuple(args.seeds), args.epochs)


if __name__ == "__main__":
    main()
