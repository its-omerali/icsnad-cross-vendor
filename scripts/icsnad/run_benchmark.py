"""Cross-vendor benchmark for ICS-NAD, run one rotation per invocation.

Usage:
    python -m scripts.icsnad.run_benchmark --rotation ABB
    python -m scripts.icsnad.run_benchmark --rotation Schneider
    python -m scripts.icsnad.run_benchmark --rotation Siemens

Writes results/icsnad/rotation_<name>.json after each rotation; the final
aggregator (run_benchmark_aggregate.py) stitches them into one report.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.icsnad.ae import AutoencoderConfig, AutoencoderDetector
from src.icsnad.data import (
    ATTACK_CATEGORIES,
    CrossVendorConfig,
    LABEL_COLUMN,
    NUMERIC_FEATURES,
    VENDORS,
    assign_cross_vendor,
    iter_frames,
    load_catalogue,
)

CACHE_DIR = Path("data/icsnad_cache")
OUT_DIR = Path("results/icsnad")
SEEDS = (0, 1, 2, 3, 4)
DET_NAMES = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp",
             "isolation_forest", "autoencoder"]


# ---------------------------------------------------------------------------
def load_split_cached(records, cache_tag: str):
    """Load (and cache) features, binary labels, category labels and metadata."""
    cache_path = CACHE_DIR / f"{cache_tag}.npz"
    meta_path = CACHE_DIR / f"{cache_tag}_meta.parquet"
    if cache_path.exists() and meta_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        meta = pd.read_parquet(meta_path)
        return d["X"], d["y_bin"], d["y_cat"], meta
    frames = []
    for record, frame in iter_frames(records):
        frame = frame.copy()
        frame["__vendor"] = record.vendor
        frame["__hint"] = record.attack_hint
        frame["__file"] = record.path.name
        frames.append(frame)
    if not frames:
        X = np.zeros((0, len(NUMERIC_FEATURES)), dtype=np.float32)
        y_bin = np.zeros(0, dtype=np.int32)
        y_cat = np.zeros(0, dtype=object)
        meta = pd.DataFrame(columns=["vendor", "hint", "file", "label"])
    else:
        combined = pd.concat(frames, ignore_index=True)
        labels = combined[LABEL_COLUMN]
        y_bin = (labels != "BENIGN").astype(np.int32).to_numpy()
        y_cat = labels.map(ATTACK_CATEGORIES).fillna("unknown").to_numpy()
        X = combined[list(NUMERIC_FEATURES)].astype(np.float32).to_numpy()
        meta = combined[["__vendor", "__hint", "__file", LABEL_COLUMN]].rename(
            columns={LABEL_COLUMN: "label", "__vendor": "vendor",
                     "__hint": "hint", "__file": "file"}
        ).reset_index(drop=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y_bin=y_bin, y_cat=y_cat)
    meta.to_parquet(meta_path, index=False)
    return X, y_bin, y_cat, meta


# ---------------------------------------------------------------------------
def pickled_bytes(obj) -> int:
    buf = io.BytesIO()
    pickle.dump(obj, buf, protocol=pickle.HIGHEST_PROTOCOL)
    return buf.getbuffer().nbytes


def median_latency_ms(call: Callable[[], object], repeats: int = 200, warmup: int = 15) -> float:
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        call()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples) * 1e3)


def _ms(values) -> tuple[float, float]:
    values = list(values)
    return (float(mean(values)), float(pstdev(values)) if len(values) > 1 else 0.0)


def build_detector(name: str, seed: int):
    import lightgbm as lgb
    import xgboost as xgb
    builders = {
        "logistic_regression": (LogisticRegression(C=3e-4, solver="lbfgs",
                                                   class_weight="balanced", max_iter=200), True),
        "random_forest":       (RandomForestClassifier(n_estimators=200, max_depth=24,
                                                       min_samples_leaf=5, n_jobs=1,
                                                       class_weight="balanced", random_state=seed), False),
        "xgboost":             (xgb.XGBClassifier(n_estimators=200, max_depth=4,
                                                   learning_rate=0.05, subsample=0.8,
                                                   colsample_bytree=0.8, eval_metric="logloss",
                                                   tree_method="hist", n_jobs=1, random_state=seed), False),
        "lightgbm":            (lgb.LGBMClassifier(n_estimators=400, num_leaves=63,
                                                    learning_rate=0.03, class_weight="balanced",
                                                    n_jobs=1, random_state=seed, verbose=-1), False),
        "mlp":                 (MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                                               solver="adam", alpha=1e-4, batch_size=256,
                                               learning_rate_init=1e-3, max_iter=30,
                                               early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=5, random_state=seed), True),
        "isolation_forest":    (IsolationForest(n_estimators=100, max_samples=1024,
                                                 max_features=0.3, random_state=seed, n_jobs=1), False),
        "autoencoder":         (AutoencoderDetector(AutoencoderConfig(solver="adam",
                                                                       learning_rate_init=1e-3,
                                                                       max_iter=40, seed=seed)), True),
    }
    return builders[name]


def score_estimator(est, X):
    if hasattr(est, "decision_function"):
        return est.decision_function(X)
    if hasattr(est, "predict_proba"):
        proba = est.predict_proba(X)
        return proba[:, 1] if proba.ndim == 2 else proba
    if hasattr(est, "score") and callable(getattr(est, "score")):
        return est.score(X)
    return est.predict(X).astype(float)


def best_f1_threshold(scores_val, y_val):
    if y_val.sum() == 0 or (y_val == 0).sum() == 0:
        return float(np.median(scores_val))
    p, r, t = precision_recall_curve(y_val, scores_val)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-9)
    return float(t[int(np.argmax(f1))]) if len(f1) else float(np.median(scores_val))


def per_attack_ap(scores, y_bin, meta):
    out = {}
    benign_mask = (meta["label"] == "BENIGN").values
    for attack in sorted(meta["label"][~benign_mask].unique()):
        mask = benign_mask | (meta["label"] == attack).values
        if (y_bin[mask] == 1).sum() == 0:
            continue
        out[attack] = float(average_precision_score(y_bin[mask], scores[mask]))
    return out


def per_category_ap(scores, y_bin, y_cat):
    out = {}
    for cat in sorted(set(y_cat[y_bin == 1])):
        mask = (y_cat == cat) | (y_cat == "benign")
        if (y_bin[mask] == 1).sum() == 0:
            continue
        out[cat] = float(average_precision_score(y_bin[mask], scores[mask]))
    return out


# ---------------------------------------------------------------------------
def run_rotation(held_out: str, only: list[str] | None = None) -> dict:
    print(f"\n--- HELD-OUT = {held_out} ---")
    catalogue = load_catalogue("data/ics_nad/Dataset")
    parts = assign_cross_vendor(catalogue, CrossVendorConfig(held_out=held_out))
    X_tr, y_tr, _, _ = load_split_cached(parts["train"], f"{held_out}_train")
    X_va, y_va, _, _ = load_split_cached(parts["val"], f"{held_out}_val")
    X_te, y_te, c_te, meta_te = load_split_cached(parts["test"], f"{held_out}_test")
    print(f"  train {X_tr.shape}  val {X_va.shape}  test {X_te.shape}")
    print(f"  attack rate: train {y_tr.mean():.3f}  val {y_va.mean():.3f}  test {y_te.mean():.3f}")

    # copy=False standardises the arrays in place: X_tr, X_va and X_te are
    # themselves standardised, so every detector, the tree ensembles included,
    # receives standardised features (the splits of the tree ensembles depend on
    # the order of the values, so this has little effect on them).
    scaler = StandardScaler(copy=False).fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    rep: dict = {
        "shapes": {"train": list(X_tr.shape), "val": list(X_va.shape), "test": list(X_te.shape)},
        "class_balance": {"train": float(y_tr.mean()), "val": float(y_va.mean()),
                           "test": float(y_te.mean())},
        "detectors": {},
    }
    det_list = [d for d in DET_NAMES if (only is None or d in only)]
    for det_name in det_list:
        print(f"\n  >> {det_name}")
        seed_runs = []
        for seed in SEEDS:
            est, scaled = build_detector(det_name, seed)
            X_fit_tr = X_tr_s if scaled else X_tr
            X_fit_va = X_va_s if scaled else X_va
            X_fit_te = X_te_s if scaled else X_te
            t0 = time.time()
            if det_name == "isolation_forest":
                est.fit(X_fit_tr[y_tr == 0])
                dur = time.time() - t0
                sc_val = -est.score_samples(X_fit_va)
                sc_test = -est.score_samples(X_fit_te)
            elif det_name == "autoencoder":
                est.fit(X_fit_tr[y_tr == 0])
                dur = time.time() - t0
                sc_val = est.score(X_fit_va)
                sc_test = est.score(X_fit_te)
            else:
                est.fit(X_fit_tr, y_tr)
                dur = time.time() - t0
                sc_val = score_estimator(est, X_fit_va)
                sc_test = score_estimator(est, X_fit_te)
            thr = best_f1_threshold(sc_val, y_va)
            y_pred = (sc_test >= thr).astype(int)
            r = {
                "seed": seed, "fit_seconds": dur, "threshold": thr,
                "val": {"AP": float(average_precision_score(y_va, sc_val)) if y_va.sum() > 0 else float("nan"),
                         "ROC_AUC": float(roc_auc_score(y_va, sc_val)) if y_va.sum() > 0 else float("nan")},
                "test": {"AP": float(average_precision_score(y_te, sc_test)),
                          "ROC_AUC": float(roc_auc_score(y_te, sc_test)),
                          "F1": float(f1_score(y_te, y_pred)),
                          "precision": float((y_pred & y_te).sum() / max(y_pred.sum(), 1)),
                          "recall": float((y_pred & y_te).sum() / max(y_te.sum(), 1)),
                          "per_category_AP": per_category_ap(sc_test, y_te, c_te),
                          "per_attack_AP": per_attack_ap(sc_test, y_te, meta_te)},
            }
            if seed == 0:
                one = X_fit_te[:1]
                with threadpool_limits(limits=1):
                    if det_name == "autoencoder":
                        r["latency_ms"] = median_latency_ms(lambda: est.score(one))
                    elif det_name == "isolation_forest":
                        r["latency_ms"] = median_latency_ms(lambda: est.score_samples(one))
                    else:
                        r["latency_ms"] = median_latency_ms(lambda: score_estimator(est, one))
                try:
                    r["model_bytes"] = pickled_bytes(est.net if det_name == "autoencoder" else est)
                except Exception:
                    r["model_bytes"] = 0
                # save sample scores for ROC/PR plotting
                np.savez_compressed(OUT_DIR / f"scores_{held_out}_{det_name}_seed0.npz",
                                    scores_val=sc_val, scores_test=sc_test,
                                    y_val=y_va, y_test=y_te)
            seed_runs.append(r)
            print(f"    seed {seed}: fit {dur:5.1f}s  AP {r['test']['AP']:.4f} F1 {r['test']['F1']:.4f}")
        rep["detectors"][det_name] = {
            "runs": seed_runs,
            "test_AP_mean_std": _ms(x["test"]["AP"] for x in seed_runs),
            "test_F1_mean_std": _ms(x["test"]["F1"] for x in seed_runs),
            "test_AUC_mean_std": _ms(x["test"]["ROC_AUC"] for x in seed_runs),
            "val_AP_mean_std": _ms(x["val"]["AP"] for x in seed_runs),
            "fit_seconds_mean_std": _ms(x["fit_seconds"] for x in seed_runs),
            "latency_ms_seed0": seed_runs[0].get("latency_ms", float("nan")),
            "model_bytes_seed0": seed_runs[0].get("model_bytes", 0),
        }
    return rep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation", required=True, choices=list(VENDORS))
    parser.add_argument("--only", nargs="+", default=None,
                        help="train only these detectors (defaults to all seven)")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = run_rotation(args.rotation, only=args.only)
    out_path = OUT_DIR / f"rotation_{args.rotation}.json"
    if out_path.exists() and args.only is not None:
        existing = json.loads(out_path.read_text())
        existing["detectors"].update(report["detectors"])
        existing["shapes"] = report["shapes"]
        existing["class_balance"] = report["class_balance"]
        out_path.write_text(json.dumps(existing, indent=1))
    else:
        out_path.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {OUT_DIR / f'rotation_{args.rotation}.json'}")


if __name__ == "__main__":
    main()
