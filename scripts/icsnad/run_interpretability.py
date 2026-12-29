"""SHAP and LIME interpretability for the ICS-NAD detectors.

Two tracks:
1. SHAP TreeExplainer on the random forest (an exact tree-SHAP),
   evaluated on 2,000 held-out ABB flows.
2. SHAP KernelExplainer on the FT-Transformer (a model-agnostic
   approximation that needs a prediction function), evaluated on
   400 held-out flows due to its cubic time in the number of
   features.
3. LIME TabularExplainer on 20 representative test flows for both the
   random forest and the FT-Transformer; the first ten are selected
   as the top-scoring attack flows, the next five are the top-scoring
   benign (false positives) and the last five are the lowest-scoring
   attack (false negatives).

Each pass writes a JSON of mean |phi| per feature and the per-flow
explanation records that the figure script turns into a bar chart and
a case-study panel.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.run_interpretability
Writes results/icsnad/shap_summary.json and results/icsnad/lime_cases.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from src.icsnad.ft_transformer import NUMERIC_FEATURES, predict_proba, train_ft_transformer

CACHE = Path("data/icsnad_cache")
OUT = Path("results/icsnad")
OUT.mkdir(parents=True, exist_ok=True)
ROTATION = "ABB"


def _load(split: str, vendor: str):
    d = np.load(CACHE / f"{vendor}_{split}.npz", allow_pickle=True)
    return d["X"].astype(np.float32), d["y_bin"].astype(np.int64)


def main() -> int:
    import shap  # local: large import, keep lazy
    import lime
    import lime.lime_tabular

    print(f"loading rotation {ROTATION}")
    X_tr, y_tr = _load("train", ROTATION)
    X_va, y_va = _load("val", ROTATION)
    X_te, y_te = _load("test", ROTATION)

    scaler = StandardScaler(copy=False).fit(X_tr)
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    # --- Random forest -----------------------------------------------
    print("fitting random forest (identical config to benchmark)")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=24, min_samples_leaf=5,
        n_jobs=1, random_state=0, class_weight="balanced",
    )
    rf.fit(X_tr, y_tr)

    print("tree-SHAP on 2000 test rows")
    bg = X_tr[np.random.default_rng(0).choice(len(X_tr), 500, replace=False)]
    explainer_tree = shap.TreeExplainer(rf)
    sample = np.random.default_rng(1).choice(len(X_te), 2000, replace=False)
    t0 = time.time()
    shap_values_rf = explainer_tree.shap_values(X_te[sample])
    print(f"  tree-SHAP done in {time.time()-t0:.1f}s")
    if isinstance(shap_values_rf, list):
        # old SHAP: list of per-class arrays
        shap_rf_attack = shap_values_rf[1]
    else:
        # new SHAP: array (N, F, C)
        shap_rf_attack = (shap_values_rf[..., 1]
                          if shap_values_rf.ndim == 3 else shap_values_rf)
    mean_abs_rf = np.mean(np.abs(shap_rf_attack), axis=0)

    # --- FT-Transformer ----------------------------------------------
    print("training FT-Transformer (seed 0) for interpretability")
    model, _ = train_ft_transformer(
        X_tr_s, y_tr, X_va_s, y_va,
        epochs=5, batch_size=512, lr=2e-3, seed=0, verbose=False,
    )

    def ft_predict(X):
        X32 = X.astype(np.float32)
        return np.stack([1.0 - predict_proba(model, X32),
                         predict_proba(model, X32)], axis=1)

    bg_s = X_tr_s[np.random.default_rng(0).choice(len(X_tr_s), 100,
                                                   replace=False)]
    print("kernel-SHAP on 400 test rows (FT-Transformer)")
    explainer_kernel = shap.KernelExplainer(ft_predict, bg_s)
    sample_ft = np.random.default_rng(2).choice(len(X_te_s), 400,
                                                 replace=False)
    t0 = time.time()
    shap_values_ft = explainer_kernel.shap_values(X_te_s[sample_ft],
                                                    nsamples=200,
                                                    silent=True)
    print(f"  kernel-SHAP done in {time.time()-t0:.1f}s")
    if isinstance(shap_values_ft, list):
        shap_ft_attack = shap_values_ft[1]
    else:
        shap_ft_attack = (shap_values_ft[..., 1]
                          if shap_values_ft.ndim == 3 else shap_values_ft)
    mean_abs_ft = np.mean(np.abs(shap_ft_attack), axis=0)

    shap_summary = {
        "rotation": ROTATION,
        "features": list(NUMERIC_FEATURES),
        "rf_mean_abs_shap": mean_abs_rf.tolist(),
        "ft_mean_abs_shap": mean_abs_ft.tolist(),
        "n_samples_rf": int(len(sample)),
        "n_samples_ft": int(len(sample_ft)),
    }
    (OUT / "shap_summary.json").write_text(json.dumps(shap_summary, indent=1))
    print(f"  wrote {OUT / 'shap_summary.json'}")

    # --- LIME --------------------------------------------------------
    # Build a selection of 20 representative test rows.
    p_test_ft = predict_proba(model, X_te_s)
    p_test_rf = rf.predict_proba(X_te)[:, 1]
    top_att = np.argsort(p_test_ft)[::-1]
    top_att_true = top_att[y_te[top_att] == 1][:10]
    top_benign_fp = top_att[y_te[top_att] == 0][:5]
    low_att = np.argsort(p_test_ft)
    low_att_true = low_att[y_te[low_att] == 1][:5]
    picks = np.concatenate([top_att_true, top_benign_fp, low_att_true])
    pick_labels = (["TP"] * len(top_att_true) + ["FP"] * len(top_benign_fp)
                   + ["FN"] * len(low_att_true))

    lime_rf = lime.lime_tabular.LimeTabularExplainer(
        X_tr, feature_names=list(NUMERIC_FEATURES),
        class_names=["benign", "attack"],
        discretize_continuous=False, verbose=False,
        random_state=0, mode="classification",
    )
    lime_ft = lime.lime_tabular.LimeTabularExplainer(
        X_tr_s, feature_names=list(NUMERIC_FEATURES),
        class_names=["benign", "attack"],
        discretize_continuous=False, verbose=False,
        random_state=0, mode="classification",
    )

    def rf_predict(X):
        return rf.predict_proba(X)

    cases = []
    for idx, flag in zip(picks, pick_labels):
        rf_exp = lime_rf.explain_instance(X_te[idx], rf_predict,
                                          num_features=10, num_samples=500)
        ft_exp = lime_ft.explain_instance(X_te_s[idx], ft_predict,
                                          num_features=10, num_samples=500)
        rf_list = rf_exp.as_list(label=1)
        ft_list = ft_exp.as_list(label=1)
        cases.append({
            "test_index": int(idx),
            "flag": flag,
            "label": int(y_te[idx]),
            "rf_score": float(p_test_rf[idx]),
            "ft_score": float(p_test_ft[idx]),
            "rf_lime": [[str(k), float(v)] for k, v in rf_list],
            "ft_lime": [[str(k), float(v)] for k, v in ft_list],
        })
    (OUT / "lime_cases.json").write_text(json.dumps(cases, indent=1))
    print(f"  wrote {OUT / 'lime_cases.json'} ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
