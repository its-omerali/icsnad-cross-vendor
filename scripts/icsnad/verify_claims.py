"""Recompute every number quoted in the ICS-NAD manuscript from the stored
result files and write them to results/icsnad/claims.json.

Inputs (all produced by the released pipeline):
  results/icsnad/rotation_<vendor>.json        baseline detectors, five seeds
  results/icsnad/ft_rotation_<vendor>.json     FT-Transformer, three seeds
  results/icsnad/scores_<vendor>_<det>_seed0.npz
  results/icsnad/optsweep_full/optsweep_<vendor>.json
  results/icsnad/leakage_audit.json
  results/icsnad/shap_summary.json, lime_cases.json
  results/icsnad/attention_<vendor>_ft_transformer_seed0.npz
  data/icsnad_cache/<vendor>_test_meta.parquet  (row-aligned attack labels)

Category assignment follows the attack descriptions of the ICS-NAD data
paper (Zhou et al., Scientific Data 2026): Nmap scans are reconnaissance,
Hping3 floods are DoS/DDoS, the Netwox attacks (large ICMP, ICMP redirect,
ICMP unreachable, route manipulation, wrong TCP flags) are FDI, and ARP
poisoning is MitM.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, precision_recall_curve

RES = Path("results/icsnad")
CACHE = Path("data/icsnad_cache")
VENDORS = ("ABB", "Schneider", "Siemens")
DETECTORS = ("logistic_regression", "random_forest", "xgboost", "lightgbm",
             "mlp", "isolation_forest", "autoencoder", "ft_transformer")
SHORT = {"logistic_regression": "LR", "random_forest": "RF", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "mlp": "MLP", "isolation_forest": "iForest",
         "autoencoder": "AE", "ft_transformer": "FT-Transformer"}

CATEGORY = {
    "NMAP": "Reconnaissance", "PORTSCAN": "Reconnaissance",
    "ACKFLOOD": "DoS/DDoS", "ACKPFLOOD": "DoS/DDoS", "SYNFLOOD": "DoS/DDoS",
    "TCPFLOOD": "DoS/DDoS", "ICMPFLOOD": "DoS/DDoS", "FRAGGLE": "DoS/DDoS",
    "SMURF": "DoS/DDoS", "PINGOFDEATH": "DoS/DDoS", "WINNUKE": "DoS/DDoS",
    "TEARDROP": "DoS/DDoS", "LAND": "DoS/DDoS",
    "ICMPBIG": "FDI", "ICMPREDIRECT": "FDI", "ICMPNOTREACH": "FDI",
    "ROUTEIP": "FDI", "TCPFIN1": "FDI", "TCPSYNFIN0": "FDI",
    "ARP": "MitM", "BENIGN": "Benign",
}


def load_scores(vendor: str, det: str):
    d = np.load(RES / f"scores_{vendor}_{det}_seed0.npz", allow_pickle=True)
    if "scores_test" in d:
        return d["scores_test"].astype(float), d["y_test"].astype(int)
    return d["scores"].astype(float), d["y"].astype(int)


def operating_points(y, s):
    prec, rec, _ = precision_recall_curve(y, s)
    p_at_r90 = float(prec[rec >= 0.90].max())
    p_at_r95 = float(prec[rec >= 0.95].max())
    ok = prec >= 0.90
    r_at_p90 = float(rec[ok].max()) if ok.any() else 0.0
    return {"precision_at_recall_0.90": p_at_r90,
            "precision_at_recall_0.95": p_at_r95,
            "recall_at_precision_0.90": r_at_p90}


def main() -> None:
    claims: dict = {"table_cross_vendor": {}, "per_category_seed0": {},
                    "operating_points_seed0": {}, "labels": {}}

    # 1. Cross-vendor table.
    for v in VENDORS:
        rot = json.loads((RES / f"rotation_{v}.json").read_text())
        claims["labels"][v] = {"shapes": rot["shapes"], "class_balance": rot["class_balance"]}
        for det, r in rot["detectors"].items():
            claims["table_cross_vendor"].setdefault(det, {})[v] = {
                "test_AP": r["test_AP_mean_std"], "test_F1": r["test_F1_mean_std"],
                "test_AUC": r["test_AUC_mean_std"], "val_AP": r["val_AP_mean_std"],
                "fit_seconds": r["fit_seconds_mean_std"],
                "latency_ms_seed0": r["latency_ms_seed0"],
                "model_bytes_seed0": r["model_bytes_seed0"], "n_seeds": len(r["runs"])}
        ft = json.loads((RES / f"ft_rotation_{v}.json").read_text())["aggregate"]
        claims["table_cross_vendor"].setdefault("ft_transformer", {})[v] = {
            "test_AP": [ft["test_AP"]["mean"], ft["test_AP"]["std"]],
            "test_F1": [ft["test_F1"]["mean"], ft["test_F1"]["std"]],
            "test_AUC": [ft["test_AUC"]["mean"], ft["test_AUC"]["std"]],
            "val_AP": [ft["val_AP"]["mean"], ft["val_AP"]["std"]],
            "fit_seconds": [ft["fit_seconds"]["mean"], ft["fit_seconds"]["std"]],
            "n_seeds": 3}
    claims["mean_AP_across_rotations"] = {
        det: float(np.mean([claims["table_cross_vendor"][det][v]["test_AP"][0] for v in VENDORS]))
        for det in DETECTORS}

    # 2. Per-category AP and PR operating points, seed 0.
    for v in VENDORS:
        meta = pd.read_parquet(CACHE / f"{v}_test_meta.parquet")
        lab = meta["label"].str.upper().to_numpy()
        cat = np.array([CATEGORY[l] for l in lab])
        claims["labels"][v]["test_label_counts"] = {k: int(c) for k, c in zip(*np.unique(lab, return_counts=True))}
        for det in DETECTORS:
            s, y = load_scores(v, det)
            assert len(s) == len(lab) and ((lab != "BENIGN").astype(int) == y).all()
            per = {}
            for c in ("Reconnaissance", "DoS/DDoS", "FDI", "MitM"):
                mk = (cat == "Benign") | (cat == c)
                if (cat == c).sum() == 0:
                    continue
                per[c] = {"AP": float(average_precision_score(y[mk], s[mk])),
                          "n_attack": int((cat == c).sum())}
            claims["per_category_seed0"].setdefault(det, {})[v] = per
            claims["operating_points_seed0"].setdefault(det, {})[v] = {
                "AP_seed0": float(average_precision_score(y, s)), **operating_points(y, s)}

    # 3. Optimiser study.
    opt = {}
    for v in VENDORS:
        d = json.loads((RES / "optsweep_full" / f"optsweep_{v}.json").read_text())
        for model in ("mlp_sweep", "ae_sweep"):
            rows = d[model]
            aps = np.array([r["test_AP"] for r in rows])
            best = max(rows, key=lambda r: r["test_AP"])
            vsel = max(rows, key=lambda r: r["val_AP"])
            per_solver = {}
            for sol in ("adam", "sgd", "lbfgs"):
                a = np.array([r["test_AP"] for r in rows if r["solver"] == sol])
                per_solver[sol] = {"max": float(a.max()), "min": float(a.min()),
                                   "range": float(a.max() - a.min())}
            opt.setdefault(model, {})[v] = {
                "spread": float(aps.max() - aps.min()), "max": float(aps.max()),
                "min": float(aps.min()), "best": {"solver": best["solver"], "lr": best["lr"],
                                                   "test_AP": best["test_AP"]},
                "per_solver": per_solver,
                "val_selected": {"solver": vsel["solver"], "lr": vsel["lr"],
                                 "test_AP": vsel["test_AP"]},
                "loss_of_val_selection": float(aps.max() - vsel["test_AP"])}
        if "rf_tuner" not in d:
            continue
        t = d["rf_tuner"]
        opt.setdefault("rf_tuner", {})[v] = {
            "grid_best": {k: t["grid"]["best"][k] for k in ("val_AP", "test_AP", "params")},
            "random_best": {k: t["random"]["best"][k] for k in ("val_AP", "test_AP", "params")},
            "val_diff": abs(t["grid"]["best"]["val_AP"] - t["random"]["best"]["val_AP"]),
            "test_diff": abs(t["grid"]["best"]["test_AP"] - t["random"]["best"]["test_AP"]),
            "grid_test_range": [min(r["test_AP"] for r in t["grid"]["trials"]),
                                max(r["test_AP"] for r in t["grid"]["trials"])],
            "random_test_range": [min(r["test_AP"] for r in t["random"]["trials"]),
                                  max(r["test_AP"] for r in t["random"]["trials"])],
            "all_test_max": max(r["test_AP"] for k in ("grid", "random") for r in t[k]["trials"]),
            "random_unique": len({tuple(r["params"].values()) for r in t["random"]["trials"]}),
            "default_config_test_AP": next((r["test_AP"] for r in t["grid"]["trials"]
                                            if r["params"] == {"n_estimators": 200, "max_depth": 24,
                                                               "min_samples_leaf": 5}), None)}
    for model in ("mlp_sweep", "ae_sweep"):
        opt[model]["mean_spread"] = float(np.mean([opt[model][v]["spread"] for v in VENDORS]))
    claims["optimiser"] = opt

    # 4. Leakage audit.
    claims["leakage"] = json.loads((RES / "leakage_audit.json").read_text())

    # 5. SHAP, attention and LIME.
    sh = json.loads((RES / "shap_summary.json").read_text())
    feats = sh["features"]
    rf = np.array(sh["rf_mean_abs_shap"]); ftv = np.array(sh["ft_mean_abs_shap"])
    att = {v: np.load(RES / f"attention_full_{v}_ft_transformer_seed0.npz", allow_pickle=True)
           for v in VENDORS}
    groups = att["ABB"]["groups"]
    gnames = ("packet", "byte", "payload", "timing", "tcp_flag", "window", "frag")
    interp = {
        "rf_top5": [[feats[i], float(rf[i] / rf.sum())] for i in np.argsort(rf)[::-1][:5]],
        "ft_top5": [[feats[i], float(ftv[i] / ftv.sum())] for i in np.argsort(ftv)[::-1][:5]],
        "spearman_rf_vs_ft_shap": float(spearmanr(rf, ftv).correlation),
        "top10_overlap_rf_ft": len(set(np.argsort(rf)[::-1][:10]) & set(np.argsort(ftv)[::-1][:10])),
        "attention": {}}
    for v in VENDORS:
        a = att[v]["mean_cls"].astype(float)
        a_norm = a / a.sum()
        ent = float(-(a_norm * np.log(a_norm)).sum() / np.log(len(a_norm)))
        interp["attention"][v] = {
            "top5": [[feats[i], float(a_norm[i])] for i in np.argsort(a)[::-1][:5]],
            "group_mass": {g: float(a_norm[groups == gi].sum()) for gi, g in enumerate(gnames)},
            "group_share_of_features": {g: float((groups == gi).mean()) for gi, g in enumerate(gnames)},
            "normalised_entropy": ent, "max_over_uniform": float(a_norm.max() * len(a_norm))}
    a_abb = att["ABB"]["mean_cls"].astype(float)
    interp["spearman_attention_ABB_vs_ft_shap"] = float(spearmanr(a_abb, ftv).correlation)
    interp["spearman_attention_ABB_vs_rf_shap"] = float(spearmanr(a_abb, rf).correlation)

    cases = json.loads((RES / "lime_cases.json").read_text())
    lime = {}
    for flag in ("TP", "FP", "FN"):
        sel = [c for c in cases if c["flag"] == flag]
        jac, neg_rf, neg_ft, mag_rf, mag_ft = [], [], [], [], []
        for c in sel:
            fr = {k for k, _ in c["rf_lime"]}; ff = {k for k, _ in c["ft_lime"]}
            jac.append(len(fr & ff) / len(fr | ff))
            neg_rf.append(np.mean([w < 0 for _, w in c["rf_lime"]]))
            neg_ft.append(np.mean([w < 0 for _, w in c["ft_lime"]]))
            mag_rf.append(np.mean([abs(w) for _, w in c["rf_lime"]]))
            mag_ft.append(np.mean([abs(w) for _, w in c["ft_lime"]]))
        lime[flag] = {"n_cases": len(sel), "mean_jaccard_top10": float(np.mean(jac)),
                      "jaccard_each": [round(x, 3) for x in jac],
                      "share_negative_rf": float(np.mean(neg_rf)),
                      "share_negative_ft": float(np.mean(neg_ft)),
                      "mean_abs_weight_rf": float(np.mean(mag_rf)),
                      "mean_abs_weight_ft": float(np.mean(mag_ft)),
                      "rf_score_range": [min(c["rf_score"] for c in sel), max(c["rf_score"] for c in sel)],
                      "ft_score_range": [min(c["ft_score"] for c in sel), max(c["ft_score"] for c in sel)],
                      "first_case": {k: sel[0][k] for k in ("test_index", "rf_score", "ft_score")} | {
                          "rf_top3": [k for k, _ in sel[0]["rf_lime"][:3]],
                          "ft_top3": [k for k, _ in sel[0]["ft_lime"][:3]]}}
    interp["lime"] = lime
    claims["interpretability"] = interp

    out = RES / "claims.json"
    out.write_text(json.dumps(claims, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
