"""Result outputs (Figures).

All figures are drawn from stored result files. Every axis carries a label in
words, every multi-panel figure has panel letters that the captions refer to,
the held-out vendor is named together with what changes in that rotation
(vendor only, or vendor and plant), and the per-category heat map shows absent
categories explicitly together with the number of flows and distinct feature
vectors behind each cell.

Figures are saved as vector PDF (LaTeX) and 600 dpi PNG (Word).

You can use your own libraries for plotting figures. 
Since the authors wanted to make the code iterative and scalable, therefore, figures were left towards the end of the pipeline. As the results will be published in a research article, 
this script reads the stored result files and generates respective figures (using academic style)

Usage:
    PYTHONPATH=. python -m scripts.icsnad.make_figures_revision
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from scripts.icsnad.verify_claims import CATEGORY, DETECTORS, SHORT, VENDORS, load_scores  # noqa: E402

RES = Path("results/icsnad")
REV = RES / "revision"
CACHE = Path("data/icsnad_cache")
OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)

COL_W = 3.45      # IEEE column width (inches)
PAGE_W = 7.16     # IEEE text width (inches)
CATS = ("Reconnaissance", "DoS/DDoS", "FDI", "MitM")
DET_COLOUR = {"logistic_regression": "#7f7f7f", "random_forest": "#0072B2",
              "xgboost": "#56B4E9", "lightgbm": "#009E73", "mlp": "#E69F00",
              "isolation_forest": "#CC79A7", "autoencoder": "#D55E00",
              "ft_transformer": "#000000"}
DET_STYLE = {"logistic_regression": ":", "random_forest": "-", "xgboost": "--",
             "lightgbm": "-.", "mlp": "-", "isolation_forest": ":",
             "autoencoder": "--", "ft_transformer": "-"}
ROT_COLOUR = {"ABB": "#0072B2", "Schneider": "#E69F00", "Siemens": "#009E73"}
ROT_TITLE = {"ABB": "ABB held out (new vendor and plant)",
             "Schneider": "Schneider held out (new vendor)",
             "Siemens": "Siemens held out (new vendor)"}
ROT_SHORT = {"ABB": "ABB held out", "Schneider": "Schneider held out",
             "Siemens": "Siemens held out"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "TeX Gyre Termes", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
})

CLAIMS = json.loads((RES / "claims.json").read_text())
DUP = json.loads((REV / "duplicates.json").read_text())


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------
def fig_dataset() -> None:
    """Attack-labelled flows per vendor and attack label (log colour scale)."""
    order = [l for l in CATEGORY if l != "BENIGN"]
    counts = np.zeros((len(order), 3))
    benign = []
    for j, v in enumerate(VENDORS):
        vc = pd.read_parquet(CACHE / f"{v}_test_meta.parquet")["label"].str.upper().value_counts()
        benign.append(int(vc.get("BENIGN", 0)))
        for i, l in enumerate(order):
            counts[i, j] = vc.get(l, 0)
    keep = counts.sum(axis=1) > 0
    order = [l for l, k in zip(order, keep) if k]
    counts = counts[keep]
    fig, ax = plt.subplots(figsize=(COL_W, 3.35))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#f2f2f2")
    im = ax.imshow(np.ma.masked_where(counts == 0, counts), aspect="auto", cmap=cmap,
                   norm=LogNorm(vmin=10, vmax=1e4))
    for i in range(len(order)):
        for j in range(3):
            c = counts[i, j]
            ax.text(j, i, f"{int(c):,}" if c > 0 else "--", ha="center", va="center",
                    fontsize=6.5, color="white" if c > 2500 else "black")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{v}\n({b:,} benign)" for v, b in zip(VENDORS, benign)])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{l} ({CATEGORY[l]})" for l in order], fontsize=6.5)
    ax.set_xlabel("Vendor (number of benign flows)")
    ax.set_ylabel("Attack label (category)")
    ax.tick_params(axis="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Attack-labelled flows (logarithmic scale)")
    cb.ax.tick_params(labelsize=6.5)
    _save(fig, "fig_dataset")


def fig_cross_vendor() -> None:
    tab = CLAIMS["table_cross_vendor"]
    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    x = np.arange(len(DETECTORS))
    w = 0.27
    for k, v in enumerate(VENDORS):
        m = [tab[d][v]["test_AP"][0] for d in DETECTORS]
        s = [tab[d][v]["test_AP"][1] for d in DETECTORS]
        ax.bar(x + (k - 1) * w, m, w, yerr=s, capsize=1.2, color=ROT_COLOUR[v],
               edgecolor="white", linewidth=0.3, error_kw={"elinewidth": 0.5},
               label=ROT_TITLE[v])
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[d] for d in DETECTORS], rotation=30, ha="right")
    ax.set_xlabel("Detector")
    ax.set_ylabel("Test average precision")
    ax.set_ylim(0, 1.05)
    ax.yaxis.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_axisbelow(True)
    ax.legend(ncol=1, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0),
              handlelength=1.2, borderaxespad=0.2)
    _save(fig, "fig_cross_vendor")


def fig_per_category() -> None:
    """Seed-0 AP per category, with absent categories and the support of each cell."""
    pc = CLAIMS["per_category_seed0"]
    cols = [(v, c) for v in VENDORS for c in CATS]
    M = np.full((len(DETECTORS), len(cols)), np.nan)
    for i, d in enumerate(DETECTORS):
        for j, (v, c) in enumerate(cols):
            if c in pc[d][v]:
                M[i, j] = pc[d][v][c]["AP"]
    fig, ax = plt.subplots(figsize=(PAGE_W, 2.75))
    im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#eeeeee",
                                       edgecolor="#bbbbbb", hatch="////", linewidth=0))
                continue
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.5,
                    color="black" if M[i, j] > 0.55 else "white")
    for j, (v, c) in enumerate(cols):
        if np.isnan(M[:, j]).all():
            ax.text(j, len(DETECTORS) / 2 - 0.5, "no flows of this category in the test set",
                    ha="center", va="center", fontsize=6.5, color="#444444", rotation=90)
    names = {"Reconnaissance": "Recon-\nnaissance", "DoS/DDoS": "DoS/DDoS", "FDI": "FDI", "MitM": "MitM"}
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([names[c] for _, c in cols], fontsize=6.5)
    ax.tick_params(axis="x", pad=2)
    n = len(DETECTORS)
    for j, (v, c) in enumerate(cols):
        info = DUP[v]["per_category"].get(c)
        flows = f"{info['flows']:,}" if info else "0"
        vecs = f"{info['distinct_vectors']:,}" if info else "0"
        ax.text(j, n + 0.75, flows, ha="center", va="center", fontsize=6.5, clip_on=False)
        ax.text(j, n + 1.4, vecs, ha="center", va="center", fontsize=6.5, clip_on=False)
    ax.text(-0.62, n + 0.75, "Test flows", ha="right", va="center", fontsize=6.5, clip_on=False)
    ax.text(-0.62, n + 1.4, "Distinct vectors", ha="right", va="center", fontsize=6.5,
            clip_on=False)
    ax.set_yticks(range(len(DETECTORS)))
    ax.set_yticklabels([SHORT[d] for d in DETECTORS])
    ax.set_ylabel("Detector")
    ax.tick_params(axis="both", length=0)
    for b in (3.5, 7.5):
        ax.axvline(b, color="white", linewidth=2.5)
    for k, v in enumerate(VENDORS):
        ax.text(1.5 + 4 * k, -0.75, f"({'abc'[k]}) {ROT_TITLE[v]}", ha="center", va="bottom",
                fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
    cb.set_label("Test average precision (seed 0)")
    cb.ax.tick_params(labelsize=6.5)
    _save(fig, "fig_per_category")


def fig_pr() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.05), sharey=True)
    for k, (ax, v) in enumerate(zip(axes, VENDORS)):
        for d in DETECTORS:
            s, y = load_scores(v, d)
            p, r, _ = precision_recall_curve(y, s)
            ax.plot(r, p, color=DET_COLOUR[d], linestyle=DET_STYLE[d],
                    linewidth=1.2 if d == "ft_transformer" else 0.9, label=SHORT[d])
        prev = CLAIMS["labels"][v]["class_balance"]["test"]
        ax.axhline(prev, color="#999999", linewidth=0.6, linestyle=(0, (1, 2)))
        ax.text(0.02, prev + 0.02, f"attack share {prev:.3f}", fontsize=6.5, color="#555555")
        ax.set_title(f"({'abc'[k]}) {ROT_TITLE[v]}")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(True, linewidth=0.3, color="#e5e5e5")
    axes[0].set_ylabel("Precision")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    _save(fig, "fig_pr_curves")


def fig_optsweep() -> None:
    sol_col = {"adam": "#0072B2", "sgd": "#E69F00", "lbfgs": "#009E73"}
    sol_lab = {"adam": "Adam", "sgd": "SGD", "lbfgs": "L-BFGS (no learning rate)"}
    with plt.rc_context({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7}):
        fig, axes = plt.subplots(2, 3, figsize=(COL_W, 3.2), sharex=True)
        for col, v in enumerate(VENDORS):
            d = json.loads((RES / "optsweep_full" / f"optsweep_{v}.json").read_text())
            for row, (key, name) in enumerate((("mlp_sweep", "MLP"), ("ae_sweep", "AE"))):
                ax = axes[row, col]
                for sol in ("adam", "sgd", "lbfgs"):
                    rr = sorted((r for r in d[key] if r["solver"] == sol), key=lambda r: r["lr"])
                    ax.plot([r["lr"] for r in rr], [r["test_AP"] for r in rr], marker="o",
                            markersize=2.2, linewidth=0.8, color=sol_col[sol], label=sol_lab[sol])
                ax.set_xscale("log")
                ax.grid(True, linewidth=0.3, color="#e5e5e5")
                ax.set_title(f"({'abcdef'[3 * row + col]}) {name}, {v}")
                ax.set_xticks([1e-4, 1e-3, 1e-2])
                ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.045),
                   handlelength=1.5, columnspacing=0.8)
        fig.supxlabel("Initial learning rate", fontsize=7.5, y=0.0)
        fig.supylabel("Test average precision", fontsize=7.5, x=0.0)
        fig.tight_layout(h_pad=0.6, w_pad=0.4)
        _save(fig, "fig_optsweep")


def fig_tuner() -> None:
    with plt.rc_context({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 7}):
        fig, axes = plt.subplots(1, 3, figsize=(COL_W, 1.85))
        for k, (ax, v) in enumerate(zip(axes, VENDORS)):
            t = json.loads((RES / "optsweep_full" / f"optsweep_{v}.json").read_text())["rf_tuner"]
            for kind, colour, marker in (("grid", "#0072B2", "o"), ("random", "#D55E00", "^")):
                tr = t[kind]["trials"]
                ax.scatter([r["val_AP"] for r in tr], [r["test_AP"] for r in tr], s=7,
                           color=colour, marker=marker, alpha=0.75, linewidths=0,
                           label="Grid search" if kind == "grid" else "Random search")
                b = t[kind]["best"]
                ax.scatter([b["val_AP"]], [b["test_AP"]], s=40, marker="*", color=colour,
                           edgecolor="black", linewidths=0.4, zorder=5,
                           label="Selected on validation" if kind == "grid" else None)
            ax.set_title(f"({'abc'[k]}) {v} held out")
            ax.grid(True, linewidth=0.3, color="#e5e5e5")
            ax.ticklabel_format(useOffset=False, style="plain")
            ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f" if v == "Schneider" else "%.3f"))
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
            for lab in ax.get_xticklabels():
                lab.set_rotation(30)
                lab.set_ha("right")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09),
                   handlelength=1.2, columnspacing=0.8)
        fig.supxlabel("Validation average precision", fontsize=7.5, y=0.0)
        fig.supylabel("Test average precision", fontsize=7.5, x=0.0)
        fig.tight_layout(w_pad=0.3)
        _save(fig, "fig_tuner")


def fig_attention() -> None:
    att = CLAIMS["interpretability"]["attention"]
    groups = ["packet", "byte", "payload", "timing", "tcp_flag", "window", "frag"]
    labels = ["Packet\ncounts", "Bytes and\nload", "Payload", "Timing", "TCP\nflags",
              "TCP\nwindow", "Fragment-\nation"]
    share = [att["ABB"]["group_share_of_features"][g] for g in groups]
    fig, ax = plt.subplots(figsize=(COL_W, 1.85))
    x = np.arange(len(groups))
    w = 0.27
    for k, v in enumerate(VENDORS):
        ax.bar(x + (k - 1) * w, [att[v]["group_mass"][g] for g in groups], w,
               color=ROT_COLOUR[v], edgecolor="white", linewidth=0.3, label=ROT_SHORT[v])
    ax.scatter(x, share, marker="_", s=140, color="black", linewidths=1.1, zorder=5,
               label="Share of the 46 features")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Statistic family")
    ax.set_ylabel("Share of [CLS] attention")
    ax.set_ylim(0, 0.45)
    ax.yaxis.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_axisbelow(True)
    ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0),
              handlelength=1.2, columnspacing=0.8)
    _save(fig, "fig_attention")


def fig_shap() -> None:
    sh = json.loads((RES / "shap_summary.json").read_text())
    f = np.array(sh["features"])
    rf = np.array(sh["rf_mean_abs_shap"])
    ft = np.array(sh["ft_mean_abs_shap"])
    rf, ft = rf / rf.sum(), ft / ft.sum()
    top = np.argsort(np.maximum(rf, ft))[::-1][:12][::-1]
    fig, ax = plt.subplots(figsize=(COL_W, 2.25))
    y = np.arange(len(top))
    h = 0.38
    ax.barh(y + h / 2, rf[top], h, color=DET_COLOUR["random_forest"],
            label="RF, tree-SHAP (2,000 test flows)")
    ax.barh(y - h / 2, ft[top], h, color="#555555",
            label="FT-Transformer, kernel-SHAP (400 test flows)")
    ax.set_yticks(y)
    ax.set_yticklabels(f[top], fontsize=7)
    ax.set_xlabel("Share of the total mean absolute SHAP value")
    ax.set_ylabel("Feature")
    ax.xaxis.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "fig_shap")


def fig_lime() -> None:
    cases = json.loads((RES / "lime_cases.json").read_text())
    tp = next(c for c in cases if c["flag"] == "TP")
    fp = next(c for c in cases if c["flag"] == "FP")
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.0))
    for r, (case, name) in enumerate(((tp, "True positive"), (fp, "False positive"))):
        for c, (key, model, score) in enumerate((("rf_lime", "RF", case["rf_score"]),
                                                 ("ft_lime", "FT-Transformer", case["ft_score"]))):
            ax = axes[r, c]
            items = case[key][:8][::-1]
            vals = [w for _, w in items]
            ax.barh(range(len(items)), vals,
                    color=["#0072B2" if w > 0 else "#D55E00" for w in vals], height=0.65)
            ax.set_yticks(range(len(items)))
            ax.set_yticklabels([k for k, _ in items], fontsize=6.5)
            ax.axvline(0, color="black", linewidth=0.5)
            ax.set_title(f"({'abcd'[2 * r + c]}) {name}, {model}\n(attack probability {score:.3f})",
                         fontsize=7)
            ax.tick_params(axis="x", labelsize=6.5)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
            ax.xaxis.grid(True, linewidth=0.3, color="#e5e5e5")
            if r == 1:
                ax.set_xlabel("LIME weight")
            if c == 0:
                ax.set_ylabel("Feature")
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    _save(fig, "fig_lime")


def fig_null() -> None:
    """Null distributions of the shuffled-label audit for the three rotations."""
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 1.85), sharey=True)
    for k, (ax, v) in enumerate(zip(axes, VENDORS)):
        path = REV / f"permutation_null_{v}.json"
        if not path.exists():
            ax.set_visible(False)
            continue
        d = json.loads(path.read_text())
        bins = np.linspace(0, 1, 51)
        vec = np.array(d["vector_level_null"]["values"])
        perm = np.array(d["permuted_label_random_forest"]["values"])
        # the flow-level null is too narrow for a histogram: show its 95% interval
        ax.axvspan(d["flow_level_null"]["p2.5"], d["flow_level_null"]["p97.5"], color="#bbbbbb",
                   linewidth=0, label="Random score per flow (95% interval)")
        ax.hist(vec, bins=bins, weights=np.full(vec.size, 1 / vec.size), histtype="step",
                linewidth=1.0, color="#0072B2", label="Random score per distinct vector")
        ax.hist(perm, bins=bins, weights=np.full(perm.size, 1 / perm.size), color="#D55E00",
                alpha=0.75, label=f"RF trained on permuted labels ({perm.size} runs)")
        ax.axvline(d["attack_share"], color="black", linestyle="--", linewidth=0.8,
                   label="Attack share of the test set")
        from sklearn.metrics import average_precision_score
        s_rf, y_rf = load_scores(v, "random_forest")
        true_ap = average_precision_score(y_rf, s_rf)      # seed 0, as the permuted forests
        ax.axvline(true_ap, color="black", linewidth=1.0, label="RF trained on true labels")
        if d.get("single_permutation_AP"):
            ax.axvline(d["single_permutation_AP"], color="#D55E00", linestyle=":",
                       linewidth=1.0, label="Single permutation, smaller forest")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 0.32)
        ax.set_title(f"({'abc'[k]}) {ROT_SHORT[v]}")
        ax.set_xlabel("Test average precision")
        ax.grid(True, linewidth=0.3, color="#e5e5e5")
    axes[0].set_ylabel("Share of draws")
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout(w_pad=0.8)
    _save(fig, "fig_null")


def main() -> None:
    import sys
    names = sys.argv[1:] or ["dataset", "cross_vendor", "per_category", "pr", "optsweep",
                             "tuner", "attention", "shap", "lime", "null"]
    for n in names:
        globals()[f"fig_{n}"]()


if __name__ == "__main__":
    main()
