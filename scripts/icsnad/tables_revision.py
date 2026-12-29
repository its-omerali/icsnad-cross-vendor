"""LaTeX tables for the ICS-NAD paper.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.tables_revision --out <generated dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts.icsnad.run_benchmark import best_f1_threshold
from scripts.icsnad.verify_claims import DETECTORS, SHORT, VENDORS

RES = Path("results/icsnad")
REV = RES / "revision"
CACHE = Path("data/icsnad_cache")

VENDOR_INFO = {  # protocol and physical process as described in the ICS-NAD data paper
    "ABB": ("Private TCP", "Thermal power"),
    "Schneider": ("Modbus", "Sewage"),
    "Siemens": ("S7Comm", "Sewage"),
}
FILES = {"ABB": (11, 35.5), "Schneider": (22, 37.5), "Siemens": (8, 7.4)}


def table_dataset(claims: dict) -> str:
    rows = []
    tot = [0, 0.0, 0, 0]
    labels = set()
    for v in VENDORS:
        lab = pd.read_parquet(CACHE / f"{v}_test_meta.parquet")["label"].str.upper()
        n, n_att = len(lab), int((lab != "BENIGN").sum())
        att_labels = set(lab[lab != "BENIGN"].unique())
        labels |= att_labels
        proto, proc = VENDOR_INFO[v]
        f, mb = FILES[v]
        tot = [tot[0] + f, tot[1] + mb, tot[2] + n, tot[3] + n_att]
        rows.append(f"{v} & {proto} & {proc} & {f} & {n:,} & {n_att:,} & {len(att_labels)} \\\\")
    rows.append("\\midrule")
    rows.append(f"Total & & & {tot[0]} & {tot[2]:,} & {tot[3]:,} & {len(labels)} \\\\")
    return ("\\begin{tabular}{@{}lllrrrr@{}}\n\\toprule\n"
            "Vendor & Protocol & Process & Files & Flows & Attack & Labels \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def table_cost() -> str:
    c = json.loads((RES / "cost_same_machine.json").read_text())["detectors"]
    lines = []
    for d in DETECTORS:
        if d not in c:
            continue
        x = c[d]
        lines.append(f"{SHORT[d]} & {x['fit_seconds']:.1f} & {x['latency_ms']:.3f} & "
                     f"{x['model_bytes'] / 1024:,.0f} \\\\")
    return ("\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n"
            "Detector & Fit (s) & Latency (ms) & Size (KiB) \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")




def ft_f1_max_rule() -> dict:
    """F1 of the FT-Transformer at the max-F1 validation threshold, per rotation."""
    out = {}
    for v in VENDORS:
        vals = []
        for seed in (0, 1, 2):
            d = np.load(RES / "ft_scores" / f"{v}_seed{seed}.npz")
            thr = best_f1_threshold(d["scores_val"], d["y_val"])
            vals.append(float(f1_score(d["y_test"], (d["scores_test"] >= thr).astype(int))))
        out[v] = {"per_seed": vals, "mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def table_cross_vendor(claims: dict, ft_f1: dict) -> str:
    tab = claims["table_cross_vendor"]
    mean_ap = claims["mean_AP_across_rotations"]
    lines = []
    for d in DETECTORS:
        cells = []
        for v in VENDORS:
            m, s = tab[d][v]["test_AP"]
            f1 = ft_f1[v]["mean"] if d == "ft_transformer" else tab[d][v]["test_F1"][0]
            cells.append(f"{m:.3f}\\,$\\pm$\\,{s:.3f} & {f1:.3f}")
        if d == "ft_transformer":
            lines.append("\\midrule")
        lines.append(f"{SHORT[d]} & " + " & ".join(cells) + f" & {mean_ap[d]:.3f} \\\\")
    head = ("\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
            "Detector & \\multicolumn{2}{c}{ABB held out} & \\multicolumn{2}{c}{Schneider held out}"
            " & \\multicolumn{2}{c}{Siemens held out} & Mean \\\\\n"
            " & \\multicolumn{2}{c}{(new vendor and plant)} & \\multicolumn{2}{c}{(new vendor)}"
            " & \\multicolumn{2}{c}{(new vendor)} & \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
            " & AP & F1 & AP & F1 & AP & F1 & AP \\\\\n\\midrule\n")
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def oracle_ap() -> dict:
    from sklearn.metrics import average_precision_score
    from scripts.icsnad.duplicate_analysis import load, vector_ids
    out = {}
    for v in VENDORS:
        X, y, _ = load(v, "test")
        (vid,) = vector_ids(X)
        share = pd.DataFrame({"vid": vid, "y": y}).groupby("vid")["y"].mean()
        out[v] = float(average_precision_score(y, share.loc[vid].to_numpy()))
    return out


def table_duplicates(dup: dict, oracle: dict) -> str:
    def row(name, fn, fmt="{:,}"):
        return f"{name} & " + " & ".join(fmt.format(fn(dup[v])) for v in VENDORS) + " \\\\"
    rows = [
        row("Test flows", lambda r: r["n_flows"]),
        row("Distinct vectors", lambda r: r["n_distinct_vectors"]),
        row("\\quad of benign flows", lambda r: r["benign"]["distinct_vectors"]),
        row("\\quad of attack flows", lambda r: r["attack"]["distinct_vectors"]),
        row("Flows in repeated vectors (\\%)", lambda r: 100 * r["share_flows_in_repeated_vectors"], "{:.1f}"),
        row("\\quad benign flows (\\%)", lambda r: 100 * r["benign"]["share_in_repeated_vectors"], "{:.1f}"),
        row("\\quad attack flows (\\%)", lambda r: 100 * r["attack"]["share_in_repeated_vectors"], "{:.1f}"),
        row("Label-conflicting vectors", lambda r: r["label_conflicting_vectors"]),
        row("\\quad benign flows in them", lambda r: r["flows_in_label_conflicting_vectors"]["benign"]),
        row("\\quad attack flows in them", lambda r: r["flows_in_label_conflicting_vectors"]["attack"]),
        "Highest attainable AP & " + " & ".join(f"{oracle[v]:.4f}" for v in VENDORS) + " \\\\",
    ]
    return ("\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n"
            " & ABB & Schneider & Siemens \\\\\n"
            "Quantity & held out & held out & held out \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def table_distinct(dup: dict) -> str:
    lines = []
    for d in DETECTORS:
        cells = []
        for v in VENDORS:
            a = dup[v]["AP"][d]
            cells.append(f"{a['all_flows']:.3f} & {a['distinct_vectors']:.3f}")
        if d == "ft_transformer":
            lines.append("\\midrule")
        lines.append(f"{SHORT[d]} & " + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
            "Detector & \\multicolumn{2}{c}{ABB held out} & \\multicolumn{2}{c}{Schneider held out}"
            " & \\multicolumn{2}{c}{Siemens held out} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
            " & All & Distinct & All & Distinct & All & Distinct \\\\\n\\midrule\n")
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/tables")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    claims = json.loads((RES / "claims.json").read_text())
    dup = json.loads((REV / "duplicates.json").read_text())
    ft_f1 = ft_f1_max_rule()
    oracle = oracle_ap()
    (REV / "ft_f1_max_rule.json").write_text(json.dumps(ft_f1, indent=1))
    (REV / "oracle_ap.json").write_text(json.dumps(oracle, indent=1))
    (out / "table_dataset.tex").write_text(table_dataset(claims))
    (out / "table_cross_vendor.tex").write_text(table_cross_vendor(claims, ft_f1))
    (out / "table_duplicates.tex").write_text(table_duplicates(dup, oracle))
    (out / "table_distinct.tex").write_text(table_distinct(dup))
    (out / "table_cost.tex").write_text(table_cost())
    print("tables written to", out, json.dumps(ft_f1))


if __name__ == "__main__":
    main()
