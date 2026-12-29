"""Retrain the seed-0 FT-Transformer of each rotation and record the mean
[CLS] attention of the last block over the complete test set.

The earlier attention record averaged only the first 3,000 test flows,
which come from one or two capture files. This script replaces it with the
mean over every test flow and also reports the test AP of the retrained
model so it can be compared with the stored seed-0 result.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.ft_attention_full
Writes results/icsnad/attention_full_<vendor>_ft_transformer_seed0.npz.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from src.icsnad.ft_transformer import (GROUP_IDS, NUMERIC_FEATURES, FTConfig,
                                       mean_cls_attention, predict_proba,
                                       train_ft_transformer)

CACHE = Path("data/icsnad_cache")
RES = Path("results/icsnad")


def _load(v: str, split: str):
    d = np.load(CACHE / f"{v}_{split}.npz", allow_pickle=True)
    return d["X"].astype(np.float32), d["y_bin"].astype(np.int64)


def main() -> None:
    torch.set_num_threads(1)
    summary = {}
    for v in ("ABB", "Schneider", "Siemens"):
        Xtr, ytr = _load(v, "train")
        Xva, yva = _load(v, "val")
        Xte, yte = _load(v, "test")
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva, Xte = (sc.transform(a).astype(np.float32) for a in (Xtr, Xva, Xte))
        model, _ = train_ft_transformer(Xtr, ytr, Xva, yva, cfg=FTConfig(), epochs=5,
                                        batch_size=512, lr=2e-3, seed=0)
        ap = float(average_precision_score(yte, predict_proba(model, Xte)))
        att = mean_cls_attention(model, Xte)
        np.savez_compressed(RES / f"attention_full_{v}_ft_transformer_seed0.npz",
                            mean_cls=att.astype(np.float32),
                            features=np.array(NUMERIC_FEATURES, dtype=object),
                            groups=GROUP_IDS, n_flows=len(Xte), test_AP=ap)
        stored = json.loads((RES / f"ft_rotation_{v}.json").read_text())["seeds"][0]["test_AP"]
        summary[v] = {"test_AP_retrained": ap, "test_AP_stored_seed0": stored, "n_flows": len(Xte)}
        print(v, summary[v], flush=True)
    (RES / "attention_full_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
