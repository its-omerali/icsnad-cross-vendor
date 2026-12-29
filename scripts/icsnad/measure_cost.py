"""Measure training time, single-flow inference latency and serialised size
of all eight detectors on one machine, under identical conditions.

Protocol: ABB-held-out rotation, seed 0, one CPU thread for every library
(threadpoolctl for NumPy/SciPy/OpenMP back ends, torch.set_num_threads(1)
for PyTorch). Latency is the median wall-clock time of 200 single-flow
scoring calls after 15 warm-up calls. Size is the length of the pickled
model (protocol 5); for the FT-Transformer it is the length of the
serialised state dictionary.

Usage:
    PYTHONPATH=. python -m scripts.icsnad.measure_cost
Writes results/icsnad/cost_same_machine.json.
"""
from __future__ import annotations

import io
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.icsnad.run_benchmark import build_detector, score_estimator
from src.icsnad.ft_transformer import FTConfig, predict_proba, train_ft_transformer

CACHE = Path("data/icsnad_cache")
OUT = Path("results/icsnad/cost_same_machine.json")
ROTATION = "ABB"


def _load(split: str):
    d = np.load(CACHE / f"{ROTATION}_{split}.npz", allow_pickle=True)
    return d["X"].astype(np.float32), d["y_bin"].astype(np.int64)


def _median_latency_ms(call, repeats: int = 200, warmup: int = 15) -> float:
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        call()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples) * 1e3)


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main() -> None:
    torch.set_num_threads(1)
    X_tr, y_tr = _load("train")
    X_va, y_va = _load("val")
    X_te, _ = _load("test")
    scaler = StandardScaler().fit(X_tr)
    Xs_tr, Xs_va, Xs_te = (scaler.transform(a).astype(np.float32) for a in (X_tr, X_va, X_te))
    one_raw, one_std = X_te[:1], Xs_te[:1]

    report = {"rotation": ROTATION, "seed": 0, "cpu": _cpu_name(),
              "threads": 1, "torch": torch.__version__, "detectors": {}}
    names = ("logistic_regression", "random_forest", "xgboost", "lightgbm",
             "mlp", "isolation_forest", "autoencoder")
    with threadpool_limits(limits=1):
        for name in names:
            est, needs_scaling = build_detector(name, seed=0)
            Xfit, one = (Xs_tr, one_std) if needs_scaling else (X_tr, one_raw)
            t0 = time.perf_counter()
            if name == "autoencoder":
                est.fit(Xfit[y_tr == 0])
            elif name == "isolation_forest":
                est.fit(Xfit)
            else:
                est.fit(Xfit, y_tr)
            fit_s = time.perf_counter() - t0
            if name == "autoencoder":
                lat = _median_latency_ms(lambda: est.score(one))
                size = len(pickle.dumps(est.net, protocol=5))
            elif name == "isolation_forest":
                lat = _median_latency_ms(lambda: est.score_samples(one))
                size = len(pickle.dumps(est, protocol=5))
            else:
                lat = _median_latency_ms(lambda: score_estimator(est, one))
                size = len(pickle.dumps(est, protocol=5))
            report["detectors"][name] = {"fit_seconds": fit_s, "latency_ms": lat,
                                         "model_bytes": size}
            print(f"{name:20s} fit {fit_s:8.2f}s  latency {lat:7.3f} ms  size {size/1024:9.1f} KiB",
                  flush=True)
            OUT.write_text(json.dumps(report, indent=1))

    t0 = time.perf_counter()
    model, _ = train_ft_transformer(Xs_tr, y_tr, Xs_va, y_va, cfg=FTConfig(), epochs=5,
                                    batch_size=512, lr=2e-3, seed=0, verbose=False)
    fit_s = time.perf_counter() - t0
    model.eval()
    lat = _median_latency_ms(lambda: predict_proba(model, one_std))
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    n_params = int(sum(p.numel() for p in model.parameters()))
    report["detectors"]["ft_transformer"] = {"fit_seconds": fit_s, "latency_ms": lat,
                                             "model_bytes": buf.getbuffer().nbytes,
                                             "parameters": n_params}
    print(f"{'ft_transformer':20s} fit {fit_s:8.2f}s  latency {lat:7.3f} ms  "
          f"size {buf.getbuffer().nbytes/1024:9.1f} KiB  params {n_params}", flush=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
