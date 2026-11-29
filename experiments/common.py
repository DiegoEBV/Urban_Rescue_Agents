"""Utilidades de experimentación: ejecución paralela reproducible y estadística."""
from __future__ import annotations

import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import SimConfig  # noqa: E402
from src.environment.simulation import Simulation  # noqa: E402

DATA = os.path.join(ROOT, "results", "data")
FIG = os.path.join(ROOT, "results", "figures")
LOGS = os.path.join(ROOT, "results", "logs")
for d in (DATA, FIG, LOGS):
    os.makedirs(d, exist_ok=True)

SEEDS = list(range(1000, 1030))     # semillas fijas -> reproducibilidad (números aleatorios comunes)


def _run(kw):
    tag = kw.pop("_tag", "")
    cfg = SimConfig(log_events=False, **kw)
    sim = Simulation(cfg)
    m = sim.run()
    m["tag"] = tag
    m["series_rescued"] = sim.series["rescued"]
    m["series_burning"] = sim.series["burning"]
    m["series_entropy"] = sim.series["entropy"]
    m["series_reward"] = sim.series["reward"]
    return m


def run_batch(configs, procs=None):
    procs = procs or max(1, os.cpu_count() or 1)
    with Pool(procs) as p:
        return p.map(_run, configs, chunksize=1)


def save_rows(rows, name):
    keys = [k for k in rows[0] if not k.startswith("series_")]
    path = os.path.join(DATA, name + ".csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    with open(os.path.join(DATA, name + "_series.json"), "w") as f:
        json.dump([{k: r[k] for k in ("tag", "policy", "seed", "series_rescued", "series_burning",
                                       "series_entropy", "series_reward")} for r in rows], f)
    return path


def ci95(x):
    x = np.asarray([v for v in x if v == v], dtype=float)
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else float("nan"), float("nan"), float("nan")
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return float(m), float(s), float(h)


def summarize(rows, group_key, metrics):
    groups = {}
    for r in rows:
        groups.setdefault(r[group_key], []).append(r)
    out = {}
    for g, rs in groups.items():
        out[g] = {m: ci95([r[m] for r in rs]) for m in metrics}
        out[g]["n"] = len(rs)
    return out


def paired_test(rows, group_key, a, b, metric):
    """Prueba pareada (mismas semillas): t pareada y Wilcoxon de rangos con signo."""
    da = {r["seed"]: r[metric] for r in rows if r[group_key] == a}
    db = {r["seed"]: r[metric] for r in rows if r[group_key] == b}
    seeds = sorted(set(da) & set(db))
    xa = np.array([da[s] for s in seeds], float)
    xb = np.array([db[s] for s in seeds], float)
    t = stats.ttest_rel(xa, xb)
    try:
        w = stats.wilcoxon(xa, xb)
        wp = float(w.pvalue)
    except ValueError:
        wp = float("nan")
    d = xa - xb
    dz = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("nan")
    return {"a": a, "b": b, "metric": metric, "mean_diff": float(d.mean()), "t_p": float(t.pvalue),
            "wilcoxon_p": wp, "cohen_dz": dz, "n": len(seeds)}
