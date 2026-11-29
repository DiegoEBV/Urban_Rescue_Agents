"""Experimento 2: análisis de sensibilidad (20 semillas por nivel).

(a) factor de descuento   gamma ∈ {0.5, 0.9, 0.95, 0.99}       [hybrid, oracle]
(b) ruido perceptual       eps   ∈ {0.0, 0.1, 0.2, 0.3}         [reactive, nocoord, hybrid]
(c) frecuencia de réplicas rate  ∈ {0.0, 0.02, 0.05}            [reactive, hybrid, oracle]
(d) escala del equipo      (2,2,2) / (3,4,3) / (4,6,4)           [hybrid, nocoord]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_batch, save_rows, summarize, SEEDS, DATA  # noqa: E402

M = ["rescued", "survival_rate", "cells_burned", "cumulative_reward", "mean_response_time",
     "decision_latency_ms", "vi_mean_iters", "vi_mean_ms", "mean_belief_entropy", "final_belief_entropy",
     "roads_cleared", "fires_extinguished", "messages_sent", "messages_lost", "conflicts"]
SEEDS20 = SEEDS[:20]
TEAMS = {"small": (2, 2, 2), "default": (3, 4, 3), "large": (4, 6, 4)}


def main():
    out = {}
    # (a) gamma
    cfgs = [dict(policy=p, seed=s, gamma=g, _tag=f"{p}|{g}") for p in ("hybrid", "oracle")
            for g in (0.5, 0.9, 0.95, 0.99) for s in SEEDS20]
    rows = run_batch(cfgs)
    save_rows(rows, "sens_gamma")
    out["gamma"] = summarize(rows, "tag", M)
    # (b) ruido
    cfgs = [dict(policy=p, seed=s, noise=e, _tag=f"{p}|{e}") for p in ("reactive", "nocoord", "hybrid")
            for e in (0.0, 0.1, 0.2, 0.3) for s in SEEDS20]
    rows = run_batch(cfgs)
    save_rows(rows, "sens_noise")
    out["noise"] = summarize(rows, "tag", M)
    # (c) réplicas
    cfgs = [dict(policy=p, seed=s, aftershock_rate=r, _tag=f"{p}|{r}") for p in ("reactive", "hybrid", "oracle")
            for r in (0.0, 0.02, 0.05) for s in SEEDS20]
    rows = run_batch(cfgs)
    save_rows(rows, "sens_aftershock")
    out["aftershock"] = summarize(rows, "tag", M)
    # (d) escala
    cfgs = [dict(policy=p, seed=s, n_rubble=t[0], n_ambulance=t[1], n_fire=t[2], _tag=f"{p}|{k}")
            for p in ("hybrid", "nocoord") for k, t in TEAMS.items() for s in SEEDS[:15]]
    rows = run_batch(cfgs)
    save_rows(rows, "sens_team")
    out["team"] = summarize(rows, "tag", M)
    with open(os.path.join(DATA, "sensitivity_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    for k, v in out.items():
        print("==", k)
        for tag, s in v.items():
            print(f"  {tag:18s} rescued={s['rescued'][0]:.2f}±{s['rescued'][2]:.2f} burned={s['cells_burned'][0]:.1f} "
                  f"R={s['cumulative_reward'][0]:.0f} VIit={s['vi_mean_iters'][0]:.0f} H={s['mean_belief_entropy'][0]:.0f}")


if __name__ == "__main__":
    main()
