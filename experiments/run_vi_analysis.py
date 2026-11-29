"""Experimento 3: convergencia de Value Iteration vs gamma y validación VI ≡ PI.

Se resuelve el MDP de navegación sobre el mapa inicial de 10 semillas, con objetivo en
cada hospital, midiendo iteraciones, tiempo y horizonte efectivo (celdas con gradiente
de valor no nulo). También se verifica que Policy Iteration produzca la misma política.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, SEEDS  # noqa: E402
from config import SimConfig  # noqa: E402
from src.environment.simulation import Simulation  # noqa: E402
from src.algorithms.value_iteration import value_iteration, policy_iteration, q_values  # noqa: E402
from src.algorithms.planning import bfs_distances  # noqa: E402


def main():
    rows = []
    agree = []
    for seed in SEEDS[:10]:
        sim = Simulation(SimConfig(seed=seed))
        m, w = sim.map, sim.world
        pp = np.where(m.traversable & (w.rubble == 0), 1.0, 0.0)
        hz = np.zeros_like(pp)
        for goal in m.hospitals:
            gm = np.zeros_like(pp, dtype=bool)
            gm[goal] = True
            dist = bfs_distances(pp > 0, [goal])
            for g in (0.5, 0.9, 0.95, 0.99):
                res = value_iteration(pp, gm, hz, g, eps=0.5)
                floor = -1.0 / (1 - g)
                reach = (dist > 0)
                informative = reach & (res.V > floor + 1e-3)
                rows.append({"seed": seed, "gamma": g, "iters": res.iterations, "ms": 1000 * res.seconds,
                             "converged": res.converged, "frac_informative": float(informative.sum() / reach.sum()),
                             "max_informative_dist": int(dist[informative].max()) if informative.any() else 0})
            V, pi, it = policy_iteration(pp, gm, hz, 0.95)
            res = value_iteration(pp, gm, hz, 0.95, eps=1e-3)
            same = 0
            tot = 0
            for r, c in np.argwhere((pp > 0) & ~gm & (dist > 0)):
                qv = q_values(res.V, (r, c), pp, hz, 0.95)
                qp = q_values(V, (r, c), pp, hz, 0.95)
                tot += 1
                same += int(np.argmax(qv) == np.argmax(qp) or abs(qv.max() - qv[np.argmax(qp)]) < 1e-6)
            agree.append({"seed": seed, "goal": goal, "pi_iterations": it, "policy_agreement": same / tot,
                          "max_abs_V_diff": float(np.max(np.abs(V - res.V)[(pp > 0) & (dist > 0)]))})
    summ = {}
    for g in (0.5, 0.9, 0.95, 0.99):
        r = [x for x in rows if x["gamma"] == g]
        summ[str(g)] = {k: float(np.mean([x[k] for x in r])) for k in ("iters", "ms", "frac_informative",
                                                                      "max_informative_dist")}
        summ[str(g)]["effective_horizon_1_over_1mg"] = 1 / (1 - g)
    out = {"vi_by_gamma": summ, "vi_vs_pi": {
        "mean_policy_agreement": float(np.mean([a["policy_agreement"] for a in agree])),
        "max_abs_V_diff": float(np.max([a["max_abs_V_diff"] for a in agree])),
        "mean_pi_iterations": float(np.mean([a["pi_iterations"] for a in agree]))}, "rows": rows}
    with open(os.path.join(DATA, "vi_analysis.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(json.dumps({k: out[k] for k in ("vi_by_gamma", "vi_vs_pi")}, indent=2))


if __name__ == "__main__":
    main()
