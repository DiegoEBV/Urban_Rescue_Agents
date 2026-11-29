"""Experimento 1: comparación de políticas bajo condiciones idénticas (30 semillas).

reactive : agente puramente reactivo (Alternativa A)
oracle   : MDP con observabilidad total + asignación centralizada (Alternativa B, referencia)
hybrid   : POMDP factorizado + Contract-Net + VI (Alternativa C, propuesta)
nocoord  : ablación de C sin comunicación ni negociación
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_batch, save_rows, summarize, paired_test, SEEDS, DATA  # noqa: E402

METRICS = ["rescued", "survival_rate", "dead", "mean_rescue_time", "mean_response_time", "fires_extinguished",
           "cells_burned", "roads_cleared", "missions_completed", "fuel_used", "conflicts", "cumulative_reward",
           "decision_latency_ms", "messages_sent", "mean_belief_entropy", "vi_mean_iters", "vi_mean_ms",
           "agents_damaged", "reactive_overrides", "aftershocks"]
POLICIES = ["reactive", "nocoord", "hybrid", "oracle"]


def main(seeds=SEEDS):
    cfgs = [dict(policy=p, seed=s, _tag=p) for p in POLICIES for s in seeds]
    rows = run_batch(cfgs)
    save_rows(rows, "baselines")
    summ = summarize(rows, "policy", METRICS)
    tests = [paired_test(rows, "policy", "hybrid", b, m) for b in ("reactive", "nocoord", "oracle")
             for m in ("rescued", "cells_burned", "cumulative_reward", "mean_response_time", "roads_cleared")]
    with open(os.path.join(DATA, "baselines_summary.json"), "w") as f:
        json.dump({"summary": summ, "tests": tests}, f, indent=2)
    for p in POLICIES:
        s = summ[p]
        print(f"{p:9s} rescued={s['rescued'][0]:.2f}±{s['rescued'][2]:.2f} burned={s['cells_burned'][0]:.1f} "
              f"R={s['cumulative_reward'][0]:.0f} lat={s['decision_latency_ms'][0]:.2f}ms")
    for t in tests:
        print(t)


if __name__ == "__main__":
    main()
