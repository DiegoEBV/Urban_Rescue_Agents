"""Métricas cuantitativas de desempeño (definiciones en docs/mathematical_model.md §6)."""
from __future__ import annotations

import numpy as np


def compute_metrics(sim) -> dict:
    w, cfg = sim.world, sim.cfg
    civs = w.civilians
    N = len(civs)
    rescued = [c for c in civs if c.state == "rescued"]
    resp = [c.contact_t - c.discovered_t for c in civs
            if c.contact_t is not None and c.discovered_t is not None]
    lat = [x for a in sim.agents for x in a.stats["latency"]]
    vi_calls = sum(a.planner.stats["vi_calls"] for a in sim.agents)
    vi_iters = sum(a.planner.stats["vi_iters"] for a in sim.agents)
    vi_sec = sum(a.planner.stats["vi_seconds"] for a in sim.agents)
    cnp = {}
    for c in sim.coordinators:
        for k, v in c.cnp.stats.items():
            cnp[k] = cnp.get(k, 0) + v
    m = {
        "policy": cfg.policy, "seed": cfg.seed, "gamma": cfg.gamma, "noise": cfg.noise,
        "aftershock_rate": cfg.aftershock_rate, "n_agents": len(sim.agents), "steps": sim.t,
        # --- vidas
        "civilians": N,
        "rescued": len(rescued),
        "survival_rate": len(rescued) / N if N else 0.0,
        "dead": sum(c.state == "dead" for c in civs),
        "alive_end": sum(c.state in ("rescued", "trapped", "carried") for c in civs),
        "mean_rescue_time": float(np.mean([c.rescued_t for c in rescued])) if rescued else float("nan"),
        "mean_response_time": float(np.mean(resp)) if resp else float("nan"),
        "discovered": sum(c.discovered_t is not None for c in civs),
        # --- incendios
        "fires_extinguished": sim.counters["extinguished"],
        "cells_burned": int(w.ever_burned.sum()),
        "burnt_out": int(w.burnt.sum()),
        "burning_end": int((w.fire > 0).sum()),
        # --- vías
        "roads_cleared": sim.counters["cleared"],
        "blocked_end": int((w.rubble > 0).sum()),
        "new_blocks": sim.counters["new_blocks"],
        "aftershocks": sim.counters["aftershocks"],
        # --- operación
        "missions_completed": len(rescued) + sim.counters["extinguished"] + sim.counters["cleared"],
        "fuel_used": float(sum(a.stats["fuel_used"] for a in sim.agents)),
        "conflicts": sim.counters["conflicts"],
        "blocked_bumps": sim.counters["move_fail_blocked"],
        "agents_damaged": sim.counters["agents_damaged"],
        "reactive_overrides": sum(a.stats["reactive_overrides"] for a in sim.agents),
        "cumulative_reward": float(sim.counters["reward"]),
        # --- cómputo / comunicación
        "decision_latency_ms": 1000 * float(np.mean(lat)) if lat else 0.0,
        "decision_latency_p95_ms": 1000 * float(np.percentile(lat, 95)) if lat else 0.0,
        "vi_calls": vi_calls,
        "vi_mean_iters": vi_iters / vi_calls if vi_calls else 0.0,
        "vi_mean_ms": 1000 * vi_sec / vi_calls if vi_calls else 0.0,
        "messages_sent": sim.bus.stats["sent"],
        "messages_lost": sim.bus.stats["lost"],
        "comm_payload": sim.bus.stats["payload"],
        "mean_belief_entropy": float(np.mean(sim.series["entropy"])) if sim.series["entropy"] else float("nan"),
        "final_belief_entropy": float(sim.series["entropy"][-1]) if sim.series["entropy"] else float("nan"),
        "cnp_awarded": cnp.get("awarded", 0), "cnp_done": cnp.get("done", 0),
        "cnp_failed": cnp.get("failed", 0), "cnp_timeouts": cnp.get("timeouts", 0),
        "cnp_busy_conflicts": cnp.get("busy_conflicts", 0),
        "wall_time_s": getattr(sim, "wall_time", float("nan")),
    }
    return m
