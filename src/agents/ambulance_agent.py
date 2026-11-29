"""Ambulancia de Rescate Médico: localiza, excava, carga y traslada civiles."""
from __future__ import annotations

import numpy as np

from .base_agent import BaseAgent
from ..algorithms.planning import survival_prob
from ..communication import messages as M


class AmbulanceAgent(BaseAgent):
    role = "ambulance"
    task_kind = "rescue"
    belief_var = "civ"
    symbol = "^"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.load = []               # civiles transportados
        self.fire_wait = 0

    def refuel_points(self):
        return list(self.map.depots) + list(self.map.hospitals)

    def feasible(self, target):
        return super().feasible(target) and len(self.load) < self.cfg.amb_capacity

    def utility(self, target, eta, cfp=None):
        """U_rescue = 100 * p_civ * P(sobrevive | ETA + excavación + traslado) + 5.

        Prioriza por gravedad (salud estimada) y tiempo de supervivencia."""
        b = self.belief
        hp = b.civ_hp[target]
        hp = 60.0 if np.isnan(hp) else hp
        decay = 0.5 * (self.cfg.civ_decay_min + self.cfg.civ_decay_max)
        to_hosp = 1.2 * min(abs(target[0] - h[0]) + abs(target[1] - h[1]) for h in self.map.hospitals)
        total = eta + 2 + to_hosp
        ps = survival_prob(hp, decay, total)
        urgency = 1.0 + (100.0 - hp) / 100.0        # más grave => más urgente
        return 100.0 * b.p_civ[target] * ps * urgency / 2.0 + 5.0

    def role_goal(self, sim):
        if self.load:
            return list(self.map.hospitals), "unload"
        return None

    def act_on_task(self, sim):
        tgt = self.task["target"]
        if sim.world.fire[tgt] >= 2:
            self.fire_wait += 1
            self.intent = "espera extinción"
            if self.fire_wait == 1:
                self.request_assistance(sim, "extinguish", tgt)
                sim.log(sim.t, "request_fire_support", agent=self.id, target=tgt)
            if self.fire_wait > 12:
                self.fire_wait = 0
                self.report(sim, M.FAILURE, "fire")
                return ("stay",)
            return ("stay",)
        self.fire_wait = 0
        self.intent = "excavando"
        return ("rescue", tgt)

    def on_loaded(self, sim, civ):
        self.load.append(civ)
        self.belief.set_certain("civ", civ.pos, False)
        self.certain_out.append(("civ", civ.pos, False))
        if self.task and self.task["target"] == civ.pos:
            self.report(sim, M.INFORM_DONE)
        self.planner.invalidate()
