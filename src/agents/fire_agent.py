"""Brigada contra Incendios: detecta, prioriza y extingue focos; gestiona agua."""
from __future__ import annotations

from .base_agent import BaseAgent
from ..communication import messages as M

HOSE_RANGE = 2


class FireAgent(BaseAgent):
    role = "fire"
    task_kind = "extinguish"
    belief_var = "fire"
    symbol = "o"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.water = self.cfg.water_max

    def access_cells(self, target):
        return self.map.access_within(target, HOSE_RANGE)

    def needs_resupply(self):
        return self.water <= 0

    def feasible(self, target):
        return super().feasible(target) and self.water > 0

    def utility(self, target, eta, cfp=None):
        """U_fire = p_fire*(20*k + 50*[civil amenazado] + 5*vecinos combustibles) + bonificación por solicitud."""
        b = self.belief
        k = max(1.0, b.fire_int[target])
        r, c = target
        threat, burnable = 0, 0
        for i in range(max(0, r - 1), min(self.map.H, r + 2)):
            for j in range(max(0, c - 1), min(self.map.W, c + 2)):
                if b.p_civ[i, j] > 0.5:
                    threat = 1
                if self.map.building[i, j] and b.p_fire[i, j] < 0.5:
                    burnable += 1
        req = cfp.get("requests", 0) if cfp else 0
        return b.p_fire[target] * (20.0 * k + 50.0 * threat + 5.0 * burnable / 4.0) + 30.0 * req

    def act_on_task(self, sim):
        self.intent = "extinguiendo"
        return ("extinguish", self.task["target"])

    def on_extinguished(self, sim, cell):
        self.belief.set_certain("fire", cell, False)
        self.certain_out.append(("fire", cell, False))
        if self.task and self.task["target"] == cell:
            self.report(sim, M.INFORM_DONE)
