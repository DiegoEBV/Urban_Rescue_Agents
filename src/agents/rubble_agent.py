"""Unidad de Remoción de Escombros (análoga a PoliceForce en RoboCup Rescue)."""
from __future__ import annotations

from .base_agent import BaseAgent
from ..communication import messages as M


class RubbleAgent(BaseAgent):
    role = "rubble"
    task_kind = "clear"
    belief_var = "blk"
    symbol = "s"

    def access_cells(self, target):
        return [n for n in self.map.neighbors4(*target) if self.map.traversable[n]] or [target]

    def utility(self, target, eta, cfp=None):
        """U_clear = p_blk * (5 + 15*solicitudes + 10*[cerca de víctima/fuego creído])."""
        b = self.belief
        requests = cfp.get("requests", 0) if cfp else 0
        r, c = target
        near = 0
        for i in range(max(0, r - 2), min(self.map.H, r + 3)):
            for j in range(max(0, c - 2), min(self.map.W, c + 3)):
                if b.p_civ[i, j] > 0.5 or b.p_fire[i, j] > 0.5:
                    near = 1
                    break
        base = 5.0 + 15.0 * requests + 10.0 * near
        if self.map.sector_of(target) == self.home_sector:
            base *= 1.1
        return b.p_blk[target] * base

    def act_on_task(self, sim):
        self.intent = "despejando"
        return ("clear", self.task["target"])

    def on_cleared(self, sim, cell):
        self.belief.set_certain("blk", cell, False)
        self.certain_out.append(("blk", cell, False))
        if self.task and self.task["target"] == cell:
            self.report(sim, M.INFORM_DONE)
