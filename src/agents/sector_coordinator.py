"""Agente Coordinador de Sector.

No es un controlador central omnisciente: sólo conoce lo que los agentes de campo le
reportan (mensajes con pérdidas), mantiene su propia creencia b^k_t del sector,
genera tareas cuando la creencia supera un umbral, actúa como *manager* del
Contract-Net para las tareas de SU sector, retransmite observaciones a los agentes
de su sector y a los coordinadores pares (coordinación inter-sector), y escala las
CFP sin ofertas a todo el equipo.
"""
from __future__ import annotations

import time

import numpy as np

from .behaviours import CoordinatorCNPBehaviour, JadeAgentBase
from ..algorithms.belief_state import BeliefState
from ..communication import messages as M
from ..communication.contract_net import ContractNetManager, ROLE_OF_KIND


class SectorCoordinator(JadeAgentBase):
    role = "coordinator"
    symbol = "*"

    def __init__(self, aid, sector, cfg, umap, bus, logger, util_agents):
        self.id = aid
        self._init_jade(aid)
        self.sector = sector
        self.cfg = cfg
        self.map = umap
        self.bus = bus
        self.belief = BeliefState(umap, cfg, "bayes")
        self.cnp = ContractNetManager(self, cfg, bus, logger)
        self.registry = {}          # agent_id -> (rol, posición conocida, t)  [Directory Facilitator]
        self.idle = {}              # agent_id -> disponible según su último informe
        self.peers = []
        self.seen = set()
        self.util_agents = util_agents   # agentes "plantilla" por rol para evaluar utilidad con mi creencia
        self.latency = []
        self.pos = umap.sector_centers[sector]
        self.mask = umap.sector_map == sector
        self._cnp_behaviour = CoordinatorCNPBehaviour(self)

    def setup(self):
        if not self.behaviours:
            self.add_behaviour(self._cnp_behaviour)

    def registry_by_role(self):
        """Participantes potenciales: agentes disponibles según el último informe
        (si no hay disponibles se invita a todos los del rol)."""
        out = {}
        for aid, (role, pos, _) in self.registry.items():
            out.setdefault(role, []).append((aid, self.map.sector_of(pos), self.idle.get(aid, True)))
        res = {}
        for role, lst in out.items():
            free = [(a, s) for a, s, i in lst if i]
            res[role] = free if free else [(a, s) for a, s, _ in lst]
        return res

    def step(self, sim):
        self._cnp_behaviour.action(sim)

    def _step_logic(self, sim):
        t0 = time.perf_counter()
        t = sim.t
        self.belief.predict()
        own_batches, all_new = [], []
        for msg in self.bus.inbox(self.id):
            p, c = msg.performative, msg.content
            if p == M.INFORM:
                if "obs" in c:      # informe directo de un agente de campo
                    self.registry[msg.sender] = (c["role"], tuple(c["pos"]), t)
                    self.idle[msg.sender] = c["task"] is None and c["status"] == "ok"
                    b = c["obs"]
                    if b["bid"] not in self.seen:
                        self.seen.add(b["bid"])
                        self._apply(b, t)
                        own_batches.append(b)
                        all_new.append(b)
                for b in c.get("batches", []):   # retransmisión de un coordinador par
                    if b["bid"] not in self.seen:
                        self.seen.add(b["bid"])
                        self._apply(b, t)
                        all_new.append(b)
                for aid, info in c.get("registry", {}).items():
                    if aid not in self.registry or self.registry[aid][2] < info[2]:
                        self.registry[aid] = (info[0], tuple(info[1]), info[2])
                        self.idle[aid] = info[3]
            elif p == M.REQUEST:
                key = (c["kind"], tuple(c["target"]))
                task = self.cnp.active(key)
                if task is None and self.map.sector_of(tuple(c["target"])) == self.sector:
                    task = self.cnp.upsert(c["kind"], tuple(c["target"]), 10.0, t)
                if task is not None:
                    task.requests += 1
                    task.utility += 15.0
                    sim.log(t, "request_received", coord=self.id, kind=c["kind"], target=tuple(c["target"]),
                            from_=msg.sender)
                elif self.map.sector_of(tuple(c["target"])) != self.sector:
                    # reenviar al coordinador responsable del sector del objetivo
                    self.bus.send(M.Message(M.REQUEST, self.id, sim.coordinator_id(self.map.sector_of(tuple(c["target"]))),
                                            c, t))
            else:
                self.cnp.handle(msg, t)
        # retransmisión (difusión) de observaciones
        local_reg = {a: (r, p, tt, self.idle.get(a, True)) for a, (r, p, tt) in self.registry.items()
                     if self.map.sector_of(p) == self.sector}
        if own_batches or local_reg:
            for peer in self.peers:
                self.bus.send(M.Message(M.INFORM, self.id, peer, {"batches": own_batches, "registry": local_reg}, t))
        if all_new:
            for aid, (role, pos, _) in self.registry.items():
                if self.map.sector_of(pos) == self.sector:
                    self.bus.send(M.Message(M.INFORM, self.id, aid, {"batches": all_new}, t))
        self.generate_tasks(t, sim)
        self.cnp.timeouts(t)
        self.cnp.evaluate(t)
        self.cnp.announce(t, self.registry_by_role())
        self.latency.append(time.perf_counter() - t0)

    def _apply(self, batch, t):
        self.belief.update(batch, t)
        for var, cell, val in batch.get("certain", []):
            self.belief.set_certain(var, tuple(cell), val)

    def generate_tasks(self, t, sim):
        thr = self.cfg.task_threshold
        b = self.belief
        for kind, var in (("rescue", "civ"), ("extinguish", "fire"), ("clear", "blk")):
            arr = b.__dict__["p_" + var]
            proto = self.util_agents[ROLE_OF_KIND[kind]]
            hot = np.argwhere((arr > thr) & self.mask)
            for cell in map(tuple, hot):
                task = self.cnp.active((kind, cell))
                extra = {"requests": task.requests} if task else {"requests": 0}
                proto.belief = b
                u = proto.utility(cell, 0.0, extra) + (15.0 * task.requests if task else 0.0)
                self.cnp.upsert(kind, cell, u, t)
            # cancelar tareas cuya creencia cayó (objetivo resuelto o falso positivo)
            for key, task in list(self.cnp.tasks.items()):
                if task.kind == kind and task.status in ("open", "announced", "awarded", "agreed") \
                        and arr[task.target] < 0.3:
                    self.cnp.cancel(key, t, "belief_dropped")
