"""Agente de campo híbrido (estilo InteRRaP / TouringMachines).

Capas (de mayor a menor prioridad de control):
  1. Capa REACTIVA      : reglas situación->acción de latencia mínima
                          (evacuar zona de réplica / fuego intenso, reaccionar a una
                          vía bloqueada encontrada, combustible crítico, avería).
  2. Capa COOPERATIVA   : participación en Contract-Net y difusión de observaciones.
  3. Capa DELIBERATIVA  : selección de objetivos por utilidad esperada descontada y
                          navegación con Value Iteration sobre la creencia b_t.
Arbitraje: subsunción — si una regla reactiva se dispara, su acción reemplaza a la
del plan deliberativo en ese paso (el plan se conserva y se re-evalúa después).

Modos de decisión (para la experimentación):
  hybrid   : creencias bayesianas + comunicación + Contract-Net + VI (propuesto)
  nocoord  : creencias bayesianas + VI, sin comunicación (ablación)
  oracle   : observabilidad total + asignación centralizada + VI (referencia MDP)
  reactive : sin creencias (sobrescribe), sin comunicación, navegación voraz
"""
from __future__ import annotations

import time

import numpy as np

from .behaviours import (
    CooperativeCNPBehaviour,
    DeliberativeVIBehaviour,
    JadeAgentBase,
    ReactiveSafetyBehaviour,
)
from ..algorithms.belief_state import BeliefState
from ..algorithms.planning import RoutePlanner, bfs_distances, est_distance, box_sum, hazard_map
from ..communication import messages as M
from ..environment.urban_map import DIRS

BELIEF_MODE = {"hybrid": "bayes", "nocoord": "bayes", "reactive": "overwrite", "oracle": "truth"}


class BaseAgent(JadeAgentBase):
    role = "base"
    task_kind = None
    belief_var = None

    def __init__(self, aid, pos, cfg, umap, rng, mode, home_sector):
        self.id = aid
        self._init_jade(aid)
        self.pos = tuple(pos)
        self.cfg = cfg
        self.map = umap
        self.rng = rng
        self.mode = mode
        self.home_sector = home_sector
        self.belief = BeliefState(umap, cfg, BELIEF_MODE[mode])
        self.planner = RoutePlanner(cfg, rng)
        self.planner_opt = RoutePlanner(cfg, rng)   # plan "optimista" a través de escombros
        self.requested = {}                          # celda -> último paso en que se solicitó despeje
        self.fuel = cfg.fuel_max
        self.status = "ok"                 # ok | damaged | stranded
        self.damage_timer = 0
        self.task = None                   # dict(tid, kind, target, manager, t)
        self.pending = None                # (tid, manager, t) oferta enviada
        self.refuel_mode = False
        self.explore_goal = None
        self.explore_t = -999
        self.move_failed = None            # celda bloqueada encontrada en el último paso
        self.wait_streak = 0               # pasos consecutivos esperando por congestión
        self.seen_batches = set()
        self.certain_out = []              # información cierta a difundir
        self.last_obs = None
        self.intent = "idle"
        self.goal_cells = []
        self.layer = "-"
        self.stats = {"fuel_used": 0.0, "moves": 0, "waits": 0, "latency": [], "reactive_overrides": 0,
                      "tasks_done": 0, "proposals": 0}
        self._coop_behaviour = CooperativeCNPBehaviour(self)
        self._reactive_behaviour = ReactiveSafetyBehaviour(self)
        self._deliberative_behaviour = DeliberativeVIBehaviour(self)

    def setup(self):
        """Registra los comportamientos InteRRaP estilo JADE del agente."""
        if not self.behaviours:
            self.add_behaviour(self._coop_behaviour)
            self.add_behaviour(self._reactive_behaviour)
            self.add_behaviour(self._deliberative_behaviour)

    # ================================================================ estado
    def damage(self, steps):
        self.status = "damaged"
        self.damage_timer = max(self.damage_timer, steps)

    def tick(self):
        if self.status == "damaged":
            self.damage_timer -= 1
            if self.damage_timer <= 0:
                self.status = "ok"
        if self.fuel <= 0 and self.status == "ok":
            self.status = "stranded"

    @property
    def idle(self):
        return self.task is None

    def sector(self):
        return self.map.sector_of(self.pos)

    def refuel_points(self):
        return list(self.map.depots)

    # ============================================================ percepción
    def perceive(self, obs, t, world=None):
        if self.mode == "oracle":
            self.belief.sync_truth(world)
        else:
            self.belief.predict()
            self.belief.update(obs, t)
        if self.move_failed is not None:
            self.belief.set_certain("blk", self.move_failed, True)
        self.last_obs = obs

    def receive_batches(self, batches, t):
        for b in batches:
            if b["bid"] in self.seen_batches or b["sender"] == self.id:
                continue
            self.seen_batches.add(b["bid"])
            self.belief.update(b, t)
            for var, cell, val in b.get("certain", []):
                self.belief.set_certain(var, tuple(cell), val)

    # ========================================================= comunicación
    def send(self, sim, perf, receiver, content):
        sim.bus.send(M.Message(perf, self.id, receiver, content, sim.t, conversation_id=content.get("tid", "")))

    def broadcast_observation(self, sim):
        if self.mode != "hybrid" or self.last_obs is None:
            return
        o = self.last_obs
        batch = {k: o[k] for k in ("rr", "cc", "eps", "blk", "civ", "fire", "hp", "fint")}
        batch.update(bid=f"{self.id}@{sim.t}", sender=self.id, certain=list(self.certain_out))
        self.certain_out = []
        content = {"obs": batch, "pos": self.pos, "status": self.status, "fuel": self.fuel,
                   "role": self.role, "task": self.task["tid"] if self.task else None}
        self.send(sim, M.INFORM, sim.coordinator_id(self.sector()), content)

    def process_messages(self, sim):
        t = sim.t
        cfps = []
        for msg in sim.bus.inbox(self.id):
            p = msg.performative
            if p == M.INFORM:
                self.receive_batches(msg.content.get("batches", []), t)
            elif p == M.CFP:
                cfps.append(msg)
            elif p == M.ACCEPT:
                c = msg.content
                if self.task is not None and self.task.get("tentative") and \
                        tuple(self.task["target"]) == tuple(c["target"]):
                    self.task.update(tid=c["tid"], manager=msg.sender, tentative=False)
                    self.pending = None
                    self.send(sim, M.AGREE, msg.sender, {"tid": c["tid"]})
                    sim.log(t, "agent_commit", agent=self.id, tid=c["tid"], target=tuple(c["target"]))
                elif self.task is None and self.feasible(c["target"]):
                    self.task = {"tid": c["tid"], "kind": c["kind"], "target": tuple(c["target"]),
                                 "manager": msg.sender, "t": t}
                    self.pending = None
                    self.planner.invalidate()
                    self.send(sim, M.AGREE, msg.sender, {"tid": c["tid"]})
                    sim.log(t, "agent_commit", agent=self.id, tid=c["tid"], target=tuple(c["target"]))
                else:
                    self.send(sim, M.FAILURE, msg.sender, {"tid": c["tid"], "reason": "busy"})
            elif p == M.REJECT:
                if self.pending and (self.pending[0] == msg.content["tid"]
                                     or self.pending[3] == tuple(msg.content["target"])):
                    self.pending = None
                if self.task is not None and self.task.get("tentative") and \
                        tuple(self.task["target"]) == tuple(msg.content["target"]):
                    self.task = None          # otro agente ya tiene la tarea: se abandona
                    self.planner.invalidate()
            elif p == M.CANCEL:
                if self.task and self.task["tid"] == msg.content["tid"]:
                    sim.log(t, "agent_task_cancelled", agent=self.id, tid=self.task["tid"],
                            reason=msg.content.get("reason"))
                    self.task = None
        if cfps or (self.task is None and self.pending is None) or \
                (self.task is not None and self.task.get("tentative")):
            self.handle_cfps(sim, cfps)

    def handle_cfps(self, sim, cfps):
        """Participante Contract-Net con autonomía local.

        Evalúa (a) las CFP recibidas y (b) los objetivos que su PROPIA creencia
        detecta; oferta sólo a la mejor opción (racionalidad local). Si la mejor
        opción es local, envía una propuesta no solicitada (FIPA-Propose) al
        coordinador del sector del objetivo, quien la acepta sólo si nadie más tiene
        la tarea (deconflicción descentralizada)."""
        t = sim.t
        if self.pending and t - self.pending[2] > 4:
            self.pending = None
            if self.task is not None and self.task.get("tentative"):
                self.task = None          # sin respuesta (mensaje perdido): se libera
        busy = self.task is not None or self.pending is not None or self.status != "ok" or self.refuel_mode
        best, best_bid, local_best = None, -np.inf, None
        if not busy:
            dist = self.distance_map()
            for msg in cfps:
                c = msg.content
                tgt = tuple(c["target"])
                if not self.feasible(tgt):
                    continue
                eta = est_distance(dist, self.access_cells(tgt), self.pos)
                if self.fuel < eta + self.fuel_margin(tgt):
                    continue
                bid = (self.cfg.gamma ** eta) * self.utility(tgt, eta, c)
                if bid > best_bid:
                    best, best_bid = msg, bid
            for tgt in self.candidate_targets():
                if not self.feasible(tgt):
                    continue
                eta = est_distance(dist, self.access_cells(tgt), self.pos)
                if self.fuel < eta + self.fuel_margin(tgt):
                    continue
                bid = (self.cfg.gamma ** eta) * self.utility(tgt, eta)
                if bid > best_bid:
                    best, best_bid, local_best = None, bid, tgt
        for msg in cfps:
            if msg is best:
                self.send(sim, M.PROPOSE, msg.sender, {"tid": msg.content["tid"], "bid": best_bid})
                self.pending = (msg.content["tid"], msg.sender, t, tuple(msg.content["target"]))
                self.stats["proposals"] += 1
            else:
                self.send(sim, M.REFUSE, msg.sender, {"tid": msg.content["tid"]})
        if local_best is not None:
            coord = sim.coordinator_id(self.map.sector_of(local_best))
            self.send(sim, M.PROPOSE, coord, {"tid": None, "kind": self.task_kind, "target": local_best,
                                              "bid": best_bid, "unsolicited": True})
            self.pending = (None, coord, t, local_best)
            self.stats["proposals"] += 1
            # compromiso tentativo: avanza hacia el objetivo mientras espera la respuesta
            self.task = {"tid": f"{self.id}-tent-{t}", "kind": self.task_kind, "target": local_best,
                         "manager": None, "t": t, "tentative": True}
            self.planner.invalidate()
    def report(self, sim, perf, reason=None):
        """Notifica al coordinador el resultado de la tarea (modo híbrido)."""
        if self.task is None:
            return
        if self.mode == "hybrid" and self.task.get("manager"):
            content = {"tid": self.task["tid"]}
            if reason:
                content["reason"] = reason
            self.send(sim, perf, self.task["manager"], content)
        if perf == M.INFORM_DONE:
            self.stats["tasks_done"] += 1
        sim.log(sim.t, "agent_" + ("done" if perf == M.INFORM_DONE else "failure"), agent=self.id,
                tid=self.task["tid"], reason=reason)
        self.task = None
        self.planner.invalidate()

    def request_assistance(self, sim, kind, cell):
        if self.mode == "hybrid":
            self.send(sim, M.REQUEST, sim.coordinator_id(self.map.sector_of(cell)),
                      {"kind": kind, "target": cell})

    # ======================================================== utilidades rol
    def access_cells(self, target):
        return self.map.access.get(target, [target])

    def feasible(self, target):
        return self.status == "ok" and not self.refuel_mode

    def fuel_margin(self, target):
        d = min(abs(target[0] - p[0]) + abs(target[1] - p[1]) for p in self.refuel_points())
        return 1.3 * d + 8

    def utility(self, target, eta, cfp=None):
        raise NotImplementedError

    def target_belief(self, target):
        return self.belief.__dict__["p_" + self.belief_var][target]

    def candidate_targets(self):
        arr = self.belief.__dict__["p_" + self.belief_var]
        thr = self.cfg.task_threshold if self.mode != "reactive" else 0.5
        return [tuple(x) for x in np.argwhere(arr > thr)]

    def act_on_task(self, sim):
        raise NotImplementedError

    def role_goal(self, sim):
        return None

    # ======================================================== percepción mapa
    def pass_prob(self):
        """p(n) = 1 - b_blk(n); celdas casi ciertamente bloqueadas (b>0.95) se tratan como
        intransitables para que el VI no "pruebe" escombros conocidos."""
        b = self.belief.p_blk
        return np.where(self.map.traversable & (b <= 0.95), 1.0 - b, 0.0)

    def distance_map(self):
        passable = self.map.traversable & (self.belief.p_blk < 0.5)
        return bfs_distances(passable, [self.pos])

    def hazard(self, sim):
        h = hazard_map(self.map, self.belief.p_fire, self.belief.fire_int, sim.world.danger > 0)
        return h * 0.2 if self.role == "fire" else h

    # ======================================================= ciclo de control
    def decide(self, sim):
        t0 = time.perf_counter()
        self.layer = "-"
        self._coop_behaviour.action(sim)
        if self.status != "ok":
            self.intent = self.status
            action = ("stay",)
        else:
            self.check_task_validity(sim)
            if self.mode in ("nocoord", "reactive") and self.task is None:
                self.self_select(sim)
            action = self._reactive_behaviour.action(sim)
            if action is not None:
                self.layer = "reactiva"
                self.stats["reactive_overrides"] += 1
            else:
                self.layer = "deliberativa"
                action = self._deliberative_behaviour.action(sim)
        self.move_failed = None
        self.stats["latency"].append(time.perf_counter() - t0)
        return action

    # ----------------------------------------------------------- reactiva
    def reactive_layer(self, sim):
        w = sim.world
        r, c = self.pos
        # R1: zona de réplica activa y el objetivo no está en ella -> evacuar
        goal_in_danger = any(w.danger[g] > 0 for g in self.goal_cells) if self.goal_cells else False
        if w.danger[r, c] > 0 and not goal_in_danger:
            epi = w.aftershocks[-1][1:3] if w.aftershocks else None
            step = self.escape_step(lambda cell: w.danger[cell] > 0, away_from=epi)
            if step is not None:
                self.intent = "evacuar réplica"
                return ("move", step)
        # R2: fuego intenso adyacente (no brigadas) -> alejarse
        if self.role != "fire":
            hot = any(w.fire[n] >= 3 for n in self.map.neighbors4(r, c))
            if hot and not (self.task and self.task["target"] in set(self.map.neighbors4(r, c))):
                step = self.escape_step(lambda cell: any(w.fire[n] >= 3 for n in self.map.neighbors4(*cell)))
                if step is not None:
                    self.intent = "evitar fuego"
                    return ("move", step)
        # R3: vía bloqueada encontrada -> solicitar despeje y replanificar (o despejar)
        if self.move_failed is not None:
            cell = self.move_failed
            self.planner.invalidate()
            if self.role == "rubble":
                self.intent = "despeje reactivo"
                return ("clear", cell)
            self.request_assistance(sim, "clear", cell)
            sim.log(sim.t, "blocked_route", agent=self.id, cell=cell)
        # R4: congestión persistente (posible bloqueo mutuo) -> maniobra lateral aleatoria
        if self.wait_streak >= 3:
            self.wait_streak = 0
            opts = [(dr, dc) for dr, dc in DIRS
                    if self.map.inside(self.pos[0] + dr, self.pos[1] + dc)
                    and self.map.traversable[self.pos[0] + dr, self.pos[1] + dc]
                    and self.belief.p_blk[self.pos[0] + dr, self.pos[1] + dc] < 0.5]
            if opts:
                self.intent = "evitar congestión"
                self.planner.invalidate()
                return ("move", opts[int(self.rng.integers(len(opts)))])
        return None

    def escape_step(self, is_bad, away_from=None):
        """Paso de evasión: hacia una celda segura; si todas son peligrosas, la que más
        aleja del epicentro (gradiente de seguridad)."""
        def far(cell):
            if away_from is None:
                return 0
            return -max(abs(cell[0] - away_from[0]), abs(cell[1] - away_from[1]))
        opts = []
        for dr, dc in DIRS:
            n = (self.pos[0] + dr, self.pos[1] + dc)
            if self.map.inside(*n) and self.map.traversable[n] and self.belief.p_blk[n] < 0.5:
                opts.append((is_bad(n), far(n), self.rng.random(), (dr, dc)))
        if not opts:
            return None
        opts.sort()
        if not opts[0][0]:
            return opts[0][3]
        if away_from is not None and opts[0][1] < far(self.pos):
            return opts[0][3]
        return None

    # -------------------------------------------------------- deliberativa
    def current_goal(self, sim):
        if not self.refuel_mode:
            d = min(abs(self.pos[0] - p[0]) + abs(self.pos[1] - p[1]) for p in self.refuel_points())
            if self.fuel < 1.6 * d + 10 or self.needs_resupply():
                self.refuel_mode = True
                sim.log(sim.t, "refuel_mode", agent=self.id, fuel=round(self.fuel, 1))
                if self.task is not None:
                    self.report(sim, M.FAILURE, "resources")
        if self.refuel_mode:
            return self.refuel_points(), "refuel"
        g = self.role_goal(sim)
        if g is not None:
            return g
        if self.task is not None:
            return self.access_cells(self.task["target"]), "task"
        return self.exploration_goal(sim), "explore"

    def needs_resupply(self):
        return False

    def deliberative_layer(self, sim):
        goal, purpose = self.current_goal(sim)
        self.goal_cells = goal
        if not goal:
            self.intent = "espera"
            return ("stay",)
        if self.pos in goal:
            if purpose == "refuel":
                self.intent = "reabastecer"
                return ("refuel",)
            if purpose == "task":
                return self.act_on_task(sim)
            if purpose == "unload":
                self.intent = "entregar víctima"
                return ("unload",)
            self.explore_goal = None
            self.intent = "espera" if self.mode == "oracle" else "explorar"
            return ("stay",)
        self.intent = {"task": f"→ {self.task['kind'] if self.task else ''}", "refuel": "→ depósito",
                       "unload": "→ hospital", "explore": "explorar"}.get(purpose, purpose)
        step = self.navigate(sim, goal, (purpose, tuple(goal[:3])))
        if step == (0, 0):
            return ("stay",)
        return ("move", step)

    def navigate(self, sim, goal, key):
        if self.mode == "reactive":
            return self.greedy_step(goal)
        pp, hz = self.pass_prob(), self.hazard(sim)
        step = self.planner.next_move(self.pos, goal, key, pp, hz, sim.t)
        floor = -self.cfg.step_cost / (1.0 - self.cfg.gamma)
        if self.planner.V[self.pos] > floor + 0.5:
            return step
        # No existe ruta creída transitable: plan optimista que atraviesa escombros
        # (p_pass >= 0.3) y solicitud de despeje del primer tramo bloqueado.
        pp2 = np.where(self.map.traversable, np.maximum(pp, 0.3), 0.0)
        step = self.planner_opt.next_move(self.pos, goal, key + ("opt",), pp2, hz, sim.t)
        for i, cell in enumerate(self.planner_opt.path[1:]):
            if self.belief.p_blk[cell] > 0.5:
                if sim.t - self.requested.get(cell, -999) > 15:
                    self.requested[cell] = sim.t
                    self.request_assistance(sim, "clear", cell)
                    sim.log(sim.t, "route_clear_request", agent=self.id, cell=cell)
                if i == 0 and self.role != "rubble":
                    self.intent = "espera despeje"
                    return (0, 0)
                break
        self.planner.path = self.planner_opt.path
        return step

    def greedy_step(self, goal):
        """Navegación reactiva: paso que reduce la distancia Manhattan (sin planificación)."""
        def md(cell):
            return min(abs(cell[0] - g[0]) + abs(cell[1] - g[1]) for g in goal)
        cur = md(self.pos)
        best, opts = [], []
        for dr, dc in DIRS:
            n = (self.pos[0] + dr, self.pos[1] + dc)
            if self.map.inside(*n) and self.map.traversable[n] and self.belief.p_blk[n] < 0.5:
                opts.append((dr, dc))
                if md(n) < cur:
                    best.append((dr, dc))
        if best and self.rng.random() > 0.1:
            return best[int(self.rng.integers(len(best)))]
        if opts:
            return opts[int(self.rng.integers(len(opts)))]
        return (0, 0)

    def exploration_goal(self, sim):
        """Exploración activa: maximiza la reducción esperada de entropía descontada."""
        t = sim.t
        if self.mode == "oracle":
            return [self.pos]
        if self.explore_goal is not None and t - self.explore_t < 12 and self.explore_goal != self.pos:
            return [self.explore_goal]
        street = self.map.traversable
        if self.mode == "reactive":
            cells = np.argwhere(street)
            self.explore_goal = tuple(cells[int(self.rng.integers(len(cells)))])
        else:
            info = box_sum(self.belief.info_map(), self.cfg.sensor_radius)
            dist = self.distance_map()
            ok = street & (dist >= 3)
            score = np.where(ok, info * (self.cfg.gamma ** np.maximum(dist, 0)), -1.0)
            score = score * np.where(self.map.sector_map == self.home_sector, 1.5, 1.0)
            if score.max() <= 0:
                cells = np.argwhere(street)
                self.explore_goal = tuple(cells[int(self.rng.integers(len(cells)))])
            else:
                self.explore_goal = tuple(np.unravel_index(int(np.argmax(score)), score.shape))
        self.explore_t = t
        return [self.explore_goal]

    # ------------------------------------------- autoselección (sin CNP)
    def self_select(self, sim):
        cands = [c for c in self.candidate_targets() if self.feasible(c)]
        if not cands:
            return
        if self.mode == "reactive":
            tgt = min(cands, key=lambda c: abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1]))
        else:
            dist = self.distance_map()
            best, bv = None, -np.inf
            for c in cands:
                eta = est_distance(dist, self.access_cells(c), self.pos)
                v = (self.cfg.gamma ** eta) * self.utility(c, eta)
                if v > bv:
                    best, bv = c, v
            tgt = best
        self.task = {"tid": f"{self.id}-self-{sim.t}", "kind": self.task_kind, "target": tgt,
                     "manager": None, "t": sim.t}
        self.planner.invalidate()

    def check_task_validity(self, sim):
        if self.task is None:
            return
        if self.target_belief(self.task["target"]) < 0.3:
            self.report(sim, M.FAILURE, "resolved")
