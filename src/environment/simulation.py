"""Motor de simulación: ciclo percepción -> comunicación -> decisión -> acción -> dinámica."""
from __future__ import annotations

import json
import time
from typing import Dict, List

import numpy as np

from .urban_map import UrbanMap
from .disaster_events import World, DisasterEventGenerator
from ..agents.rubble_agent import RubbleAgent
from ..agents.ambulance_agent import AmbulanceAgent
from ..agents.fire_agent import FireAgent, HOSE_RANGE
from ..agents.sector_coordinator import SectorCoordinator
from ..algorithms.planning import bfs_distances, est_distance
from ..communication.messages import MessageBus

# Recompensa de equipo R(s,a) en "equivalentes-vida" (1 vida = 100)
R_RESCUE, R_DEATH, R_EXTINGUISH, R_BURNT, R_CLEAR, R_FUEL = 100.0, -100.0, 10.0, -5.0, 1.0, -0.05


class Simulation:
    def __init__(self, cfg):
        self.cfg = cfg
        ss = np.random.SeedSequence(cfg.seed)
        s_world, s_events, s_agents, s_obs, s_comm, s_act = ss.spawn(6)
        self.rng_world = np.random.default_rng(s_world)
        self.rng_events = np.random.default_rng(s_events)
        self.rng_agents = np.random.default_rng(s_agents)
        self.rng_obs = np.random.default_rng(s_obs)
        self.rng_act = np.random.default_rng(s_act)
        self.map = UrbanMap(cfg.grid_size, cfg.block)
        self.world = World(cfg, self.map, self.rng_world)
        self.bus = MessageBus(np.random.default_rng(s_comm))
        self.events: List[dict] = []
        self.t = 0
        self.frames = []
        self.series = {k: [] for k in ("rescued", "dead", "alive_trapped", "burning", "blocked", "reward",
                                       "entropy", "messages")}
        self.counters = {"rescued": 0, "died": 0, "extinguished": 0, "cleared": 0, "burnt": 0,
                         "conflicts": 0, "move_fail_blocked": 0, "reward": 0.0, "aftershocks": 0,
                         "new_blocks": 0, "agents_damaged": 0, "fires_ignited": 0}
        self._build_agents()
        protected = set(self.map.hospitals) | set(self.map.depots) | {a.pos for a in self.agents}
        self.world.initialize(protected)
        self.counters["fires_ignited"] = int(self.world.ever_burned.sum())
        self.event_gen = DisasterEventGenerator(cfg, self.rng_events)
        self.log(0, "init", policy=cfg.policy, seed=cfg.seed, civilians=cfg.n_civilians,
                 blocked=int((self.world.rubble > 0).sum()), fires=int((self.world.fire > 0).sum()))

    # ----------------------------------------------------------------- setup
    def _build_agents(self):
        cfg, m = self.cfg, self.map
        self.agents = []
        specs = [(RubbleAgent, cfg.n_rubble, "R", m.depots), (AmbulanceAgent, cfg.n_ambulance, "A", m.hospitals),
                 (FireAgent, cfg.n_fire, "F", m.depots)]
        for cls, n, pfx, bases in specs:
            for i in range(n):
                base = bases[i % len(bases)]
                home = (m.sector_of(base) + i) % 4 if n > len(bases) else m.sector_of(base)
                self.agents.append(cls(f"{pfx}{i}", base, cfg, m, self.rng_agents, cfg.policy, home))
        self.by_id = {a.id: a for a in self.agents}
        proto = {"rubble": RubbleAgent("proto_r", (0, 0), cfg, m, self.rng_agents, "hybrid", 0),
                 "ambulance": AmbulanceAgent("proto_a", (0, 0), cfg, m, self.rng_agents, "hybrid", 0),
                 "fire": FireAgent("proto_f", (0, 0), cfg, m, self.rng_agents, "hybrid", 0)}
        self.coordinators = [SectorCoordinator(f"C{k}", k, cfg, m, self.bus, self.log, proto) for k in range(4)]
        for c in self.coordinators:
            c.peers = [o.id for o in self.coordinators if o is not c]
            for a in self.agents:     # registro inicial en el Directory Facilitator
                c.registry[a.id] = (a.role, a.pos, 0)

    def coordinator_id(self, sector: int) -> str:
        return f"C{sector}"

    def log(self, t, event, **kw):
        if self.cfg.log_events:
            d = {"t": t, "event": event}
            d.update({k.rstrip("_"): (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()})
            self.events.append(d)

    # ------------------------------------------------------------ percepción
    def observe(self, agent):
        cfg, w, m = self.cfg, self.world, self.map
        rng = self.rng_obs
        R = cfg.sensor_radius - (cfg.dust_radius_penalty if w.dusty else 0)
        r0, c0 = agent.pos
        rs = np.arange(max(0, r0 - R), min(m.H, r0 + R + 1))
        cs = np.arange(max(0, c0 - R), min(m.W, c0 + R + 1))
        rr, cc = [a.ravel() for a in np.meshgrid(rs, cs, indexing="ij")]
        d = np.maximum(np.abs(rr - r0), np.abs(cc - c0))
        e = cfg.noise + (cfg.dust_noise_add if w.dusty else 0.0)
        eps = np.clip(np.where(d <= 1, 0.5 * e, e), 0.0, 0.45)
        n = len(rr)
        u = rng.random((4, n))
        true_blk = (w.rubble[rr, cc] > 0)
        blk = np.where(m.traversable[rr, cc] & ~m.special[rr, cc], true_blk ^ (u[0] < eps), False)
        true_civ = self._civ_present[rr, cc]
        civ = np.where(true_civ, u[1] >= eps, u[1] < eps / 3) & m.edge_building[rr, cc]
        true_fire = w.fire[rr, cc] > 0
        fire = np.where(true_fire, u[2] >= eps / 2, u[2] < eps / 6) & m.building[rr, cc]
        hp = np.where(true_civ & civ, self._civ_hp[rr, cc] + rng.normal(0, 5, n), np.nan)
        fint = np.where(fire, np.maximum(w.fire[rr, cc], 1), 0).astype(float)
        for i in np.flatnonzero(true_civ & civ):
            c = w.civ_at[(rr[i], cc[i])]
            if c.discovered_t is None:
                c.discovered_t = self.t
        return {"rr": rr, "cc": cc, "eps": eps, "blk": blk, "civ": civ, "fire": fire, "hp": hp, "fint": fint}

    def _refresh_civ_maps(self):
        H, W = self.map.H, self.map.W
        self._civ_present = np.zeros((H, W), dtype=bool)
        self._civ_hp = np.zeros((H, W))
        for c in self.world.civilians:
            if c.state == "trapped":
                self._civ_present[c.pos] = True
                self._civ_hp[c.pos] = c.hp

    # -------------------------------------------------------- oráculo (MDP)
    def central_allocation(self):
        """Asignación centralizada con información completa (referencia MDP/oráculo)."""
        w, m, cfg = self.world, self.map, self.cfg
        taken = {a.task["target"] for a in self.agents if a.task}
        pairs = []
        targets = {"rescue": [c.pos for c in w.civilians if c.state == "trapped"],
                   "extinguish": [tuple(x) for x in np.argwhere(w.fire > 0)],
                   "clear": [tuple(x) for x in np.argwhere(w.rubble > 0)]}
        passable = m.traversable & (w.rubble == 0)
        for a in self.agents:
            if a.task is not None or a.status != "ok" or a.refuel_mode or not a.feasible(a.pos):
                continue
            dist = bfs_distances(passable, [a.pos])
            for tgt in targets[a.task_kind]:
                if tgt in taken or not a.feasible(tgt):
                    continue
                eta = est_distance(dist, a.access_cells(tgt), a.pos)
                if a.fuel < eta + a.fuel_margin(tgt):
                    continue
                pairs.append(((cfg.gamma ** eta) * a.utility(tgt, eta), a, tgt))
        pairs.sort(key=lambda x: -x[0])
        used = set()
        for v, a, tgt in pairs:
            if a.id in used or tgt in taken:
                continue
            a.task = {"tid": f"O-{a.id}-{self.t}", "kind": a.task_kind, "target": tgt, "manager": None, "t": self.t}
            a.planner.invalidate()
            used.add(a.id)
            taken.add(tgt)

    # ------------------------------------------------------------------ step
    def step(self):
        cfg, w = self.cfg, self.world
        self.t += 1
        t = self.t
        step_reward = 0.0
        # 1) dinámica exógena: réplicas, fuego, civiles
        ev = self.event_gen.sample(t, self.map)
        if ev is not None:
            center, rad = ev
            nb, dmg = w.aftershock(t, center, rad, self.agents, self.rng_events)
            self.counters["aftershocks"] += 1
            self.counters["new_blocks"] += nb
            self.counters["agents_damaged"] += len(dmg)
            self.log(t, "aftershock", center=center, radius=rad, new_blocks=nb, damaged=dmg)
        n_new, n_burnt = w.step_fire()
        self.counters["fires_ignited"] += n_new
        self.counters["burnt"] += n_burnt
        step_reward += R_BURNT * n_burnt
        died = w.step_civilians(t)
        self.counters["died"] += died
        step_reward += R_DEATH * died
        self._refresh_civ_maps()
        # 2) comunicaciones: entrega de lo enviado en t-1
        self.bus.p_loss = cfg.comm_loss_disrupted if w.comm_disrupted else cfg.comm_loss
        self.bus.deliver()
        # 3) percepción y actualización de creencias
        for a in self.agents:
            a.tick()
            a.perceive(self.observe(a), t, w)
        # 4) coordinación
        if cfg.policy == "hybrid":
            for a in self.agents:
                a.broadcast_observation(self)
            for c in self.coordinators:
                c.step(self)
        elif cfg.policy == "oracle":
            self.central_allocation()
            for c in w.civilians:            # observabilidad total: todo se conoce al instante
                if c.state == "trapped" and c.discovered_t is None:
                    c.discovered_t = t
        # 5) decisión (arquitectura híbrida de cada agente)
        actions = {a.id: a.decide(self) for a in self.agents}
        # 6) ejecución de acciones en el entorno
        step_reward += self._execute(actions)
        # 7) peligro residual en zonas de réplica
        for a in self.agents:
            if w.danger[a.pos] > 0 and a.status == "ok" and self.rng_act.random() < cfg.danger_damage_p:
                a.damage(cfg.damage_repair_steps)
                self.counters["agents_damaged"] += 1
                self.log(t, "agent_damaged", agent=a.id)
        w.tick_timers()
        self.counters["reward"] += step_reward
        self._record(step_reward)

    def _execute(self, actions: Dict[str, tuple]) -> float:
        cfg, w, m = self.cfg, self.world, self.map
        reward = 0.0
        occ = {}
        for a in self.agents:
            occ[a.pos] = occ.get(a.pos, 0) + 1
        order = list(self.agents)
        self.rng_act.shuffle(order)
        for a in order:
            act = actions[a.id]
            kind = act[0]
            if kind == "move":
                dr, dc = act[1]
                n = (a.pos[0] + dr, a.pos[1] + dc)
                if not m.inside(*n) or not m.traversable[n] or a.fuel < cfg.move_fuel:
                    continue
                if w.rubble[n] > 0:
                    a.move_failed = n
                    self.counters["move_fail_blocked"] += 1
                    continue
                if occ.get(n, 0) >= cfg.cell_capacity and not m.special[n]:
                    self.counters["conflicts"] += 1
                    a.stats["waits"] += 1
                    a.wait_streak += 1
                    continue
                a.wait_streak = 0
                a.fuel -= cfg.move_fuel
                a.stats["fuel_used"] += cfg.move_fuel
                reward += R_FUEL * cfg.move_fuel
                if self.rng_act.random() < cfg.slip:
                    continue
                occ[a.pos] -= 1
                occ[n] = occ.get(n, 0) + 1
                a.pos = n
                a.stats["moves"] += 1
            elif kind == "clear":
                cell = act[1]
                if abs(cell[0] - a.pos[0]) + abs(cell[1] - a.pos[1]) <= 1 and w.rubble[cell] > 0:
                    w.rubble[cell] = max(0, w.rubble[cell] - cfg.clear_rate)
                    a.fuel -= cfg.action_fuel
                    a.stats["fuel_used"] += cfg.action_fuel
                    if w.rubble[cell] == 0:
                        self.counters["cleared"] += 1
                        reward += R_CLEAR
                        self.log(self.t, "cleared", agent=a.id, cell=cell)
                        a.on_cleared(self, cell)
                elif w.rubble[cell] == 0:
                    a.on_cleared(self, cell)
            elif kind == "rescue":
                cell = act[1]
                civ = w.trapped_civ(cell)
                if civ is None:
                    a.belief.set_certain("civ", cell, False)
                    a.certain_out.append(("civ", cell, False))
                    continue
                if w.fire[cell] < 2 and len(a.load) < cfg.amb_capacity:
                    if civ.contact_t is None:
                        civ.contact_t = self.t
                    civ.buried -= 1
                    a.fuel -= cfg.action_fuel
                    a.stats["fuel_used"] += cfg.action_fuel
                    if civ.buried <= 0:
                        civ.state = "carried"
                        self.log(self.t, "civilian_loaded", agent=a.id, civ=civ.id, hp=round(civ.hp, 1))
                        a.on_loaded(self, civ)
            elif kind == "extinguish":
                cell = act[1]
                if w.fire[cell] > 0 and a.water > 0 and \
                        max(abs(cell[0] - a.pos[0]), abs(cell[1] - a.pos[1])) <= HOSE_RANGE:
                    a.water -= 1
                    a.fuel -= cfg.action_fuel
                    a.stats["fuel_used"] += cfg.action_fuel
                    if self.rng_act.random() < cfg.extinguish_p:
                        w.fire[cell] -= 1
                        if w.fire[cell] == 0:
                            self.counters["extinguished"] += 1
                            reward += R_EXTINGUISH
                            self.log(self.t, "extinguished", agent=a.id, cell=cell)
                            a.on_extinguished(self, cell)
                elif w.fire[cell] == 0:
                    a.on_extinguished(self, cell)
            elif kind == "refuel":
                if a.pos in a.refuel_points():
                    a.fuel = cfg.fuel_max
                    if hasattr(a, "water"):
                        a.water = cfg.water_max
                    a.refuel_mode = False
                    if a.status == "stranded":
                        a.status = "ok"
            elif kind == "unload":
                if a.pos in m.hospitals:
                    for civ in a.load:
                        if civ.state == "carried":
                            civ.state = "rescued"
                            civ.rescued_t = self.t
                            self.counters["rescued"] += 1
                            reward += R_RESCUE
                            self.log(self.t, "civilian_rescued", agent=a.id, civ=civ.id, hp=round(civ.hp, 1))
                    a.load = []
                    a.planner.invalidate()
        for a in self.agents:     # civiles que murieron durante el traslado
            if hasattr(a, "load"):
                a.load = [c for c in a.load if c.state == "carried"]
        return reward

    # --------------------------------------------------------------- registro
    def _record(self, step_reward):
        w = self.world
        s = self.series
        s["rescued"].append(self.counters["rescued"])
        s["dead"].append(self.counters["died"])
        s["alive_trapped"].append(sum(c.state == "trapped" for c in w.civilians))
        s["burning"].append(int((w.fire > 0).sum()))
        s["blocked"].append(int((w.rubble > 0).sum()))
        s["reward"].append(self.counters["reward"])
        if self.cfg.policy in ("hybrid", "nocoord"):
            s["entropy"].append(float(np.mean([a.belief.entropy() for a in self.agents])))
        s["messages"].append(self.bus.stats["sent"])
        if self.cfg.record_frames:
            self.frames.append(self.snapshot())

    def snapshot(self):
        w = self.world
        return {
            "t": self.t,
            "rubble": (w.rubble > 0).copy(),
            "fire": w.fire.copy(),
            "burnt": w.burnt.copy(),
            "danger": (w.danger > 0).copy(),
            "dust": w.dusty,
            "civs": [(c.pos, c.state, c.hp) for c in w.civilians],
            "agents": [{"id": a.id, "role": a.role, "pos": a.pos, "status": a.status, "intent": a.intent,
                        "layer": a.layer, "fuel": a.fuel, "water": getattr(a, "water", None),
                        "load": len(getattr(a, "load", [])),
                        "target": a.task["target"] if a.task else None,
                        "path": list(a.planner.path) if a.mode != "reactive" else []} for a in self.agents],
            "counters": dict(self.counters),
            "tasks": [(t.kind, t.target, t.status, t.assignee) for c in self.coordinators
                      for t in c.cnp.tasks.values() if t.status in ("announced", "awarded", "agreed")],
            "aftershock": [x for x in w.aftershocks if x[0] == self.t],
            "messages": self.bus.stats["sent"],
            "entropy": self.series["entropy"][-1] if self.series["entropy"] else None,
        }

    def done(self):
        w = self.world
        no_civ = all(c.state in ("rescued", "dead") for c in w.civilians)
        return self.t >= self.cfg.horizon or (no_civ and (w.fire > 0).sum() == 0)

    def run(self, callback=None):
        t0 = time.perf_counter()
        while not self.done():
            self.step()
            if callback is not None:
                callback(self)
        self.wall_time = time.perf_counter() - t0
        from ..metrics.performance import compute_metrics
        return compute_metrics(self)

    def save_events(self, path):
        with open(path, "w") as f:
            for e in self.events:
                f.write(json.dumps(e, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
