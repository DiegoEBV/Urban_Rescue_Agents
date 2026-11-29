"""Estado verdadero del mundo (s ∈ S) y dinámica estocástica exógena T_env.

Incluye: escombros, incendios (crecimiento/propagación/consumo), civiles
(deterioro de salud), réplicas sísmicas (bloqueos, igniciones, daño a agentes,
polvo que reduce la visibilidad e interferencia de comunicaciones).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .urban_map import UrbanMap, DIRS


@dataclass
class Civilian:
    id: int
    pos: tuple
    hp: float
    decay: float
    buried: int
    state: str = "trapped"          # trapped | carried | rescued | dead
    discovered_t: Optional[int] = None
    contact_t: Optional[int] = None
    rescued_t: Optional[int] = None
    died_t: Optional[int] = None


class World:
    """Estado global verdadero. Los agentes NO acceden a él directamente
    (salvo la política oráculo), sólo a través de observaciones ruidosas."""

    def __init__(self, cfg, umap: UrbanMap, rng: np.random.Generator):
        self.cfg = cfg
        self.map = umap
        self.rng = rng
        H, W = umap.H, umap.W
        self.rubble = np.zeros((H, W), dtype=int)
        self.fire = np.zeros((H, W), dtype=int)          # intensidad 0..3
        self.fuel = np.where(umap.building, cfg.building_fuel, 0.0)
        self.burnt = np.zeros((H, W), dtype=bool)
        self.ever_burned = np.zeros((H, W), dtype=bool)
        self.danger = np.zeros((H, W), dtype=int)       # pasos restantes de zona de peligro
        self.dust_timer = 0
        self.comm_timer = 0
        self.decay_mult = np.ones((H, W))
        self.civilians: List[Civilian] = []
        self.civ_at = {}
        self.aftershocks = []                            # (t, r, c, radius)
        self.t = 0

    # ------------------------------------------------------------------ init
    def initialize(self, protected_cells):
        cfg, m, rng = self.cfg, self.map, self.rng
        protected = set(protected_cells)
        streets = [tuple(x) for x in np.argwhere(m.street)]
        cand = [s for s in streets if s not in protected]
        n_block = int(round(cfg.init_block_frac * len(streets)))
        for k in rng.choice(len(cand), size=n_block, replace=False):
            self.rubble[cand[k]] = rng.integers(cfg.rubble_min, cfg.rubble_max + 1)
        edge = [tuple(x) for x in np.argwhere(m.edge_building)]
        picks = rng.choice(len(edge), size=cfg.n_civilians, replace=False)
        for i, k in enumerate(picks):
            p = edge[k]
            c = Civilian(i, p, float(rng.uniform(cfg.civ_hp_min, cfg.civ_hp_max)),
                         float(rng.uniform(cfg.civ_decay_min, cfg.civ_decay_max)),
                         int(rng.integers(cfg.civ_buried_min, cfg.civ_buried_max + 1)))
            self.civilians.append(c)
            self.civ_at[p] = c
        buildings = [tuple(x) for x in np.argwhere(m.building)]
        for k in rng.choice(len(buildings), size=cfg.n_init_fires, replace=False):
            self.ignite(buildings[k], intensity=1)

    # --------------------------------------------------------------- helpers
    def ignite(self, cell, intensity=1):
        if self.map.building[cell] and not self.burnt[cell] and self.fire[cell] == 0:
            self.fire[cell] = intensity
            self.ever_burned[cell] = True
            return True
        return False

    def passable(self, cell) -> bool:
        return bool(self.map.traversable[cell] and self.rubble[cell] == 0)

    def trapped_civ(self, cell) -> Optional[Civilian]:
        c = self.civ_at.get(cell)
        return c if (c is not None and c.state == "trapped") else None

    @property
    def dusty(self) -> bool:
        return self.dust_timer > 0

    @property
    def comm_disrupted(self) -> bool:
        return self.comm_timer > 0

    # -------------------------------------------------------------- dynamics
    def step_fire(self):
        """Crecimiento, propagación estocástica y consumo de combustible."""
        cfg, rng, m = self.cfg, self.rng, self.map
        H, W = m.H, m.W
        burning = np.argwhere(self.fire > 0)
        newly_burnt = 0
        new_ignitions = []
        for r, c in burning:
            k = self.fire[r, c]
            if k < 3 and rng.random() < cfg.fire_p_grow:
                self.fire[r, c] = k + 1
            self.fuel[r, c] -= k
            if self.fuel[r, c] <= 0:
                self.fire[r, c] = 0
                self.burnt[r, c] = True
                newly_burnt += 1
                continue
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and rng.random() < cfg.fire_p_spread * k:
                    new_ignitions.append((nr, nc))
                fr, fc = r + 2 * dr, c + 2 * dc
                if 0 <= fr < H and 0 <= fc < W and rng.random() < cfg.fire_p_spread_far * k:
                    new_ignitions.append((fr, fc))
        n_new = sum(self.ignite(p) for p in new_ignitions)
        return n_new, newly_burnt

    def step_civilians(self, t):
        cfg = self.cfg
        died = 0
        for c in self.civilians:
            if c.state == "trapped":
                dmg = c.decay * self.decay_mult[c.pos] + cfg.fire_civ_damage * self.fire[c.pos]
                if self.burnt[c.pos]:
                    dmg = c.hp + 1
                c.hp -= dmg
            elif c.state == "carried":
                c.hp -= c.decay * cfg.carried_decay_factor
            else:
                continue
            if c.hp <= 0:
                c.hp = 0.0
                c.state = "dead"
                c.died_t = t
                died += 1
        return died

    def aftershock(self, t, center, radius, agents, rng):
        """Réplica: nuevos bloqueos, igniciones, daño a agentes, polvo e interferencia.

        Usa un generador propio (rng de eventos) con sorteos incondicionales por
        celda, de modo que la misma semilla produce la misma réplica en todas las
        políticas (números aleatorios comunes -> comparación justa)."""
        cfg, m = self.cfg, self.map
        r0, c0 = center
        occupied = {a.pos for a in agents}
        new_blocks = 0
        H, W = m.H, m.W
        for r in range(max(0, r0 - radius), min(H, r0 + radius + 1)):
            for c in range(max(0, c0 - radius), min(W, c0 + radius + 1)):
                u1, u2 = rng.random(), rng.random()
                amount = int(rng.integers(cfg.rubble_min, cfg.rubble_max + 1))
                if m.street[r, c] and (r, c) not in occupied and u1 < cfg.aftershock_block_p:
                    if self.rubble[r, c] == 0:
                        new_blocks += 1
                    self.rubble[r, c] += amount
                elif m.building[r, c]:
                    self.decay_mult[r, c] *= cfg.aftershock_decay_mult
                    if u2 < cfg.aftershock_ignite_p:
                        self.ignite((r, c))
                if m.traversable[r, c]:
                    self.danger[r, c] = cfg.aftershock_effect_steps
        damaged = []
        for a in agents:
            u = rng.random()
            if max(abs(a.pos[0] - r0), abs(a.pos[1] - c0)) <= radius and u < cfg.aftershock_damage_p:
                a.damage(cfg.damage_repair_steps)
                damaged.append(a.id)
        self.dust_timer = cfg.aftershock_effect_steps
        self.comm_timer = cfg.aftershock_effect_steps
        self.aftershocks.append((t, r0, c0, radius))
        return new_blocks, damaged

    def tick_timers(self):
        self.danger = np.maximum(self.danger - 1, 0)
        self.dust_timer = max(0, self.dust_timer - 1)
        self.comm_timer = max(0, self.comm_timer - 1)


class DisasterEventGenerator:
    """Genera réplicas (aleatorias o programadas) según un proceso de Bernoulli."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.scripted = {s[0]: s[1:] for s in cfg.scripted_aftershocks}

    def sample(self, t, umap):
        if t in self.scripted:
            r, c, rad = self.scripted[t]
            return (r, c), rad
        if self.rng.random() < self.cfg.aftershock_rate:
            r = int(self.rng.integers(0, umap.H))
            c = int(self.rng.integers(0, umap.W))
            rad = int(self.rng.integers(self.cfg.aftershock_radius_min, self.cfg.aftershock_radius_max + 1))
            return (r, c), rad
        return None
