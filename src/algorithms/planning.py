"""Utilidades de planificación: BFS, mapas de riesgo, utilidades de tareas y un
planificador con caché que envuelve Value Iteration (capa deliberativa)."""
from __future__ import annotations

from collections import deque

import numpy as np

from .value_iteration import value_iteration, greedy_action, greedy_path
from ..environment.urban_map import DIRS


def bfs_distances(passable: np.ndarray, sources) -> np.ndarray:
    """Distancias en pasos (BFS) desde un conjunto de fuentes; -1 = inalcanzable."""
    H, W = passable.shape
    dist = np.full((H, W), -1, dtype=int)
    dq = deque()
    for s in sources:
        if dist[s] < 0:
            dist[s] = 0
            dq.append(s)
    while dq:
        r, c = dq.popleft()
        d = dist[r, c] + 1
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and dist[nr, nc] < 0 and passable[nr, nc]:
                dist[nr, nc] = d
                dq.append((nr, nc))
    return dist


def est_distance(dist_map, cells, origin):
    """Distancia estimada a un conjunto de celdas; si no son alcanzables bajo la
    creencia actual se usa 1.5x Manhattan (supone que habrá que despejar)."""
    best = None
    for cl in cells:
        d = dist_map[cl]
        if d >= 0 and (best is None or d < best):
            best = d
    if best is None:
        best = 1.5 * min(abs(cl[0] - origin[0]) + abs(cl[1] - origin[1]) for cl in cells) if cells else 999
    return float(best)


def box_sum(a: np.ndarray, k: int) -> np.ndarray:
    """Suma en ventana (2k+1)x(2k+1) mediante sumas acumuladas."""
    p = np.pad(a, k)
    cs = p.cumsum(0).cumsum(1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    n = 2 * k + 1
    H, W = a.shape
    return cs[n:n + H, n:n + W] - cs[:H, n:n + W] - cs[n:n + H, :W] + cs[:H, :W]


def hazard_map(umap, p_fire, fire_int, danger_mask) -> np.ndarray:
    """h(s) en [0,1]: riesgo por fuego en edificios adyacentes + zonas de réplica."""
    risk = np.where(umap.building, p_fire * (fire_int / 3.0), 0.0)
    p = np.pad(risk, 1)
    adj = np.maximum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
    h = np.where(umap.traversable, adj, 0.0)
    h = np.maximum(h, np.where(danger_mask, 0.6, 0.0))
    return np.clip(h, 0, 1)


def survival_prob(hp, decay, total_time):
    """P(supervivencia) aproximada: logística sobre el margen (tiempo hasta la muerte - tiempo de servicio)."""
    ttd = hp / max(decay, 1e-6)
    return 1.0 / (1.0 + np.exp(-(ttd - total_time) / 10.0))


class RoutePlanner:
    """Capa deliberativa de navegación: resuelve el MDP local con Value Iteration
    y reutiliza la solución mientras el objetivo y el mapa creído no cambien."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.V = None
        self.goal_key = None
        self.t_plan = -10 ** 9
        self.path = []
        self.stats = {"vi_calls": 0, "vi_iters": 0, "vi_seconds": 0.0}

    def invalidate(self):
        self.V = None

    def plan_needed(self, goal_key, t, pass_prob):
        if self.V is None or goal_key != self.goal_key:
            return True
        if t - self.t_plan >= self.cfg.replan_period:
            return True
        # monitoreo de la ruta: si la creencia sobre la ruta empeoró, replanificar
        for cell in self.path[1:6]:
            if pass_prob[cell] < 0.5:
                return True
        return False

    def next_move(self, pos, goal_cells, goal_key, pass_prob, hazard, t, gamma=None):
        cfg = self.cfg
        gamma = cfg.gamma if gamma is None else gamma
        goal_mask = np.zeros(pass_prob.shape, dtype=bool)
        for g in goal_cells:
            goal_mask[g] = True
        pp = pass_prob.copy()
        pp[pos] = 1.0
        if self.plan_needed(goal_key, t, pp):
            res = value_iteration(pp, goal_mask, hazard, gamma, cfg.goal_reward, cfg.step_cost,
                                  cfg.hazard_weight, cfg.slip, cfg.vi_eps, cfg.vi_max_iter)
            self.V = res.V
            self.goal_key = goal_key
            self.t_plan = t
            self.stats["vi_calls"] += 1
            self.stats["vi_iters"] += res.iterations
            self.stats["vi_seconds"] += res.seconds
            self._goal_mask = goal_mask
        self.path = greedy_path(self.V, pos, pp, self._goal_mask)
        a, _ = greedy_action(self.V, pos, pp, hazard, gamma, self.rng,
                             step_cost=cfg.step_cost, hazard_weight=cfg.hazard_weight, slip=cfg.slip)
        return a
