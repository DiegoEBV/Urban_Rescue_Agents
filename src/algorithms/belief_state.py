"""Estado de creencia factorizado b_t y su actualización bayesiana.

El estado oculto relevante para cada agente se factoriza por celda en tres
variables binarias independientes:  X^blk_c (calle bloqueada), X^civ_c
(civil vivo atrapado), X^fire_c (edificio en llamas).  Para cada factor:

    b_{t+1}(x') = eta * O(o_{t+1} | x') * sum_x T(x' | x) b_t(x)

  * Predicción (T): bloqueo   b- = b + (1-b) h_blk                 (réplicas)
                    fuego     b- = b + (1-b) h_fire(vecinos)       (propagación)
                    civil     b- = b                               (estático)
  * Corrección (O): modelo de sensor con tasa de error epsilon:
        bloqueo: P(o=1|x=1)=1-e,   P(o=1|x=0)=e
        civil  : P(o=1|x=1)=1-e,   P(o=1|x=0)=e/3
        fuego  : P(o=1|x=1)=1-e/2, P(o=1|x=0)=e/6
Esta factorización es exacta bajo independencia condicional entre celdas y
reduce el espacio de creencias de 2^{3N} a 3N parámetros (aproximación explícita
y verificable del POMDP completo; ver docs/mathematical_model.md).
"""
from __future__ import annotations

import numpy as np

CLIP = 1e-4


def bern_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def likelihoods(var: str, eps: np.ndarray):
    """Devuelve (P(o=1|x=1), P(o=1|x=0)) para cada variable."""
    if var == "blk":
        return 1 - eps, eps
    if var == "civ":
        return 1 - eps, eps / 3
    if var == "fire":
        return 1 - eps / 2, eps / 6
    raise ValueError(var)


def bayes_binary(prior: np.ndarray, obs: np.ndarray, l1: np.ndarray, l0: np.ndarray) -> np.ndarray:
    """Corrección bayesiana elemento a elemento para un factor binario."""
    like1 = np.where(obs, l1, 1 - l1)
    like0 = np.where(obs, l0, 1 - l0)
    num = like1 * prior
    post = num / (num + like0 * (1 - prior))
    return np.minimum(np.maximum(post, CLIP), 1 - CLIP)


class BeliefState:
    def __init__(self, umap, cfg, mode="bayes"):
        self.map = umap
        self.cfg = cfg
        self.mode = mode            # bayes | overwrite (reactivo) | truth (oráculo)
        H, W = umap.H, umap.W
        street = umap.traversable & ~umap.special
        self.p_blk = np.where(street, cfg.init_block_frac, CLIP)
        n_edge = max(1, int(umap.edge_building.sum()))
        self.p_civ = np.where(umap.edge_building, min(0.5, cfg.n_civilians / n_edge), CLIP)
        n_b = max(1, int(umap.building.sum()))
        self.p_fire = np.where(umap.building, min(0.5, cfg.n_init_fires / n_b), CLIP)
        self.fire_int = np.zeros((H, W))          # intensidad estimada (último valor visto)
        self.civ_hp = np.full((H, W), np.nan)      # salud estimada del civil
        self.civ_hp_t = np.full((H, W), -1)
        self.last_seen = np.full((H, W), -1)
        self._build = umap.building
        self._trav = umap.traversable
        self.h_blk = cfg.aftershock_rate * cfg.aftershock_block_p * \
            (np.pi * ((cfg.aftershock_radius_min + cfg.aftershock_radius_max) / 2) ** 2) / (H * W)

    # ------------------------------------------------------------- predicción
    def predict(self):
        if self.mode != "bayes":
            return
        street = self._trav & ~self.map.special
        self.p_blk = np.where(street, self.p_blk + (1 - self.p_blk) * self.h_blk, self.p_blk)
        f = np.pad(self.p_fire * (np.maximum(self.fire_int, 1) / 3.0), 1)
        neigh = f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
        h_fire = np.clip(self.cfg.fire_p_spread * 2 * neigh, 0, 0.5)
        self.p_fire = np.where(self._build, self.p_fire + (1 - self.p_fire) * h_fire, self.p_fire)

    # ------------------------------------------------------------- corrección
    def update(self, obs: dict, t: int):
        """obs: dict con arreglos 'rr','cc' (celdas vistas), 'eps' (error por celda),
        'blk','civ','fire' (booleanos), 'hp','fint' (valores observados)."""
        rr, cc = obs["rr"], obs["cc"]
        if len(rr) == 0:
            return
        eps = obs["eps"]
        if self.mode == "bayes":
            for var, arr in (("blk", self.p_blk), ("civ", self.p_civ), ("fire", self.p_fire)):
                l1, l0 = likelihoods(var, eps)
                arr[rr, cc] = bayes_binary(arr[rr, cc], obs[var], l1, l0)
        else:  # sobrescribir: el reactivo cree literalmente su última observación
            self.p_blk[rr, cc] = np.where(obs["blk"], 1 - CLIP, CLIP)
            self.p_civ[rr, cc] = np.where(obs["civ"], 1 - CLIP, CLIP)
            self.p_fire[rr, cc] = np.where(obs["fire"], 1 - CLIP, CLIP)
        # restricciones estructurales
        self.p_blk[self._build] = CLIP
        self.p_civ[~self.map.edge_building] = CLIP
        self.p_fire[~self._build] = CLIP
        seen_civ = obs["civ"] & ~np.isnan(obs["hp"])
        if np.any(seen_civ):
            self.civ_hp[rr[seen_civ], cc[seen_civ]] = obs["hp"][seen_civ]
            self.civ_hp_t[rr[seen_civ], cc[seen_civ]] = t
        fi = obs["fire"]
        self.fire_int[rr, cc] = np.where(fi, obs["fint"], 0)
        self.last_seen[rr, cc] = t

    def set_certain(self, var: str, cell, value: bool):
        """Información cierta (p.ej. el propio agente despejó la calle)."""
        arr = {"blk": self.p_blk, "civ": self.p_civ, "fire": self.p_fire}[var]
        arr[cell] = 1 - CLIP if value else CLIP
        if var == "fire" and not value:
            self.fire_int[cell] = 0

    def sync_truth(self, world):
        """Modo oráculo: la creencia es el estado verdadero (observabilidad total)."""
        m = self.map
        self.p_blk = np.where(world.rubble > 0, 1 - CLIP, CLIP)
        civ = np.full((m.H, m.W), CLIP)
        hp = np.full((m.H, m.W), np.nan)
        for c in world.civilians:
            if c.state == "trapped":
                civ[c.pos] = 1 - CLIP
                hp[c.pos] = c.hp
        self.p_civ = civ
        self.civ_hp = hp
        self.p_fire = np.where(world.fire > 0, 1 - CLIP, CLIP)
        self.fire_int = world.fire.astype(float)

    # ---------------------------------------------------------------- métricas
    def entropy(self) -> float:
        """Entropía total (bits) de la creencia sobre las celdas relevantes."""
        m = self.map
        street = m.traversable & ~m.special
        return float(bern_entropy(self.p_blk[street]).sum()
                     + bern_entropy(self.p_civ[m.edge_building]).sum()
                     + bern_entropy(self.p_fire[m.building]).sum())

    def info_map(self) -> np.ndarray:
        """Entropía local de civiles+fuego (para exploración activa)."""
        h = np.zeros(self.p_civ.shape)
        h[self.map.edge_building] = bern_entropy(self.p_civ[self.map.edge_building])
        h[self._build] += 0.5 * bern_entropy(self.p_fire[self._build])
        return h
