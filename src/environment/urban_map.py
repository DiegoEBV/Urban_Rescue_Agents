"""Topología urbana estática: grilla 2D con calles, manzanas, hospitales y depósitos."""
from __future__ import annotations

import numpy as np

STREET, BUILDING, HOSPITAL, DEPOT = 0, 1, 2, 3
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))          # N, S, O, E
DIR_NAMES = ("N", "S", "W", "E")


class UrbanMap:
    """Mapa urbano: calles cada `block` celdas; el resto son edificios (manzanas).

    - Celdas transitables: calles, hospitales y depósitos.
    - Edificios: no transitables; contienen civiles e incendios; se interactúa
      con ellos desde una celda de calle adyacente (celda de acceso).
    - Sectores: 4 cuadrantes, cada uno con un Agente Coordinador.
    """

    def __init__(self, size: int = 25, block: int = 4):
        self.H = self.W = size
        self.size = size
        t = np.full((size, size), BUILDING, dtype=np.int8)
        idx = np.arange(size)
        lines = idx % block == 0
        t[lines, :] = STREET
        t[:, lines] = STREET
        m = size - 1
        self.hospitals = [(block, block), (m - block, m - block)]
        mid = (size // 2) // block * block
        self.depots = [(block, m - block), (m - block, block), (mid, mid)]
        for p in self.hospitals:
            t[p] = HOSPITAL
        for p in self.depots:
            t[p] = DEPOT
        self.type = t
        self.traversable = t != BUILDING
        self.building = t == BUILDING
        self.street = t == STREET
        half = size // 2
        rr, cc = np.indices((size, size))
        self.sector_map = (rr >= half).astype(int) * 2 + (cc >= half).astype(int)
        self.n_sectors = 4
        # celdas de acceso (calle adyacente) de cada edificio
        self.access = {}
        edge = np.zeros_like(self.building)
        for r in range(size):
            for c in range(size):
                if self.building[r, c]:
                    acc = [(r + dr, c + dc) for dr, dc in DIRS
                           if self.inside(r + dr, c + dc) and self.traversable[r + dr, c + dc]]
                    self.access[(r, c)] = acc
                    edge[r, c] = len(acc) > 0
        self.edge_building = edge
        self.special = (t == HOSPITAL) | (t == DEPOT)
        # centro de cada sector (posición lógica del coordinador)
        q = block + block // 2   # centro de una manzana (posición lógica, no física)
        self.sector_centers = {0: (q, q), 1: (q, size - 1 - q), 2: (size - 1 - q, q), 3: (size - 1 - q, size - 1 - q)}

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < self.H and 0 <= c < self.W

    def neighbors4(self, r: int, c: int):
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.H and 0 <= nc < self.W:
                yield nr, nc

    def sector_of(self, cell) -> int:
        return int(self.sector_map[cell])

    def access_within(self, cell, radius: int):
        """Celdas transitables a distancia de Chebyshev <= radius (alcance de manguera)."""
        r, c = cell
        out = []
        for i in range(max(0, r - radius), min(self.H, r + radius + 1)):
            for j in range(max(0, c - radius), min(self.W, c + radius + 1)):
                if self.traversable[i, j]:
                    out.append((i, j))
        return out
