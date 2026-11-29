"""Value Iteration (Bellman, 1957) sobre el MDP de navegación local de un agente.

MDP local  M_i = <S_i, A_i, T_i, R_i, gamma>  (abstracción factorizada del Dec-POMDP):
  S_i : celdas transitables de la grilla (posición del agente).
  A_i : {N, S, O, E, Quedarse}.
  T_i : moverse a la celda n tiene éxito con prob. p(n) = (1-slip)*(1-b_block(n));
        si falla, el agente permanece en s. (b_block = creencia de bloqueo).
  R_i : -c por paso, -lambda*h(n)*p(n) por riesgo (fuego / zona de réplica),
        +R_goal al alcanzar una celda objetivo (absorbente).
Actualización de Bellman (vectorizada con NumPy):
  V_{k+1}(s) = max_a [ r(s,a) + gamma * sum_{s'} T(s'|s,a) V_k(s') ]
Criterio de parada (Puterman, 1994, Thm. 6.3.1): ||V_{k+1}-V_k||_inf < eps(1-gamma)/(2 gamma)
  => la política voraz es eps-óptima para ESTE MDP local.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

# desplazamientos sobre el arreglo con padding (1 celda): N, S, O, E
_SHIFTS = ((0, 1), (2, 1), (1, 0), (1, 2))
ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))


@dataclass
class VIResult:
    V: np.ndarray
    iterations: int
    residual: float
    converged: bool
    seconds: float


def value_iteration(pass_prob: np.ndarray, goal_mask: np.ndarray, hazard: np.ndarray,
                    gamma: float, goal_reward: float = 100.0, step_cost: float = 1.0,
                    hazard_weight: float = 5.0, slip: float = 0.05, eps: float = 0.5,
                    max_iter: int = 3000) -> VIResult:
    t0 = time.perf_counter()
    H, W = pass_prob.shape
    trav = pass_prob > 0
    p_in = (1.0 - slip) * pass_prob
    v_floor = -step_cost / (1.0 - gamma)          # valor de "nunca llegar" (cota inferior)
    V = np.where(trav, v_floor, 0.0)
    V[goal_mask] = goal_reward
    P = np.pad(p_in, 1)
    HZ = np.pad(hazard, 1)
    Pn = [P[a:a + H, b:b + W] for a, b in _SHIFTS]
    Cn = [-step_cost - hazard_weight * HZ[a:a + H, b:b + W] * Pn[k] for k, (a, b) in enumerate(_SHIFTS)]
    gP = [gamma * p for p in Pn]
    g1P = [gamma * (1.0 - p) for p in Pn]
    fixed = ~(trav & ~goal_mask)            # celdas no libres (objetivo / no transitables)
    thr = eps * (1.0 - gamma) / (2.0 * gamma)
    Vp = np.zeros((H + 2, W + 2))           # buffer con padding: las vistas se actualizan solas
    Vp[1:-1, 1:-1] = V
    V = Vp[1:-1, 1:-1]
    Vn = [Vp[a:a + H, b:b + W] for a, b in _SHIFTS]
    best = np.empty((H, W))
    q = np.empty((H, W))
    tmp = np.empty((H, W))
    residual = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        np.multiply(V, gamma, out=best)
        best -= step_cost                                   # acción Quedarse
        for k in range(4):
            np.multiply(gP[k], Vn[k], out=q)
            np.multiply(g1P[k], V, out=tmp)
            q += tmp
            q += Cn[k]
            np.maximum(best, q, out=best)
        np.copyto(best, V, where=fixed)
        np.subtract(best, V, out=tmp)
        residual = float(np.max(np.abs(tmp)))
        V[...] = best
        if residual < thr:
            break
    V = V.copy()
    return VIResult(V, it, residual, residual < thr, time.perf_counter() - t0)


def q_values(V, pos, pass_prob, hazard, gamma, step_cost=1.0, hazard_weight=5.0, slip=0.05):
    """Q(s,a) para las 5 acciones en la posición pos (para la selección voraz)."""
    H, W = V.shape
    r, c = pos
    out = []
    for dr, dc in ACTIONS:
        if dr == 0 and dc == 0:
            out.append(-step_cost + gamma * V[r, c])
            continue
        nr, nc = r + dr, c + dc
        if not (0 <= nr < H and 0 <= nc < W) or pass_prob[nr, nc] <= 0:
            out.append(-np.inf)
            continue
        p = (1 - slip) * pass_prob[nr, nc]
        out.append(-step_cost - hazard_weight * hazard[nr, nc] * p + gamma * (p * V[nr, nc] + (1 - p) * V[r, c]))
    return np.array(out)


def greedy_action(V, pos, pass_prob, hazard, gamma, rng, **kw):
    """pi(s) = argmax_a Q(s,a) con desempate aleatorio (empates exactos)."""
    q = q_values(V, pos, pass_prob, hazard, gamma, **kw)
    best = np.max(q)
    cand = np.flatnonzero(q >= best - 1e-9)
    return ACTIONS[int(rng.choice(cand))], q


def greedy_path(V, pos, pass_prob, goal_mask, max_len=80):
    """Ruta más probable siguiendo el gradiente de V (para visualización y monitoreo)."""
    H, W = V.shape
    path = [pos]
    cur = pos
    seen = {pos}
    for _ in range(max_len):
        if goal_mask[cur]:
            break
        best, nxt = V[cur], None
        for dr, dc in ACTIONS[:4]:
            nr, nc = cur[0] + dr, cur[1] + dc
            if 0 <= nr < H and 0 <= nc < W and pass_prob[nr, nc] > 0 and (nr, nc) not in seen:
                if V[nr, nc] > best + 1e-12:
                    best, nxt = V[nr, nc], (nr, nc)
        if nxt is None:
            break
        path.append(nxt)
        seen.add(nxt)
        cur = nxt
    return path


def policy_iteration(pass_prob, goal_mask, hazard, gamma, goal_reward=100.0, step_cost=1.0,
                     hazard_weight=5.0, slip=0.05, max_iter=100, eval_sweeps=50):
    """Policy Iteration (evaluación iterativa + mejora voraz). Se usa en pruebas para
    validar que converge a la misma política que Value Iteration."""
    H, W = pass_prob.shape
    trav = pass_prob > 0
    free = trav & ~goal_mask
    V = np.where(trav, -step_cost / (1 - gamma), 0.0)
    V[goal_mask] = goal_reward
    pi = np.full((H, W), 4, dtype=int)
    P = np.pad((1 - slip) * pass_prob, 1)
    HZ = np.pad(hazard, 1)
    Pn = [P[a:a + H, b:b + W] for a, b in _SHIFTS]
    Cn = [-step_cost - hazard_weight * HZ[a:a + H, b:b + W] * Pn[k] for k, (a, b) in enumerate(_SHIFTS)]
    for it in range(1, max_iter + 1):
        for _ in range(eval_sweeps):                        # evaluación de pi
            Vp = np.pad(V, 1)
            Vn = np.stack([Vp[a:a + H, b:b + W] for a, b in _SHIFTS] + [V])
            Pk = np.stack(Pn + [np.zeros_like(V)])
            Ck = np.stack(Cn + [np.full_like(V, -step_cost)])
            sel = np.take_along_axis
            p = sel(Pk, pi[None], 0)[0]
            cst = sel(Ck, pi[None], 0)[0]
            vn = sel(Vn, pi[None], 0)[0]
            V = np.where(free, cst + gamma * (p * vn + (1 - p) * V), V)
        Vp = np.pad(V, 1)                                   # mejora de la política
        qs = [Cn[k] + gamma * (Pn[k] * Vp[a:a + H, b:b + W] + (1 - Pn[k]) * V)
              for k, (a, b) in enumerate(_SHIFTS)] + [-step_cost + gamma * V]
        Q = np.stack(qs)
        new_pi = np.where(free, np.argmax(Q, axis=0), pi)
        if np.array_equal(new_pi, pi):
            return V, pi, it
        pi = new_pi
    return V, pi, max_iter
