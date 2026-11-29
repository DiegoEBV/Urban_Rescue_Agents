"""Fase I: matriz causa-efecto, priorización de variables (AHP + puntajes) y
análisis de sensibilidad de la priorización (Monte Carlo sobre pesos + escenarios).

Criterio C4 (sensibilidad del sistema) se alimenta con efectos MEDIDOS en los
experimentos de sensibilidad cuando existen (ruido, réplicas, tamaño de equipo, γ);
el resto de puntajes son juicios expertos documentados en la tabla VARS.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIG  # noqa: E402

# --------------------------------------------------------------- variables
# id, nombre, tipo, unidad/escala, rango usado en el simulador, C1 supervivencia, C2 frecuencia, C5 cómputo
VARS = [
    ("E1", "Réplicas sísmicas", "externa", "Bernoulli/paso", "p∈{0,0.02,0.05}; r∈[3,5]", 5, 3, 3),
    ("E2", "Bloqueo dinámico de calles", "externa", "unid. escombro", "15% inicial; 1–3 u/celda", 4, 5, 4),
    ("E3", "Propagación del fuego", "externa", "intensidad 0–3", "p_spread=0.02k", 4, 4, 2),
    ("E4", "Visibilidad reducida", "externa", "radio/ruido", "r: 3→2; ε+0.10 por 8 pasos", 3, 3, 2),
    ("E5", "Ubicación de civiles atrapados", "externa", "celdas", "20 civiles en bordes de manzana", 5, 5, 3),
    ("E6", "Deterioro de infraestructura", "externa", "multiplicador", "×1.3 de deterioro por réplica", 4, 2, 1),
    ("E7", "Transitabilidad de rutas", "externa", "p(pasar)", "1−b_blk ∈ [0,1]", 4, 5, 4),
    ("E8", "Interferencia de comunicaciones", "externa", "p(pérdida)", "0.05 → 0.30 tras réplica", 3, 3, 2),
    ("I1", "Capacidad de transporte", "interna", "civiles/ambulancia", "1 × 4 ambulancias", 5, 5, 1),
    ("I2", "Tiempo de respuesta", "interna", "pasos", "contacto − detección", 5, 5, 2),
    ("I3", "Combustible disponible", "interna", "unidades", "160; −1/mov, −0.5/acción", 3, 4, 1),
    ("I4", "Estado operativo del agente", "interna", "{ok,dañado,varado}", "5 pasos de reparación", 3, 2, 1),
    ("I5", "Capacidad de limpieza", "interna", "unid./paso", "1 u/paso × 3 unidades", 4, 5, 1),
    ("I6", "Capacidad de extinción", "interna", "agua (unid.)", "15 u; p=0.85", 4, 4, 1),
    ("I7", "Conocimiento parcial del mapa", "interna", "celdas vistas", "radio sensor 3 (Chebyshev)", 4, 5, 3),
    ("I8", "Estado de tareas asignadas", "interna", "{abierta…hecha}", "CNP con temporizadores", 4, 5, 3),
    ("I9", "Incertidumbre de creencia H(b)", "interna", "bits", "≈40–130 bits", 4, 5, 4),
    ("I10", "Factor de descuento γ", "interna", "adimensional", "{0.5,0.9,0.95,0.99}", 4, 5, 5),
]
OUT = "O"
# relaciones causa -> efecto (signo: + aumenta, − disminuye)
EDGES = [
    ("E1", "E2", "+"), ("E1", "E3", "+"), ("E1", "E4", "+"), ("E1", "E6", "+"), ("E1", "E8", "+"), ("E1", "I4", "−"),
    ("E2", "E7", "−"), ("E6", "E2", "+"), ("E6", OUT, "−"),
    ("E3", OUT, "−"), ("E3", "E4", "+"), ("E3", "I6", "−"), ("E3", "E7", "−"),
    ("E4", "I7", "−"), ("E4", "I9", "+"), ("E5", "I9", "+"), ("E5", "I2", "+"),
    ("E7", "I2", "−"), ("E7", "I3", "+"), ("E8", "I8", "−"), ("E8", "I7", "−"),
    ("I1", OUT, "+"), ("I2", OUT, "−"), ("I3", "I4", "+"), ("I3", "I2", "−"), ("I4", "I2", "−"),
    ("I5", "E7", "+"), ("I6", "E3", "−"), ("I7", "I9", "−"), ("I7", "I2", "−"), ("I8", "I2", "−"),
    ("I9", "I8", "−"), ("I9", "I2", "+"), ("I10", "I2", "−"), ("I10", "I8", "+"),
]
CRITERIA = ["C1 Supervivencia", "C2 Frecuencia", "C3 Influencia", "C4 Sensibilidad", "C5 Cómputo"]
# AHP: matriz de comparación por pares (Saaty 1–9) entre criterios
AHP = np.array([
    [1,   3,   2,   2,   5],
    [1/3, 1,   1/2, 1/2, 2],
    [1/2, 2,   1,   1,   3],
    [1/2, 2,   1,   1,   3],
    [1/5, 1/2, 1/3, 1/3, 1],
], dtype=float)
RI = {3: 0.58, 4: 0.90, 5: 1.12}


def ahp_weights(A):
    vals, vecs = np.linalg.eig(A)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w /= w.sum()
    n = A.shape[0]
    ci = (vals[k].real - n) / (n - 1)
    return w, float(ci / RI[n]), float(vals[k].real)


def influence_scores():
    ids = [v[0] for v in VARS]
    out1 = {i: set() for i in ids}
    for a, b, _ in EDGES:
        out1[a].add(b)
    score = {}
    for i in ids:
        two = set()
        for j in out1[i]:
            two |= out1.get(j, set())
        score[i] = len(out1[i]) + 0.5 * len(two - out1[i]) + (1 if OUT in out1[i] else 0)
    lo, hi = min(score.values()), max(score.values())
    return {i: 1 + 4 * (s - lo) / (hi - lo) for i, s in score.items()}, score


def measured_sensitivity():
    """Efecto medido |Δ supervivencia| (en p.p.) entre los extremos de cada factor."""
    path = os.path.join(DATA, "sensitivity_summary.json")
    eff = {}
    if not os.path.exists(path):
        return eff
    S = json.load(open(path))
    sr = lambda grp, tag: S[grp][tag]["survival_rate"][0]
    eff["E1"] = abs(sr("aftershock", "hybrid|0.0") - sr("aftershock", "hybrid|0.05"))
    eff["E4"] = abs(sr("noise", "hybrid|0.0") - sr("noise", "hybrid|0.3"))
    eff["I9"] = eff["E4"]
    eff["I7"] = abs(sr("noise", "nocoord|0.0") - sr("noise", "nocoord|0.3"))
    eff["I10"] = abs(sr("gamma", "hybrid|0.5") - sr("gamma", "hybrid|0.95"))
    eff["I1"] = abs(sr("team", "hybrid|small") - sr("team", "hybrid|large"))
    return {k: 100 * v for k, v in eff.items()}


EXPERT_C4 = {"E2": 4, "E3": 4, "E5": 4, "E6": 2, "E7": 4, "E8": 3, "I2": 5, "I3": 2, "I4": 2,
             "I5": 3, "I6": 3, "I8": 4}


def main():
    w, cr, lam = ahp_weights(AHP)
    infl, raw_infl = influence_scores()
    meas = measured_sensitivity()
    mx = max(meas.values()) if meas else 1.0
    rows = []
    for vid, name, typ, unit, rng, c1, c2, c5 in VARS:
        c4 = 1 + 4 * meas[vid] / mx if vid in meas else EXPERT_C4.get(vid, 3)
        sc = np.array([c1, c2, infl[vid], c4, c5], float)
        rows.append({"id": vid, "name": name, "type": typ, "unit": unit, "range": rng,
                     "scores": sc.round(2).tolist(), "c4_source": "medido" if vid in meas else "experto",
                     "measured_delta_pp": round(meas.get(vid, float("nan")), 2), "priority": float(sc @ w)})
    rows.sort(key=lambda r: -r["priority"])
    for k, r in enumerate(rows):
        r["rank"] = k + 1
    # sensibilidad de la priorización: Monte Carlo sobre pesos (Dirichlet centrado en w)
    rng = np.random.default_rng(0)
    S = np.array([r["scores"] for r in rows])
    base_rank = np.arange(len(rows))
    top5 = np.zeros(len(rows))
    rhos = []
    for _ in range(5000):
        wp = rng.dirichlet(w * 40)
        pr = S @ wp
        order = np.argsort(-pr)
        rank = np.empty(len(rows), int)
        rank[order] = np.arange(len(rows))
        top5 += rank < 5
        rhos.append(np.corrcoef(rank, base_rank)[0, 1])
    for r, p in zip(rows, top5 / 5000):
        r["p_top5"] = float(p)
    # escenarios de intensidad externa (alta sismicidad / comunicaciones degradadas)
    scen = {}
    for name, mod in {"alta_sismicidad": {"E1": (1, 5), "E2": (1, 5), "E6": (1, 4)},
                      "comms_degradadas": {"E8": (1, 5), "I8": (3, 5), "I9": (3, 5)}}.items():
        S2 = S.copy()
        for i, r in enumerate(rows):
            for vid, (col, val) in mod.items():
                if r["id"] == vid:
                    S2[i, col] = val
        order = np.argsort(-(S2 @ w))
        scen[name] = [rows[i]["id"] for i in order[:6]]
    out = {"ahp_weights": dict(zip(CRITERIA, w.round(4).tolist())), "ahp_CR": cr, "lambda_max": lam,
           "variables": rows, "influence_raw": raw_infl, "mc_spearman_mean": float(np.mean(rhos)),
           "mc_spearman_p05": float(np.percentile(rhos, 5)), "scenario_top6": scen, "edges": EDGES}
    with open(os.path.join(DATA, "priority_matrix.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("AHP pesos:", out["ahp_weights"], "CR=%.3f" % cr)
    for r in rows:
        print(f"{r['rank']:2d} {r['id']:4s} {r['name']:34s} P={r['priority']:.2f} top5={r['p_top5']:.2f} "
              f"C4={r['scores'][3]} ({r['c4_source']})")
    print("Spearman medio MC:", out["mc_spearman_mean"], "escenarios:", scen)
    draw_graph(rows)


def draw_graph(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    G = nx.DiGraph()
    names = {v[0]: v[1] for v in VARS}
    names[OUT] = "Supervivencia\nde civiles"
    for a, b, s in EDGES:
        G.add_edge(a, b, sign=s)
    ext = [v[0] for v in VARS if v[1] and v[2] == "externa"]
    inte = [v[0] for v in VARS if v[2] == "interna"]
    pos = {}
    for i, n in enumerate(ext):
        pos[n] = (0, -i * 1.0)
    for i, n in enumerate(inte):
        pos[n] = (2.2 + (i % 2) * 1.2, -i * 0.78)
    pos[OUT] = (5.6, -3.5)
    fig, ax = plt.subplots(figsize=(10, 7.2))
    pr = {r["id"]: r["priority"] for r in rows}
    pmin, pmax = min(pr.values()), max(pr.values())
    col = [("#ffd54f" if n == OUT else plt.cm.Reds(0.25 + 0.7 * (pr[n] - pmin) / (pmax - pmin))) for n in G.nodes]
    nx.draw_networkx_nodes(G, pos, node_color=col, node_size=1500, edgecolors="k", ax=ax)
    pos_e = [(a, b) for a, b, d in G.edges(data=True) if d["sign"] == "+"]
    neg_e = [(a, b) for a, b, d in G.edges(data=True) if d["sign"] != "+"]
    nx.draw_networkx_edges(G, pos, edgelist=pos_e, edge_color="#c62828", arrowsize=12, ax=ax,
                           connectionstyle="arc3,rad=0.12", node_size=1500)
    nx.draw_networkx_edges(G, pos, edgelist=neg_e, edge_color="#1565c0", style="dashed", arrowsize=12, ax=ax,
                           connectionstyle="arc3,rad=0.12", node_size=1500)
    nx.draw_networkx_labels(G, pos, labels={n: n if n != OUT else "O" for n in G.nodes}, font_size=9,
                            font_weight="bold", ax=ax)
    for n, (x, y) in pos.items():
        ax.text(x, y - 0.42, names[n], ha="center", fontsize=6.5)
    ax.text(0, 0.75, "Variables externas", ha="center", weight="bold")
    ax.text(2.8, 0.75, "Variables internas", ha="center", weight="bold")
    ax.plot([], [], color="#c62828", label="relación positiva (+)")
    ax.plot([], [], color="#1565c0", ls="--", label="relación negativa (−)")
    ax.legend(loc="lower right", fontsize=8)
    ax.axis("off")
    ax.set_title("Diagrama causa-efecto (color del nodo = prioridad)", fontsize=11, pad=28)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "causal_diagram.png"), dpi=170)


if __name__ == "__main__":
    main()
