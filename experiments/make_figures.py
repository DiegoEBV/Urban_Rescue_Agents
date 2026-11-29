"""Genera figuras y tablas (LaTeX) EXCLUSIVAMENTE a partir de results/data/*."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIG, ROOT  # noqa: E402

TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(TAB, exist_ok=True)
POL = ["reactive", "nocoord", "hybrid", "oracle"]
LBL = {"reactive": "A: Reactiva", "nocoord": "C sin coord.", "hybrid": "C: Híbrida (prop.)", "oracle": "B: MDP oráculo"}
COL = {"reactive": "#9e9e9e", "nocoord": "#80cbc4", "hybrid": "#1e88e5", "oracle": "#ffb300"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.load(open(os.path.join(DATA, name)))


def fmt(m, h, d=1):
    return f"{m:.{d}f} $\\pm$ {h:.{d}f}"


def baselines():
    B = load("baselines_summary.json")
    S = B["summary"]
    mets = [("rescued", "Civiles rescatados"), ("cells_burned", "Celdas afectadas por fuego"),
            ("cumulative_reward", "Recompensa acumulada"), ("mean_response_time", "Tiempo de respuesta (pasos)")]
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.6))
    for ax, (k, t) in zip(axs, mets):
        m = [S[p][k][0] for p in POL]
        h = [S[p][k][2] for p in POL]
        ax.bar(range(4), m, yerr=h, color=[COL[p] for p in POL], capsize=3, edgecolor="k", lw=0.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["A", "C-nc", "C", "B"])
        ax.set_title(t, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_baselines.png"), dpi=200)
    plt.close(fig)
    # tabla principal
    rows = [("Civiles rescatados", "rescued", 2), ("Tasa de supervivencia (\\%)", "survival_rate", 1),
            ("Tiempo medio de rescate", "mean_rescue_time", 1), ("Tiempo de respuesta", "mean_response_time", 1),
            ("Incendios extinguidos", "fires_extinguished", 1), ("Celdas afectadas por fuego", "cells_burned", 1),
            ("Vías despejadas", "roads_cleared", 1), ("Misiones completadas", "missions_completed", 1),
            ("Combustible consumido", "fuel_used", 0), ("Conflictos de ruta", "conflicts", 1),
            ("Recompensa acumulada", "cumulative_reward", 0), ("Latencia de decisión (ms)", "decision_latency_ms", 2),
            ("Mensajes enviados ($\\times 10^3$)", "messages_sent", 1)]
    lines = ["\\begin{tabular}{l" + "c" * 4 + "}", "\\toprule",
             "Métrica & A: Reactiva & C sin coord. & C: Híbrida & B: Oráculo \\\\", "\\midrule"]
    for name, k, d in rows:
        vals = []
        for p in POL:
            m, s, h = S[p][k]
            if k == "survival_rate":
                m, h = 100 * m, 100 * h
            if k == "messages_sent":
                m, h = m / 1000, h / 1000
            vals.append(fmt(m, h, d) if m == m else "--")
        lines.append(f"{name} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_baselines.tex"), "w").write("\n".join(lines))
    # pruebas
    T = B["tests"]
    lines = ["\\begin{tabular}{llrrr}", "\\toprule", "Comparación & Métrica & $\\bar d$ & $p$ (t pareada) & $p$ (Wilcoxon) \\\\",
             "\\midrule"]
    names = {"rescued": "rescatados", "cells_burned": "celdas quemadas", "cumulative_reward": "recompensa",
             "mean_response_time": "t. respuesta", "roads_cleared": "vías despejadas"}
    for t in T:
        if t["metric"] in ("rescued", "cells_burned", "cumulative_reward"):
            pp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
            lines.append(f"C vs {LBL[t['b']].split(':')[0]} & {names[t['metric']]} & {t['mean_diff']:.2f} & "
                         f"{pp(t['t_p'])} & {pp(t['wilcoxon_p'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_tests.tex"), "w").write("\n".join(lines))
    # series de tiempo
    ser = load("baselines_series.json")
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.7))
    for p in POL:
        rs = [r for r in ser if r["policy"] == p]
        T_ = max(len(r["series_rescued"]) for r in rs)
        A = np.array([r["series_rescued"] + [r["series_rescued"][-1]] * (T_ - len(r["series_rescued"])) for r in rs])
        Bf = np.array([r["series_burning"] + [r["series_burning"][-1]] * (T_ - len(r["series_burning"])) for r in rs])
        x = np.arange(1, T_ + 1)
        for ax, M in ((axs[0], A), (axs[1], Bf)):
            mu, sd = M.mean(0), M.std(0) / np.sqrt(len(M)) * 1.96
            ax.plot(x, mu, color=COL[p], label=LBL[p])
            ax.fill_between(x, mu - sd, mu + sd, color=COL[p], alpha=0.2)
    axs[0].set_title("Rescatados acumulados (media, IC95%)")
    axs[1].set_title("Focos activos (media, IC95%)")
    for ax in axs:
        ax.set_xlabel("paso t")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_timeseries.png"), dpi=200)
    plt.close(fig)


def sensitivity():
    S = load("sensitivity_summary.json")
    V = load("vi_analysis.json")
    fig, axs = plt.subplots(1, 4, figsize=(11.5, 2.6))
    # gamma
    gs = [0.5, 0.9, 0.95, 0.99]
    ax = axs[0]
    for p in ("hybrid", "oracle"):
        m = [S["gamma"][f"{p}|{g}"]["rescued"][0] for g in gs]
        h = [S["gamma"][f"{p}|{g}"]["rescued"][2] for g in gs]
        ax.errorbar(range(4), m, yerr=h, marker="o", color=COL[p], label=LBL[p], capsize=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels([str(g) for g in gs])
    ax.set_xlabel("γ")
    ax.set_title("Rescatados vs γ")
    ax.legend(fontsize=7)
    ax = axs[1]
    it = [S["gamma"][f"hybrid|{g}"]["vi_mean_iters"][0] for g in gs]
    ms = [S["gamma"][f"hybrid|{g}"]["vi_mean_ms"][0] for g in gs]
    ax.bar(range(4), it, color="#90caf9", edgecolor="k", lw=0.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels([str(g) for g in gs])
    ax.set_xlabel("γ")
    ax.set_ylabel("iteraciones VI")
    ax2 = ax.twinx()
    ax2.plot(range(4), ms, "r-o")
    ax2.set_ylabel("ms por VI", color="r")
    ax.set_title("Costo de Value Iteration")
    # ruido
    es = [0.0, 0.1, 0.2, 0.3]
    ax = axs[2]
    for p in ("reactive", "nocoord", "hybrid"):
        m = [S["noise"][f"{p}|{e}"]["rescued"][0] for e in es]
        h = [S["noise"][f"{p}|{e}"]["rescued"][2] for e in es]
        ax.errorbar(es, m, yerr=h, marker="o", color=COL[p], label=LBL[p], capsize=3)
    ax.set_xlabel("ruido perceptual ε")
    ax.set_title("Rescatados vs ruido")
    ax.legend(fontsize=6.5, loc="lower left")
    # réplicas
    rs = [0.0, 0.02, 0.05]
    ax = axs[3]
    for p in ("reactive", "hybrid", "oracle"):
        m = [S["aftershock"][f"{p}|{r}"]["rescued"][0] for r in rs]
        h = [S["aftershock"][f"{p}|{r}"]["rescued"][2] for r in rs]
        ax.errorbar(rs, m, yerr=h, marker="o", color=COL[p], label=LBL[p], capsize=3)
    ax.set_xlabel("tasa de réplicas por paso")
    ax.set_title("Rescatados vs réplicas")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_sensitivity.png"), dpi=200)
    plt.close(fig)
    # entropía vs ruido (series)
    ser = load("sens_noise_series.json")
    fig, ax = plt.subplots(figsize=(4, 2.6))
    for e, c in zip(es, ["#c8e6c9", "#81c784", "#388e3c", "#1b5e20"]):
        rs_ = [r for r in ser if r["tag"] == f"hybrid|{e}"]
        L = min(len(r["series_entropy"]) for r in rs_)
        M = np.array([r["series_entropy"][:L] for r in rs_])
        ax.plot(np.arange(1, L + 1), M.mean(0), color=c, label=f"ε={e}")
    ax.set_xlabel("paso t")
    ax.set_ylabel("H(b) media (bits)")
    ax.set_title("Entropía de creencia (híbrida)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_entropy.png"), dpi=200)
    plt.close(fig)
    # tabla de sensibilidad
    lines = ["\\begin{tabular}{llccc}", "\\toprule", "Factor & Nivel & Rescatados & Recompensa & Extra \\\\", "\\midrule"]
    for g in gs:
        s = S["gamma"][f"hybrid|{g}"]
        lines.append(f"$\\gamma$ (C) & {g} & {fmt(*s['rescued'][::2], 2)} & {s['cumulative_reward'][0]:.0f} & "
                     f"VI: {s['vi_mean_iters'][0]:.0f} it, {s['vi_mean_ms'][0]:.2f} ms \\\\")
    lines.append("\\midrule")
    for e in es:
        s = S["noise"][f"hybrid|{e}"]
        r = S["noise"][f"reactive|{e}"]
        lines.append(f"$\\varepsilon$ (C / A) & {e} & {s['rescued'][0]:.2f} / {r['rescued'][0]:.2f} & "
                     f"{s['cumulative_reward'][0]:.0f} / {r['cumulative_reward'][0]:.0f} & "
                     f"$\\bar H(b)$={s['mean_belief_entropy'][0]:.0f} bits \\\\")
    lines.append("\\midrule")
    for rr in rs:
        s = S["aftershock"][f"hybrid|{rr}"]
        o = S["aftershock"][f"oracle|{rr}"]
        r = S["aftershock"][f"reactive|{rr}"]
        lines.append(f"Réplicas (C / B / A) & {rr} & {s['rescued'][0]:.2f} / {o['rescued'][0]:.2f} / {r['rescued'][0]:.2f} & "
                     f"{s['cumulative_reward'][0]:.0f} & msj. perdidos {s['messages_lost'][0]:.0f} \\\\")
    lines.append("\\midrule")
    for k in ("small", "default", "large"):
        s = S["team"][f"hybrid|{k}"]
        n = S["team"][f"nocoord|{k}"]
        lines.append(f"Equipo (C / C-nc) & {k} & {s['rescued'][0]:.2f} / {n['rescued'][0]:.2f} & "
                     f"{s['cumulative_reward'][0]:.0f} / {n['cumulative_reward'][0]:.0f} & "
                     f"conflictos {s['conflicts'][0]:.0f} / {n['conflicts'][0]:.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_sensitivity.tex"), "w").write("\n".join(lines))
    vb = V["vi_by_gamma"]
    lines = ["\\begin{tabular}{ccccc}", "\\toprule",
             "$\\gamma$ & $1/(1-\\gamma)$ & Iter. VI & ms & Celdas con gradiente \\\\", "\\midrule"]
    for g in ("0.5", "0.9", "0.95", "0.99"):
        x = vb[g]
        lines.append(f"{g} & {x['effective_horizon_1_over_1mg']:.0f} & {x['iters']:.1f} & {x['ms']:.2f} & "
                     f"{100 * x['frac_informative']:.0f}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_vi.tex"), "w").write("\n".join(lines))


def priority():
    P = load("priority_matrix.json")
    lines = ["\\begin{tabular}{rllcccccc}", "\\toprule",
             "\\# & Id & Variable & C1 & C2 & C3 & C4 & C5 & $P$ \\\\", "\\midrule"]
    for r in P["variables"][:10]:
        s = r["scores"]
        star = "$^\\dagger$" if r["c4_source"] == "medido" else ""
        lines.append(f"{r['rank']} & {r['id']} & {r['name']} & {s[0]:.0f} & {s[1]:.0f} & {s[2]:.1f} & "
                     f"{s[3]:.1f}{star} & {s[4]:.0f} & {r['priority']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_priority.tex"), "w").write("\n".join(lines))


if __name__ == "__main__":
    baselines()
    sensitivity()
    priority()
    print("figuras en", FIG, "tablas en", TAB)
