"""Visualización en tiempo real (Matplotlib) y alternativa por consola (ASCII).

Panel izquierdo : mapa urbano (calles, edificios, escombros, fuego, zonas de réplica,
                  civiles por salud, hospitales/depósitos, agentes por rol con su ruta
                  planificada y línea al objetivo asignado, coordinadores de sector).
Panel derecho   : KPIs en vivo, series de tiempo y tabla de estado de cada agente.
"""
from __future__ import annotations

import numpy as np

ROLE_STYLE = {
    "rubble": dict(marker="s", color="#8d6e63", label="Remoción escombros"),
    "ambulance": dict(marker="^", color="#ffffff", label="Ambulancia"),
    "fire": dict(marker="o", color="#1e88e5", label="Brigada incendios"),
}
FIRE_COLORS = {1: "#ffb74d", 2: "#f57c00", 3: "#d50000"}


def _base_image(sim, fr):
    m = sim.map
    img = np.zeros((m.H, m.W, 3))
    img[m.building] = (0.20, 0.22, 0.26)
    img[m.traversable] = (0.78, 0.78, 0.74)
    img[fr["danger"]] = (0.98, 0.86, 0.55)
    img[fr["rubble"]] = (0.30, 0.25, 0.20)
    img[fr["burnt"]] = (0.08, 0.08, 0.08)
    for k, col in FIRE_COLORS.items():
        rgb = tuple(int(col[i:i + 2], 16) / 255 for i in (1, 3, 5))
        img[fr["fire"] == k] = rgb
    for h in m.hospitals:
        img[h] = (0.85, 0.15, 0.25)
    for d in m.depots:
        img[d] = (0.10, 0.55, 0.35)
    return img


class Dashboard:
    def __init__(self, sim, figsize=(15, 8.4)):
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        self.plt = plt
        self.sim = sim
        self.fig = plt.figure(figsize=figsize, facecolor="#101418")
        gs = GridSpec(3, 2, width_ratios=[1.25, 1], height_ratios=[0.9, 1.0, 1.3], figure=self.fig,
                      wspace=0.12, hspace=0.35, left=0.03, right=0.98, top=0.93, bottom=0.05)
        self.ax_map = self.fig.add_subplot(gs[:, 0])
        self.ax_kpi = self.fig.add_subplot(gs[0, 1])
        self.ax_ts = self.fig.add_subplot(gs[1, 1])
        self.ax_tab = self.fig.add_subplot(gs[2, 1])
        for ax in (self.ax_kpi, self.ax_tab):
            ax.axis("off")
        self.ax_ts.set_facecolor("#161b22")

    def render(self, fr):
        sim, m = self.sim, self.sim.map
        ax = self.ax_map
        ax.clear()
        ax.imshow(_base_image(sim, fr), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        # sectores
        half = m.H // 2
        ax.axhline(half - 0.5, color="#4fc3f7", lw=0.8, ls=":")
        ax.axvline(half - 0.5, color="#4fc3f7", lw=0.8, ls=":")
        for k, (r, c) in m.sector_centers.items():
            ax.scatter([c], [r], marker="*", s=260, color="#ffd54f", edgecolor="k", zorder=6)
            ax.text(c + 0.6, r - 0.6, f"C{k}", color="#ffd54f", fontsize=8, weight="bold", zorder=7)
        # civiles
        for pos, state, hp in fr["civs"]:
            if state == "trapped":
                col = (1 - hp / 100, hp / 100, 0.2)
                ax.scatter([pos[1]], [pos[0]], marker="P", s=70, color=col, edgecolor="white", lw=0.6, zorder=5)
            elif state == "dead":
                ax.scatter([pos[1]], [pos[0]], marker="x", s=40, color="#9e9e9e", zorder=5)
        # agentes, rutas y objetivos
        for a in fr["agents"]:
            st = ROLE_STYLE[a["role"]]
            r, c = a["pos"]
            if a["path"] and len(a["path"]) > 1:
                pr = [p[0] for p in a["path"]]
                pc = [p[1] for p in a["path"]]
                ax.plot(pc, pr, color=st["color"], lw=1.2, alpha=0.7, zorder=3)
            if a["target"] is not None:
                ax.plot([c, a["target"][1]], [r, a["target"][0]], color=st["color"], lw=0.7, ls="--", alpha=0.6)
            ec = "red" if a["status"] != "ok" else ("#ffeb3b" if a["layer"] == "reactiva" else "black")
            ax.scatter([c], [r], marker=st["marker"], s=120, color=st["color"], edgecolor=ec, lw=1.6, zorder=8)
            if a["load"]:
                ax.scatter([c], [r], marker="+", s=60, color="red", zorder=9)
            ax.text(c + 0.35, r + 0.55, a["id"], color="white", fontsize=7, zorder=9)
        for (t, r0, c0, rad) in fr["aftershock"]:
            ax.add_patch(self.plt.Circle((c0, r0), rad, fill=False, color="#ff1744", lw=2.5, zorder=10))
            ax.text(c0, r0, "RÉPLICA", color="#ff1744", fontsize=11, weight="bold", ha="center", zorder=11)
        dust = "  | POLVO: visibilidad reducida" if fr["dust"] else ""
        ax.set_title(f"t = {fr['t']}   política = {sim.cfg.policy}   γ = {sim.cfg.gamma}{dust}",
                     color="white", fontsize=11)
        self._kpis(fr)
        self._series(fr)
        self._table(fr)

    def _kpis(self, fr):
        ax = self.ax_kpi
        ax.clear()
        ax.axis("off")
        c = fr["counters"]
        n = len(fr["civs"])
        trapped = sum(s == "trapped" for _, s, _ in fr["civs"])
        burning = int((fr["fire"] > 0).sum())
        blocked = int(fr["rubble"].sum())
        items = [("Rescatados", f"{c['rescued']}/{n}", "#66bb6a"), ("Fallecidos", c["died"], "#ef5350"),
                 ("Atrapados", trapped, "#ffca28"), ("Focos activos", burning, "#ff7043"),
                 ("Incendios apagados", c["extinguished"], "#42a5f5"), ("Vías bloqueadas", blocked, "#a1887f"),
                 ("Vías despejadas", c["cleared"], "#bcaaa4"), ("Réplicas", c["aftershocks"], "#ff1744"),
                 ("Recompensa", f"{c['reward']:.0f}", "#e0e0e0"), ("Mensajes", fr["messages"], "#90a4ae"),
                 ("Tareas CNP activas", len(fr["tasks"]), "#ce93d8"),
                 ("Entropía media", f"{fr['entropy']:.0f}" if fr["entropy"] is not None else "-", "#80deea")]
        for i, (k, v, col) in enumerate(items):
            x = (i % 4) * 0.25
            y = 0.78 - (i // 4) * 0.36
            ax.text(x, y + 0.12, str(v), color=col, fontsize=15, weight="bold", transform=ax.transAxes)
            ax.text(x, y, k, color="#b0bec5", fontsize=8, transform=ax.transAxes)
        ax.set_title("Indicadores en tiempo real", color="white", fontsize=10, loc="left")

    def _series(self, fr):
        ax = self.ax_ts
        ax.clear()
        s = self.sim.series
        t = np.arange(1, len(s["rescued"]) + 1)[: fr["t"]]
        k = fr["t"]
        ax.plot(t, s["rescued"][:k], color="#66bb6a", label="rescatados")
        ax.plot(t, s["dead"][:k], color="#ef5350", label="fallecidos")
        ax.plot(t, s["burning"][:k], color="#ffa726", ls="--", label="focos")
        ax.plot(t, np.array(s["blocked"][:k]) / 5, color="#a1887f", label="bloqueos/5")
        for (ta, *_rest) in self.sim.world.aftershocks:
            if ta <= k:
                ax.axvline(ta, color="#ff1744", ls=":", lw=1)
        ax.legend(fontsize=7, facecolor="#161b22", labelcolor="white", loc="upper left", ncol=4)
        ax.tick_params(colors="#b0bec5", labelsize=7)
        ax.set_xlim(0, self.sim.cfg.horizon)
        ax.set_title("Evolución de métricas", color="white", fontsize=10, loc="left")

    def _table(self, fr):
        ax = self.ax_tab
        ax.clear()
        ax.axis("off")
        ax.set_title("Estado de los agentes (capa activa / intención / recursos)", color="white",
                     fontsize=10, loc="left")
        y = 0.97
        ax.text(0, y, f"{'ID':<4}{'Rol':<11}{'Capa':<13}{'Intención':<20}{'Comb.':>6}{'Agua':>6}{'Obj.':>9}",
                family="monospace", fontsize=7.5, color="#90caf9", transform=ax.transAxes, va="top")
        for a in fr["agents"]:
            y -= 0.083
            tgt = f"{a['target'][0]},{a['target'][1]}" if a["target"] is not None else "-"
            w = a["water"] if a["water"] is not None else "-"
            col = "#ef9a9a" if a["status"] != "ok" else ("#fff59d" if a["layer"] == "reactiva" else "#e0e0e0")
            ax.text(0, y, f"{a['id']:<4}{a['role'][:10]:<11}{a['layer'][:12]:<13}{a['intent'][:19]:<20}"
                          f"{a['fuel']:>6.0f}{str(w):>6}{tgt:>9}",
                    family="monospace", fontsize=7.5, color=col, transform=ax.transAxes, va="top")

    def save_frame(self, fr, path):
        self.render(fr)
        self.fig.savefig(path, dpi=110, facecolor=self.fig.get_facecolor())


def animate(sim, out_path, fps=8, every=1):
    """Exporta la animación de los frames grabados (MP4 con ffmpeg o GIF con Pillow)."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import animation
    dash = Dashboard(sim)
    frames = sim.frames[::every]
    anim = animation.FuncAnimation(dash.fig, lambda i: dash.render(frames[i]), frames=len(frames))
    if out_path.endswith(".mp4"):
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
    else:
        writer = animation.PillowWriter(fps=fps)
    anim.save(out_path, writer=writer, dpi=90, savefig_kwargs={"facecolor": dash.fig.get_facecolor()})
    return out_path


def live(sim, delay=0.05):
    """Ejecución interactiva: la simulación avanza y se redibuja en cada paso."""
    import matplotlib.pyplot as plt
    sim.cfg.record_frames = False
    dash = Dashboard(sim)
    plt.ion()
    while not sim.done():
        sim.step()
        dash.render(sim.snapshot())
        plt.pause(delay)
        if not plt.fignum_exists(dash.fig.number):
            break
    plt.ioff()
    plt.show()


# ------------------------------------------------------------------ consola
GLYPH = {"rubble": "R", "ambulance": "A", "fire": "F"}


def ascii_frame(sim) -> str:
    w, m = sim.world, sim.map
    grid = [["#" if m.building[r, c] else "." for c in range(m.W)] for r in range(m.H)]
    for r, c in np.argwhere(w.rubble > 0):
        grid[r][c] = "x"
    for r, c in np.argwhere(w.burnt):
        grid[r][c] = "_"
    for r, c in np.argwhere(w.fire > 0):
        grid[r][c] = "f" if w.fire[r, c] == 1 else ("F" if w.fire[r, c] == 2 else "@")
    for civ in w.civilians:
        if civ.state == "trapped":
            grid[civ.pos[0]][civ.pos[1]] = "c"
    for h in m.hospitals:
        grid[h[0]][h[1]] = "H"
    for d in m.depots:
        grid[d[0]][d[1]] = "D"
    for a in sim.agents:
        grid[a.pos[0]][a.pos[1]] = GLYPH[a.role]
    c = sim.counters
    lines = [" ".join(row) for row in grid]
    head = (f"t={sim.t:3d} | rescatados={c['rescued']} fallecidos={c['died']} focos={int((w.fire > 0).sum())} "
            f"bloqueos={int((w.rubble > 0).sum())} réplicas={c['aftershocks']} R={c['reward']:.0f}")
    status = [f"  {a.id:<3} {a.role:<9} {a.layer:<12} {a.intent:<18} pos={a.pos} comb={a.fuel:.0f}"
              + (f" carga={len(a.load)}" if hasattr(a, 'load') else "") for a in sim.agents]
    return "\n".join([head] + lines + status)
