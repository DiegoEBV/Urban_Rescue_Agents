"""Punto de entrada: simulación individual (3D PyGame, GUI Matplotlib, consola o exportación de video).

Ejemplos:
  python main.py --demo --3d                  # demostración 3D interactiva en PyGame (estilo clase)
  python main.py --demo --gui                 # demostración en vivo (ventana Matplotlib)
  python main.py --demo --console             # demostración por consola (respaldo)
  python main.py --demo --save demo/demo.mp4  # exporta video + capturas + log
  python main.py --policy reactive --seed 3   # un episodio y sus métricas
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SimConfig, DEMO_CONFIG, POLICIES  # noqa: E402
from src.environment.simulation import Simulation  # noqa: E402


def build_config(args) -> SimConfig:
    cfg = DEMO_CONFIG if args.demo else SimConfig()
    kw = {}
    for name in ("seed", "policy", "gamma", "noise", "horizon", "aftershock_rate"):
        v = getattr(args, name)
        if v is not None:
            kw[name] = v
    return cfg.with_(**kw)


def main():
    ap = argparse.ArgumentParser(description="Sistema multiagente de rescate urbano (RoboCup-Rescue-like)")
    ap.add_argument("--demo", action="store_true", help="escenario controlado de la demostración")
    ap.add_argument("--policy", choices=POLICIES)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--noise", type=float)
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--aftershock-rate", dest="aftershock_rate", type=float)
    ap.add_argument("--3d", dest="view_3d", action="store_true", help="visualización 3D interactiva en PyGame con HUD FIPA-ACL")
    ap.add_argument("--gui", action="store_true", help="visualización interactiva en tiempo real (Matplotlib)")
    ap.add_argument("--console", action="store_true", help="visualización ASCII por consola")
    ap.add_argument("--delay", type=float, default=0.05, help="pausa entre pasos (s)")
    ap.add_argument("--save", help="exportar animación (.mp4 o .gif) y capturas")
    ap.add_argument("--log", help="ruta del log de eventos JSONL")
    args = ap.parse_args()

    cfg = build_config(args)
    if args.save:
        cfg = cfg.with_(record_frames=True)
    sim = Simulation(cfg)
    print(f"Escenario: política={cfg.policy} semilla={cfg.seed} γ={cfg.gamma} ruido={cfg.noise} "
          f"réplicas programadas={list(cfg.scripted_aftershocks)}")

    if args.view_3d:
        from src.visualization.engine3d import live_3d
        metrics = live_3d(sim, rebuild_sim=lambda: Simulation(cfg))
    elif args.gui:
        from src.visualization.dashboard import live
        live(sim, args.delay)
        metrics = sim.run()
    elif args.console:
        from src.visualization.dashboard import ascii_frame
        def cb(s):
            print("\033[2J\033[H" + ascii_frame(s), flush=True)
            time.sleep(args.delay)
        metrics = sim.run(cb)
    else:
        metrics = sim.run()

    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items()},
                     indent=2, ensure_ascii=False))
    log_path = args.log or os.path.join("results", "logs", f"episode_{cfg.policy}_seed{cfg.seed}.jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    sim.save_events(log_path)
    print(f"Log de eventos: {log_path}  ({len(sim.events)} eventos)")

    if args.save:
        import matplotlib
        matplotlib.use("Agg")
        from src.visualization.dashboard import animate, Dashboard
        out = args.save
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        animate(sim, out)
        dash = Dashboard(sim)
        base = os.path.splitext(out)[0]
        for t in sorted({1, 25, 31, 34, 45, 80, 140, len(sim.frames)}):
            if 1 <= t <= len(sim.frames):
                dash.save_frame(sim.frames[t - 1], f"{base}_t{t:03d}.png")
        print(f"Animación y capturas en {os.path.dirname(out) or '.'}")


if __name__ == "__main__":
    main()
