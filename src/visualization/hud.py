"""Interfaz HUD en tiempo real para la simulación 3D de rescate urbano.

Inspirado en el HUD de los casos de clase (Torre de Control 3D, Zombies y Acuario):
  - Barra superior de telemetría (rescatados, fallecidos, fuego, escombros, entropía, cámara).
  - Panel lateral derecho:
      * Inspector del agente seleccionado (capa InteRRaP activa, Behaviours JADE, recursos, tarea).
      * Resumen del Directory Facilitator (DFService).
      * Consola de mensajes FIPA-ACL en tiempo real con código de color por performativa.
  - Barra inferior de controles interactivos para la demostración en vivo.
"""
from __future__ import annotations

from typing import Optional


class RescueHUD:
    def __init__(self) -> None:
        self.font_title = None
        self.font_med = None
        self.font_small = None

    def _init_fonts(self) -> None:
        import pygame

        if self.font_title is None:
            self.font_title = pygame.font.SysFont("consolas", 16, bold=True)
            self.font_med = pygame.font.SysFont("consolas", 13, bold=True)
            self.font_small = pygame.font.SysFont("consolas", 12)

    def render(
        self,
        surface,
        sim,
        camera,
        selected_agent,
        belief_mode: bool,
        speed: float,
        paused: bool,
    ) -> None:
        import pygame

        self._init_fonts()
        w, h = surface.get_size()
        cnt = sim.counters
        wrld = sim.world

        # 1. Barra superior de telemetría
        top_panel = pygame.Surface((w - 24, 54), pygame.SRCALPHA)
        top_panel.fill((10, 18, 28, 220))
        pygame.draw.rect(top_panel, (55, 95, 130, 230), top_panel.get_rect(), 1, border_radius=8)
        surface.blit(top_panel, (12, 10))

        title = (
            f"RESCATE URBANO MULTI-AGENTE 3D · JADE + POMDP/VI  "
            f"[política={sim.cfg.policy}  γ={sim.cfg.gamma}  ε={sim.cfg.noise}]"
        )
        surface.blit(self.font_title.render(title, True, (130, 225, 255)), (24, 17))

        ent_txt = f"{sim.series['entropy'][-1]:.0f}b" if sim.series["entropy"] else "-"
        stats_line = (
            f"Paso: {sim.t}/{sim.cfg.horizon}  |  "
            f"Rescatados: {cnt['rescued']}/{sim.cfg.n_civilians}  |  "
            f"Fallecidos: {cnt['died']}  |  "
            f"Focos: {int((wrld.fire > 0).sum())}  |  "
            f"Escombros: {int((wrld.rubble > 0).sum())}  |  "
            f"H(b): {ent_txt}  |  "
            f"Vel: {speed:.1f}x {'[PAUSA]' if paused else ''}  |  "
            f"{camera.MODES[camera.mode_index]}"
        )
        surface.blit(self.font_small.render(stats_line, True, (205, 220, 235)), (24, 41))

        if wrld.dusty:
            badge_txt, badge_col = "RÉPLICA / POLVO ACTIVO", (255, 195, 65)
        elif belief_mode:
            badge_txt, badge_col = "MODO CREENCIA b_t (POMDP)", (95, 235, 255)
        elif sim.done():
            badge_txt, badge_col = "EPISODIO COMPLETADO", (110, 245, 150)
        else:
            badge_txt, badge_col = "VISTA VERDAD DEL ENTORNO", (120, 230, 165)
        badge = self.font_med.render(badge_txt, True, badge_col)
        surface.blit(badge, (w - badge.get_width() - 26, 19))

        # 2. Panel lateral derecho (Inspector + DFService + Consola FIPA-ACL)
        panel_w = 390
        panel_h = h - 122
        px = w - panel_w - 12
        py = 72
        right_panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        right_panel.fill((10, 16, 26, 215))
        pygame.draw.rect(right_panel, (55, 90, 120, 215), right_panel.get_rect(), 1, border_radius=8)
        surface.blit(right_panel, (px, py))

        y = py + 12
        # 2a. Inspector de agente seleccionado
        surface.blit(self.font_med.render("INSPECTOR DE AGENTE [Tab]", True, (130, 225, 255)), (px + 14, y))
        y += 22
        if selected_agent is not None:
            ag = selected_agent
            tgt = ag.task["target"] if ag.task else "-"
            tkind = ag.task["kind"] if ag.task else "explorar"
            water_str = f"  Agua: {ag.water}" if hasattr(ag, "water") else ""
            load_str = f"  Carga: {len(ag.load)}" if hasattr(ag, "load") else ""
            beh_names = ", ".join(b.__class__.__name__.replace("Behaviour", "") for b in ag.behaviours) or "-"
            info_lines = [
                (f"AID: {ag.id} ({ag.role})   Estado: {ag.status}", (235, 245, 255)),
                (f"Pos: {ag.pos}  Sector: C{ag.sector()}  Capa: {ag.layer.upper()}", (195, 220, 240)),
                (f"Intención: {ag.intent}", (255, 225, 120)),
                (f"Tarea: {tkind} -> {tgt}", (180, 235, 200)),
                (f"Combustible: {ag.fuel:.0f}/{sim.cfg.fuel_max:.0f}{water_str}{load_str}", (195, 215, 230)),
                (f"Creencia H(b): {ag.belief.entropy():.1f} bits", (130, 230, 255)),
                (f"Behaviours: {beh_names}", (165, 185, 210)),
            ]
            for text, col in info_lines:
                surface.blit(self.font_small.render(text[:50], True, col), (px + 14, y))
                y += 17

        y += 6
        pygame.draw.line(surface, (45, 75, 105), (px + 12, y), (px + panel_w - 12, y), 1)
        y += 10

        # 2b. Resumen DFService (Directory Facilitator estilo JADE)
        df = sim.df
        df_line = (
            f"DFService: {len(df.all_agents())} reg. "
            f"(R:{len(df.search_by_role('rubble'))} "
            f"A:{len(df.search_by_role('ambulance'))} "
            f"F:{len(df.search_by_role('fire'))} "
            f"C:{len(df.search_by_role('coordinator'))})"
        )
        surface.blit(self.font_med.render("PLATAFORMA JADE (DFService / Bus)", True, (255, 210, 105)), (px + 14, y))
        y += 20
        surface.blit(self.font_small.render(df_line, True, (205, 220, 235)), (px + 14, y))
        y += 17
        bus_line = f"Mensajes: {sim.bus.stats['sent']} env. | {sim.bus.stats['lost']} perdidos | p_loss={sim.bus.p_loss:.2f}"
        surface.blit(self.font_small.render(bus_line, True, (185, 205, 220)), (px + 14, y))
        y += 22

        pygame.draw.line(surface, (45, 75, 105), (px + 12, y), (px + panel_w - 12, y), 1)
        y += 10

        # 2c. Consola FIPA-ACL en tiempo real
        surface.blit(self.font_med.render("CONSOLA FIPA-ACL EN VIVO", True, (125, 240, 185)), (px + 14, y))
        y += 22
        max_lines = max(4, (py + panel_h - y - 10) // 16)
        logs = sim.bus.acl_logs[-max_lines:]
        if not logs:
            surface.blit(self.font_small.render("(sin mensajes CNP todavía)", True, (130, 145, 165)), (px + 14, y))
        else:
            for t_msg, summary, col in logs:
                line = f"t={t_msg:03d} {summary}"
                surface.blit(self.font_small.render(line[:51], True, col), (px + 14, y))
                y += 16

        # 3. Leyenda compacta de roles e infraestructura en la esquina superior izquierda del viewport 3D
        legend_items = [
            ((242, 178, 36), "R: Bulldozer (escombros)"),
            ((240, 248, 255), "A: Ambulancia (cruz roja)"),
            ((225, 48, 48), "F: Bombero (escalera/agua)"),
            ((250, 205, 70), "C: Dron Coordinador"),
            ((75, 230, 120), "Personas 3D: Civiles (HP)"),
            ((75, 170, 250), "HOSP: Hospital (entregas)"),
            ((48, 165, 132), "DEP: Depósito (agua/comb.)"),
        ]
        leg_h = 18 * len(legend_items) + 12
        leg_surf = pygame.Surface((230, leg_h), pygame.SRCALPHA)
        leg_surf.fill((10, 16, 26, 185))
        pygame.draw.rect(leg_surf, (55, 90, 120, 195), leg_surf.get_rect(), 1, border_radius=6)
        surface.blit(leg_surf, (22, 82))
        ly = 88
        for col, txt in legend_items:
            pygame.draw.rect(surface, col, (32, ly + 2, 10, 10), border_radius=2)
            surface.blit(self.font_small.render(txt, True, (215, 228, 240)), (48, ly))
            ly += 18

        # 4. Barra inferior de controles
        bot_panel = pygame.Surface((w - 24, 32), pygame.SRCALPHA)
        bot_panel.fill((10, 18, 28, 220))
        pygame.draw.rect(bot_panel, (55, 95, 130, 210), bot_panel.get_rect(), 1, border_radius=6)
        surface.blit(bot_panel, (12, h - 42))
        controls = (
            "[Espacio] Pausa  [N] Un paso  [Tab] Cambiar agente  [V] Creencia/Verdad  "
            "[1-4] Cámara  [Arrastrar/Flechas] Orbitar  [Rueda] Zoom  [+/-] Vel  [T] Réplica  [R] Reiniciar"
        )
        surface.blit(self.font_small.render(controls, True, (185, 205, 225)), (22, h - 33))
