"""Motor gráfico 3D interactivo en PyGame para el Sistema Multiagente de Rescate Urbano.

Inspirado en los proyectos de clase (Pac-Man POMDP 3D, Torre de Control 3D y Caso Zombies):
  - Proyección 3D en perspectiva con cámara orbital y 4 presets (teclas 1–4).
  - Ciudad 3D (edificios con altura, calles, hospitales, depósitos, escombros, fuego animado).
  - Haces visuales de radio FIPA-ACL en 3D (VisualRadioBeam) entre agentes y coordinadores.
  - Modo docente / creencia bayesiana (tecla V): alterna entre verdad del entorno y creencia b_t
    del agente seleccionado, visualizando la incertidumbre del POMDP en vivo.
  - Ruta planificada por Value Iteration (VI) y objetivo asignado para el agente seleccionado.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..communication.acl import PERFORMATIVE_COLORS
from ..environment.urban_map import BUILDING, DEPOT, HOSPITAL, STREET


class Camera3D:
    """Cámara orbital 3D con presets estilo vista3d.py / engine3d.py."""

    MODES = (
        "1: Isométrica",
        "2: Diorama bajo",
        "3: Vista opuesta",
        "4: Seguir agente",
    )
    PRESETS = (
        (-36.0, 44.0, 29.0, 620.0, False),
        (-42.0, 24.0, 27.0, 620.0, False),
        (144.0, 42.0, 29.0, 620.0, False),
        (-28.0, 36.0, 15.0, 620.0, True),
    )

    def __init__(self) -> None:
        self.mode_index = 0
        self.yaw_deg, self.pitch_deg, self.dist, self.fov, self.follow_agent = self.PRESETS[0]
        self.target = [0.0, 0.0, 0.0]

    def set_mode(self, idx: int) -> None:
        self.mode_index = idx % len(self.PRESETS)
        self.yaw_deg, self.pitch_deg, self.dist, self.fov, self.follow_agent = self.PRESETS[self.mode_index]

    def orbit(self, dyaw: float, dpitch: float) -> None:
        self.yaw_deg = (self.yaw_deg + dyaw) % 360.0
        self.pitch_deg = max(14.0, min(82.0, self.pitch_deg + dpitch))

    def zoom(self, delta: float) -> None:
        self.dist = max(10.0, min(55.0, self.dist + delta))

    def position(self) -> Tuple[float, float, float]:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        return (
            self.target[0] + self.dist * math.cos(pitch) * math.sin(yaw),
            self.target[1] + self.dist * math.cos(pitch) * math.cos(yaw),
            self.target[2] + self.dist * math.sin(pitch),
        )

    def project(self, point: Tuple[float, float, float], center_2d: Tuple[int, int]) -> Tuple[Tuple[int, int], float]:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        dx = point[0] - self.target[0]
        dy = point[1] - self.target[1]
        dz = point[2] - self.target[2]
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        rx = dx * cy - dy * sy
        ry = dx * sy + dy * cy
        rz = dz
        depth = max(0.35, self.dist - ry * cp - rz * sp)
        sx = center_2d[0] + (rx / depth) * self.fov
        sy_2d = center_2d[1] + ((ry * sp - rz * cp) / depth) * self.fov
        return (int(round(sx)), int(round(sy_2d))), depth


def _building_height(r: int, c: int) -> float:
    return 0.75 + 0.35 * ((r * 7 + c * 11) % 4)


def _shade(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return tuple(max(0, min(255, int(round(v * factor)))) for v in color)


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


class Scene3DRenderer:
    """Renderizador 3D por software (algoritmo del pintor) para el entorno urbano.

    Cada rol de agente posee su propia silueta 3D compuesta (ambulancia con cruz roja y
    sirena, camión de bomberos con escalera y chorro de agua, bulldozer con orugas y pala,
    y drones coordinadores flotantes con antena) orientada según su desplazamiento.
    """

    def __init__(self, sim) -> None:
        self.sim = sim
        self.cx = sim.map.W / 2.0
        self.cy = sim.map.H / 2.0
        self._from_pos = {a.id: (float(a.pos[0]), float(a.pos[1])) for a in sim.agents}
        self._to_pos = {a.id: (float(a.pos[0]), float(a.pos[1])) for a in sim.agents}
        self._visual_pos = {a.id: (float(a.pos[0]), float(a.pos[1])) for a in sim.agents}
        self._lane_offset = {a.id: (0.0, 0.0) for a in sim.agents}  # (dx, dy) en plano mundo
        self._heading_angle = {a.id: 0.0 for a in sim.agents}
        self._target_angle = {a.id: 0.0 for a in sim.agents}
        # Efectos visuales de réplica sísmica (sacudida, onda expansiva, banner, polvo)
        self._seen_aftershocks = len(sim.world.aftershocks)
        self._shake_timer = 0.0
        self._shake_max = 1.6
        self._banner_timer = 0.0
        self._shockwaves: List[Tuple[int, int, int, float, float]] = []  # (r0, c0, rad, elapsed, duration)
        self._last_quake_info: Optional[Tuple[int, int, int]] = None

    def check_aftershocks(self) -> None:
        """Detecta nuevas réplicas en sim.world.aftershocks y dispara los efectos sísmicos."""
        qs = self.sim.world.aftershocks
        if len(qs) > self._seen_aftershocks:
            for _, r0, c0, rad in qs[self._seen_aftershocks:]:
                self._shake_timer = self._shake_max
                self._banner_timer = 2.8
                self._last_quake_info = (r0, c0, rad)
                self._shockwaves.append((r0, c0, rad, 0.0, 1.8))
            self._seen_aftershocks = len(qs)

    def update_quake_fx(self, dt: float) -> None:
        self.check_aftershocks()
        if self._shake_timer > 0.0:
            self._shake_timer = max(0.0, self._shake_timer - dt)
        if self._banner_timer > 0.0:
            self._banner_timer = max(0.0, self._banner_timer - dt)
        active = []
        for r0, c0, rad, el, dur in self._shockwaves:
            el += dt
            if el < dur:
                active.append((r0, c0, rad, el, dur))
        self._shockwaves = active

    def cell_to_world(self, r: float, c: float, z: float = 0.0) -> Tuple[float, float, float]:
        return (c + 0.5 - self.cx, r + 0.5 - self.cy, z)

    def agent_world_pos(self, a, z: float = 0.0) -> Tuple[float, float, float]:
        vr, vc = self._visual_pos.get(a.id, a.pos)
        wx, wy, wz = self.cell_to_world(vr, vc, z)
        ox, oy = self._lane_offset.get(a.id, (0.0, 0.0))
        return (wx + ox, wy + oy, wz)

    def notify_step(self) -> None:
        """Registra el nuevo destino discreto tras un sim.step() para interpolar a 60 FPS."""
        for a in self.sim.agents:
            cur_v = self._visual_pos.get(a.id, (float(a.pos[0]), float(a.pos[1])))
            nr, nc = float(a.pos[0]), float(a.pos[1])
            self._from_pos[a.id] = cur_v
            self._to_pos[a.id] = (nr, nc)
            dr, dc = nr - cur_v[0], nc - cur_v[1]
            if abs(dr) > 0.05 or abs(dc) > 0.05:
                self._target_angle[a.id] = math.atan2(dr, dc)

    def update_smooth(self, alpha: float, dt: float, paused: bool = False) -> None:
        """Actualiza posiciones visuales y giros suaves entre pasos discretos."""
        t = max(0.0, min(1.0, alpha))
        for a in self.sim.agents:
            aid = a.id
            if paused:
                # En pausa o paso a paso (N): desliza suavemente hacia la celda destino
                vr, vc = self._visual_pos.get(aid, (float(a.pos[0]), float(a.pos[1])))
                tr, tc = float(a.pos[0]), float(a.pos[1])
                k = min(1.0, dt * 12.0)
                self._visual_pos[aid] = (vr + (tr - vr) * k, vc + (tc - vc) * k)
            else:
                fr, fc = self._from_pos.get(aid, (float(a.pos[0]), float(a.pos[1])))
                tr, tc = self._to_pos.get(aid, (float(a.pos[0]), float(a.pos[1])))
                self._visual_pos[aid] = (fr + (tr - fr) * t, fc + (tc - fc) * t)
            # Interpolación angular más corta para doblar esquinas con suavidad
            cur_ang = self._heading_angle.get(aid, 0.0)
            tgt_ang = self._target_angle.get(aid, cur_ang)
            diff = math.atan2(math.sin(tgt_ang - cur_ang), math.cos(tgt_ang - cur_ang))
            self._heading_angle[aid] = cur_ang + diff * min(1.0, dt * 14.0)

        # Desplazamiento lateral de doble vía (carril derecho) y separación sin solapamiento
        cell_groups = {}
        for a in self.sim.agents:
            cell_groups.setdefault(a.pos, []).append(a)
        for cell, group in cell_groups.items():
            is_special = bool(self.sim.map.special[cell])
            n_g = len(group)
            for idx, a in enumerate(group):
                aid = a.id
                fx, fy = self._heading_vec(aid)
                if is_special and n_g > 1:
                    # En hospitales/depósitos con varios vehículos: estacionar en anillo sin encimarse
                    theta = 2.0 * math.pi * idx / n_g
                    tx, ty = 0.24 * math.cos(theta), 0.24 * math.sin(theta)
                else:
                    # Carril derecho: vector perpendicular (-fy, fx) * 0.21
                    rx, ry = -fy, fx
                    side = 0.21
                    if n_g > 1:
                        # Si otro agente en la misma celda va en dirección similar, usar carril izquierdo
                        other = group[1 - idx] if n_g == 2 else group[(idx + 1) % n_g]
                        ofx, ofy = self._heading_vec(other.id)
                        if fx * ofx + fy * ofy > 0.3 and idx % 2 == 1:
                            side = -0.21
                    tx, ty = rx * side, ry * side
                ox, oy = self._lane_offset.get(aid, (tx, ty))
                k_off = min(1.0, dt * 10.0)
                self._lane_offset[aid] = (ox + (tx - ox) * k_off, oy + (ty - oy) * k_off)

    def _heading_vec(self, aid: str) -> Tuple[float, float]:
        ang = self._heading_angle.get(aid, 0.0)
        return (math.cos(ang), math.sin(ang))

    def _add_oriented_box(
        self,
        polys: List[Tuple[float, List[Tuple[int, int]], Tuple[int, int, int], Optional[Tuple[int, int, int]]]],
        cx: float,
        cy: float,
        fx: float,
        fy: float,
        u0: float,
        u1: float,
        v0: float,
        v1: float,
        z0: float,
        z1: float,
        top_col: Tuple[int, int, int],
        border_col: Optional[Tuple[int, int, int]],
        cam: Camera3D,
        cam_pos: Tuple[float, float, float],
        center_2d: Tuple[int, int],
    ) -> None:
        """Agrega un prisma 3D orientado en el marco local (u=frente, v=derecha, z=arriba)."""
        rx, ry = -fy, fx

        def pt(u: float, v: float, z: float) -> Tuple[float, float, float]:
            return (cx + u * fx + v * rx, cy + u * fy + v * ry, z)

        side_f = _shade(top_col, 0.78)
        side_s = _shade(top_col, 0.62)
        side_b = _shade(top_col, 0.52)
        um, vm, zm = (u0 + u1) * 0.5, (v0 + v1) * 0.5, (z0 + z1) * 0.5

        faces = (
            ((fx, fy, 0.0), pt(u1, vm, zm), (pt(u1, v0, z0), pt(u1, v1, z0), pt(u1, v1, z1), pt(u1, v0, z1)), side_f),
            ((-fx, -fy, 0.0), pt(u0, vm, zm), (pt(u0, v1, z0), pt(u0, v0, z0), pt(u0, v0, z1), pt(u0, v1, z1)), side_b),
            ((rx, ry, 0.0), pt(um, v1, zm), (pt(u0, v1, z0), pt(u1, v1, z0), pt(u1, v1, z1), pt(u0, v1, z1)), side_s),
            ((-rx, -ry, 0.0), pt(um, v0, zm), (pt(u1, v0, z0), pt(u0, v0, z0), pt(u0, v0, z1), pt(u1, v0, z1)), side_s),
            ((0.0, 0.0, 1.0), pt(um, vm, z1), (pt(u0, v0, z1), pt(u1, v0, z1), pt(u1, v1, z1), pt(u0, v1, z1)), top_col),
        )
        for normal, fc, verts, col in faces:
            vx, vy, vz = cam_pos[0] - fc[0], cam_pos[1] - fc[1], cam_pos[2] - fc[2]
            if vx * normal[0] + vy * normal[1] + vz * normal[2] <= 0:
                continue
            pts_2d = []
            dsum = 0.0
            for v in verts:
                p2, d = cam.project(v, center_2d)
                pts_2d.append(p2)
                dsum += d
            polys.append((dsum * 0.25, pts_2d, col, border_col))

    def _add_pyramid(
        self,
        polys: List[Tuple[float, List[Tuple[int, int]], Tuple[int, int, int], Optional[Tuple[int, int, int]]]],
        cx: float,
        cy: float,
        z0: float,
        radius: float,
        height: float,
        col: Tuple[int, int, int],
        cam: Camera3D,
        cam_pos: Tuple[float, float, float],
        center_2d: Tuple[int, int],
    ) -> None:
        """Pirámide 3D para llamas de incendio y balizas."""
        apex = (cx, cy, z0 + height)
        b = (
            (cx - radius, cy - radius, z0),
            (cx + radius, cy - radius, z0),
            (cx + radius, cy + radius, z0),
            (cx - radius, cy + radius, z0),
        )
        for i in range(4):
            v0, v1 = b[i], b[(i + 1) % 4]
            pts_2d = []
            dsum = 0.0
            for v in (v0, v1, apex):
                p2, d = cam.project(v, center_2d)
                pts_2d.append(p2)
                dsum += d
            shade = 0.85 + 0.15 * (i % 2)
            polys.append((dsum / 3.0, pts_2d, _shade(col, shade), None))

    def _draw_ambulance_3d(self, polys, a, cx, cy, fx, fy, is_sel, anim_time, cam, cam_pos, center_2d):
        """Furgoneta médica 3D: carrocería blanca, parabrisas, cruz roja 3D y sirena azul/roja."""
        border = (90, 255, 255) if is_sel else (35, 50, 70)
        body_col = (242, 248, 255) if a.status == "ok" else (160, 110, 165)
        # Chasis principal + franja lateral celeste (escala ajustada para doble carril limpio)
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.32, 0.32, -0.16, 0.16, 0.04, 0.15, (60, 165, 235), border, cam, cam_pos, center_2d)
        # Cabina/compartimiento médico trasero
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.31, 0.12, -0.15, 0.15, 0.15, 0.46, body_col, border, cam, cam_pos, center_2d)
        # Trompa/parabrisas delantero más bajo
        self._add_oriented_box(polys, cx, cy, fx, fy, 0.12, 0.31, -0.14, 0.14, 0.15, 0.33, (45, 78, 125), border, cam, cam_pos, center_2d)
        # Cruz roja 3D en el techo
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.22, -0.02, -0.035, 0.035, 0.46, 0.52, (235, 45, 55), None, cam, cam_pos, center_2d)
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.155, -0.085, -0.10, 0.10, 0.46, 0.52, (235, 45, 55), None, cam, cam_pos, center_2d)
        # Sirena alternante rojo / azul en la parte frontal del techo
        siren_col = (255, 50, 60) if int(anim_time * 6) % 2 == 0 else (65, 185, 255)
        self._add_oriented_box(polys, cx, cy, fx, fy, 0.03, 0.10, -0.07, 0.07, 0.46, 0.55, siren_col, None, cam, cam_pos, center_2d)
        # Si lleva un civil rescatado: baliza dorada pulsante encima
        if getattr(a, "load", None):
            pulse = 0.06 * math.sin(anim_time * 8.0)
            self._add_pyramid(polys, cx, cy, 0.60 + pulse, 0.10, 0.22, (255, 225, 75), cam, cam_pos, center_2d)

    def _draw_fire_truck_3d(self, polys, a, cx, cy, fx, fy, is_sel, anim_time, cam, cam_pos, center_2d):
        """Camión de bomberos 3D: cuerpo rojo largo, tanque metálico, cabina y escalera."""
        border = (90, 255, 255) if is_sel else (45, 18, 18)
        red = (225, 48, 48) if a.status == "ok" else (145, 65, 110)
        # Base larga de camión
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.36, 0.34, -0.17, 0.17, 0.04, 0.22, red, border, cam, cam_pos, center_2d)
        # Cabina alta delantera
        self._add_oriented_box(polys, cx, cy, fx, fy, 0.09, 0.33, -0.16, 0.16, 0.22, 0.48, red, border, cam, cam_pos, center_2d)
        # Parabrisas frontal oscuro
        self._add_oriented_box(polys, cx, cy, fx, fy, 0.27, 0.35, -0.13, 0.13, 0.28, 0.42, (35, 55, 85), None, cam, cam_pos, center_2d)
        # Tanque de agua plateado atrás (altura proporcional al agua restante)
        water_frac = max(0.2, getattr(a, "water", 15) / max(1, self.sim.cfg.water_max))
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.32, 0.05, -0.14, 0.14, 0.22, 0.22 + 0.20 * water_frac, (185, 200, 215), border, cam, cam_pos, center_2d)
        # Escalera telescópica blanca/gris en el techo
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.30, 0.14, -0.05, 0.05, 0.44, 0.52, (235, 240, 245), (90, 100, 115), cam, cam_pos, center_2d)
        # Sirena roja/ámbar
        siren_col = (255, 70, 50) if int(anim_time * 7) % 2 == 0 else (255, 205, 65)
        self._add_oriented_box(polys, cx, cy, fx, fy, 0.16, 0.23, -0.09, 0.09, 0.48, 0.56, siren_col, None, cam, cam_pos, center_2d)

    def _draw_rubble_bulldozer_3d(self, polys, a, cx, cy, fx, fy, is_sel, anim_time, cam, cam_pos, center_2d):
        """Bulldozer / excavadora 3D: orugas negras, cuerpo amarillo industrial, cabina y pala."""
        border = (90, 255, 255) if is_sel else (45, 35, 15)
        yellow = (242, 178, 36) if a.status == "ok" else (155, 110, 130)
        # Dos orugas oscuras laterales
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.28, 0.20, -0.20, -0.12, 0.02, 0.16, (48, 52, 58), (20, 22, 26), cam, cam_pos, center_2d)
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.28, 0.20, 0.12, 0.20, 0.02, 0.16, (48, 52, 58), (20, 22, 26), cam, cam_pos, center_2d)
        # Cuerpo principal amarillo
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.26, 0.18, -0.14, 0.14, 0.10, 0.30, yellow, border, cam, cam_pos, center_2d)
        # Cabina del operador (trasera-central, vidriada oscura)
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.21, 0.03, -0.11, 0.11, 0.30, 0.50, (45, 58, 74), yellow, cam, cam_pos, center_2d)
        # Techo amarillo + baliza ámbar de maquinaria pesada
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.23, 0.05, -0.13, 0.13, 0.50, 0.55, yellow, border, cam, cam_pos, center_2d)
        beacon = (255, 155, 25) if int(anim_time * 5) % 2 == 0 else (255, 230, 95)
        self._add_oriented_box(polys, cx, cy, fx, fy, -0.12, -0.05, -0.035, 0.035, 0.55, 0.62, beacon, None, cam, cam_pos, center_2d)
        # Pala frontal metálica ancha (vibra si está despejando)
        vib = 0.05 * math.sin(anim_time * 24.0) if "despej" in a.intent else 0.0
        self._add_oriented_box(polys, cx, cy, fx, fy, 0.22 + vib, 0.33 + vib, -0.21, 0.21, 0.04, 0.26, (165, 175, 185), (75, 82, 92), cam, cam_pos, center_2d)

    def _draw_coordinator_drone_3d(self, polys, coord, anim_time, cam, cam_pos, center_2d):
        """Dron / nodo aéreo coordinador 3D flotante con 4 brazos, núcleo dorado y antena."""
        r, c = coord.pos
        wx, wy, _ = self.cell_to_world(r, c, 0.0)
        bob = 2.25 + 0.12 * math.sin(anim_time * 3.0 + coord.sector * 1.4)
        # Brazos en cruz
        self._add_box(polys, wx - 0.36, wy - 0.06, wx + 0.36, wy + 0.06, bob, bob + 0.08, (75, 88, 108), (150, 170, 195), cam, cam_pos, center_2d)
        self._add_box(polys, wx - 0.06, wy - 0.36, wx + 0.06, wy + 0.36, bob, bob + 0.08, (75, 88, 108), (150, 170, 195), cam, cam_pos, center_2d)
        # Núcleo dorado del coordinador
        self._add_box(polys, wx - 0.16, wy - 0.16, wx + 0.16, wy + 0.16, bob - 0.04, bob + 0.22, (250, 205, 70), (255, 245, 175), cam, cam_pos, center_2d)
        # Antena / baliza superior
        self._add_pyramid(polys, wx, wy, bob + 0.22, 0.10, 0.32, (95, 235, 255), cam, cam_pos, center_2d)

    def _draw_civilian_3d(self, polys, r, c, hp, civ_id, anim_time, cam, cam_pos, center_2d, belief_only=False):
        """Figura humana 3D de un civil atrapado pidiendo auxilio sobre el edificio."""
        wx, wy, _ = self.cell_to_world(r, c, 0.0)
        z0 = _building_height(r, c)
        if belief_only:
            shirt = (80, 225, 250)
            pants = (50, 130, 175)
            skin = (180, 240, 255)
        else:
            hp_ratio = max(0.0, min(1.0, hp / 100.0))
            shirt = _lerp_color((245, 55, 55), (65, 225, 120), hp_ratio)
            pants = (45, 62, 92)
            skin = (248, 210, 175)
        border = (20, 25, 32)
        # Piernas
        self._add_box(polys, wx - 0.11, wy - 0.06, wx - 0.01, wy + 0.06, z0, z0 + 0.24, pants, border, cam, cam_pos, center_2d)
        self._add_box(polys, wx + 0.01, wy - 0.06, wx + 0.11, wy + 0.06, z0, z0 + 0.24, pants, border, cam, cam_pos, center_2d)
        # Torso (color según salud HP: verde sano -> amarillo -> rojo crítico)
        self._add_box(polys, wx - 0.13, wy - 0.08, wx + 0.13, wy + 0.08, z0 + 0.24, z0 + 0.56, shirt, border, cam, cam_pos, center_2d)
        # Brazos levantados agitándose pidiendo auxilio
        wave = 0.08 * math.sin(anim_time * 9.0 + civ_id * 1.7)
        self._add_box(polys, wx - 0.22, wy - 0.05, wx - 0.13, wy + 0.05, z0 + 0.44 + wave, z0 + 0.72 + wave, shirt, border, cam, cam_pos, center_2d)
        self._add_box(polys, wx + 0.13, wy - 0.05, wx + 0.22, wy + 0.05, z0 + 0.44 - wave, z0 + 0.72 - wave, shirt, border, cam, cam_pos, center_2d)
        # Cabeza
        self._add_box(polys, wx - 0.10, wy - 0.10, wx + 0.10, wy + 0.10, z0 + 0.56, z0 + 0.76, skin, border, cam, cam_pos, center_2d)

    def _add_box(
        self,
        polys: List[Tuple[float, List[Tuple[int, int]], Tuple[int, int, int], Optional[Tuple[int, int, int]]]],
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        z0: float,
        z1: float,
        top_col: Tuple[int, int, int],
        border_col: Optional[Tuple[int, int, int]],
        cam: Camera3D,
        cam_pos: Tuple[float, float, float],
        center_2d: Tuple[int, int],
    ) -> None:
        side_ns = _shade(top_col, 0.72)
        side_ew = _shade(top_col, 0.56)
        mx, my, mz = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5
        faces = (
            ((0, -1, 0), (mx, y0, mz), ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), side_ns),
            ((0, 1, 0), (mx, y1, mz), ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)), side_ns),
            ((-1, 0, 0), (x0, my, mz), ((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)), side_ew),
            ((1, 0, 0), (x1, my, mz), ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), side_ew),
            ((0, 0, 1), (mx, my, z1), ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), top_col),
        )
        for normal, fc, verts, col in faces:
            vx, vy, vz = cam_pos[0] - fc[0], cam_pos[1] - fc[1], cam_pos[2] - fc[2]
            if vx * normal[0] + vy * normal[1] + vz * normal[2] <= 0:
                continue
            pts_2d = []
            dsum = 0.0
            for v in verts:
                p2, d = cam.project(v, center_2d)
                pts_2d.append(p2)
                dsum += d
            polys.append((dsum * 0.25, pts_2d, col, border_col))

    def render(
        self,
        surface,
        viewport_rect,
        cam: Camera3D,
        selected_agent,
        belief_mode: bool,
        anim_time: float,
    ) -> None:
        import pygame

        sim = self.sim
        m, w = sim.map, sim.world
        # Sacudida sísmica amortiguada de la cámara durante una réplica
        shake_x, shake_y = 0, 0
        if self._shake_timer > 0.0:
            intensity = (self._shake_timer / self._shake_max) ** 1.4
            amp = 15.0 * intensity
            shake_x = int(round(amp * math.sin(anim_time * 58.0)))
            shake_y = int(round(amp * math.cos(anim_time * 73.0)))
        center_2d = (viewport_rect.centerx + shake_x, viewport_rect.centery + 18 + shake_y)

        if cam.follow_agent and selected_agent is not None:
            vr, vc = self._visual_pos.get(selected_agent.id, selected_agent.pos)
            wx, wy, _ = self.cell_to_world(vr, vc, 0.0)
            cam.target = [
                cam.target[0] + (wx - cam.target[0]) * 0.18,
                cam.target[1] + (wy - cam.target[1]) * 0.18,
                0.3,
            ]
        else:
            cam.target = [
                cam.target[0] * 0.85,
                cam.target[1] * 0.85,
                0.0,
            ]

        cam_pos = cam.position()
        surface.set_clip(viewport_rect)

        # Fondo degradado nocturno urbano (tintado si hay polvo de réplica)
        bg = (24, 22, 18) if w.dusty else (12, 18, 28)
        pygame.draw.rect(surface, bg, viewport_rect)

        # 1) Base del tablero (calles, hospitales, depósitos, mapa de calor de creencia/peligro)
        belief = selected_agent.belief if (belief_mode and selected_agent is not None) else None
        for r in range(m.H):
            for c in range(m.W):
                tcell = m.type[r, c]
                if tcell == BUILDING:
                    continue
                x0, y0 = c - self.cx, r - self.cy
                x1, y1 = x0 + 1.0, y0 + 1.0
                if tcell == HOSPITAL:
                    col = (46, 130, 215)
                elif tcell == DEPOT:
                    col = (38, 150, 120)
                else:
                    col = (34, 42, 54)
                    if belief is not None:
                        p_blk = float(belief.p_blk[r, c])
                        if p_blk > 0.18:
                            col = _lerp_color(col, (220, 135, 45), min(1.0, p_blk))
                    if w.danger[r, c] > 0:
                        pulse = 0.45 + 0.35 * math.sin(anim_time * 7.0)
                        col = _lerp_color(col, (245, 200, 45), pulse)
                verts = ((x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0))
                pts = [cam.project(v, center_2d)[0] for v in verts]
                pygame.draw.polygon(surface, col, pts)
                pygame.draw.polygon(surface, (48, 58, 72), pts, 1)
                # Línea amarilla divisoria de doble vía en tramos rectos de calle
                if tcell == STREET:
                    horiz = (r % sim.cfg.block == 0)
                    vert = (c % sim.cfg.block == 0)
                    if horiz and not vert:
                        p1 = cam.project((x0 + 0.18, y0 + 0.5, 0.01), center_2d)[0]
                        p2 = cam.project((x1 - 0.18, y0 + 0.5, 0.01), center_2d)[0]
                        pygame.draw.line(surface, (195, 175, 75), p1, p2, 1)
                    elif vert and not horiz:
                        p1 = cam.project((x0 + 0.5, y0 + 0.18, 0.01), center_2d)[0]
                        p2 = cam.project((x0 + 0.5, y1 - 0.18, 0.01), center_2d)[0]
                        pygame.draw.line(surface, (195, 175, 75), p1, p2, 1)

        # 2) Ruta planificada por Value Iteration del agente seleccionado (en el suelo)
        if selected_agent is not None and getattr(selected_agent, "mode", "") != "reactive":
            path = getattr(selected_agent.planner, "path", [])
            if len(path) >= 2:
                pts = [cam.project(self.cell_to_world(r, c, 0.08), center_2d)[0] for r, c in path]
                pygame.draw.lines(surface, (80, 240, 255), False, pts, 3)

        # 3) Volúmenes 3D ordenados por profundidad (edificios, escombros, hospitales, agentes)
        polys: List[Tuple[float, List[Tuple[int, int]], Tuple[int, int, int], Optional[Tuple[int, int, int]]]] = []

        # Edificios
        for r in range(m.H):
            for c in range(m.W):
                if not m.building[r, c]:
                    continue
                x0, y0 = c - self.cx + 0.06, r - self.cy + 0.06
                x1, y1 = c - self.cx + 0.94, r - self.cy + 0.94
                h = _building_height(r, c)
                if belief is not None:
                    pf = float(belief.p_fire[r, c])
                    pc = float(belief.p_civ[r, c])
                    base_col = (56, 68, 86)
                    if pf > 0.25:
                        base_col = _lerp_color(base_col, (235, 85, 45), min(1.0, pf))
                    elif pc > 0.25:
                        base_col = _lerp_color(base_col, (75, 215, 240), min(1.0, pc))
                    border = (95, 118, 148)
                else:
                    if w.burnt[r, c]:
                        base_col = (44, 40, 42)
                        h *= 0.45
                    elif w.fire[r, c] > 0:
                        k = int(w.fire[r, c])
                        flicker = 0.85 + 0.15 * math.sin(anim_time * 9.0 + r + c)
                        raw = (245, 110 - 25 * (k - 1), 35)
                        base_col = _shade(raw, flicker)
                    else:
                        base_col = (64, 82, 108)
                    border = (92, 114, 145)
                self._add_box(polys, x0, y0, x1, y1, 0.0, h, base_col, border, cam, cam_pos, center_2d)
                # Llamas 3D piramidales animadas sobre edificios en llamas
                if belief is None and w.fire[r, c] > 0:
                    k = int(w.fire[r, c])
                    wx, wy, _ = self.cell_to_world(r, c, 0.0)
                    fl_h = 0.32 + 0.22 * k + 0.10 * math.sin(anim_time * 11.0 + r * 2 + c)
                    self._add_pyramid(polys, wx, wy, h, 0.26, fl_h, (255, 130, 30), cam, cam_pos, center_2d)
                    if k >= 2:
                        self._add_pyramid(polys, wx + 0.14, wy - 0.12, h, 0.16, fl_h * 0.78, (255, 220, 60), cam, cam_pos, center_2d)

        # Escombros en calles (montículos irregulares de 2–3 bloques según cantidad)
        for r in range(m.H):
            for c in range(m.W):
                if not m.street[r, c]:
                    continue
                if belief is not None:
                    if belief.p_blk[r, c] <= 0.5:
                        continue
                    n_chunks = 2 if belief.p_blk[r, c] < 0.8 else 3
                    col_a, col_b = (185, 128, 68), (150, 102, 54)
                else:
                    if w.rubble[r, c] <= 0:
                        continue
                    n_chunks = int(w.rubble[r, c])
                    col_a, col_b = (146, 120, 92), (112, 94, 76)
                bx, by = c - self.cx, r - self.cy
                self._add_box(polys, bx + 0.12, by + 0.18, bx + 0.62, by + 0.78, 0.0, 0.26 + 0.08 * n_chunks, col_a, (80, 64, 48), cam, cam_pos, center_2d)
                if n_chunks >= 2:
                    self._add_box(polys, bx + 0.45, by + 0.14, bx + 0.88, by + 0.58, 0.0, 0.22 + 0.10 * n_chunks, col_b, (70, 56, 44), cam, cam_pos, center_2d)
                if n_chunks >= 3:
                    self._add_box(polys, bx + 0.28, by + 0.32, bx + 0.72, by + 0.72, 0.28, 0.66, (168, 138, 106), (85, 68, 52), cam, cam_pos, center_2d)

        # Hospitales (edificio blanco-celeste con cruz roja 3D) y depósitos (con tanques)
        for r, c in m.hospitals:
            bx, by = c - self.cx, r - self.cy
            self._add_box(polys, bx + 0.10, by + 0.10, bx + 0.90, by + 0.90, 0.0, 0.42, (225, 238, 250), (85, 165, 240), cam, cam_pos, center_2d)
            self._add_box(polys, bx + 0.30, by + 0.44, bx + 0.70, by + 0.56, 0.42, 0.48, (235, 50, 60), None, cam, cam_pos, center_2d)
            self._add_box(polys, bx + 0.44, by + 0.30, bx + 0.56, by + 0.70, 0.42, 0.48, (235, 50, 60), None, cam, cam_pos, center_2d)
        for r, c in m.depots:
            bx, by = c - self.cx, r - self.cy
            self._add_box(polys, bx + 0.12, by + 0.12, bx + 0.88, by + 0.88, 0.0, 0.26, (48, 165, 132), (175, 245, 220), cam, cam_pos, center_2d)
            self._add_box(polys, bx + 0.18, by + 0.20, bx + 0.46, by + 0.50, 0.26, 0.54, (210, 225, 235), (85, 110, 125), cam, cam_pos, center_2d)
            self._add_box(polys, bx + 0.54, by + 0.20, bx + 0.82, by + 0.50, 0.26, 0.54, (90, 190, 245), (55, 110, 155), cam, cam_pos, center_2d)

        # Agentes de campo en 3D con siluetas, orientación suave y circulación por carril derecho
        for a in sim.agents:
            wx, wy, _ = self.agent_world_pos(a, 0.0)
            fx, fy = self._heading_vec(a.id)
            is_sel = a is selected_agent
            if a.role == "ambulance":
                self._draw_ambulance_3d(polys, a, wx, wy, fx, fy, is_sel, anim_time, cam, cam_pos, center_2d)
            elif a.role == "fire":
                self._draw_fire_truck_3d(polys, a, wx, wy, fx, fy, is_sel, anim_time, cam, cam_pos, center_2d)
            elif a.role == "rubble":
                self._draw_rubble_bulldozer_3d(polys, a, wx, wy, fx, fy, is_sel, anim_time, cam, cam_pos, center_2d)
            else:
                self._add_box(polys, wx - 0.25, wy - 0.25, wx + 0.25, wy + 0.25, 0.05, 0.52, (200, 200, 200), (20, 28, 38), cam, cam_pos, center_2d)

        # Coordinadores de sector (drones aéreos flotantes con antena)
        for coord in sim.coordinators:
            self._draw_coordinator_drone_3d(polys, coord, anim_time, cam, cam_pos, center_2d)

        # Civiles atrapados como figuras humanas 3D agitando los brazos
        if not belief_mode:
            for civ in w.civilians:
                if civ.state == "trapped":
                    self._draw_civilian_3d(polys, civ.pos[0], civ.pos[1], civ.hp, civ.id, anim_time, cam, cam_pos, center_2d)
        elif belief is not None:
            for idx, (r, c) in enumerate(np.argwhere(belief.p_civ > 0.45)):
                self._draw_civilian_3d(polys, int(r), int(c), 60.0, idx, anim_time, cam, cam_pos, center_2d, belief_only=True)

        # Dibujar todos los polígonos de atrás hacia adelante
        polys.sort(key=lambda item: item[0], reverse=True)
        for _, pts, col, border in polys:
            pygame.draw.polygon(surface, col, pts)
            if border is not None:
                pygame.draw.polygon(surface, border, pts, 1)

        # 4) Mini barras de salud sobre los civiles atrapados
        if not belief_mode:
            for civ in w.civilians:
                if civ.state != "trapped":
                    continue
                r, c = civ.pos
                h = _building_height(r, c) + 0.92
                p2, _ = cam.project(self.cell_to_world(r, c, h), center_2d)
                hp_ratio = max(0.0, min(1.0, civ.hp / 100.0))
                bar_w = 22
                bx, by = p2[0] - bar_w // 2, p2[1] - 4
                pygame.draw.rect(surface, (18, 22, 30), (bx - 1, by - 1, bar_w + 2, 6))
                ccol = _lerp_color((255, 60, 60), (75, 240, 120), hp_ratio)
                pygame.draw.rect(surface, ccol, (bx, by, max(2, int(bar_w * hp_ratio)), 4))

        # 5) Línea al objetivo y anillo de selección del agente activo
        if selected_agent is not None:
            ap2, _ = cam.project(self.agent_world_pos(selected_agent, 0.72), center_2d)
            pygame.draw.circle(surface, (80, 245, 255), ap2, 11, 2)
            if selected_agent.task is not None:
                tr, tc = selected_agent.task["target"]
                tp2, _ = cam.project(self.cell_to_world(tr, tc, 0.9), center_2d)
                pygame.draw.line(surface, (110, 245, 255), ap2, tp2, 2)
                pygame.draw.circle(surface, (255, 235, 90), tp2, 6, 2)

        # 5b) Chorro de agua 3D animado para brigadas que están extinguiendo
        for a in sim.agents:
            if a.role == "fire" and a.intent == "extinguiendo" and a.task is not None:
                tr, tc = a.task["target"]
                axw, ayw, _ = self.agent_world_pos(a, 0.0)
                txw, tyw, _ = self.cell_to_world(tr, tc, 0.0)
                p_src, _ = cam.project((axw, ayw, 0.52), center_2d)
                p_dst, _ = cam.project((txw, tyw, _building_height(tr, tc) + 0.15), center_2d)
                p_mid, _ = cam.project(
                    (
                        (axw + txw) * 0.5,
                        (ayw + tyw) * 0.5,
                        1.45 + 0.1 * math.sin(anim_time * 18.0),
                    ),
                    center_2d,
                )
                pygame.draw.lines(surface, (85, 210, 255), False, [p_src, p_mid, p_dst], 3)
                pygame.draw.circle(surface, (200, 245, 255), p_dst, 4)

        # 6) Haces visuales FIPA-ACL en 3D (VisualRadioBeam)
        pos_lookup = {a.id: self.agent_world_pos(a, 0.68) for a in sim.agents}
        for coord in sim.coordinators:
            pos_lookup[coord.id] = self.cell_to_world(coord.pos[0], coord.pos[1], 2.35)
        for beam in sim.bus.radio_beams:
            p_src = pos_lookup.get(beam.sender)
            p_dst = pos_lookup.get(beam.receiver)
            if p_src is None or p_dst is None:
                continue
            s2, _ = cam.project(p_src, center_2d)
            d2, _ = cam.project(p_dst, center_2d)
            mid_w = (
                (p_src[0] + p_dst[0]) * 0.5,
                (p_src[1] + p_dst[1]) * 0.5,
                max(p_src[2], p_dst[2]) + 1.15,
            )
            m2, _ = cam.project(mid_w, center_2d)
            col = PERFORMATIVE_COLORS.get(beam.performative, (160, 210, 255))
            alpha = max(0.25, min(1.0, beam.ttl / max(beam.max_ttl, 1e-6)))
            draw_col = _shade(col, alpha)
            pygame.draw.lines(surface, draw_col, False, [s2, m2, d2], 2)
            # Pulso viajando a lo largo del arco
            prog = 1.0 - alpha
            px = int((1 - prog) ** 2 * s2[0] + 2 * (1 - prog) * prog * m2[0] + prog ** 2 * d2[0])
            py = int((1 - prog) ** 2 * s2[1] + 2 * (1 - prog) * prog * m2[1] + prog ** 2 * d2[1])
            pygame.draw.circle(surface, (255, 255, 255), (px, py), 3)

        # Etiquetas de infraestructura (Hospital / Depósito), coordinadores y agentes
        font_tag = pygame.font.SysFont("consolas", 11, bold=True)
        for r, c in m.hospitals:
            p2, _ = cam.project(self.cell_to_world(r, c, 0.72), center_2d)
            lbl = font_tag.render("HOSP", True, (155, 220, 255))
            surface.blit(lbl, (p2[0] - lbl.get_width() // 2, p2[1] - 8))
        for r, c in m.depots:
            p2, _ = cam.project(self.cell_to_world(r, c, 0.72), center_2d)
            lbl = font_tag.render("DEP", True, (130, 250, 205))
            surface.blit(lbl, (p2[0] - lbl.get_width() // 2, p2[1] - 8))
        for coord in sim.coordinators:
            p2, _ = cam.project(self.cell_to_world(coord.pos[0], coord.pos[1], 2.8), center_2d)
            lbl = font_tag.render(coord.id, True, (255, 235, 130))
            surface.blit(lbl, (p2[0] - lbl.get_width() // 2, p2[1] - 8))
        for a in sim.agents:
            p2, _ = cam.project(self.agent_world_pos(a, 0.92), center_2d)
            tcol = (90, 255, 255) if a is selected_agent else (225, 235, 245)
            lbl = font_tag.render(a.id, True, tcol)
            surface.blit(lbl, (p2[0] - lbl.get_width() // 2, p2[1] - 10))

        # 7) Ondas expansivas sísmicas 3D desde el epicentro
        for r0, c0, rad, el, dur in self._shockwaves:
            wx0, wy0, _ = self.cell_to_world(r0, c0, 0.08)
            for delay, base_col in ((0.0, (255, 85, 50)), (0.28, (255, 205, 65))):
                prog = (el - delay) / max(0.01, dur - delay)
                if 0.0 < prog < 1.0:
                    cur_r = 0.6 + (rad + 1.5) * prog
                    fade = 1.0 - prog
                    ring_pts = []
                    segs = 28
                    for i in range(segs):
                        ang = 2.0 * math.pi * i / segs
                        p2, _ = cam.project((wx0 + cur_r * math.cos(ang), wy0 + cur_r * math.sin(ang), 0.14), center_2d)
                        ring_pts.append(p2)
                    pygame.draw.polygon(surface, _shade(base_col, 0.45 + 0.55 * fade), ring_pts, max(1, int(4 * fade)))

        # 8) Neblina de polvo en suspensión + destello de alerta sísmica
        if w.dusty or self._shake_timer > 0.0:
            haze = pygame.Surface((viewport_rect.width, viewport_rect.height), pygame.SRCALPHA)
            if w.dusty:
                haze.fill((195, 155, 85, 28))
                # Partículas sutiles de polvo flotando
                for i in range(26):
                    px_d = int((i * 73 + anim_time * (28 + (i % 5) * 9)) % viewport_rect.width)
                    py_d = int((i * 59 + math.sin(anim_time * 2.0 + i) * 18) % viewport_rect.height)
                    pygame.draw.circle(haze, (230, 200, 135, 70), (px_d, py_d), 2)
            if self._shake_timer > 0.0:
                flash_a = int(75 * (self._shake_timer / self._shake_max))
                pygame.draw.rect(haze, (255, 80, 45, flash_a), haze.get_rect(), 8)
            surface.blit(haze, viewport_rect.topleft)

        # 9) Banner temporal de alerta sísmica en el centro superior del viewport
        if self._banner_timer > 0.0 and self._last_quake_info is not None:
            r0, c0, rad = self._last_quake_info
            font_alert = pygame.font.SysFont("consolas", 15, bold=True)
            msg = f"ALERTA SÍSMICA: Réplica en ({r0}, {c0}) · Radio {rad} · Polvo e interferencia 30%"
            txt_surf = font_alert.render(msg, True, (255, 240, 200))
            bw, bh = txt_surf.get_width() + 28, 32
            bx = viewport_rect.centerx - bw // 2
            by = viewport_rect.top + 14
            pulse_r = 200 + int(55 * math.sin(anim_time * 14.0))
            banner = pygame.Surface((bw, bh), pygame.SRCALPHA)
            banner.fill((110, 24, 18, 225))
            pygame.draw.rect(banner, (pulse_r, 115, 55, 245), banner.get_rect(), 2, border_radius=6)
            surface.blit(banner, (bx, by))
            surface.blit(txt_surf, (bx + 14, by + 8))

        surface.set_clip(None)


def live_3d(sim, rebuild_sim: Optional[Callable[[], object]] = None) -> dict:
    """Lanza la ventana interactiva 3D en PyGame con HUD, haces FIPA-ACL y controles en vivo."""
    import pygame
    from .hud import RescueHUD
    from ..metrics.performance import compute_metrics

    pygame.init()
    screen = pygame.display.set_mode((1340, 820), pygame.RESIZABLE)
    pygame.display.set_caption("Rescate Urbano Multi-Agente 3D · JADE + POMDP/VI (PyGame)")
    clock = pygame.time.Clock()

    sim.bus.record_visuals = True
    cam = Camera3D()
    renderer = Scene3DRenderer(sim)
    hud = RescueHUD()

    paused = False
    belief_mode = False
    speed = 1.0          # multiplicador de pasos por segundo (base 4 pasos/s)
    step_accum = 0.0
    anim_time = 0.0
    selected_idx = 0
    dragging = False
    last_mouse = (0, 0)
    running = True

    while running:
        dt = min(0.05, clock.tick(60) / 1000.0)
        anim_time += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k == pygame.K_SPACE:
                    paused = not paused
                elif k == pygame.K_n:
                    paused = True
                    if not sim.done():
                        sim.step()
                        renderer.notify_step()
                elif k == pygame.K_TAB:
                    selected_idx = (selected_idx + 1) % max(1, len(sim.agents))
                elif k in (pygame.K_v, pygame.K_b):
                    belief_mode = not belief_mode
                elif k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    cam.set_mode(k - pygame.K_1)
                elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    speed = min(6.0, round(speed + 0.5, 1))
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed = max(0.5, round(speed - 0.5, 1))
                elif k == pygame.K_t:
                    sim.trigger_manual_aftershock()
                elif k == pygame.K_r and rebuild_sim is not None:
                    sim = rebuild_sim()
                    sim.bus.record_visuals = True
                    renderer = Scene3DRenderer(sim)
                    selected_idx = 0
                    step_accum = 0.0
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging = True
                    last_mouse = event.pos
                elif event.button == 4:
                    cam.zoom(-2.0)
                elif event.button == 5:
                    cam.zoom(2.0)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                cam.orbit(dx * 0.45, dy * 0.35)
                last_mouse = event.pos
            elif event.type == pygame.MOUSEWHEEL:
                cam.zoom(-event.y * 2.0)

        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            cam.orbit(-55.0 * dt, 0.0)
        if keys[pygame.K_RIGHT]:
            cam.orbit(55.0 * dt, 0.0)
        if keys[pygame.K_UP]:
            cam.orbit(0.0, 40.0 * dt)
        if keys[pygame.K_DOWN]:
            cam.orbit(0.0, -40.0 * dt)

        if not paused and not sim.done():
            step_accum += dt * (4.0 * speed)
            while step_accum >= 1.0 and not sim.done():
                sim.step()
                renderer.notify_step()
                step_accum -= 1.0

        renderer.update_smooth(step_accum, dt, paused=paused or sim.done())
        renderer.update_quake_fx(dt)
        sim.bus.decay_beams(dt * 1.4)

        w_win, h_win = screen.get_size()
        panel_w = 390
        viewport = pygame.Rect(12, 72, max(320, w_win - panel_w - 32), max(240, h_win - 122))
        selected_agent = sim.agents[selected_idx] if sim.agents else None

        screen.fill((8, 12, 20))
        renderer.render(screen, viewport, cam, selected_agent, belief_mode, anim_time)
        pygame.draw.rect(screen, (55, 95, 130), viewport, 1)
        hud.render(screen, sim, cam, selected_agent, belief_mode, speed, paused)
        pygame.display.flip()

    pygame.quit()
    return compute_metrics(sim)
