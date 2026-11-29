"""Configuración central del simulador (todos los parámetros documentados).

Las unidades temporales son *pasos de simulación* (ticks). Cada valor por defecto
se justifica en docs/mathematical_model.md y en el informe (Sección de diseño).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from typing import Tuple

POLICIES = ("reactive", "oracle", "hybrid", "nocoord")


@dataclass
class SimConfig:
    # --- Escenario -------------------------------------------------------
    seed: int = 0
    grid_size: int = 25            # grilla 25x25 (calles cada 4 celdas -> manzanas 3x3)
    block: int = 4
    horizon: int = 250             # T: número máximo de pasos por episodio
    policy: str = "hybrid"         # reactive | oracle | hybrid | nocoord

    # --- Agentes ---------------------------------------------------------
    n_rubble: int = 3
    n_ambulance: int = 4
    n_fire: int = 3
    fuel_max: float = 160.0        # unidades de combustible
    move_fuel: float = 1.0         # combustible por desplazamiento
    action_fuel: float = 0.5       # combustible por acción (limpiar/extinguir/excavar)
    water_max: int = 15            # unidades de agua (brigadas)
    extinguish_p: float = 0.85     # prob. de reducir la intensidad 1 nivel por acción
    clear_rate: int = 1            # unidades de escombro removidas por paso
    amb_capacity: int = 1          # civiles transportables simultáneamente
    cell_capacity: int = 2         # agentes por celda de calle (2 carriles)

    # --- Civiles -----------------------------------------------------------
    n_civilians: int = 20
    civ_hp_min: float = 40.0
    civ_hp_max: float = 100.0
    civ_decay_min: float = 0.2     # pérdida de salud por paso (atrapado)
    civ_decay_max: float = 0.8
    civ_buried_min: int = 1        # pasos de excavación requeridos
    civ_buried_max: int = 3
    carried_decay_factor: float = 0.5

    # --- Escombros e incendios iniciales ---------------------------------
    init_block_frac: float = 0.15  # fracción de calles bloqueadas tras el sismo principal
    rubble_min: int = 1
    rubble_max: int = 3
    n_init_fires: int = 3
    fire_p_grow: float = 0.08      # prob. de aumentar intensidad por paso
    fire_p_spread: float = 0.02    # prob. (x intensidad) de propagación a vecino adyacente
    fire_p_spread_far: float = 0.004  # propagación a distancia 2 (cruzando calle)
    building_fuel: float = 40.0
    fire_civ_damage: float = 1.5   # daño extra a civiles por nivel de intensidad

    # --- Réplicas sísmicas ------------------------------------------------
    aftershock_rate: float = 0.02  # prob. de réplica por paso (proceso de Bernoulli)
    aftershock_radius_min: int = 3
    aftershock_radius_max: int = 5
    aftershock_block_p: float = 0.30
    aftershock_ignite_p: float = 0.03
    aftershock_damage_p: float = 0.10
    aftershock_decay_mult: float = 1.3  # deterioro de infraestructura -> civiles empeoran
    aftershock_effect_steps: int = 8    # polvo / interferencia / zona de peligro
    danger_damage_p: float = 0.02
    damage_repair_steps: int = 5
    # réplicas programadas para la demo: (paso, fila, columna, radio)
    scripted_aftershocks: Tuple[Tuple[int, int, int, int], ...] = ()

    # --- Percepción y comunicación ----------------------------------------
    sensor_radius: int = 3
    noise: float = 0.10            # epsilon: prob. base de error perceptual
    dust_noise_add: float = 0.10
    dust_radius_penalty: int = 1
    comm_loss: float = 0.05        # prob. de pérdida de un mensaje
    comm_loss_disrupted: float = 0.30

    # --- Planificación (capa deliberativa) ---------------------------------
    gamma: float = 0.95
    vi_eps: float = 0.5            # epsilon-optimalidad de Value Iteration
    vi_max_iter: int = 3000
    step_cost: float = 1.0
    hazard_weight: float = 5.0
    goal_reward: float = 100.0
    slip: float = 0.05             # prob. de fallo del actuador al moverse
    replan_period: int = 15
    task_threshold: float = 0.7    # umbral de creencia para crear tareas

    # --- Contract-Net -------------------------------------------------------
    cnp_timeout: int = 60
    agree_timeout: int = 4
    recfp_cooldown: int = 3
    max_cfp_per_kind: int = 5

    # --- Registro ---------------------------------------------------------
    record_frames: bool = False
    log_events: bool = True

    def with_(self, **kw) -> "SimConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)


# Escenario controlado para la demostración en vivo: semilla fija y una réplica
# programada en el paso 30 sobre el centro de la ciudad, que bloquea rutas
# ya asignadas y fuerza replanificación y renegociación.
DEMO_CONFIG = SimConfig(
    seed=7,
    policy="hybrid",
    horizon=220,
    aftershock_rate=0.01,
    scripted_aftershocks=((30, 12, 12, 4),),
    record_frames=True,
)
