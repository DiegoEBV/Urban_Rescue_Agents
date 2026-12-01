"""HostAgent estilo JADE: inicializa la plataforma multiagente de rescate urbano.

Siguiendo el patrón de HostAgent visto en clase (Acuario, Torre de Control 3D y
Caso Zombies), despliega los agentes heterogéneos de campo (remoción, ambulancias,
brigadas contra incendios) y los 4 coordinadores de sector, registrándolos en el
Directory Facilitator (`DFService`).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .ambulance_agent import AmbulanceAgent
from .behaviours import JadeAgentBase
from .fire_agent import FireAgent
from .rubble_agent import RubbleAgent
from .sector_coordinator import SectorCoordinator
from ..communication.acl import DFService


class HostAgent(JadeAgentBase):
    """Agente anfitrión que despliega y registra toda la plataforma multiagente."""

    role = "host"

    def __init__(self, local_name: str = "Host") -> None:
        self.id = local_name
        self._init_jade(local_name)

    def deploy(self, sim) -> Tuple[List, Dict[str, object], List[SectorCoordinator]]:
        """Crea agentes de campo y coordinadores, y los registra en `sim.df`."""
        cfg, m = sim.cfg, sim.map
        df: DFService = sim.df
        df.clear()
        df.register(self, service_type="host", sector=None)

        agents = []
        specs = [
            (RubbleAgent, cfg.n_rubble, "R", m.depots),
            (AmbulanceAgent, cfg.n_ambulance, "A", m.hospitals),
            (FireAgent, cfg.n_fire, "F", m.depots),
        ]
        for cls, n, pfx, bases in specs:
            for i in range(n):
                base = bases[i % len(bases)]
                home = (m.sector_of(base) + i) % 4 if n > len(bases) else m.sector_of(base)
                ag = cls(f"{pfx}{i}", base, cfg, m, sim.rng_agents, cfg.policy, home)
                ag.setup()
                agents.append(ag)
                df.register(ag, service_type=ag.role, sector=home)

        by_id = {a.id: a for a in agents}
        proto = {
            "rubble": RubbleAgent("proto_r", (0, 0), cfg, m, sim.rng_agents, "hybrid", 0),
            "ambulance": AmbulanceAgent("proto_a", (0, 0), cfg, m, sim.rng_agents, "hybrid", 0),
            "fire": FireAgent("proto_f", (0, 0), cfg, m, sim.rng_agents, "hybrid", 0),
        }
        coordinators = [
            SectorCoordinator(f"C{k}", k, cfg, m, sim.bus, sim.log, proto)
            for k in range(4)
        ]
        for c in coordinators:
            c.setup()
            c.peers = [o.id for o in coordinators if o is not c]
            df.register(c, service_type="coordinator", sector=c.sector)
            for a in agents:
                c.registry[a.id] = (a.role, a.pos, 0)

        sim.log(
            0,
            "host_deploy",
            host=self.id,
            field_agents=len(agents),
            coordinators=len(coordinators),
            df_entries=len(df.all_agents()),
        )
        return agents, by_id, coordinators
