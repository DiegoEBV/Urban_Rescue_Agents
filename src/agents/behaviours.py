"""Comportamientos estilo JADE (CyclicBehaviour, TickerBehaviour, OneShotBehaviour, ParallelBehaviour).

Permite estructurar las capas InteRRaP de cada agente de rescate y el ciclo de los
coordinadores de sector siguiendo el mismo patrón arquitectónico visto en clase
(Torre de Control 3D y Caso Zombies), preservando el paso discreto reproducible.
"""
from __future__ import annotations

from typing import Any, List, Optional

from ..communication.acl import AID


class Behaviour:
    """Clase base análoga a jade.core.behaviours.Behaviour."""

    def __init__(self, agent: Any) -> None:
        self.my_agent = agent
        self._done = False

    def action(self, sim: Any = None) -> Any:
        raise NotImplementedError

    def done(self) -> bool:
        return self._done


class CyclicBehaviour(Behaviour):
    """Comportamiento que se ejecuta en cada paso de la simulación."""

    def done(self) -> bool:
        return False


class OneShotBehaviour(Behaviour):
    """Comportamiento que se ejecuta una sola vez y finaliza."""

    def action(self, sim: Any = None) -> Any:
        res = self.on_execute(sim)
        self._done = True
        return res

    def on_execute(self, sim: Any = None) -> Any:
        raise NotImplementedError


class TickerBehaviour(Behaviour):
    """Comportamiento periódico cada `period_steps` pasos discretos."""

    def __init__(self, agent: Any, period_steps: int) -> None:
        super().__init__(agent)
        self.period_steps = max(1, int(period_steps))
        self._ticks = 0

    def action(self, sim: Any = None) -> Any:
        self._ticks += 1
        if self._ticks >= self.period_steps:
            self._ticks = 0
            return self.on_tick(sim)
        return None

    def on_tick(self, sim: Any = None) -> Any:
        raise NotImplementedError


class ParallelBehaviour(Behaviour):
    """Compone varios sub-comportamientos ejecutados de forma coordinada."""

    def __init__(self, agent: Any) -> None:
        super().__init__(agent)
        self.sub_behaviours: List[Behaviour] = []

    def add_sub_behaviour(self, behaviour: Behaviour) -> None:
        self.sub_behaviours.append(behaviour)

    def action(self, sim: Any = None) -> List[Any]:
        results = []
        active = []
        for sub in self.sub_behaviours:
            results.append(sub.action(sim))
            if not sub.done():
                active.append(sub)
        self.sub_behaviours = active
        return results

    def done(self) -> bool:
        return len(self.sub_behaviours) == 0


class JadeAgentBase:
    """Mixin base estilo jade.core.Agent (AID, setup, lista de behaviours)."""

    def _init_jade(self, local_name: str) -> None:
        self.local_name = local_name
        self.aid = AID(local_name=local_name, is_local_name=True)
        self.behaviours: List[Behaviour] = []
        self.alive: bool = True

    def setup(self) -> None:
        """Registra comportamientos iniciales del agente."""

    def add_behaviour(self, behaviour: Behaviour) -> None:
        self.behaviours.append(behaviour)


# ---------------------------------------------------------------------------
# Comportamientos concretos del sistema de rescate urbano (arquitectura InteRRaP)
# ---------------------------------------------------------------------------
class CooperativeCNPBehaviour(CyclicBehaviour):
    """Capa cooperativa: procesa mensajes FIPA-ACL y participa en Contract-Net."""

    def action(self, sim: Any = None) -> None:
        if self.my_agent.mode == "hybrid":
            self.my_agent.process_messages(sim)


class ReactiveSafetyBehaviour(CyclicBehaviour):
    """Capa reactiva (subsunción): reglas R1–R4 de evasión y desbloqueo inmediato."""

    def action(self, sim: Any = None) -> Optional[tuple]:
        return self.my_agent.reactive_layer(sim)


class DeliberativeVIBehaviour(CyclicBehaviour):
    """Capa deliberativa: utilidad esperada descontada + Value Iteration sobre b_t."""

    def action(self, sim: Any = None) -> tuple:
        return self.my_agent.deliberative_layer(sim)


class CoordinatorCNPBehaviour(CyclicBehaviour):
    """Comportamiento cíclico del Coordinador de Sector (DF + manager Contract-Net)."""

    def action(self, sim: Any = None) -> None:
        self.my_agent._step_logic(sim)
