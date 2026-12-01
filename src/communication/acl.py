"""Estándar FIPA-ACL, DFService y trazas visuales de radio (estilo JADE en Python).

Alineado con los patrones vistos en clase (Torre de Control 3D / Zombies):
  - Performative: actos comunicativos FIPA-ACL (str Enum compatible con messages.py).
  - AID: identificador de agente (Agent Identifier).
  - ACLMessage: envoltorio FIPA-ACL con soporte para create_reply().
  - VisualRadioBeam: pulso visual 3D para representar transmisiones ACL en vivo.
  - DFService: Directory Facilitator (páginas amarillas por rol y sector).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class Performative(str, Enum):
    INFORM = "inform"
    INFORM_DONE = "inform-done"
    FAILURE = "failure"
    REQUEST = "request"
    CFP = "cfp"
    PROPOSE = "propose"
    REFUSE = "refuse"
    ACCEPT_PROPOSAL = "accept-proposal"
    REJECT_PROPOSAL = "reject-proposal"
    AGREE = "agree"
    CANCEL = "cancel"


# Colores RGB para consola HUD y haces visuales 3D por performativa
PERFORMATIVE_COLORS: Dict[str, Tuple[int, int, int]] = {
    Performative.CFP.value: (255, 210, 75),
    Performative.PROPOSE.value: (95, 210, 255),
    Performative.ACCEPT_PROPOSAL.value: (95, 245, 145),
    Performative.REJECT_PROPOSAL.value: (255, 125, 115),
    Performative.AGREE.value: (125, 255, 195),
    Performative.REQUEST.value: (255, 145, 65),
    Performative.INFORM_DONE.value: (120, 235, 120),
    Performative.FAILURE.value: (255, 85, 85),
    Performative.CANCEL.value: (220, 120, 255),
    Performative.REFUSE.value: (170, 175, 190),
    Performative.INFORM.value: (140, 185, 225),
}


@dataclass(frozen=True)
class AID:
    """Agent Identifier (análogo a jade.core.AID)."""
    local_name: str
    is_local_name: bool = True

    def __str__(self) -> str:
        return self.local_name


@dataclass
class ACLMessage:
    """Mensaje FIPA-ACL con performativa, emisor/receptor AID y contenido estructurado."""
    performative: Performative
    sender: Optional[AID] = None
    receivers: List[AID] = field(default_factory=list)
    content: Dict[str, Any] = field(default_factory=dict)
    t: int = 0
    conversation_id: str = ""

    def add_receiver(self, aid: AID) -> None:
        self.receivers.append(aid)

    def create_reply(self, performative: Performative = Performative.INFORM) -> "ACLMessage":
        reply = ACLMessage(
            performative=performative,
            conversation_id=self.conversation_id,
        )
        if self.sender is not None:
            reply.add_receiver(self.sender)
        return reply


@dataclass
class VisualRadioBeam:
    """Transmisión FIPA-ACL visible en la escena 3D entre dos agentes."""
    sender: str
    receiver: str
    performative: str
    summary: str
    t: int
    ttl: float = 1.0
    max_ttl: float = 1.0


class DFService:
    """Directory Facilitator (páginas amarillas estilo JADE).

    Mantiene el registro de agentes desplegados por `HostAgent` y permite
    búsquedas por nombre local, rol o sector. Se instancia por simulación
    para aislar episodios concurrentes o pruebas automáticas.
    """

    def __init__(self) -> None:
        self._registry: Dict[str, Any] = {}
        self._services: Dict[str, Dict[str, Any]] = {}

    def register(self, agent: Any, service_type: Optional[str] = None, sector: Optional[int] = None) -> None:
        aid = getattr(agent, "id", getattr(agent, "local_name", str(agent)))
        role = service_type or getattr(agent, "role", "unknown")
        self._registry[aid] = agent
        self._services[aid] = {"role": role, "sector": sector}

    def deregister(self, agent: Any) -> None:
        aid = getattr(agent, "id", getattr(agent, "local_name", str(agent)))
        self._registry.pop(aid, None)
        self._services.pop(aid, None)

    def get_agent(self, local_name: str) -> Optional[Any]:
        return self._registry.get(local_name)

    def search_by_role(self, role: str) -> List[Any]:
        return [ag for aid, ag in self._registry.items() if self._services[aid]["role"] == role]

    def search_by_sector(self, sector: int, role: Optional[str] = None) -> List[Any]:
        out = []
        for aid, ag in self._registry.items():
            meta = self._services[aid]
            if meta["sector"] == sector and (role is None or meta["role"] == role):
                out.append(ag)
        return out

    def all_agents(self) -> List[Any]:
        return list(self._registry.values())

    def clear(self) -> None:
        self._registry.clear()
        self._services.clear()
