"""Mensajes estructurados inspirados en FIPA-ACL y bus de comunicación con pérdidas."""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List

# Actos comunicativos (performativas FIPA) utilizados
INFORM = "inform"                 # observaciones / estado
INFORM_DONE = "inform-done"       # tarea completada
FAILURE = "failure"               # tarea fallida (motivo)
REQUEST = "request"               # solicitud de asistencia (despeje / extinción)
CFP = "cfp"                       # call for proposals (Contract-Net)
PROPOSE = "propose"
REFUSE = "refuse"
ACCEPT = "accept-proposal"
REJECT = "reject-proposal"
AGREE = "agree"                   # confirmación de compromiso
CANCEL = "cancel"

_ids = itertools.count()


@dataclass
class Message:
    performative: str
    sender: str
    receiver: str
    content: Dict[str, Any]
    t: int
    conversation_id: str = ""
    mid: int = field(default_factory=lambda: next(_ids))

    def size(self) -> int:
        obs = self.content.get("obs")
        n = 1
        if obs is not None:
            n += len(obs["rr"])
        for b in self.content.get("batches", []):
            n += len(b["rr"])
        return n


class MessageBus:
    """Canal asíncrono: lo enviado en t se entrega en t+1. Cada mensaje se pierde
    con prob. p_loss (mayor durante la interferencia post-réplica)."""

    def __init__(self, rng):
        self.rng = rng
        self.pending: List[Message] = []
        self.inboxes: Dict[str, List[Message]] = defaultdict(list)
        self.stats = defaultdict(int)
        self.p_loss = 0.0
        self.trace = []

    def send(self, msg: Message):
        self.stats["sent"] += 1
        self.stats["sent_" + msg.performative] += 1
        self.stats["payload"] += msg.size()
        if self.rng.random() < self.p_loss:
            self.stats["lost"] += 1
            return
        self.pending.append(msg)

    def deliver(self):
        self.inboxes = defaultdict(list)
        for m in self.pending:
            self.inboxes[m.receiver].append(m)
        self.stats["delivered"] += len(self.pending)
        self.pending = []

    def inbox(self, agent_id: str) -> List[Message]:
        return self.inboxes.get(agent_id, [])
