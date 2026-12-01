"""Mensajes estructurados inspirados en FIPA-ACL y bus de comunicación con pérdidas."""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from .acl import (
    ACLMessage,
    AID,
    DFService,
    PERFORMATIVE_COLORS,
    Performative,
    VisualRadioBeam,
)

# Actos comunicativos (performativas FIPA) utilizados (compatibles con Performative)
INFORM = Performative.INFORM.value                 # observaciones / estado
INFORM_DONE = Performative.INFORM_DONE.value       # tarea completada
FAILURE = Performative.FAILURE.value               # tarea fallida (motivo)
REQUEST = Performative.REQUEST.value               # solicitud de asistencia (despeje / extinción)
CFP = Performative.CFP.value                       # call for proposals (Contract-Net)
PROPOSE = Performative.PROPOSE.value
REFUSE = Performative.REFUSE.value
ACCEPT = Performative.ACCEPT_PROPOSAL.value
REJECT = Performative.REJECT_PROPOSAL.value
AGREE = Performative.AGREE.value                   # confirmación de compromiso
CANCEL = Performative.CANCEL.value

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

    def __init__(self, rng, record_visuals: bool = False):
        self.rng = rng
        self.pending: List[Message] = []
        self.inboxes: Dict[str, List[Message]] = defaultdict(list)
        self.stats = defaultdict(int)
        self.p_loss = 0.0
        self.trace = []
        self.record_visuals = record_visuals
        self.radio_beams: List[VisualRadioBeam] = []
        self.acl_logs: List[Tuple[int, str, Tuple[int, int, int]]] = []

    def send(self, msg: Message):
        self.stats["sent"] += 1
        self.stats["sent_" + msg.performative] += 1
        self.stats["payload"] += msg.size()
        if self.rng.random() < self.p_loss:
            self.stats["lost"] += 1
            return
        self.pending.append(msg)
        if self.record_visuals:
            self._record_visual(msg)

    def _record_visual(self, msg: Message):
        perf = msg.performative
        if perf == INFORM and "obs" in msg.content:
            return
        tgt = msg.content.get("target")
        bid = msg.content.get("bid")
        detail = ""
        if tgt is not None:
            detail = f" {msg.content.get('kind', '')}@{tuple(tgt)}"
        elif bid is not None:
            detail = f" bid={bid:.1f}"
        elif msg.content.get("reason"):
            detail = f" ({msg.content['reason']})"
        elif msg.content.get("tid"):
            detail = f" {msg.content['tid']}"
        summary = f"{msg.sender}->{msg.receiver} [{perf.upper()}]{detail}"
        color = PERFORMATIVE_COLORS.get(perf, (200, 215, 230))
        self.acl_logs.append((msg.t, summary, color))
        if len(self.acl_logs) > 60:
            self.acl_logs.pop(0)
        if perf != INFORM or len(self.radio_beams) < 24:
            self.radio_beams.append(
                VisualRadioBeam(
                    sender=msg.sender,
                    receiver=msg.receiver,
                    performative=perf,
                    summary=summary,
                    t=msg.t,
                )
            )
            if len(self.radio_beams) > 36:
                self.radio_beams.pop(0)

    def decay_beams(self, dt: float):
        for beam in self.radio_beams:
            beam.ttl -= dt
        self.radio_beams = [b for b in self.radio_beams if b.ttl > 0.0]

    def deliver(self):
        self.inboxes = defaultdict(list)
        for m in self.pending:
            self.inboxes[m.receiver].append(m)
        self.stats["delivered"] += len(self.pending)
        self.pending = []

    def inbox(self, agent_id: str) -> List[Message]:
        return self.inboxes.get(agent_id, [])
