"""Protocolo de negociación inspirado en FIPA-Contract-Net (Smith, 1980).

Rol *manager* (Agente Coordinador de Sector):
  1. CFP(tarea)            -> participantes del rol adecuado (ronda 0: los del sector;
                              ronda >=1: todos los del rol, vía escalamiento inter-sector)
  2. PROPOSE / REFUSE       <- participantes (oferta = utilidad descontada esperada)
  3. evaluación             : se elige la mejor oferta (argmax)
  4. ACCEPT / REJECT        -> participantes
  5. AGREE                  <- adjudicatario (confirma compromiso)
  6. ejecución              : monitoreo con temporizadores
  7. INFORM-DONE / FAILURE  <- adjudicatario  (FAILURE o timeout => reasignación)
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, Optional

from . import messages as M

ROLE_OF_KIND = {"rescue": "ambulance", "extinguish": "fire", "clear": "rubble"}
ACTIVE = ("open", "announced", "awarded", "agreed")
_tid = itertools.count()


@dataclass
class Task:
    tid: str
    kind: str
    target: tuple
    utility: float
    sector: int
    manager: str
    created_t: int
    status: str = "open"
    assignee: Optional[str] = None
    cfp_t: int = -10 ** 6
    award_t: int = -1
    round: int = 0
    requests: int = 0
    proposals: Dict[str, float] = field(default_factory=dict)
    excluded: Dict[str, int] = field(default_factory=dict)   # agente -> paso hasta el que se excluye

    def key(self):
        return (self.kind, self.target)


class ContractNetManager:
    def __init__(self, owner, cfg, bus, logger):
        self.owner = owner            # SectorCoordinator
        self.cfg = cfg
        self.bus = bus
        self.log = logger
        self.tasks: Dict[tuple, Task] = {}
        self.stats = {"created": 0, "awarded": 0, "done": 0, "failed": 0, "timeouts": 0,
                      "cancelled": 0, "no_bids": 0, "busy_conflicts": 0}

    # ------------------------------------------------------------- tareas
    def active(self, key):
        t = self.tasks.get(key)
        return t if t is not None and t.status in ACTIVE else None

    def upsert(self, kind, target, utility, t):
        key = (kind, target)
        task = self.active(key)
        if task is None:
            task = Task(f"{self.owner.id}-T{next(_tid)}", kind, target, utility,
                        self.owner.sector, self.owner.id, t)
            self.tasks[key] = task
            self.stats["created"] += 1
            self.log(t, "task_created", tid=task.tid, kind=kind, target=target, utility=round(utility, 1))
        else:
            task.utility = utility
        return task

    def cancel(self, key, t, reason):
        task = self.active(key)
        if task is None:
            return
        if task.assignee:
            self._send(M.CANCEL, task.assignee, task, t, reason=reason)
        task.status = "cancelled"
        self.stats["cancelled"] += 1
        self.log(t, "task_cancelled", tid=task.tid, reason=reason)

    def by_tid(self, tid):
        for task in self.tasks.values():
            if task.tid == tid:
                return task
        return None

    def _send(self, perf, receiver, task, t, **extra):
        content = {"tid": task.tid, "kind": task.kind, "target": task.target,
                   "utility": task.utility, "requests": task.requests, "manager": self.owner.id}
        content.update(extra)
        self.bus.send(M.Message(perf, self.owner.id, receiver, content, t, conversation_id=task.tid))

    # ------------------------------------------------------- recepción
    def handle(self, msg, t):
        if msg.performative == M.PROPOSE and msg.content.get("unsolicited"):
            self.handle_unsolicited(msg, t)
            return
        task = self.by_tid(msg.content.get("tid"))
        if task is None:
            return
        p = msg.performative
        if p == M.PROPOSE and task.status == "announced":
            task.proposals[msg.sender] = float(msg.content["bid"])
        elif p == M.AGREE and task.status == "awarded" and task.assignee == msg.sender:
            task.status = "agreed"
            self.log(t, "task_agreed", tid=task.tid, agent=msg.sender)
        elif p == M.INFORM_DONE and task.status in ACTIVE:
            task.status = "done"
            var = {"rescue": "civ", "extinguish": "fire", "clear": "blk"}[task.kind]
            self.owner.belief.set_certain(var, task.target, False)   # el resultado es información cierta
            self.stats["done"] += 1
            self.log(t, "task_done", tid=task.tid, agent=msg.sender)
        elif p == M.FAILURE and task.status in ("awarded", "agreed") and task.assignee == msg.sender:
            reason = msg.content.get("reason", "?")
            if reason == "busy":
                self.stats["busy_conflicts"] += 1
            self.stats["failed"] += 1
            self.log(t, "task_failed", tid=task.tid, agent=msg.sender, reason=reason)
            if reason == "resolved":
                task.status = "done"
            else:
                task.excluded[msg.sender] = t + 10
                self._reopen(task)

    def handle_unsolicited(self, msg, t):
        """Propuesta no solicitada (bottom-up): se adjudica si la tarea está libre."""
        c = msg.content
        key = (c["kind"], tuple(c["target"]))
        task = self.active(key)
        if task is None:
            task = self.upsert(c["kind"], tuple(c["target"]), float(c["bid"]), t)
        if task.excluded.get(msg.sender, -1) >= t:
            self._send(M.REJECT, msg.sender, task, t)
            return
        if task.status == "open":
            task.assignee = msg.sender
            task.status = "awarded"
            task.award_t = t
            self.stats["awarded"] += 1
            self._send(M.ACCEPT, msg.sender, task, t)
            self.log(t, "task_awarded", tid=task.tid, agent=msg.sender, bid=round(float(c["bid"]), 2),
                     n_bids=1, unsolicited=True)
        elif task.status == "announced":
            task.proposals[msg.sender] = float(c["bid"])
        else:
            self._send(M.REJECT, msg.sender, task, t)

    def _reopen(self, task):
        task.status = "open"
        task.assignee = None
        task.round += 1
        task.proposals = {}

    # ------------------------------------------------------- ciclo CNP
    def evaluate(self, t):
        for task in self.tasks.values():
            if task.status == "announced" and t >= task.cfp_t + 2:
                bids = {a: b for a, b in task.proposals.items() if task.excluded.get(a, -1) < t}
                if bids:
                    winner = max(bids, key=bids.get)
                    task.assignee = winner
                    task.status = "awarded"
                    task.award_t = t
                    self.stats["awarded"] += 1
                    self._send(M.ACCEPT, winner, task, t)
                    for a in bids:
                        if a != winner:
                            self._send(M.REJECT, a, task, t)
                    self.log(t, "task_awarded", tid=task.tid, agent=winner, bid=round(bids[winner], 2),
                             n_bids=len(bids))
                else:
                    self.stats["no_bids"] += 1
                    task.status = "open"
                    task.round += 1

    def timeouts(self, t):
        cfg = self.cfg
        for task in self.tasks.values():
            if task.status == "awarded" and t - task.award_t > cfg.agree_timeout:
                self.stats["timeouts"] += 1
                self.log(t, "agree_timeout", tid=task.tid, agent=task.assignee)
                self._reopen(task)
            elif task.status == "agreed" and t - task.award_t > cfg.cnp_timeout:
                self.stats["timeouts"] += 1
                self._send(M.CANCEL, task.assignee, task, t, reason="timeout")
                self.log(t, "exec_timeout", tid=task.tid, agent=task.assignee)
                self._reopen(task)

    def announce(self, t, registry):
        """registry: rol -> lista de (agent_id, sector_conocido)."""
        cfg = self.cfg
        for kind, role in ROLE_OF_KIND.items():
            ready = [x for x in self.tasks.values()
                     if x.kind == kind and x.status == "open" and t - x.cfp_t >= cfg.recfp_cooldown]
            ready.sort(key=lambda x: -x.utility)
            for task in ready[:cfg.max_cfp_per_kind]:
                pool = registry.get(role, [])
                local = [a for a, s in pool if s == self.owner.sector]
                parts = local if (task.round == 0 and local) else [a for a, _ in pool]
                if not parts:
                    continue
                task.status = "announced"
                task.cfp_t = t
                task.proposals = {}
                for a in parts:
                    self._send(M.CFP, a, task, t, round=task.round)
                self.log(t, "cfp", tid=task.tid, kind=kind, target=task.target, n=len(parts), round=task.round)
