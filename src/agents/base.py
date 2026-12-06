"""Abstract vehicle agent implementing the Perception -> Reasoning -> Action loop."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any

from src.agents.schema import (
    LANE_CHANGE_OF,
    Action,
    AgentDescriptor,
    BeliefState,
    Perception,
    Performative,
    Reasoning,
    Topic,
    V2VMessage,
)

SENT_WINDOW = 0.5  # [s] own messages recalled in the belief state (those of the previous decision)
REMEMBER_WINDOW = 2.0  # [s] received messages recalled in the belief state (covers the policies' TTLs)


class AgentMemory:
    """Belief state of an agent, persisted across PRA iterations."""

    def __init__(self, retention: float = 10.0) -> None:
        self.retention = retention
        self.latest: dict[tuple[str, Topic], V2VMessage] = {}
        self.requests: dict[str, V2VMessage] = {}  # unicast requests addressed to me, by msg_id
        self.replies: dict[str, V2VMessage] = {}  # replies to my requests, by in_reply_to
        self.sent: dict[str, V2VMessage] = {}  # my unicast requests, by msg_id
        self.known_senders: set[str] = set()
        self.facts: dict[str, Any] = {}

    def ingest(self, inbox: list[V2VMessage]) -> None:
        for m in inbox:
            self.known_senders.add(m.sender)
            if m.performative in (Performative.ACCEPT, Performative.REJECT):
                self.replies[m.in_reply_to] = m
            elif m.performative == Performative.REQUEST and m.receiver is not None:
                self.requests[m.msg_id] = m
            prev = self.latest.get((m.sender, m.topic))
            if prev is None or m.timestamp >= prev.timestamp:
                self.latest[(m.sender, m.topic)] = m

    def forget(self, now: float) -> None:
        horizon = now - self.retention
        self.latest = {k: m for k, m in self.latest.items() if m.timestamp >= horizon}
        self.requests = {k: m for k, m in self.requests.items() if m.timestamp >= horizon}
        self.sent = {k: m for k, m in self.sent.items() if m.timestamp >= horizon}

    def fresh(self, topic: Topic, now: float, ttl: float) -> dict[str, V2VMessage]:
        """Latest message per sender on ``topic`` received within ``ttl`` seconds."""
        return {s: m for (s, t), m in self.latest.items() if t == topic and now - m.timestamp <= ttl}

    def last_request_to(self, receiver: str, topic: Topic) -> V2VMessage | None:
        candidates = [m for m in self.sent.values() if m.receiver == receiver and m.topic == topic]
        return max(candidates, key=lambda m: m.timestamp, default=None)

    def reply_to(self, request: V2VMessage | None) -> V2VMessage | None:
        return None if request is None else self.replies.get(request.msg_id)


class VehicleAgent(ABC):
    """A connected vehicle seen as an autonomous agent.

    One call to :meth:`step` is one PRA iteration:

    1. :meth:`perceive` updates the belief state with the new perception;
    2. :meth:`reason` produces a structured :class:`Reasoning` (and may queue
       V2V messages through :meth:`send`);
    3. :meth:`act` turns the decision into a low-level :class:`Action`.
    """

    def __init__(self, descriptor: AgentDescriptor, rng: random.Random) -> None:
        self.descriptor = descriptor
        self.rng = rng
        self.memory = AgentMemory()
        self.now = 0.0
        self._outbox: list[V2VMessage] = []
        self._sent_log: list[V2VMessage] = []
        self._msg_counter = 0
        self.belief: BeliefState | None = None

    @property
    def id(self) -> str:
        return self.descriptor.id

    @property
    def profile(self):
        return self.descriptor.profile

    # -- PRA loop ---------------------------------------------------------- #

    def step(self, perception: Perception) -> tuple[Reasoning, Action]:
        self.perceive(perception)
        self.belief = self.snapshot(perception)
        reasoning = self.reason(perception)
        action = self.act(perception, reasoning)
        self.memory.facts["last_maneuver"] = action.maneuver
        return reasoning, action

    def perceive(self, perception: Perception) -> None:
        self.now = perception.timestamp
        self.memory.ingest(perception.inbox)
        self.memory.forget(self.now)

    def snapshot(self, perception: Perception) -> BeliefState:
        """Belief state before reasoning: what the agent knows beyond the current perception."""
        inbox = {m.msg_id for m in perception.inbox}
        remembered = [m for m in self.memory.latest.values()
                      if m.msg_id not in inbox and self.now - m.timestamp <= REMEMBER_WINDOW]
        requests = sorted(self.memory.sent.values(), key=lambda m: (m.timestamp, m.msg_id))
        return BeliefState(
            facts=self.belief_facts(perception),
            sent=[m for m in self._sent_log if self.now - m.timestamp <= SENT_WINDOW],
            remembered=sorted(remembered, key=lambda m: (m.timestamp, m.msg_id)),
            my_requests=requests,
            replies=[self.memory.replies[m.msg_id] for m in requests if m.msg_id in self.memory.replies],
        )

    def belief_facts(self, perception: Perception) -> dict[str, Any]:
        """Policy state shown to a learned policy (JSON-safe); subclasses add their own."""
        last = self.memory.facts.get("last_maneuver")
        return {"last_maneuver": last.value if last is not None else None}

    @abstractmethod
    def reason(self, perception: Perception) -> Reasoning:
        """Deliberate on the current perception and belief state."""

    def act(self, perception: Perception, reasoning: Reasoning) -> Action:
        chosen = reasoning.chosen_option()
        messages = self.flush_outbox()
        return Action(
            maneuver=chosen.maneuver,
            target_speed=chosen.target_speed,
            lane_change=LANE_CHANGE_OF.get(chosen.maneuver, 0),
            messages=messages,
        )

    # -- communication ----------------------------------------------------- #

    def send(
        self,
        performative: Performative,
        topic: Topic,
        content: dict[str, Any] | None = None,
        receiver: str | None = None,
        in_reply_to: str | None = None,
    ) -> V2VMessage:
        self._msg_counter += 1
        msg = V2VMessage(
            msg_id=f"{self.id}#{self._msg_counter}",
            sender=self.id,
            receiver=receiver,
            performative=performative,
            topic=topic,
            timestamp=round(self.now, 3),
            in_reply_to=in_reply_to,
            content=content or {},
        )
        self._outbox.append(msg)
        if performative == Performative.REQUEST and receiver is not None:
            self.memory.sent[msg.msg_id] = msg
        return msg

    def flush_outbox(self) -> list[V2VMessage]:
        messages, self._outbox = self._outbox, []
        self._sent_log = [m for m in self._sent_log if self.now - m.timestamp <= SENT_WINDOW] + messages
        return messages

    def retract(self, action: Action) -> None:
        """Forget the messages of an action that was decided but not executed (overridden by a controller)."""
        ids = {m.msg_id for m in action.messages}
        for msg_id in ids:
            self.memory.sent.pop(msg_id, None)
        self._sent_log = [m for m in self._sent_log if m.msg_id not in ids]

    def adopt(self, action: Action) -> None:
        """Align the state that depends on the decision with an executed action that replaced the expert's.

        In closed loop the expert still reasons on every state (its decision is the label), and its
        reasoning may update the agent's memory as if its own action were executed (e.g. a commitment).
        A controller that executes another action calls this after :meth:`retract`, so that the next
        prompt shows what was actually done.  Policies override it; by default there is nothing to align.
        """

    def replies(self, action: Action, topic: Topic) -> dict[str, tuple[str, Performative]]:
        """Requests of ``topic`` addressed to me that ``action`` answers: request id -> (sender, performative).

        An accept or a reject always names its request (``in_reply_to``, checked by the message schema and,
        for a model answer, against the requests in memory by the controller).
        """
        out: dict[str, tuple[str, Performative]] = {}
        for m in action.messages:
            if m.topic != topic or m.performative not in (Performative.ACCEPT, Performative.REJECT):
                continue
            request = self.memory.requests.get(m.in_reply_to)
            if request is not None and request.topic == topic:
                out[request.msg_id] = (request.sender, m.performative)
        return out
