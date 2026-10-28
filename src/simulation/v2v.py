"""Simulated V2V channel with limited range, packet loss and latency."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass

from src.agents.schema import V2VMessage


@dataclass
class _InFlight:
    msg: V2VMessage
    origin: tuple[float, float]
    due_step: int


class V2VChannel:
    def __init__(self, comm_range: float, packet_loss: float, latency_steps: int, rng: random.Random) -> None:
        self.comm_range = comm_range
        self.packet_loss = packet_loss
        self.latency_steps = latency_steps
        self.rng = rng
        self._queue: list[_InFlight] = []
        self.stats: Counter[str] = Counter()

    def send(self, msg: V2VMessage, step: int, position: tuple[float, float]) -> None:
        self._queue.append(_InFlight(msg, position, step + max(1, self.latency_steps)))
        self.stats["sent"] += 1

    def deliver(self, step: int, positions: dict[str, tuple[float, float]]) -> dict[str, list[V2VMessage]]:
        """Deliver due messages to the receivers in ``positions`` (connected vehicles)."""
        out: dict[str, list[V2VMessage]] = {}
        pending = []
        for item in self._queue:
            if item.due_step > step:
                pending.append(item)
                continue
            if item.msg.receiver is None:
                receivers = [r for r in positions if r != item.msg.sender]
            else:
                receivers = [item.msg.receiver] if item.msg.receiver in positions else []
            for r in receivers:
                if math.dist(item.origin, positions[r]) > self.comm_range:
                    self.stats["out_of_range"] += 1
                elif self.rng.random() < self.packet_loss:
                    self.stats["lost"] += 1
                else:
                    out.setdefault(r, []).append(item.msg)
                    self.stats["delivered"] += 1
        self._queue = pending
        return out
