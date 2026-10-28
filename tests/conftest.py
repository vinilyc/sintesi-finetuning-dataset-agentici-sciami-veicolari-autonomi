"""Shared builders for synthetic perceptions used by the unit tests."""

from __future__ import annotations

import random

import pytest

from src.agents.schema import (
    AgentDescriptor,
    AgentProfile,
    NeighborObservation,
    Perception,
    Relation,
    RoadContext,
    Role,
    V2VMessage,
    VehicleState,
)


def ego_state(speed: float = 20.0, lane_index: int = 0, x: float = 0.0, y: float = 0.0, heading: float = 90.0,
              edge: str = "e0", acceleration: float = 0.0) -> VehicleState:
    return VehicleState(x=x, y=y, speed=speed, acceleration=acceleration, heading=heading, edge_id=edge,
                        lane_id=f"{edge}_{lane_index}", lane_index=lane_index, lane_position=50.0, length=5.0)


def neighbor(vid: str, relation: Relation, gap: float | None, speed: float, ego_speed: float = 20.0,
             x: float = 0.0, y: float = 0.0, heading: float = 90.0, distance: float | None = None) -> NeighborObservation:
    if relation in (Relation.LEAD, Relation.LEFT_LEAD, Relation.RIGHT_LEAD):
        closing = ego_speed - speed
    else:
        closing = speed - ego_speed
    ttc = gap / closing if gap is not None and closing > 0.1 and relation in (Relation.LEAD, Relation.FOLLOW) else None
    return NeighborObservation(id=vid, relation=relation, x=x, y=y, speed=speed, heading=heading, lane_id="e0_0",
                               distance=distance if distance is not None else abs(gap or 10.0) + 5.0, gap=gap,
                               closing_speed=closing, ttc=ttc)


def perception(ego: VehicleState, neighbors=(), inbox=(), now: float = 10.0, **road) -> Perception:
    road.setdefault("num_lanes", 2)
    road.setdefault("speed_limit", 25.0)
    return Perception(timestamp=now, ego=ego, neighbors=list(neighbors), road=RoadContext(**road), inbox=list(inbox))


def descriptor(vid: str, role: Role, **profile) -> AgentDescriptor:
    return AgentDescriptor(id=vid, role=role, vehicle_type="agent", profile=AgentProfile(**profile))


def message(sender: str, performative, topic, content=None, receiver=None, in_reply_to=None, t: float = 9.9,
            msg_id: str | None = None) -> V2VMessage:
    return V2VMessage(msg_id=msg_id or f"{sender}#1", sender=sender, receiver=receiver, performative=performative,
                      topic=topic, timestamp=t, in_reply_to=in_reply_to, content=content or {})


@pytest.fixture
def rng() -> random.Random:
    return random.Random(0)
