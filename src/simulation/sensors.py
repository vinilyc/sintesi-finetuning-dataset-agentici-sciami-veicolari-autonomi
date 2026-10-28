"""On-board sensor model: builds the agent :class:`Perception` from the simulator state."""

from __future__ import annotations

import math
import random

from src.agents.schema import (
    LEADING_RELATIONS,
    NeighborObservation,
    Perception,
    Relation,
    RoadContext,
    V2VMessage,
    VehicleState,
)
from src.simulation.sumo_env import SumoEnv


def _velocity(speed: float, angle: float) -> tuple[float, float]:
    rad = math.radians(angle)
    return speed * math.sin(rad), speed * math.cos(rad)


def _crossing(angle_a: float, angle_b: float, threshold: float = 20.0) -> bool:
    """Whether two headings are far from parallel (same or opposite direction)."""
    diff = abs(angle_a - angle_b) % 180.0
    return threshold < diff < 180.0 - threshold


class SensorModel:
    def __init__(
        self,
        sensing_range: float,
        position_noise_std: float,
        speed_noise_std: float,
        dropout_prob: float,
        max_neighbors: int,
        rng: random.Random,
    ) -> None:
        self.sensing_range = sensing_range
        self.position_noise_std = position_noise_std
        self.speed_noise_std = speed_noise_std
        self.dropout_prob = dropout_prob
        self.max_neighbors = max_neighbors
        self.rng = rng

    def _noise(self, std: float) -> float:
        return self.rng.gauss(0.0, std) if std > 0 else 0.0

    def _relations(self, env: SumoEnv, vid: str) -> dict[str, tuple[Relation, float]]:
        found: dict[str, tuple[Relation, float]] = {}
        queries = [
            (Relation.LEAD, lambda: env.leader(vid, self.sensing_range)),
            (Relation.FOLLOW, lambda: env.follower(vid, self.sensing_range)),
            (Relation.LEFT_LEAD, lambda: env.side(vid, left=True, leaders=True)),
            (Relation.LEFT_FOLLOW, lambda: env.side(vid, left=True, leaders=False)),
            (Relation.RIGHT_LEAD, lambda: env.side(vid, left=False, leaders=True)),
            (Relation.RIGHT_FOLLOW, lambda: env.side(vid, left=False, leaders=False)),
        ]
        for relation, query in queries:
            res = query()
            if res is not None and res[0] != vid and res[0] not in found:
                found[res[0]] = (relation, res[1])
        return found

    def perceive(
        self, env: SumoEnv, vid: str, road: RoadContext, inbox: list[V2VMessage], now: float
    ) -> Perception:
        s = env.states[vid]
        info = env.info[vid]
        ego = VehicleState(
            x=round(s.x, 2),
            y=round(s.y, 2),
            speed=round(max(0.0, s.speed), 2),
            acceleration=round(s.accel, 2),
            heading=round(s.angle, 1),
            edge_id=s.road,
            lane_id=s.lane,
            lane_index=max(0, s.lane_index),
            lane_position=round(s.lane_pos, 2),
            length=info.length,
        )
        ego_v = _velocity(s.speed, s.angle)
        relations = self._relations(env, vid)

        neighbors: list[NeighborObservation] = []
        for oid, o in env.states.items():
            if oid == vid:
                continue
            distance = math.dist((s.x, s.y), (o.x, o.y))
            if distance > self.sensing_range:
                continue
            relation, gap = relations.get(oid, (Relation.OTHER, None))
            if relation == Relation.OTHER and self.rng.random() < self.dropout_prob:
                continue  # missed detection (occlusion)
            o_len = env.info[oid].length if oid in env.info else 5.0
            if relation in LEADING_RELATIONS:
                closing = s.speed - o.speed
            elif relation != Relation.OTHER:
                closing = o.speed - s.speed
            else:
                rel = (o.x - s.x, o.y - s.y)
                ov = _velocity(o.speed, o.angle)
                dv = (ov[0] - ego_v[0], ov[1] - ego_v[1])
                closing = -(rel[0] * dv[0] + rel[1] * dv[1]) / max(distance, 1e-6)
            if gap is not None:
                gap += self._noise(self.position_noise_std)
            spacing = gap if gap is not None else distance - (info.length + o_len) / 2
            ttc = None
            if closing > 0.1:
                if relation in (Relation.LEAD, Relation.FOLLOW):
                    ttc = max(spacing, 0.0) / closing
                elif relation == Relation.OTHER and spacing > 0 and _crossing(s.angle, o.angle):
                    ttc = spacing / closing  # proximity TTC towards crossing traffic
            neighbors.append(
                NeighborObservation(
                    id=oid,
                    relation=relation,
                    x=round(o.x + self._noise(self.position_noise_std), 2),
                    y=round(o.y + self._noise(self.position_noise_std), 2),
                    speed=round(max(0.0, o.speed + self._noise(self.speed_noise_std)), 2),
                    heading=round(o.angle, 1),
                    lane_id=o.lane,
                    distance=round(distance, 2),
                    gap=None if gap is None else round(gap, 2),
                    closing_speed=round(closing, 2),
                    ttc=None if ttc is None else round(min(ttc, 99.0), 2),
                )
            )
        # Lane-relational neighbours first, then by distance.
        neighbors.sort(key=lambda n: (n.relation == Relation.OTHER, n.distance))
        return Perception(
            timestamp=round(now, 2),
            ego=ego,
            neighbors=neighbors[: self.max_neighbors],
            road=road,
            inbox=list(inbox),
        )
