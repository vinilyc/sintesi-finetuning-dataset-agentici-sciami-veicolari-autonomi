"""Scenario 2 - unsignalized four-way intersection.

Four single-lane arms (N, E, S, W) meet at junction ``C`` with no traffic
light.  Connected agents ignore SUMO's built-in right-of-way rules
(speedMode 23) and coordinate the crossing order themselves through V2V
claims; legacy vehicles follow the right-before-left rule of the junction.
"""

from __future__ import annotations

import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.agents.policies.intersection import ARMS, IntersectionAgent, turn_of
from src.agents.schema import AgentDescriptor, RoadContext, Role
from src.simulation.netgen import VehicleSpec, build_network, write_routes, write_sumocfg
from src.simulation.scenarios.base import Sampled, Scenario, SimContext, sample
from src.simulation.sumo_env import LANE_CHANGE_MODE_TRACI_ONLY, SPEED_MODE_IGNORE_JUNCTION_PRIORITY, SumoEnv

ARM_VECTORS = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}


class IntersectionParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arm_length: float = 200.0
    speed: float = 13.89
    junction_type: str = "right_before_left"
    flow_per_arm: Sampled = (150.0, 400.0)  # veh/h
    heavy_traffic_factor: float = 1.5
    turn_probs: dict[str, float] = {"straight": 0.5, "left": 0.25, "right": 0.25}
    connected_ratio: Sampled = (0.75, 1.0)
    legacy_connected_ratio: float = 0.4
    coordination_zone: float = 80.0
    traffic_duration: float = 90.0
    degraded_packet_loss: float = 0.35
    occluded_sensing_range: float = 30.0
    occluded_dropout: float = 0.25


VTYPES = [
    dict(id="agent", accel=2.6, decel=4.5, sigma=0.0, length=5.0, minGap=2.0, maxSpeed=20.0,
         speedDev=0.1, color="0,200,0"),
    dict(id="legacy", accel=2.6, decel=4.5, sigma=0.5, length=5.0, minGap=2.5, maxSpeed=20.0,
         speedDev=0.1, color="180,180,180"),
    dict(id="emergency", vClass="emergency", accel=3.0, decel=5.0, sigma=0.1, length=6.0, minGap=2.0,
         maxSpeed=25.0, speedFactor=1.2, color="0,0,255"),
]


def _destination(origin: str, turn: str) -> str:
    offset = {"left": 1, "straight": 2, "right": 3}[turn]
    return ARMS[(ARMS.index(origin) + offset) % 4]


class UnsignalizedIntersectionScenario(Scenario):
    name = "unsignalized_intersection"
    Params = IntersectionParams

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._movement: dict[str, tuple[str, str]] = {}
        self._junction: tuple[float, float, float] | None = None  # centre x, y, radius
        self._departed_at: dict[str, float] = {}
        self._delays: dict[str, float] = {}
        self._near_misses: set[tuple[str, str]] = set()
        self._agents_departed: set[str] = set()
        self._agents_crossed: set[str] = set()
        self._agents_teleported: set[str] = set()
        self._time_loss = 0.0

    def sample_variant(self) -> None:
        p, rng = self.params, self.rng
        flow = sample(p.flow_per_arm, rng) * (p.heavy_traffic_factor if self.active("heavy_traffic") else 1.0)
        ratio = p.legacy_connected_ratio if self.active("legacy_vehicles") else sample(p.connected_ratio, rng)
        if self.active("comm_loss"):
            self.communication.packet_loss = p.degraded_packet_loss
        if self.active("occlusion"):
            self.perception.sensing_range = p.occluded_sensing_range
            self.perception.dropout_prob = p.occluded_dropout
        self.variant.update(
            flow_per_arm=round(flow, 1),
            connected_ratio=round(ratio, 3),
            packet_loss=self.communication.packet_loss,
            sensing_range=self.perception.sensing_range,
        )

    def agent_modes(self, vid: str) -> tuple[int, int]:
        return SPEED_MODE_IGNORE_JUNCTION_PRIORITY, LANE_CHANGE_MODE_TRACI_ONLY

    # -- build ------------------------------------------------------------ #

    def build(self, workdir: Path) -> Path:
        p = self.params
        workdir.mkdir(parents=True, exist_ok=True)
        nodes = [dict(id="C", x=0.0, y=0.0, type=p.junction_type)]
        edges = []
        for arm, (ux, uy) in ARM_VECTORS.items():
            nodes.append(dict(id=arm, x=ux * p.arm_length, y=uy * p.arm_length))
            edges.append(dict(id=f"in_{arm}", **{"from": arm}, to="C", numLanes=1, speed=p.speed))
            edges.append(dict(id=f"out_{arm}", **{"from": "C"}, to=arm, numLanes=1, speed=p.speed))
        net = build_network(workdir, nodes, edges, name=self.name)
        routes = {f"r_{o}{d}": [f"in_{o}", f"out_{d}"] for o in ARMS for d in ARMS if o != d}
        rou = write_routes(workdir / f"{self.name}.rou.xml", VTYPES, routes, self._demand())
        return write_sumocfg(workdir / f"{self.name}.sumocfg", net, rou, self.config.simulation.duration)

    def _turn(self) -> str:
        turns, weights = zip(*self.params.turn_probs.items())
        return self.rng.choices(turns, weights=weights)[0]

    def _demand(self) -> list[VehicleSpec]:
        p, v, rng = self.params, self.variant, self.rng
        vehicles: list[VehicleSpec] = []
        rate = v["flow_per_arm"] / 3600.0
        for arm in ARMS:
            t, i = rng.expovariate(rate), 0
            while t < p.traffic_duration:
                agent = rng.random() < v["connected_ratio"]
                dest = _destination(arm, self._turn())
                vid = f"{'ag' if agent else 'bg'}_{arm}_{i}"
                vehicles.append(VehicleSpec(vid, "agent" if agent else "legacy", f"r_{arm}{dest}", t))
                t += max(2.0, rng.expovariate(rate))
                i += 1
        if self.active("simultaneous_arrival"):
            t0 = rng.uniform(3.0, 10.0)
            for arm in ARMS:
                dest = _destination(arm, self._turn())
                vehicles.append(VehicleSpec(f"ag_sync_{arm}", "agent", f"r_{arm}{dest}", t0,
                                            depart_pos=p.arm_length - 70.0, depart_speed=p.speed))
        if self.active("emergency_vehicle"):
            arm = rng.choice(ARMS)
            vehicles.append(VehicleSpec("ag_emergency_0", "emergency", f"r_{arm}{_destination(arm, 'straight')}",
                                        rng.uniform(10.0, 40.0)))
        return vehicles

    # -- agents ----------------------------------------------------------- #

    def _movement_of(self, env: SumoEnv, vid: str) -> tuple[str, str]:
        if vid not in self._movement:
            route = env.conn.vehicle.getRoute(vid)
            self._movement[vid] = (route[0].removeprefix("in_"), route[-1].removeprefix("out_"))
        return self._movement[vid]

    def create_agent(self, vid: str, env: SumoEnv) -> IntersectionAgent:
        rng = self.vehicle_rng(vid)
        emergency = vid.startswith("ag_emergency")
        profile = self.sample_profile(rng, emergency=emergency)
        descriptor = AgentDescriptor(id=vid, role=Role.CROSSING, vehicle_type=env.info[vid].type_id, profile=profile)
        origin, destination = self._movement_of(env, vid)
        return IntersectionAgent(descriptor, rng, origin, destination, self.params.coordination_zone)

    def _junction_geometry(self, env: SumoEnv) -> tuple[float, float, float]:
        if self._junction is None:
            cx, cy = env.conn.junction.getPosition("C")
            shape = env.conn.junction.getShape("C")
            self._junction = (cx, cy, max((math.dist((cx, cy), pt) for pt in shape), default=10.0))
        return self._junction

    def road_context(self, env: SumoEnv, vid: str) -> RoadContext:
        s = env.states[vid]
        origin, destination = self._movement_of(env, vid)
        cx, cy, radius = self._junction_geometry(env)
        if s.road.startswith("in_"):
            segment, distance = "approach", env.lane_length(s.lane) - s.lane_pos
            remaining = [f"out_{destination}"]
        elif s.road.startswith(":"):
            segment, distance, remaining = "junction", 0.0, [f"out_{destination}"]
        else:
            segment, distance, remaining = "exit", None, []
        return RoadContext(
            num_lanes=1,
            speed_limit=env.lane_speed(s.lane),
            distance_to_junction=None if distance is None else round(distance, 2),
            in_junction=segment == "junction",
            junction_center=(round(cx, 2), round(cy, 2)),
            route_remaining=remaining,
            extras={
                "segment": segment,
                "origin": origin,
                "destination": destination,
                "turn": turn_of(origin, destination),
                "junction_radius": round(radius, 2),
                "coordination_zone": self.params.coordination_zone,
            },
        )

    # -- metrics ---------------------------------------------------------- #

    def collect(self, ctx: SimContext) -> None:
        env = ctx.env
        for vid in env.departed:
            self._departed_at[vid] = env.time
            if self.is_agent(vid):
                self._agents_departed.add(vid)
        free_flow = 2 * self.params.arm_length / self.params.speed
        for vid in env.arrived:
            if vid in self._departed_at:
                self._delays[vid] = max(0.0, env.time - self._departed_at[vid] - free_flow)
        # the task of an agent is crossing the junction: done once it is on its exit arm (an agent still driving
        # away when the episode is cut has crossed)
        self._agents_crossed.update(v for v, s in env.states.items() if s.road.startswith("out_") and self.is_agent(v))
        self._agents_teleported.update(v for v in env.teleported if self.is_agent(v))
        # Time lost with respect to driving at the lane speed limit, integrated over every vehicle in the
        # network at every step (as in the lane merge): unlike the delays above it also counts the vehicles
        # still queued at the end and the legacy vehicles kept waiting by the agents.
        dt = self.config.simulation.step_length
        self._time_loss += sum(dt * max(0.0, 1.0 - s.speed / env.lane_speed(s.lane))
                               for s in env.states.values() if s.lane)
        inside = [(vid, s) for vid, s in env.states.items() if s.road.startswith(":")]
        for i, (a, sa) in enumerate(inside):
            for b, sb in inside[i + 1:]:
                if math.dist((sa.x, sa.y), (sb.x, sb.y)) < 4.0 and self._movement_of(env, a)[0] != self._movement_of(env, b)[0]:
                    self._near_misses.add(tuple(sorted((a, b))))

    def metrics(self) -> dict:
        delays = self._delays
        agent_delays = [d for v, d in delays.items() if self.is_agent(v)]
        return {
            "throughput": len(delays),
            "mean_delay_s": round(sum(delays.values()) / len(delays), 2) if delays else None,
            "mean_agent_delay_s": round(sum(agent_delays) / len(agent_delays), 2) if agent_delays else None,
            "emergency_delay_s": round(delays["ag_emergency_0"], 2) if "ag_emergency_0" in delays else None,
            "near_misses": len(self._near_misses),
            "time_loss_s": round(self._time_loss, 1),
            # agents that did not complete the crossing: never reached their exit arm, or were teleported by
            # SUMO out of a jam (time_to_teleport)
            "agents_unfinished": len(self._agents_departed - self._agents_crossed),
            "agents_teleported": len(self._agents_teleported),
        }
