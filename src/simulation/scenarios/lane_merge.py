"""Scenario 1 - cooperative lane merge at a highway on-ramp.

Topology (traffic flows eastwards)::

    main_in (2 lanes) ──► accel (3 lanes) ──► main_out (2 lanes)
                    ramp ─┘   lane 0 = acceleration lane, ends at "drop"

Ramp vehicles must change to lane 1 before the acceleration lane ends; they
negotiate gaps with mainline vehicles over V2V.
"""

from __future__ import annotations

import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.agents.policies.merge import MergeAgent
from src.agents.schema import AgentDescriptor, RoadContext, Role
from src.simulation.netgen import VehicleSpec, build_network, write_routes, write_sumocfg
from src.simulation.scenarios.base import Sampled, Scenario, SimContext, sample
from src.simulation.sumo_env import SumoEnv

SEGMENTS = ("main_in", "ramp", "accel", "main_out")
STOPPED_SPEED = 1.0  # [m/s] below this a vehicle counts as stopped in the traffic-flow metrics


class LaneMergeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    main_length: float = 400.0
    ramp_length: float = 200.0
    accel_length: Sampled = (120.0, 200.0)
    short_accel_length: float = 70.0
    out_length: float = 300.0
    main_speed: float = 27.78
    ramp_speed: float = 19.44
    main_flow: Sampled = (900.0, 1800.0)  # veh/h over both lanes
    ramp_flow: Sampled = (300.0, 600.0)  # veh/h
    connected_ratio: Sampled = (0.6, 1.0)  # share of agents among mainline vehicles
    ramp_connected_ratio: float = 0.9
    non_cooperative_ratio: float = 0.4
    dense_traffic_factor: float = 1.6
    degraded_packet_loss: float = 0.4
    traffic_duration: float = 90.0


VTYPES = [
    # Agents choose their own speed: SUMO only keeps a safety layer no stricter than the agent profiles.
    dict(id="agent", accel=2.6, decel=4.5, sigma=0.0, length=5.0, minGap=2.0, maxSpeed=36.0,
         speedDev=0.1, tau=0.5, color="0,200,0"),
    dict(id="legacy", accel=2.6, decel=4.5, sigma=0.5, length=5.0, minGap=2.5, maxSpeed=36.0,
         speedDev=0.1, tau=1.0, color="180,180,180"),
    dict(id="truck", vClass="truck", accel=1.0, decel=3.5, sigma=0.3, length=12.0, minGap=2.5,
         maxSpeed=18.0, speedDev=0.05, color="120,120,120"),
]


class LaneMergeScenario(Scenario):
    name = "lane_merge"
    Params = LaneMergeParams

    def sample_variant(self) -> None:
        p, rng = self.params, self.rng
        accel = p.short_accel_length if self.active("short_accel_lane") else sample(p.accel_length, rng)
        main_flow = sample(p.main_flow, rng) * (p.dense_traffic_factor if self.active("dense_traffic") else 1.0)
        if self.active("comm_loss"):
            self.communication.packet_loss = p.degraded_packet_loss
        self.variant.update(
            accel_length=round(accel, 1),
            main_flow=round(main_flow, 1),
            ramp_flow=round(sample(p.ramp_flow, rng), 1),
            connected_ratio=round(sample(p.connected_ratio, rng), 3),
            packet_loss=self.communication.packet_loss,
        )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._segment: dict[str, str] = {}
        self._routes: dict[str, list[str]] = {}
        self._ramp_ids: set[str] = set()  # every ramp vehicle of the demand, departed or not
        self._ramp_departed: set[str] = set()
        self._merged: set[str] = set()
        self._failed: set[str] = set()
        self._stopped: set[str] = set()
        self._merge_points: dict[str, float] = {}
        # traffic flow over every vehicle (legacy ones included):
        # [vehicle-seconds, metres, stopped seconds, time loss seconds]
        self._flow = {"all": [0.0, 0.0, 0.0, 0.0], "mainline": [0.0, 0.0, 0.0, 0.0]}

    # -- build ------------------------------------------------------------ #

    def build(self, workdir: Path) -> Path:
        p, v = self.params, self.variant
        workdir.mkdir(parents=True, exist_ok=True)
        x_merge = p.main_length
        x_drop = x_merge + v["accel_length"]
        angle = math.radians(15)
        nodes = [
            dict(id="start", x=0.0, y=0.0),
            dict(id="ramp_start", x=x_merge - p.ramp_length * math.cos(angle), y=-p.ramp_length * math.sin(angle)),
            dict(id="merge", x=x_merge, y=0.0),
            dict(id="drop", x=x_drop, y=0.0),
            dict(id="end", x=x_drop + p.out_length, y=0.0),
        ]
        edges = [
            dict(id="main_in", **{"from": "start"}, to="merge", numLanes=2, speed=p.main_speed),
            dict(id="ramp", **{"from": "ramp_start"}, to="merge", numLanes=1, speed=p.ramp_speed),
            dict(id="accel", **{"from": "merge"}, to="drop", numLanes=3, speed=p.main_speed),
            dict(id="main_out", **{"from": "drop"}, to="end", numLanes=2, speed=p.main_speed),
        ]
        connections = [
            dict(**{"from": "main_in"}, to="accel", fromLane=0, toLane=1),
            dict(**{"from": "main_in"}, to="accel", fromLane=1, toLane=2),
            dict(**{"from": "ramp"}, to="accel", fromLane=0, toLane=0),
            dict(**{"from": "accel"}, to="main_out", fromLane=1, toLane=0),
            dict(**{"from": "accel"}, to="main_out", fromLane=2, toLane=1),
        ]
        net = build_network(workdir, nodes, edges, connections, name=self.name)
        routes = write_routes(
            workdir / f"{self.name}.rou.xml",
            VTYPES,
            {"r_main": ["main_in", "accel", "main_out"], "r_ramp": ["ramp", "accel", "main_out"]},
            self._demand(),
        )
        return write_sumocfg(workdir / f"{self.name}.sumocfg", net, routes, self.config.simulation.duration)

    def _demand(self) -> list[VehicleSpec]:
        p, v, rng = self.params, self.variant, self.rng
        vehicles: list[VehicleSpec] = []

        def arrivals(flow: float) -> list[float]:
            times, t = [], rng.expovariate(flow / 3600.0)
            while t < p.traffic_duration:
                times.append(t)
                t += max(1.0, rng.expovariate(flow / 3600.0))
            return times

        for i, t in enumerate(arrivals(v["main_flow"])):
            agent = rng.random() < v["connected_ratio"]
            vid = f"{'ag' if agent else 'bg'}_main_{i}"
            vehicles.append(VehicleSpec(vid, "agent" if agent else "legacy", "r_main", t, depart_lane=rng.randint(0, 1)))
        for i, t in enumerate(arrivals(v["ramp_flow"])):
            agent = rng.random() < p.ramp_connected_ratio
            vid = f"{'ag' if agent else 'bg'}_ramp_{i}"
            vehicles.append(VehicleSpec(vid, "agent" if agent else "legacy", "r_ramp", t, depart_lane=0))
            self._ramp_ids.add(vid)
        if self.active("slow_vehicle"):
            vehicles.append(VehicleSpec("bg_truck_0", "truck", "r_main", rng.uniform(2.0, 15.0), depart_lane=0))
        return vehicles

    # -- agents ----------------------------------------------------------- #

    def create_agent(self, vid: str, env: SumoEnv) -> MergeAgent:
        rng = self.vehicle_rng(vid)
        if "_ramp_" in vid:
            role, profile = Role.MERGING, self.sample_profile(rng)
        else:
            non_coop = self.active("non_cooperative") and rng.random() < self.params.non_cooperative_ratio
            role, profile = Role.MAINLINE, self.sample_profile(rng, cooperative=not non_coop)
        descriptor = AgentDescriptor(id=vid, role=role, vehicle_type=env.info[vid].type_id, profile=profile)
        return MergeAgent(descriptor, rng)

    def road_context(self, env: SumoEnv, vid: str) -> RoadContext:
        s = env.states[vid]
        internal = not s.road or s.road.startswith(":")  # junction, or off the network while teleporting
        segment = self._segment.get(vid, "main_in") if internal else s.road
        self._segment[vid] = segment
        if vid not in self._routes:
            self._routes[vid] = list(env.conn.vehicle.getRoute(vid))
        route = self._routes[vid]
        remaining = route[route.index(segment) + 1:] if segment in route else []

        d_end = None
        if segment == "ramp":
            d_end = (env.lane_length("ramp_0") - s.lane_pos if not internal else 0.0) + env.lane_length("accel_0")
        elif s.road == "accel" and s.lane_index == 0:
            d_end = env.lane_length(s.lane) - s.lane_pos
        return RoadContext(
            num_lanes=1 if internal else env.edge_lanes(s.road),
            speed_limit=env.lane_speed(s.lane or f"{segment}_0"),
            distance_to_lane_end=None if d_end is None else round(d_end, 2),
            route_remaining=remaining,
            extras={"segment": segment, "on_acceleration_lane": s.road == "accel" and s.lane_index == 0},
        )

    # -- metrics ---------------------------------------------------------- #

    def collect(self, ctx: SimContext) -> None:
        env = ctx.env
        for vid in env.departed:
            if "_ramp_" in vid:
                self._ramp_departed.add(vid)
        for vid in env.teleported + [v for pair in env.collisions for v in pair]:
            if vid in self._ramp_departed and vid not in self._merged:
                self._failed.add(vid)
        dt = self.config.simulation.step_length
        for vid, s in env.states.items():
            if not s.lane or s.speed < 0:
                # off the network (a teleport in progress): TraCI gives no lane and an invalid speed (-2^30), which
                # turned the mean speed of the v4 dense-traffic episode into -593 617 m/s; teleports are counted
                # by the task failures instead
                continue
            groups = ("all",) if "_ramp_" in vid or "truck" in vid else ("all", "mainline")
            # time lost with respect to driving at the speed limit (as SUMO's timeLoss, without the speed factor)
            loss = dt * max(0.0, 1.0 - s.speed / env.lane_speed(s.lane)) if s.lane else 0.0
            for g in groups:
                acc = self._flow[g]
                acc[0] += dt
                acc[1] += s.speed * dt
                acc[2] += dt if s.speed < STOPPED_SPEED else 0.0
                acc[3] += loss
        for vid in self._ramp_departed - self._merged - self._failed:
            s = env.states.get(vid)
            if s is None:
                continue
            if s.road == "accel" and s.lane_index == 0 and s.speed < 0.5:
                self._stopped.add(vid)
            if (s.road == "accel" and s.lane_index >= 1) or s.road == "main_out":
                self._merged.add(vid)
                self._merge_points[vid] = s.lane_pos if s.road == "accel" else self.variant["accel_length"]

    def finished(self, ctx: SimContext) -> bool:
        return bool(self._ramp_ids) and self._ramp_ids <= self._merged | self._failed

    def metrics(self) -> dict:
        merged, failed = len(self._merged), len(self._failed)
        pending = len(self._ramp_departed - self._merged - self._failed)
        points = list(self._merge_points.values())
        flow, main = self._flow["all"], self._flow["mainline"]
        return {
            "ramp_vehicles": len(self._ramp_departed),
            "merges_completed": merged,
            "merges_failed": failed,
            "merges_pending": pending,  # still on the ramp or the acceleration lane at the end
            "merge_success_rate": round(merged / (merged + failed), 3) if merged + failed else None,
            "merge_completion_rate": round(merged / len(self._ramp_departed), 3) if self._ramp_departed else None,
            "forced_stops_on_accel_lane": len(self._stopped),
            "mean_merge_position_m": round(sum(points) / len(points), 1) if points else None,
            # traffic fluidity (all vehicles, legacy included)
            "mean_speed_ms": round(flow[1] / flow[0], 2) if flow[0] else None,
            "mainline_mean_speed_ms": round(main[1] / main[0], 2) if main[0] else None,
            "stopped_vehicle_time_s": round(flow[2], 1),
            "time_loss_s": round(flow[3], 1),
        }
