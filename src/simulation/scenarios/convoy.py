"""Scenario 3 - adaptive convoy (platoon) on a two-lane highway.

A pre-formed platoon drives in the right lane (lane 0) along three road
segments, the middle one optionally with a reduced speed limit.  Scripted
events stress the coordination: a hard-braking vehicle ahead of the leader,
an aggressive cut-in, a V2V degradation window and a vehicle asking to join.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.agents.policies.convoy import ConvoyAgent
from src.agents.schema import AgentDescriptor, DrivingStyle, RoadContext, Role
from src.simulation.netgen import VehicleSpec, build_network, write_routes, write_sumocfg
from src.simulation.scenarios.base import Sampled, Scenario, SimContext, sample, sample_int
from src.simulation.sumo_env import SumoEnv

PLATOON_ID = "P0"
LEADER_ID = "ag_pl_0"
JOINER_ID = "ag_join_0"
CUTIN_ID = "bg_cutin_0"
SLOW_ID = "bg_slow_0"
LANE_CHANGE_NONE = 0
LANE_CHANGE_AGGRESSIVE = 256  # TraCI requests only, avoiding immediate collisions


class ConvoyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_lengths: list[float] = [1200.0, 800.0, 1700.0]
    speed_limit: float = 33.33
    reduced_speed_limit: float = 22.22
    platoon_size: Sampled = (3, 6)
    max_platoon_size: int = 8
    leader_position: float = 250.0
    initial_speed: float = 25.0
    initial_gap: float = 15.0
    cruise_speed: Sampled = (24.0, 31.0)
    speed_changes: int = 2
    background_flow: Sampled = (300.0, 900.0)  # veh/h on the left lane
    cacc_headway: float = 0.6
    acc_headway: float = 1.2
    hard_brake_speed: float = 8.0
    hard_brake_decel: float = 7.0
    hard_brake_duration: float = 6.0
    cut_in_duration: float = 15.0
    degraded_packet_loss: float = 0.6
    degradation_duration: float = 20.0


VTYPES = [
    dict(id="platoon", accel=2.6, decel=4.5, emergencyDecel=9.0, sigma=0.0, length=5.0, minGap=2.0,
         maxSpeed=40.0, speedDev=0.0, tau=0.5, color="0,160,255"),
    dict(id="legacy", accel=2.6, decel=4.5, sigma=0.5, length=5.0, minGap=2.5, maxSpeed=40.0,
         speedDev=0.1, lcKeepRight=0, lcSpeedGain=0, color="180,180,180"),
    dict(id="scripted", accel=2.6, decel=7.5, emergencyDecel=9.0, sigma=0.0, length=5.0, minGap=2.0,
         maxSpeed=40.0, speedDev=0.0, color="255,120,0"),
]


class AdaptiveConvoyScenario(Scenario):
    name = "adaptive_convoy"
    Params = ConvoyParams

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        steps = round(self.config.simulation.decision_interval / self.config.simulation.step_length)
        self._sample_every = max(1, steps)
        self._half_step = self.config.simulation.step_length / 2
        self._gap_errors: list[float] = []
        self._min_gap: float | None = None
        self._min_accel: dict[str, float] = {}
        self._cut_in_done = False
        self._joined_at: float | None = None

    def sample_variant(self) -> None:
        p, rng = self.params, self.rng
        duration = self.config.simulation.duration
        cruise = sample(p.cruise_speed, rng)
        schedule = [(0.0, round(cruise, 2))]
        for t in sorted(rng.uniform(15.0, duration - 20.0) for _ in range(p.speed_changes)):
            schedule.append((round(t, 1), round(sample(p.cruise_speed, rng), 2)))
        if self.active("comm_degradation"):
            self.variant["degradation_start"] = round(rng.uniform(20.0, duration - p.degradation_duration), 1)
        if self.active("leader_hard_brake"):
            self.variant["hard_brake_time"] = round(rng.uniform(25.0, 60.0), 1)
        if self.active("cut_in"):
            self.variant["cut_in_time"] = round(rng.uniform(20.0, 50.0), 1)
        self.variant.update(
            platoon_size=sample_int(p.platoon_size, rng),
            speed_schedule=schedule,
            background_flow=round(sample(p.background_flow, rng), 1),
            middle_speed_limit=p.reduced_speed_limit if self.active("speed_limit_drop") else p.speed_limit,
        )

    @property
    def members(self) -> list[str]:
        return [f"ag_pl_{i}" for i in range(self.variant["platoon_size"])]

    def scheduled_speed(self, t: float) -> float:
        return [v for start, v in self.variant["speed_schedule"] if start <= t][-1]

    # -- build ------------------------------------------------------------ #

    def build(self, workdir: Path) -> Path:
        p, v = self.params, self.variant
        workdir.mkdir(parents=True, exist_ok=True)
        xs = [0.0]
        for length in p.segment_lengths:
            xs.append(xs[-1] + length)
        nodes = [dict(id=f"n{i}", x=x, y=0.0) for i, x in enumerate(xs)]
        speeds = [p.speed_limit, v["middle_speed_limit"], p.speed_limit]
        edges = [
            dict(id=f"seg{i}", **{"from": f"n{i}"}, to=f"n{i + 1}", numLanes=2, speed=speeds[i])
            for i in range(len(p.segment_lengths))
        ]
        net = build_network(workdir, nodes, edges, name=self.name)
        route = {"r_main": [e["id"] for e in edges]}
        rou = write_routes(workdir / f"{self.name}.rou.xml", VTYPES, route, self._demand())
        return write_sumocfg(workdir / f"{self.name}.sumocfg", net, rou, self.config.simulation.duration)

    def _demand(self) -> list[VehicleSpec]:
        p, v, rng = self.params, self.variant, self.rng
        spacing = p.initial_gap + 5.0
        vehicles = [
            VehicleSpec(vid, "platoon", "r_main", 0.0, depart_lane=0,
                        depart_pos=p.leader_position - i * spacing, depart_speed=p.initial_speed)
            for i, vid in enumerate(self.members)
        ]
        tail_pos = p.leader_position - (len(self.members) - 1) * spacing
        if self.active("join_request"):
            vehicles.append(VehicleSpec(JOINER_ID, "platoon", "r_main", 0.0, depart_lane=1,
                                        depart_pos=tail_pos - 30.0, depart_speed=p.initial_speed))
        if self.active("cut_in") and len(self.members) >= 3:
            vehicles.append(VehicleSpec(CUTIN_ID, "scripted", "r_main", 0.0, depart_lane=1,
                                        depart_pos=p.leader_position - 1.5 * spacing, depart_speed=p.initial_speed))
        if self.active("leader_hard_brake"):
            vehicles.append(VehicleSpec(SLOW_ID, "scripted", "r_main", 0.0, depart_lane=0,
                                        depart_pos=p.leader_position + 100.0, depart_speed=p.initial_speed))
        rate = v["background_flow"] / 3600.0
        t, i = rng.expovariate(rate), 0
        while t < self.config.simulation.duration - 30.0:
            vehicles.append(VehicleSpec(f"bg_left_{i}", "legacy", "r_main", t, depart_lane=1))
            t += max(1.5, rng.expovariate(rate))
            i += 1
        return vehicles

    # -- agents ----------------------------------------------------------- #

    def create_agent(self, vid: str, env: SumoEnv) -> ConvoyAgent:
        rng = self.vehicle_rng(vid)
        if vid == LEADER_ID:
            role = Role.PLATOON_LEADER
        elif vid == JOINER_ID:
            role = Role.FREE_AGENT
        else:
            role = Role.PLATOON_FOLLOWER
        profile = self.sample_profile(rng, style=DrivingStyle.NORMAL, min_gap=2.0, time_headway=self.params.cacc_headway)
        descriptor = AgentDescriptor(id=vid, role=role, vehicle_type=env.info[vid].type_id, profile=profile)
        return ConvoyAgent(
            descriptor,
            rng,
            platoon_id=PLATOON_ID,
            leader_id=LEADER_ID,
            members=[] if vid == JOINER_ID else self.members,
            cacc_headway=self.params.cacc_headway,
            acc_headway=self.params.acc_headway,
            max_size=self.params.max_platoon_size,
        )

    def road_context(self, env: SumoEnv, vid: str) -> RoadContext:
        s = env.states[vid]
        internal = s.road.startswith(":")
        extras: dict = {"segment": s.road if not internal else "junction", "platoon_id": PLATOON_ID}
        if vid == LEADER_ID:
            extras["scheduled_speed"] = self.scheduled_speed(env.time)
        route = [f"seg{i}" for i in range(len(self.params.segment_lengths))]
        return RoadContext(
            num_lanes=2,
            speed_limit=env.lane_speed(s.lane),
            route_remaining=route[route.index(s.road) + 1:] if s.road in route else [],
            extras=extras,
        )

    # -- scripted events -------------------------------------------------- #

    def on_vehicle_departed(self, ctx: SimContext, vid: str) -> None:
        if vid in (CUTIN_ID, SLOW_ID):
            ctx.env.conn.vehicle.setLaneChangeMode(vid, LANE_CHANGE_NONE)

    def on_step(self, ctx: SimContext) -> None:
        env, t, p, v = ctx.env, ctx.time, self.params, self.variant
        veh = env.conn.vehicle

        if "degradation_start" in v:
            start = v["degradation_start"]
            if abs(t - start) < self._half_step:
                ctx.channel.packet_loss = p.degraded_packet_loss
                ctx.events.append({"time": t, "event": "comm_degradation_start"})
            elif abs(t - (start + p.degradation_duration)) < self._half_step:
                ctx.channel.packet_loss = self.communication.packet_loss
                ctx.events.append({"time": t, "event": "comm_degradation_end"})

        if SLOW_ID in env.states:
            t_brake = v["hard_brake_time"]
            if t < t_brake:
                veh.setSpeed(SLOW_ID, self.scheduled_speed(t))
            elif t < t_brake + p.hard_brake_duration:
                if abs(t - t_brake) < self._half_step:
                    ctx.events.append({"time": t, "event": "hard_brake", "vehicle": SLOW_ID})
                veh.setDecel(SLOW_ID, p.hard_brake_decel)
                veh.setSpeed(SLOW_ID, p.hard_brake_speed)
            else:
                veh.setSpeed(SLOW_ID, p.speed_limit)

        if CUTIN_ID in env.states:
            t_cut = v["cut_in_time"]
            pace = env.states.get("ag_pl_1")
            if t < t_cut + p.cut_in_duration and pace is not None:
                veh.setSpeed(CUTIN_ID, pace.speed)
            if abs(t - t_cut) < self._half_step:
                veh.setLaneChangeMode(CUTIN_ID, LANE_CHANGE_AGGRESSIVE)
                veh.changeLane(CUTIN_ID, 0, 5.0)
                ctx.events.append({"time": t, "event": "cut_in", "vehicle": CUTIN_ID})
            elif abs(t - (t_cut + p.cut_in_duration)) < self._half_step:
                veh.changeLane(CUTIN_ID, 1, 10.0)
                veh.setSpeed(CUTIN_ID, p.speed_limit)
                ctx.events.append({"time": t, "event": "cut_out", "vehicle": CUTIN_ID})
            if env.states[CUTIN_ID].lane_index == 0:
                self._cut_in_done = True

    # -- metrics ---------------------------------------------------------- #

    def collect(self, ctx: SimContext) -> None:
        env = ctx.env
        leader = ctx.agents.get(LEADER_ID)
        members = leader.members if leader is not None else self.members
        for vid in members:
            s = env.states.get(vid)
            if s is not None:
                self._min_accel[vid] = min(self._min_accel.get(vid, 0.0), s.accel)
        joiner = ctx.agents.get(JOINER_ID)
        if joiner is not None and self._joined_at is None and joiner.descriptor.role == Role.PLATOON_FOLLOWER:
            self._joined_at = env.time
        if ctx.step % self._sample_every:
            return
        intruders = [s.x for vid, s in env.states.items() if vid not in members and s.lane_index == 0]
        for pred, ego in zip(members, members[1:]):
            sp, se = env.states.get(pred), env.states.get(ego)
            if sp is None or se is None or sp.lane_index != 0 or se.lane_index != 0:
                continue
            if any(se.x < x < sp.x for x in intruders):
                continue
            gap = sp.x - se.x - env.info[pred].length
            desired = 2.0 + self.params.cacc_headway * se.speed
            self._gap_errors.append(gap - desired)
            self._min_gap = gap if self._min_gap is None else min(self._min_gap, gap)

    def metrics(self) -> dict:
        errors = self._gap_errors
        members = self.members
        lead_min = self._min_accel.get(members[0], 0.0)
        tail_min = self._min_accel.get(members[-1], 0.0)
        return {
            "platoon_size": len(members),
            "gap_error_rms_m": round((sum(e * e for e in errors) / len(errors)) ** 0.5, 3) if errors else None,
            "min_intra_platoon_gap_m": None if self._min_gap is None else round(self._min_gap, 2),
            "leader_min_accel": round(lead_min, 2),
            "tail_min_accel": round(tail_min, 2),
            "decel_amplification": round(tail_min / lead_min, 3) if lead_min < -0.5 else None,
            "cut_in_performed": self._cut_in_done,
            "joined_at_s": self._joined_at,
            # the vehicle asking to join (edge case join_request) never became a platoon follower
            "join_failed": int(self.active("join_request") and self._joined_at is None),
        }
