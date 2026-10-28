"""Thin TraCI wrapper: lifecycle, per-step vehicle snapshots and actuation."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import traci
import traci.constants as tc

from src.agents.schema import Action, Maneuver
from src.utils.config import setup_sumo

_SUBSCRIPTION = (
    tc.VAR_POSITION,
    tc.VAR_SPEED,
    tc.VAR_ACCELERATION,
    tc.VAR_ANGLE,
    tc.VAR_ROAD_ID,
    tc.VAR_LANE_ID,
    tc.VAR_LANE_INDEX,
    tc.VAR_LANEPOSITION,
)

# speedMode bits: 0 safe speed, 1 max accel, 2 max decel, 3 right of way at junctions, 4 red lights
SPEED_MODE_DEFAULT = 31
SPEED_MODE_IGNORE_JUNCTION_PRIORITY = 23
# laneChangeMode: no autonomous changes, TraCI requests executed respecting others' safety gaps
LANE_CHANGE_MODE_TRACI_ONLY = 512


def sumo_binary(name: str = "sumo") -> str:
    setup_sumo()
    found = shutil.which(name)
    if found:
        return found
    return str(Path(os.environ["SUMO_HOME"]) / "bin" / name)


@dataclass
class VehicleInfo:
    """Static properties, read once when the vehicle departs."""

    type_id: str
    length: float
    min_gap: float
    decel: float
    emergency_decel: float


@dataclass
class Snapshot:
    x: float
    y: float
    speed: float
    accel: float
    angle: float
    road: str
    lane: str
    lane_index: int
    lane_pos: float


class SumoEnv:
    def __init__(
        self,
        sumocfg: Path,
        step_length: float = 0.1,
        seed: int = 0,
        time_to_teleport: float = 60.0,
        gui: bool = False,
        label: str = "default",
    ) -> None:
        self.sumocfg = Path(sumocfg)
        self.step_length = step_length
        self.seed = seed
        self.time_to_teleport = time_to_teleport
        self.gui = gui
        self.label = label
        self.conn = None
        self.time = 0.0
        self.info: dict[str, VehicleInfo] = {}
        self.states: dict[str, Snapshot] = {}
        self.departed: list[str] = []
        self.arrived: list[str] = []
        self.collisions: list[tuple[str, str]] = []
        self.teleported: list[str] = []
        self._lane_cache: dict[str, tuple[float, float]] = {}
        self._edge_lanes: dict[str, int] = {}
        self._braking: set[str] = set()

    # -- lifecycle ---------------------------------------------------------- #

    def start(self) -> None:
        cmd = [
            sumo_binary("sumo-gui" if self.gui else "sumo"),
            "-c", str(self.sumocfg),
            "--step-length", str(self.step_length),
            "--seed", str(self.seed),
            "--time-to-teleport", str(self.time_to_teleport),
            "--collision.action", "remove",
            "--collision.check-junctions", "true",
            "--no-step-log", "true",
            "--no-warnings", "true",
        ]
        if self.gui:
            cmd += ["--start", "--quit-on-end"]
        traci.start(cmd, label=self.label)
        self.conn = traci.getConnection(self.label)

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self) -> SumoEnv:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def sumo_version(self) -> str:
        return self.conn.getVersion()[1] if self.conn else "unknown"

    # -- stepping ----------------------------------------------------------- #

    def step(self) -> None:
        conn = self.conn
        conn.simulationStep()
        self.time = conn.simulation.getTime()
        self.departed = list(conn.simulation.getDepartedIDList())
        for vid in self.departed:
            conn.vehicle.subscribe(vid, _SUBSCRIPTION)
            self.info[vid] = VehicleInfo(
                type_id=conn.vehicle.getTypeID(vid),
                length=conn.vehicle.getLength(vid),
                min_gap=conn.vehicle.getMinGap(vid),
                decel=conn.vehicle.getDecel(vid),
                emergency_decel=conn.vehicle.getEmergencyDecel(vid),
            )
        self.arrived = list(conn.simulation.getArrivedIDList())
        self.collisions = [(c.collider, c.victim) for c in conn.simulation.getCollisions()]
        self.teleported = list(conn.simulation.getStartingTeleportIDList())
        self.states = {
            vid: Snapshot(
                x=r[tc.VAR_POSITION][0],
                y=r[tc.VAR_POSITION][1],
                speed=r[tc.VAR_SPEED],
                accel=r[tc.VAR_ACCELERATION],
                angle=r[tc.VAR_ANGLE],
                road=r[tc.VAR_ROAD_ID],
                lane=r[tc.VAR_LANE_ID],
                lane_index=r[tc.VAR_LANE_INDEX],
                lane_pos=r[tc.VAR_LANEPOSITION],
            )
            for vid, r in conn.vehicle.getAllSubscriptionResults().items()
            if r
        }

    def pending_vehicles(self) -> int:
        return self.conn.simulation.getMinExpectedNumber()

    # -- road queries (cached) --------------------------------------------- #

    def lane_length(self, lane_id: str) -> float:
        return self._lane(lane_id)[0]

    def lane_speed(self, lane_id: str) -> float:
        return self._lane(lane_id)[1]

    def _lane(self, lane_id: str) -> tuple[float, float]:
        if lane_id not in self._lane_cache:
            self._lane_cache[lane_id] = (self.conn.lane.getLength(lane_id), self.conn.lane.getMaxSpeed(lane_id))
        return self._lane_cache[lane_id]

    def edge_lanes(self, edge_id: str) -> int:
        if edge_id not in self._edge_lanes:
            self._edge_lanes[edge_id] = self.conn.edge.getLaneNumber(edge_id)
        return self._edge_lanes[edge_id]

    # -- relational sensing ------------------------------------------------- #

    def leader(self, vid: str, distance: float) -> tuple[str, float] | None:
        res = self.conn.vehicle.getLeader(vid, distance)
        if not res or not res[0]:
            return None
        return res[0], res[1] + self.info[vid].min_gap

    def follower(self, vid: str, distance: float) -> tuple[str, float] | None:
        res = self.conn.vehicle.getFollower(vid, distance)
        if not res or not res[0] or res[0] not in self.info:
            return None
        return res[0], res[1] + self.info[res[0]].min_gap

    def side(self, vid: str, left: bool, leaders: bool) -> tuple[str, float] | None:
        v = self.conn.vehicle
        if left:
            found = v.getLeftLeaders(vid) if leaders else v.getLeftFollowers(vid)
        else:
            found = v.getRightLeaders(vid) if leaders else v.getRightFollowers(vid)
        found = [(oid, d) for oid, d in found if oid in self.info]
        if not found:
            return None
        oid, dist = min(found, key=lambda t: t[1])
        behind = oid if not leaders else vid
        return oid, dist + self.info[behind].min_gap

    # -- actuation ---------------------------------------------------------- #

    def configure_vehicle(self, vid: str, speed_mode: int, lane_change_mode: int | None = None) -> None:
        self.conn.vehicle.setSpeedMode(vid, speed_mode)
        if lane_change_mode is not None:
            self.conn.vehicle.setLaneChangeMode(vid, lane_change_mode)

    def apply(self, vid: str, action: Action) -> None:
        v = self.conn.vehicle
        info = self.info[vid]
        if action.maneuver == Maneuver.EMERGENCY_BRAKE:
            v.setDecel(vid, info.emergency_decel)
            self._braking.add(vid)
        elif vid in self._braking:
            v.setDecel(vid, info.decel)
            self._braking.discard(vid)
        v.setSpeed(vid, -1 if action.target_speed is None else action.target_speed)
        if action.lane_change:
            state = self.states[vid]
            if state.road.startswith(":"):
                return
            target = state.lane_index + action.lane_change
            if 0 <= target < self.edge_lanes(state.road):
                v.changeLane(vid, target, 3.0)
