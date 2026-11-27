"""Thin TraCI wrapper: lifecycle, per-step vehicle snapshots and actuation."""

from __future__ import annotations

import copy
import os
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import traci
import traci.connection
import traci.constants as tc

from src.agents.schema import Action, Maneuver
from src.simulation import ports
from src.utils.config import setup_sumo


class CoSimulation(Protocol):
    """A second TraCI client stepping SUMO in lockstep (e.g. the CARLA bridge, ``src/simulation/cosim.py``)."""

    sumo_port: int

    def attach(self, sumocfg: Path) -> None:
        """Start the second client; called before SUMO starts (SUMO answers no one until all have connected)."""

    def detach(self) -> None:
        """Make the second client leave SUMO; called after our client has left."""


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
# SUMO caps every speed (TraCI setSpeed included) at lane limit x speedFactor; agents choose
# their own speed, so their factor only has to leave room for targets slightly above the limit.
AGENT_SPEED_FACTOR = 1.1
LANE_CHANGE_DURATION = 3.0  # [s] a TraCI lane-change request stays in force
CONNECT_POLL_S = 0.02  # [s] between connection attempts while SUMO starts
# Maneuvers whose target speed is commanded at once (safety-relevant or already rate-limited);
# the others reach their target with at most the agent's comfortable deceleration.
IMMEDIATE_MANEUVERS = frozenset({Maneuver.EMERGENCY_BRAKE, Maneuver.STOP, Maneuver.YIELD, Maneuver.PROCEED,
                                 Maneuver.FOLLOW})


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
        cosim: CoSimulation | None = None,
    ) -> None:
        self.sumocfg = Path(sumocfg)
        self.cosim = cosim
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
        # TraCI commands still in force, re-issued after a state reload (SUMO does not save them)
        self._speed_cmd: dict[str, float] = {}
        self._lane_cmd: dict[str, tuple[int, float]] = {}  # vehicle -> (target lane, expiry time)
        self.initial_state: Path | None = None  # start from a state saved by save_state (see fork)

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
            # only used by save_state: exact positions/speeds and the RNG states, for bit-identical reloads
            "--save-state.precision", "17",
            "--save-state.rng", "true",
        ]
        if self.initial_state is not None:
            cmd += ["--load-state", str(self.initial_state)]
        if self.gui:
            cmd += ["--start", "--quit-on-end"]
        if self.cosim is None:
            self._start_with_retries(cmd)
            return
        # Co-simulation: a second TraCI client (the CARLA bridge) steps SUMO together with us. SUMO
        # answers no client before all have connected, so the bridge is launched first.
        self.cosim.attach(self.sumocfg)
        traci.start(cmd + ["--num-clients", "2"], port=self.cosim.sumo_port, label=self.label)
        self.conn = traci.getConnection(self.label)
        self.conn.setOrder(1)

    def _start_with_retries(self, cmd: list[str], attempts: int = 5) -> None:
        """Start SUMO on a port of this process's range (see ``ports``) and connect to it.  The port
        is checked just before SUMO binds it: if something takes it in between, SUMO quits and the
        next attempt uses the next port of the range."""
        for attempt in range(attempts):
            proc = None
            try:
                port = ports.free_port()
                proc = subprocess.Popen(cmd + ["--remote-port", str(port)])
                self.conn = self._connect(port, proc)
                return
            except (traci.exceptions.TraCIException, traci.exceptions.FatalTraCIError, struct.error, OSError):
                if attempt == attempts - 1:
                    raise
                try:  # a half-open connection stays registered under the label
                    traci.getConnection(self.label).close(wait=False)
                except Exception:  # noqa: BLE001 - not registered, or its socket is already broken
                    pass
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def _connect(self, port: int, proc: subprocess.Popen, timeout: float = 60.0) -> traci.connection.Connection:
        """Connect as soon as SUMO listens.  ``traci.start`` polls once a second and prints every
        miss; SUMO is usually ready within a fraction of that."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                conn = traci.connection.Connection("localhost", port, proc, None, True, self.label)
                break
            except OSError:
                if proc.poll() is not None:
                    raise traci.exceptions.TraCIException(f"SUMO quit before accepting a connection on port {port}")
                if time.monotonic() > deadline:
                    raise
                time.sleep(CONNECT_POLL_S)
        traci.switch(self.label)  # as traci.start does
        conn.getVersion()  # the handshake: a garbled answer means another SUMO is on this port
        return conn

    def close(self) -> None:
        if self.conn is not None:
            # With a co-simulation SUMO ends only when the second client leaves too: don't wait for it here.
            self.conn.close(wait=self.cosim is None)
            self.conn = None
        if self.cosim is not None:
            self.cosim.detach()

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
        self.conn.vehicle.setSpeedFactor(vid, AGENT_SPEED_FACTOR)
        if lane_change_mode is not None:
            self.conn.vehicle.setLaneChangeMode(vid, lane_change_mode)

    def apply(self, vid: str, action: Action, comfort_decel: float | None = None, interval: float = 0.5) -> None:
        """Actuate ``action``; with ``comfort_decel`` non-critical slowdowns are spread over decisions."""
        v = self.conn.vehicle
        info = self.info[vid]
        if action.maneuver == Maneuver.EMERGENCY_BRAKE:
            v.setDecel(vid, info.emergency_decel)
            self._braking.add(vid)
        elif vid in self._braking:
            v.setDecel(vid, info.decel)
            self._braking.discard(vid)
        speed = -1.0 if action.target_speed is None else action.target_speed
        if speed >= 0 and comfort_decel is not None and action.maneuver not in IMMEDIATE_MANEUVERS:
            speed = max(speed, self.states[vid].speed - comfort_decel * interval)
        v.setSpeed(vid, speed)
        self._speed_cmd[vid] = speed
        if action.lane_change:
            state = self.states[vid]
            if not state.road or state.road.startswith(":"):  # junction, or teleporting
                return
            target = state.lane_index + action.lane_change
            if 0 <= target < self.edge_lanes(state.road):
                v.changeLane(vid, target, LANE_CHANGE_DURATION)
                self._lane_cmd[vid] = (target, self.time + LANE_CHANGE_DURATION)

    # -- state save/reload (counterfactual branches) ------------------------ #

    _CACHED = ("time", "info", "states", "departed", "arrived", "collisions", "teleported", "_braking",
               "_speed_cmd", "_lane_cmd")

    def save_state(self, path: Path) -> None:
        self.conn.simulation.saveState(str(path))

    def python_state(self) -> dict:
        """The per-step caches of this wrapper (the vehicle snapshots are never mutated: shallow copies)."""
        return {name: copy.copy(getattr(self, name)) for name in self._CACHED}

    def fork(self, path: Path, cached: dict, agent_modes: dict[str, tuple[int, int]], label: str) -> SumoEnv:
        """A new SUMO instance started from the state saved in ``path`` (with the caches of :meth:`python_state`).

        Loading the state at startup restores the random number generators too (``loadState``
        over TraCI does not), so a fork continues exactly as the original would.  SUMO does not
        save the TraCI side: subscriptions, speed and lane-change modes and the speed/lane commands
        in force are applied again.
        """
        env = SumoEnv(self.sumocfg, self.step_length, self.seed, self.time_to_teleport, False, label)
        env.initial_state = Path(path)
        env._lane_cache, env._edge_lanes = self._lane_cache, self._edge_lanes
        env.start()
        for name, value in cached.items():
            setattr(env, name, copy.copy(value))
        conn = env.conn
        alive = set(conn.vehicle.getIDList())
        # subscription order = order of the snapshots, which the sensor model iterates (noise draws)
        for vid in [v for v in env.states if v in alive] + sorted(alive - set(env.states)):
            conn.vehicle.subscribe(vid, _SUBSCRIPTION)
        for vid, modes in agent_modes.items():
            if vid in alive:
                env.configure_vehicle(vid, *modes)
        for vid in env._braking & alive:
            conn.vehicle.setDecel(vid, env.info[vid].emergency_decel)
        for vid, speed in env._speed_cmd.items():
            if vid in alive:
                conn.vehicle.setSpeed(vid, speed)
        for vid, (target, until) in env._lane_cmd.items():
            if vid in alive and until > env.time + 1e-9:
                conn.vehicle.changeLane(vid, target, until - env.time)
        return env
