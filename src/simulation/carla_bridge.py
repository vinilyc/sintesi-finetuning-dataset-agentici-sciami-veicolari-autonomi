"""CARLA side of the co-simulation, run by :class:`src.simulation.cosim.CarlaCoSimulation` in a child process.

It runs with the Python of ``.venv-carla`` (``carla.python`` in ``configs/paths.yaml``), whose
``carla`` client matches the server (0.9.15, Python <= 3.10), so it imports nothing of the project:

1. waits for the CARLA server and builds the world from the OpenDRIVE export of the SUMO net;
2. joins SUMO as the second TraCI client through the official bridge (``SimulationSynchronization``
   of ``Co-Simulation/Sumo/run_synchronization.py``), which mirrors every SUMO vehicle in CARLA;
3. moves the spectator camera: fixed on a point of interest or chasing a vehicle.

It ends, removing its actors, when the main process creates the stop file (after leaving SUMO).
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from pathlib import Path


def wait_for_server(carla, host: str, port: int, timeout: float) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            client = carla.Client(host, port)
            client.set_timeout(10.0)
            client.get_server_version()
            return
        except RuntimeError:
            if time.time() > deadline:
                raise
            time.sleep(2.0)


def build_world(carla, client, xodr: Path):
    params = carla.OpendriveGenerationParameters(
        vertex_distance=2.0, max_road_length=50.0, wall_height=0.0, additional_width=0.6,
        smooth_junctions=True, enable_mesh_visibility=True)
    return client.generate_opendrive_world(xodr.read_text(encoding="utf-8"), params)


def look_at(carla, world, x: float, y: float, height: float = 70.0, pitch: float = -55.0, yaw: float = 90.0) -> None:
    """Fixed camera looking at the SUMO point (x, y) (CARLA is left-handed: y flipped)."""
    back = height / math.tan(math.radians(-pitch))
    location = carla.Location(x - back * math.cos(math.radians(yaw)), -y - back * math.sin(math.radians(yaw)), height)
    world.get_spectator().set_transform(carla.Transform(location, carla.Rotation(pitch=pitch, yaw=yaw)))


def chase(carla, world, actor) -> None:
    """Camera 25 m behind and 10 m above the actor."""
    t = actor.get_transform()
    yaw = t.rotation.yaw
    dx, dy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    location = carla.Location(t.location.x - 25 * dx, t.location.y - 25 * dy, t.location.z + 10.0)
    world.get_spectator().set_transform(carla.Transform(location, carla.Rotation(pitch=-18.0, yaw=yaw)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sumocfg", type=Path, help="SUMO config whose net has no offset (cosim.bridge_config)")
    parser.add_argument("xodr", type=Path, help="OpenDRIVE export of the net")
    parser.add_argument("--bridge-dir", type=Path, required=True, help="CARLA Co-Simulation/Sumo directory")
    parser.add_argument("--carla-host", default="127.0.0.1")
    parser.add_argument("--carla-port", type=int, default=2000)
    parser.add_argument("--sumo-host", default="127.0.0.1")
    parser.add_argument("--sumo-port", type=int, default=8813)
    parser.add_argument("--step-length", type=float, default=0.1)
    parser.add_argument("--focus", type=float, nargs=2, metavar=("X", "Y"), help="SUMO point the camera looks at")
    parser.add_argument("--follow", help="id prefix of the SUMO vehicle the camera chases")
    parser.add_argument("--stop-file", type=Path, required=True, help="created by the main process when it is done")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds to wait for the CARLA server")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)

    import carla

    sys.path.append(str(args.bridge_dir))
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
    from run_synchronization import SimulationSynchronization
    from sumo_integration.carla_simulation import CarlaSimulation
    from sumo_integration.sumo_simulation import SumoSimulation
    import sumolib
    import traci

    traci.sumolib = sumolib  # the 0.9.15 bridge reads the net through traci.sumolib, gone in recent SUMO

    wait_for_server(carla, args.carla_host, args.carla_port, args.timeout)
    client = carla.Client(args.carla_host, args.carla_port)
    client.set_timeout(120.0)
    world = build_world(carla, client, args.xodr)
    logging.info("world built from %s", args.xodr.name)
    if args.focus:
        look_at(carla, world, *args.focus)

    sync = SimulationSynchronization(
        SumoSimulation(str(args.sumocfg), args.step_length, args.sumo_host, args.sumo_port, client_order=2),
        CarlaSimulation(args.carla_host, args.carla_port, args.step_length),
        sync_vehicle_color=True)
    target = None
    try:
        while not args.stop_file.exists():
            sync.tick()
            if args.follow:
                ids = sync.sumo2carla_ids
                if target not in ids:
                    target = next((v for v in sorted(ids) if v.startswith(args.follow)), None)
                actor = sync.carla.get_actor(ids[target]) if target is not None else None
                if actor is not None:
                    chase(carla, sync.carla.world, actor)
    except traci.exceptions.FatalTraCIError:
        logging.info("SUMO closed")
    finally:
        try:
            sync.close()  # back to asynchronous mode, actors destroyed; closing TraCI may fail once SUMO is gone
        except (traci.exceptions.TraCIException, traci.exceptions.FatalTraCIError):
            pass


if __name__ == "__main__":
    main()
