"""SUMO-CARLA co-simulation: the scenarios of the project rendered in 3D by CARLA.

SUMO stays the simulator of the traffic and of the agents (sensors, V2V, policies or
learned model, exactly as without CARLA); CARLA mirrors every vehicle in 3D:

1. the SUMO network of the episode is exported to OpenDRIVE (``netconvert``), from which CARLA
   builds a world (OpenDRIVE standalone mode): same roads, same coordinates;
2. the official bridge of CARLA (``Co-Simulation/Sumo``) runs in a child process as the second
   TraCI client and spawns/moves a CARLA actor per SUMO vehicle, while the spectator camera looks
   at a point of interest or follows a vehicle (``src/simulation/carla_bridge.py``).

The child process uses its own interpreter (``carla.python`` in ``configs/paths.yaml``): the
``carla`` client must match the server version (0.9.15, published only up to Python 3.10), while
the project runs on Python 3.12. The CARLA server must be running (``CarlaUE4.exe``); its GPU
memory comes on top of the model's.
"""

from __future__ import annotations

import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from src.simulation.sumo_env import sumo_binary
from src.utils.config import PROJECT_ROOT, load_paths

BRIDGE = Path(__file__).with_name("carla_bridge.py")

# What the CARLA camera shows: follow a vehicle (id prefix) or look at a fixed SUMO point.
CAMERA = {
    "lane_merge": {"follow": "ag_ramp"},
    "unsignalized_intersection": {"focus": (200.0, 200.0)},
    "adaptive_convoy": {"follow": "ag_pl_0"},
}


def net_file(sumocfg: Path) -> Path:
    tag = ET.parse(sumocfg).getroot().find(".//net-file")
    return sumocfg.parent / tag.get("value")


def export_opendrive(net: Path) -> Path:
    xodr = net.with_suffix(".xodr")
    subprocess.run([sumo_binary("netconvert"), "-s", str(net), "--opendrive-output", str(xodr)],
                   check=True, capture_output=True)
    return xodr


def bridge_config(sumocfg: Path) -> Path:
    """Copy of the episode config whose net has no offset: OpenDRIVE and SUMO share the same coordinates."""
    net = net_file(sumocfg)
    text = re.sub(r'netOffset="[^"]*"', 'netOffset="0.00,0.00"', net.read_text(encoding="utf-8"), count=1)
    bridge_net = net.with_name("bridge.net.xml")
    bridge_net.write_text(text, encoding="utf-8")
    cfg = sumocfg.with_name("bridge.sumocfg")
    cfg.write_text(f'<configuration><input><net-file value="{bridge_net.name}"/></input></configuration>\n',
                   encoding="utf-8")
    return cfg


class CarlaCoSimulation:
    def __init__(self, carla_host: str = "127.0.0.1", carla_port: int = 2000, sumo_port: int = 8813,
                 step_length: float = 0.1, focus: tuple[float, float] | None = None, follow: str | None = None,
                 log: Path | None = None) -> None:
        """``focus``: SUMO point the fixed camera looks at; ``follow``: id prefix of the vehicle to follow."""
        self.carla_host, self.carla_port = carla_host, carla_port
        self.sumo_port = sumo_port
        self.step_length = step_length
        self.focus, self.follow = focus, follow
        self.log = log
        self._proc: subprocess.Popen | None = None
        self._stop: Path | None = None

    # -- CoSimulation protocol ---------------------------------------------- #

    def attach(self, sumocfg: Path) -> None:
        carla = load_paths()["carla"]
        cmd = [str(PROJECT_ROOT / carla["python"]), str(BRIDGE),
               str(bridge_config(sumocfg)), str(export_opendrive(net_file(sumocfg))),
               "--bridge-dir", str(Path(carla["root"]) / "Co-Simulation" / "Sumo"),
               "--carla-host", self.carla_host, "--carla-port", str(self.carla_port),
               "--sumo-port", str(self.sumo_port), "--step-length", str(self.step_length),
               "--stop-file", str(self._stop_file(sumocfg))]
        if self.focus is not None:
            cmd += ["--focus", *map(str, self.focus)]
        if self.follow is not None:
            cmd += ["--follow", self.follow]
        out = open(self.log, "w", encoding="utf-8") if self.log else subprocess.DEVNULL
        self._proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)

    def detach(self) -> None:
        if self._proc is not None:
            self._stop.touch()  # the bridge leaves at its next step, restoring CARLA and removing its actors
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
            self._proc = None

    def _stop_file(self, sumocfg: Path) -> Path:
        self._stop = sumocfg.with_name("carla.stop")
        self._stop.unlink(missing_ok=True)
        return self._stop
