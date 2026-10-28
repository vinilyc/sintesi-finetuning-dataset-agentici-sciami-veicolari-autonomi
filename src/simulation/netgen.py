"""Generation of SUMO input files (network, routes, configuration)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

from src.simulation.sumo_env import sumo_binary


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def _element(tag: str, attrs: dict, children: list[str] | None = None, indent: str = "    ") -> str:
    attr = "".join(f" {k}={quoteattr(_fmt(v))}" for k, v in attrs.items() if v is not None)
    if not children:
        return f"{indent}<{tag}{attr}/>"
    inner = "\n".join(children)
    return f"{indent}<{tag}{attr}>\n{inner}\n{indent}</{tag}>"


def write_xml(path: Path, root: str, elements: list[str]) -> Path:
    body = "\n".join(elements)
    path.write_text(f'<?xml version="1.0" encoding="UTF-8"?>\n<{root}>\n{body}\n</{root}>\n', encoding="utf-8")
    return path


def build_network(
    workdir: Path,
    nodes: list[dict],
    edges: list[dict],
    connections: list[dict] | None = None,
    name: str = "scenario",
) -> Path:
    """Write plain-XML node/edge/connection files and run ``netconvert``."""
    workdir.mkdir(parents=True, exist_ok=True)
    nod = write_xml(workdir / f"{name}.nod.xml", "nodes", [_element("node", n) for n in nodes])
    edg = write_xml(workdir / f"{name}.edg.xml", "edges", [_element("edge", e) for e in edges])
    net = workdir / f"{name}.net.xml"
    cmd = [sumo_binary("netconvert"), "-n", str(nod), "-e", str(edg), "-o", str(net),
           "--no-turnarounds", "true", "--no-warnings", "true"]
    if connections:
        con = write_xml(workdir / f"{name}.con.xml", "connections", [_element("connection", c) for c in connections])
        cmd += ["-x", str(con)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"netconvert failed:\n{result.stderr}")
    return net


@dataclass
class VehicleSpec:
    id: str
    type: str
    route: str
    depart: float
    depart_lane: str | int = "best"
    depart_pos: str | float = "base"
    depart_speed: str | float = "max"
    params: dict = field(default_factory=dict)


def write_routes(path: Path, vtypes: list[dict], routes: dict[str, list[str]], vehicles: list[VehicleSpec]) -> Path:
    elements = [_element("vType", t) for t in vtypes]
    elements += [_element("route", {"id": rid, "edges": " ".join(e)}) for rid, e in routes.items()]
    for v in sorted(vehicles, key=lambda v: (v.depart, v.id)):
        params = [_element("param", {"key": k, "value": val}, indent="        ") for k, val in v.params.items()]
        elements.append(
            _element(
                "vehicle",
                {
                    "id": v.id,
                    "type": v.type,
                    "route": v.route,
                    "depart": round(v.depart, 2),
                    "departLane": v.depart_lane,
                    "departPos": v.depart_pos,
                    "departSpeed": v.depart_speed,
                },
                params,
            )
        )
    return write_xml(path, "routes", elements)


def write_sumocfg(path: Path, net: Path, routes: Path, end: float) -> Path:
    elements = [
        _element("input", {}, [
            _element("net-file", {"value": net.name}, indent="        "),
            _element("route-files", {"value": routes.name}, indent="        "),
        ]),
        _element("time", {}, [
            _element("begin", {"value": 0}, indent="        "),
            _element("end", {"value": end}, indent="        "),
        ]),
    ]
    return write_xml(path, "configuration", elements)
