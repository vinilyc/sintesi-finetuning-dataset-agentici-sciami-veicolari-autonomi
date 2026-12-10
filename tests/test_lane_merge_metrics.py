"""Traffic-flow metrics of the lane merge with a vehicle off the network (no SUMO needed)."""

from types import SimpleNamespace

from src.simulation.scenarios import create_scenario, load_config
from src.simulation.sumo_env import Snapshot

INVALID = -1073741824.0  # TraCI's INVALID_DOUBLE_VALUE: the speed of a vehicle that is teleporting


def _snap(speed: float, lane: str, road: str) -> Snapshot:
    return Snapshot(x=0.0, y=0.0, speed=speed, accel=0.0, angle=0.0, road=road, lane=lane, lane_index=0,
                    lane_pos=0.0)


def _env(states: dict) -> SimpleNamespace:
    return SimpleNamespace(departed=[], teleported=[], collisions=[], states=states,
                           lane_speed=lambda lane: 30.0)


def test_teleporting_vehicles_do_not_enter_the_flow_metrics():
    scenario = create_scenario(load_config("lane_merge"), 7)
    on_road = {"ag_main_1": _snap(20.0, "main_in_0", "main_in"), "ag_main_2": _snap(10.0, "main_in_1", "main_in")}
    scenario.collect(SimpleNamespace(env=_env(on_road)))
    scenario.collect(SimpleNamespace(env=_env({**on_road, "ag_main_3": _snap(INVALID, "", "")})))
    m = scenario.metrics()
    assert m["mean_speed_ms"] == 15.0
    assert m["mainline_mean_speed_ms"] == 15.0
    assert m["stopped_vehicle_time_s"] == 0.0
    assert m["time_loss_s"] > 0.0
