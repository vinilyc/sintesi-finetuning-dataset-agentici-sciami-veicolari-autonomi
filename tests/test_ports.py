"""TraCI ports: disjoint sets per process, so parallel workers never start SUMO on the same port."""

from __future__ import annotations

import multiprocessing
import socket
from concurrent.futures import ProcessPoolExecutor

import pytest

from src.simulation import ports


def _claim(_: int) -> tuple[int, int]:
    return ports.slot(), ports.free_port()


def test_pool_workers_get_distinct_slots_and_ports():
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=context, initializer=ports.worker_slot_initializer,
                             initargs=(context.Value("i", 0),)) as pool:
        claims = list(pool.map(_claim, range(8)))
    for s, port in claims:
        assert s < ports.POOL_SLOTS and port in ports.slot_ports(s)
    slots = {s for s, _ in claims}
    assert len(slots) <= 4 and len({p for _, p in claims}) == len(claims)  # never the same port twice
    sets = [set(ports.slot_ports(s)) for s in slots]
    assert all(a.isdisjoint(b) for i, a in enumerate(sets) for b in sets[i + 1:])


def test_slots_partition_the_range():
    assert ports.POOL_SLOTS <= ports.slot() < ports.N_SLOTS  # outside a pool
    union = set().union(*(ports.slot_ports(s) for s in range(ports.N_SLOTS)))
    assert union == set(range(ports.PORT_MIN, ports.PORT_MAX))
    assert all(len(ports.slot_ports(s)) == ports.PORTS_PER_SLOT for s in range(ports.N_SLOTS))


def test_free_port_skips_a_busy_port_and_moves_on():
    own = ports.slot_ports(ports.slot())
    first = ports.free_port()
    nxt = own[(own.index(first) + 1) % len(own)]
    with socket.socket() as busy:
        try:
            busy.bind(("", nxt))
        except OSError:
            pytest.skip(f"port {nxt} not bindable on this machine")
        busy.listen()
        seen = [ports.free_port() for _ in range(5)]
    assert nxt not in seen and first not in seen  # the busy one is skipped, the last one not reused at once


def _run_short_episode(seed: int) -> int:
    import tempfile
    from pathlib import Path

    from src.simulation.runner import Episode
    from src.simulation.scenarios import create_scenario, load_config

    config = load_config("lane_merge")
    with tempfile.TemporaryDirectory() as tmp:
        ep = Episode(create_scenario(config, seed, ()), Path(tmp))
        ep.start()
        for _ in range(10):
            ep.advance()
        ep.finish(write=False)
    return seed


@pytest.mark.sumo
def test_parallel_sumo_starts_without_waiting(capfd):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(6, mp_context=context, initializer=ports.worker_slot_initializer,
                             initargs=(context.Value("i", 0),)) as pool:
        assert sorted(pool.map(_run_short_episode, range(12))) == list(range(12))
    assert "Retrying" not in capfd.readouterr().out  # traci.start's one-second polling is gone
