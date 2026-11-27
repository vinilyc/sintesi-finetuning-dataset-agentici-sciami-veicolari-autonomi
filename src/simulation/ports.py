"""TraCI ports for SUMO servers started by parallel processes.

``traci.start`` asks the OS for a free port, closes the probe socket and only then launches SUMO:
two processes doing it at the same time can receive the same port.  Here every process draws
from its own set of ports instead: the ports ``p`` with ``(p - PORT_MIN) % N_SLOTS == slot``.
The sets are disjoint and interleaved over the whole range, so a block of ports reserved by the
OS (Windows reserves blocks of 100 for Hyper-V/WSL) costs each process at most a port or two.
The workers of a pool take a slot each from a shared counter (``worker_slot_initializer``); a
process outside a pool falls back to a slot derived from its pid, in a separate part of the slots.
A port is handed out only if it can be bound right now.
"""

from __future__ import annotations

import os
import socket
from typing import Any

# Below the Linux ephemeral range (32768-60999) used by outgoing sockets such as our TraCI clients.
PORT_MIN = 10000
PORT_MAX = 30000
N_SLOTS = 400  # 50 ports per process
POOL_SLOTS = 64  # slots 0-63 for pool workers, the rest for processes outside a pool
PORTS_PER_SLOT = (PORT_MAX - PORT_MIN) // N_SLOTS

_slot: int | None = None
_cursor = 0


def worker_slot_initializer(counter: Any) -> None:
    """``ProcessPoolExecutor`` initializer: claim the next slot from ``counter`` (a shared ``Value('i')``)."""
    global _slot
    with counter.get_lock():
        _slot = counter.value % POOL_SLOTS
        counter.value += 1


def slot() -> int:
    if _slot is not None:
        return _slot
    return POOL_SLOTS + os.getpid() % (N_SLOTS - POOL_SLOTS)


def slot_ports(s: int) -> range:
    return range(PORT_MIN + s, PORT_MAX, N_SLOTS)


def free_port() -> int:
    """A port of this process's set that is free right now.  Successive calls move on through the
    set, so a port just released by a closed SUMO (possibly in TIME_WAIT) is not reused at once."""
    global _cursor
    candidates = slot_ports(slot())
    for i in range(len(candidates)):
        k = (_cursor + i) % len(candidates)
        if _bindable(candidates[k]):
            _cursor = (k + 1) % len(candidates)
            return candidates[k]
    raise OSError(f"no free TraCI port among {candidates}")


def _bindable(port: int) -> bool:
    # No SO_REUSEADDR: on Windows it would let us bind a port another socket is listening on.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True
