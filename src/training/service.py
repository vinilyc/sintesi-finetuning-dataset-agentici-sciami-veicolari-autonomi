"""The decision model as a network service: the model on the GPU server, the simulation (and sumo-gui) elsewhere.

A closed-loop episode sends one request per decision batch (all the agents deciding at a simulation step), so a
remote model costs one network round trip per batch (~44 ms over Tailscale between the PC and the server, against
1-3 s of generation), while driving SUMO remotely would cost one per TraCI command (~25 per 0.1 s step).

Server (GPU machine):  ``ModelServer(model, host, port).serve_forever()`` (``scripts/serve_model.py``)
Client (simulation):   ``RemoteModel(url).complete`` in place of ``DecisionModel.complete``

Protocol: ``POST /complete`` with ``{"conversations": [[{"role", "content"}, ...], ...]}`` -> ``{"answers": [...]}``
(``null`` where the prompt does not fit, as ``DecisionModel.complete``); ``GET /info`` -> the model description.
The server answers one request at a time (one GPU, one static cache).  It has no authentication: bind it to a
private address (the Tailscale one), never to a public interface.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

Complete = Callable[[list[list[dict[str, str]]]], list[str | None]]
MAX_BODY = 64 * 1024 * 1024  # [bytes] a request of 64 congested prompts is ~1 MB


class ModelServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, complete: Complete, host: str, port: int, info: dict[str, Any] | None = None,
                 log: Callable[[str], None] = print) -> None:
        super().__init__((host, port), _Handler)
        self.complete = complete
        self.info = {**(info or {}), "protocol": 1}
        self.log = log
        self.lock = threading.Lock()  # one batch at a time on the GPU
        self.requests = 0


class _Handler(BaseHTTPRequestHandler):
    server: ModelServer

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path != "/info":
            self._send(404, {"error": "unknown path"})
            return
        self._send(200, {**self.server.info, "requests": self.server.requests})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        if self.path != "/complete":
            self._send(404, {"error": "unknown path"})
            return
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0 or length > MAX_BODY:
            self._send(413, {"error": f"body of {length} bytes"})
            return
        try:
            conversations = json.loads(self.rfile.read(length))["conversations"]
            if not isinstance(conversations, list):
                raise ValueError("conversations must be a list")
        except (ValueError, KeyError, TypeError) as exc:
            self._send(400, {"error": str(exc)})
            return
        start = time.perf_counter()
        with self.server.lock:
            answers = self.server.complete(conversations)
            self.server.requests += 1
        self.server.log(f"{self.client_address[0]}: {len(conversations)} conversation(s) in "
                        f"{time.perf_counter() - start:.1f} s")
        self._send(200, {"answers": answers})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the per-request line is logged above
        pass


class RemoteModel:
    """Client with the interface of ``DecisionModel`` used by the closed loop (``complete``, ``close``, ``name``)."""

    def __init__(self, url: str, timeout: float = 900.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout  # a batch of a congested intersection can take minutes on a shared GPU
        self.info = self._call("GET", "/info")
        self.name = f"{self.info.get('adapter') or self.info.get('base')} @ {self.url}"

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())

    def complete(self, conversations: list[list[dict[str, str]]]) -> list[str | None]:
        if not conversations:
            return []
        answers = self._call("POST", "/complete", {"conversations": conversations})["answers"]
        if len(answers) != len(conversations):
            raise RuntimeError(f"{len(answers)} answers for {len(conversations)} conversations from {self.url}")
        return answers

    def close(self) -> None:  # the model stays loaded on the server for the next episode
        pass
