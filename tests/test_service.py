"""The decision model as a network service (src/training/service.py): same answers as a local call."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from src.training.service import ModelServer, RemoteModel


def fake_complete(conversations):
    return [None if "too long" in c[-1]["content"] else f"echo {c[-1]['content']}" for c in conversations]


@pytest.fixture
def server():
    s = ModelServer(fake_complete, "127.0.0.1", 0, {"base": "tiny", "format": "cot"}, log=lambda m: None)
    thread = threading.Thread(target=s.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()
    s.server_close()


def test_remote_answers_equal_local(server):
    model = RemoteModel(server)
    convs = [[{"role": "system", "content": "s"}, {"role": "user", "content": f"q{i}"}] for i in range(5)]
    convs.append([{"role": "user", "content": "too long"}])
    assert model.complete(convs) == fake_complete(convs)
    assert model.complete([]) == []
    assert model.info["format"] == "cot" and model.info["requests"] == 0


def test_bad_requests_are_rejected(server):
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(urllib.request.Request(server + "/complete", data=b'{"x": 1}', method="POST"))
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(server + "/nothing")
    assert err.value.code == 404


def test_requests_are_served_one_at_a_time(server):
    model = RemoteModel(server)
    convs = [[{"role": "user", "content": "q"}]]
    threads = [threading.Thread(target=model.complete, args=(convs,)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert json.loads(urllib.request.urlopen(server + "/info").read())["requests"] == 8
