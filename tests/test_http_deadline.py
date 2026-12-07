"""A live fetch has a wall-clock ceiling, not only a per-read one.

2026-12-03: `app_1.ask("What broke in September?", checks={"web_search": True})`
sat over 15 minutes at near-zero CPU, parked in `_ssl__SSLSocket_read -> poll`
on one connection to releasetrain.io. CPython's ssl only polls when the socket
has a timeout, so the fetch *had* one -- requests' `timeout=` is per read, and a
server that sends a byte now and then resets it on every byte. These servers
are local, so the offline guard lets them through.
"""
import socket
import threading
import time

import pytest
import requests

import http_deadline


def _serve(handler):
    """A one-connection local HTTP server running `handler(conn)`; its URL."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def run():
        conn, _ = srv.accept()
        conn.recv(65536)
        try:
            handler(conn)
        except OSError:
            pass                       # the client gave up, which is the point
        finally:
            conn.close()
            srv.close()

    threading.Thread(target=run, daemon=True).start()
    return f"http://127.0.0.1:{srv.getsockname()[1]}/"


def _drip(conn):
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
    for _ in range(1000):
        conn.sendall(b"x")
        time.sleep(0.1)                # well inside any per-read timeout


def _silent(conn):
    time.sleep(30)


def _ok(conn):
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")


def _get_bounded(url, **kw):
    """requests.get in a thread the test can stop waiting on: a regression
    fails here in seconds instead of hanging the suite."""
    box = {}

    def run():
        try:
            box["r"] = requests.get(url, **kw)
        except Exception as e:  # noqa: BLE001
            box["e"] = e

    t0 = time.monotonic()
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(8)
    assert not t.is_alive(), "fetch still running after 8 s: no wall-clock ceiling"
    return box, time.monotonic() - t0


@pytest.fixture(autouse=True)
def short_deadline(monkeypatch):
    monkeypatch.setattr(http_deadline, "DEADLINE", 1.0)


def test_a_dripping_server_cannot_hold_the_fetch_open():
    box, secs = _get_bounded(_serve(_drip), timeout=5)
    assert isinstance(box.get("e"), requests.Timeout)
    assert secs < 3


def test_a_silent_server_is_bounded_even_without_a_timeout():
    box, secs = _get_bounded(_serve(_silent))
    assert isinstance(box.get("e"), requests.Timeout)
    assert secs < 3


def test_a_prompt_response_is_untouched():
    box, _ = _get_bounded(_serve(_ok), timeout=5)
    assert box["r"].status_code == 200 and box["r"].text == "ok"
