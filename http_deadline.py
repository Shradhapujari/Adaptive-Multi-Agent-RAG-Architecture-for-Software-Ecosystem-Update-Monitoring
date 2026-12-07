"""A wall-clock ceiling on every `requests` call in the process.

`requests.get(url, timeout=15)` bounds each socket read, not the request. A
server that answers a byte at a time resets that timer on every byte, so the
fetch never ends: on 2026-12-03 a console question sat over 15 minutes in an
SSL read against releasetrain.io at near-zero CPU. The live fetchers are spread
over app_1, multiagent_rag_v3, live_sources, vendor and yesno, all calling
`requests.get` directly, so the one place they all pass through is
`HTTPAdapter.send`. Importing this module wraps it: the request, body included,
runs in a worker thread, and if it is not done in `DEADLINE` seconds the caller
gets `requests.ReadTimeout` -- which every fetcher already turns into "source
unreachable, no documents".

Tests that stub `requests.get` never reach the adapter and are unaffected.
"""
from __future__ import annotations

import os
import threading

import requests
from requests.adapters import HTTPAdapter

# Above the slowest healthy source: releasetrain's by-subreddit page takes
# 35-65 s and is read with a 90 s per-read timeout.
DEADLINE = float(os.environ.get("MARAG_HTTP_DEADLINE", "120"))

_send = getattr(HTTPAdapter.send, "_unbounded", HTTPAdapter.send)


def _send_with_deadline(self, request, stream=False, **kw):
    box = {}

    def run():
        try:
            r = _send(self, request, stream=stream, **kw)
            if not stream:
                r.content              # the body is where a drip-feed stalls
            box["r"] = r
        except BaseException as e:     # noqa: BLE001 -- re-raised in the caller
            box["e"] = e

    # ponytail: an abandoned worker stays blocked until the server ends the
    # drip or goes quiet for one per-read timeout; close its socket from here
    # if leaked threads ever show up.
    t = threading.Thread(target=run, daemon=True, name="http-deadline")
    t.start()
    t.join(DEADLINE)
    if t.is_alive():
        raise requests.ReadTimeout(
            f"no complete response within {DEADLINE:g} s", request=request)
    if "e" in box:
        raise box["e"]
    return box["r"]


_send_with_deadline._unbounded = _send
HTTPAdapter.send = _send_with_deadline
