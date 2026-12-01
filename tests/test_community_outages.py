"""The shared Reddit fetchers feed the console's community pool. A dead one
used to return [] like a quiet subreddit, so fewer problem reports reached
`decide` and a `hold` could read `safe` (E3: up to 32 newly safe under a
silent community outage, 2026-11-26). They now report the outage."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import multiagent_rag_v3 as marag  # noqa: E402


class _Resp:
    def __init__(self, status):
        self.status_code = status

    def json(self):
        return {"data": []}


def _dead(*a, **k):
    raise TimeoutError("read timed out")


@pytest.mark.parametrize("fetch,feed", [
    (lambda o: marag.fetch_vendor_reddit("ubuntu", query="update", outages=o), "Vendor Reddit"),
    (lambda o: marag.fetch_live_reddit("ubuntu update", outages=o), "Live Reddit"),
    (lambda o: marag.fetch_live_cve("ubuntu update", outages=o), "Reddit CVE"),
])
@pytest.mark.parametrize("get", [_dead, lambda *a, **k: _Resp(503)], ids=["timeout", "http503"])
def test_a_dead_reddit_feed_is_an_outage(monkeypatch, fetch, feed, get):
    import requests
    monkeypatch.setattr(requests, "get", get)
    outages = []
    assert fetch(outages) == []
    assert [name for name, _ in outages] == [feed]


def test_an_empty_answer_is_not_an_outage(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(200))
    outages = []
    assert marag.fetch_vendor_reddit("ubuntu", query="update", outages=outages) == []
    assert outages == []


def test_gather_sources_reports_a_dead_vendor_subreddit(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", _dead)
    monkeypatch.setattr(marag, "_kev_catalog", lambda bucket: [])
    src = marag.gather_sources("Is Ubuntu 24.04 safe to update?", vendors=["ubuntu"])
    assert "Vendor Reddit" in {name for name, _ in src["outages"]}


def test_the_console_reads_them_as_an_unread_community_feed():
    app_1 = pytest.importorskip("app_1")
    for feed in ("Vendor Reddit", "Live Reddit", "Reddit CVE"):
        assert app_1._unchecked([{"agent": feed}]) == {"community"}


def test_the_vendor_subreddit_gets_longer_than_the_api_takes(monkeypatch):
    # releasetrain's by-subreddit endpoint at limit=200 took 35-65 s on
    # 2026-11-30 (ubuntu 35, linux 52, debian 65); at 15 s every Linux
    # question reported a dead community feed and could not answer safe.
    import requests
    seen = {}
    monkeypatch.setattr(requests, "get", lambda *a, **k: seen.update(k) or _Resp(200))
    marag.fetch_vendor_reddit("linux", query="update", outages=[])
    assert seen["params"]["limit"] == 200 and seen["timeout"] >= 80
