"""The version headline is checked against a second source before it is shown.

"Latest Node.js version?" answered v26.13.1 on 2026-12-08: the release feed's
newest stable row was 10 Nov, and v26.14.0 had shipped on 30 Nov. The feed was
the only source the headline read, so a feed that lags was a wrong answer with
a citation. endoflife.date lists the newest release per product; when it has a
newer one, dated after the feed's, that is the headline and the source line
says what the feed still lists."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("streamlit")

import app_1  # noqa: E402
import live_sources  # noqa: E402

FEED = {"product": "Node.js", "version": "26.13.1", "date": "20261111", "is_cve": False,
        "notes": "https://github.com/nodejs/node/releases/tag/v26.13.1"}
CYCLES = [{"cycle": "26", "latest": "26.14.0", "latestReleaseDate": "2026-11-30"},
          {"cycle": "24", "latest": "24.23.0", "latestReleaseDate": "2026-11-30"}]


def _results(*rows):
    return {"grounding": SimpleNamespace(vendor_names=["node.js"]), "releases": list(rows)}


@pytest.fixture
def eol(monkeypatch):
    """endoflife.date answering with `cycles`; returns the list to edit."""
    cycles = [dict(c) for c in CYCLES]

    class _Resp:
        def json(self):
            return cycles
    monkeypatch.setattr(live_sources, "_eol_slugs", lambda: frozenset({"nodejs"}))
    monkeypatch.setattr(app_1.requests, "get", lambda *a, **k: _Resp())
    app_1._eol_latest.cache_clear()
    yield cycles
    app_1._eol_latest.cache_clear()


def test_a_newer_release_on_the_second_source_replaces_the_lagging_feed_row(eol):
    rel = app_1._headline_release(_results(FEED), "Latest Node.js version?")
    assert (rel["version"], rel["date"]) == ("26.14.0", "20261130")
    # The reader is told the feed was behind, and by how much.
    assert "endoflife.date" in rel["source"] and "26.13.1" in rel["source"]
    assert rel["url"] == "https://endoflife.date/nodejs"


def test_feed_row_stands_when_the_second_source_is_not_ahead(eol):
    eol[0].update(latest="26.13.1", latestReleaseDate="2026-11-10")
    assert app_1._headline_release(_results(FEED), "Latest Node.js version?") is FEED


def test_a_higher_number_that_is_not_a_later_release_is_not_trusted(eol):
    # Another numbering scheme, not a newer build: the date has to be later too.
    eol[0].update(latest="2026.1", latestReleaseDate="2026-11-01")
    assert app_1._headline_release(_results(FEED), "Latest Node.js version?") is FEED


def test_a_version_named_in_the_question_keeps_its_feed_row(eol):
    rel = app_1._headline_release(_results(FEED), "When was Node.js 26.13.1 released?")
    assert rel is FEED


def test_second_source_unreachable_falls_back_to_the_feed(eol, monkeypatch):
    monkeypatch.setattr(app_1.requests, "get", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert app_1._headline_release(_results(FEED), "Latest Node.js version?") is FEED


def test_product_the_second_source_does_not_list_is_left_alone(eol, monkeypatch):
    monkeypatch.setattr(live_sources, "_eol_slugs", lambda: frozenset())
    assert app_1._headline_release(_results(FEED), "Latest Node.js version?") is FEED
