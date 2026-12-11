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
import websearch  # noqa: E402

FEED = {"product": "Node.js", "version": "26.13.1", "date": "20261111", "is_cve": False,
        "notes": "https://github.com/nodejs/node/releases/tag/v26.13.1"}
CYCLES = [{"cycle": "26", "latest": "26.14.0", "latestReleaseDate": "2026-11-30"},
          {"cycle": "24", "latest": "24.23.0", "latestReleaseDate": "2026-11-30"}]


@pytest.fixture(autouse=True)
def web(monkeypatch):
    """DuckDuckGo answering with the list this returns (empty: no hits);
    `web.search.calls` counts the searches."""
    hits = _Hits()

    def search(q, limit=5, **k):
        search.calls += 1
        return list(hits), None
    search.calls = 0
    monkeypatch.setattr(websearch, "search", search)
    app_1._web_latest.cache_clear()
    hits.search = search
    yield hits
    app_1._web_latest.cache_clear()


class _Hits(list):
    pass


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


# ── DuckDuckGo freshness check (goal: a "latest" headline is confirmed live)

NODE_WEB = [
    {"title": "Node.js — Download Node.js", "body": "Get Node.js v26.15.0 LTS with npm 11.6.2"},
    {"title": "Node.js — Run JavaScript Everywhere", "body": "Download a signed Node.js v26.15.0 tarball."},
    {"title": "Node.js — Node.js 26.14.0 (LTS)", "body": "https://nodejs.org/dist/v26.14.0/node.msi"},
    {"title": "Node.js Releases", "body": "Latest preview is v27.0.0-alpha.0.2.0; Node.js v27.0.0-alpha.0.2.0."},
]


@pytest.fixture
def no_eol(monkeypatch):
    monkeypatch.setattr(live_sources, "_eol_slugs", lambda: frozenset())


def test_web_search_agreement_overrides_a_lagging_headline(no_eol, web):
    web.extend(NODE_WEB)
    rel = app_1._headline_release(_results(FEED), "Latest Node version?")
    # Two hits agree on 26.15.0; the alpha is a preview, not the latest release.
    assert rel["version"] == "26.15.0"
    assert "web search" in rel["source"] and "26.13.1" in rel["source"]
    assert rel["date"] == ""          # the web gave no date, so none is invented


def test_one_hit_is_not_enough_to_override(no_eol, web):
    web.extend(NODE_WEB[2:])         # 26.14.0 once, alpha twice
    assert app_1._headline_release(_results(FEED), "Latest Node version?") is FEED


def test_web_search_never_lowers_the_headline(no_eol, web):
    web.extend([{"title": "Node.js", "body": "Node.js v26.12.0"}] * 3)
    assert app_1._headline_release(_results(FEED), "Latest Node version?") is FEED


def test_a_pre_release_with_a_letter_suffix_is_not_a_release(no_eol, web):
    web.extend([{"title": "Node.js", "body": "Node.js 26.20.0a2 and 26.20.0rc1 are out"}] * 3)
    assert app_1._headline_release(_results(FEED), "Latest Node version?") is FEED


def test_an_unrelated_higher_number_is_not_taken(no_eol, web):
    # A Chromium build quoted on a Node.js page: two majors ahead is not Node.
    web.extend([{"title": "Node.js", "body": "Node.js ships V8 from Chrome 142.0.7444.59"}] * 3)
    assert app_1._headline_release(_results(FEED), "Latest Node version?") is FEED


def test_search_failure_keeps_the_feed_row(no_eol, web, monkeypatch):
    monkeypatch.setattr(websearch, "search", lambda *a, **k: ([], "search failed: Timeout"))
    assert app_1._headline_release(_results(FEED), "Latest Node version?") is FEED


def test_a_named_version_is_not_web_checked(no_eol, web):
    web.extend(NODE_WEB)
    app_1._headline_release(_results(FEED), "When was Node.js 26.13.1 released?")
    assert web.search.calls == 0


def test_no_latest_cue_and_a_recent_row_skips_the_search(no_eol, web, monkeypatch):
    monkeypatch.setattr(app_1, "_clock", lambda: app_1.datetime(2026, 11, 15))
    app_1._headline_release(_results(FEED), "Node.js version?")
    assert web.search.calls == 0


def test_no_latest_cue_but_an_old_row_is_web_checked(no_eol, web, monkeypatch):
    monkeypatch.setattr(app_1, "_clock", lambda: app_1.datetime(2026, 12, 10))
    web.extend(NODE_WEB)
    assert app_1._headline_release(_results(FEED), "Node.js version?")["version"] == "26.15.0"
