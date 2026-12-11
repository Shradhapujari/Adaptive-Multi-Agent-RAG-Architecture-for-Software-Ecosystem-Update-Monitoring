"""websearch.search: one retry, and a failed search is an error, not 0 results.

DuckDuckGo throttles: the same query came back empty on one try and with five
hits on the next (2026-11-19). Before this, a blocked search and a genuine miss
both read "0 results" on screen.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

import websearch  # noqa: E402


@pytest.fixture(autouse=True)
def _backend(monkeypatch):
    """_ddg is stubbed below; without this, a host lacking the ddgs package
    returns "no backend" before the stub is ever called."""
    monkeypatch.setattr(websearch, "available", lambda: True)


def _no_sleep(monkeypatch):
    monkeypatch.setattr(websearch, "_sleep", lambda s: None)


def test_retries_once_after_exception(monkeypatch):
    calls = []

    def boom_then_ok(q, limit, timelimit, news):
        calls.append(q)
        if len(calls) == 1:
            raise RuntimeError("ratelimit")
        return [{"title": "t", "body": "b", "href": "https://x.org"}]

    monkeypatch.setattr(websearch, "_ddg", boom_then_ok)
    _no_sleep(monkeypatch)
    hits, err = websearch.search("q")
    assert len(calls) == 2 and err is None and len(hits) == 1


def test_two_failures_report_error_not_empty(monkeypatch):
    def boom(*a):
        raise RuntimeError("ratelimit")

    monkeypatch.setattr(websearch, "_ddg", boom)
    _no_sleep(monkeypatch)
    assert websearch.search("q") == ([], "search failed: RuntimeError")


def test_an_empty_result_is_a_real_miss_and_not_retried(monkeypatch):
    """Throttling raised (the old code swallowed it into []); a plain empty
    result is the web having nothing, and retrying it cost 2 s per miss."""
    calls, slept = [], []
    monkeypatch.setattr(websearch, "_ddg", lambda *a: calls.append(1) or [])
    monkeypatch.setattr(websearch, "_sleep", slept.append)
    assert websearch.search("q") == ([], None)
    assert len(calls) == 1 and slept == []


def test_news_and_timelimit_are_passed_through(monkeypatch):
    seen = {}
    monkeypatch.setattr(websearch, "_ddg",
                        lambda q, l, t, n: seen.update(t=t, n=n) or [{"title": "x"}])
    websearch.search("q", timelimit="m", news=True)
    assert seen == {"t": "m", "n": True}


def test_no_backend_is_reported(monkeypatch):
    monkeypatch.setattr(websearch, "available", lambda: False)
    assert websearch.search("q") == ([], "no backend")


def test_fallback_meta_carries_the_error(monkeypatch):
    monkeypatch.setattr(websearch, "available", lambda: True)
    monkeypatch.setattr(websearch, "search", lambda q, limit=5, **k: ([], "search failed: RuntimeError"))
    docs, meta = websearch.fallback("q")
    assert docs == [] and meta["error"] == "search failed: RuntimeError"


def test_web_doc_text_is_normalised():
    """_to_doc claimed scrub() strips zero-width characters; it doesn't, so a
    CVE id split by one was invisible to the regex."""
    d = websearch._to_doc(0, {"title": "t", "body": "fixes CVE\u200b-2026-1234", "href": "https://x.org"})
    assert "\u200b" not in d["text"] and d["cves"] == ["CVE-2026-1234"]


def test_body_that_repeats_the_title_is_not_prefixed_with_it():
    """The Independent's news body opened with its own title, so the quote
    read the headline twice (Microsoft outage, 2026-11-23)."""
    t = "What caused the global Microsoft outage? Why Outlook went down"
    d = websearch._to_doc(0, {"title": t, "body": t + " - and how", "href": "https://x.org"})
    assert d["text"].count("What caused") == 1


def test_hit_without_a_host_is_dropped_and_said(monkeypatch):
    """ddgs's Brave engine returns "/go/v1/<token>" links with no host, so
    trusted() filtered every hit away and showed an empty vendor search as a
    miss (ddgs 9.16.1, 2026-12-10)."""
    cloaked = {"title": "Node.js", "body": "v26.13.0", "href": "/go/v1/AWYqRA9WNj83axuLDAFK"}
    real = {"title": "Node.js", "body": "v26.13.0", "href": "https://nodejs.org/en"}
    monkeypatch.setattr(websearch, "_ddg", lambda *a: [cloaked, real])
    assert websearch.search("q") == ([real], None)
    monkeypatch.setattr(websearch, "_ddg", lambda *a: [cloaked])
    assert websearch.search("q") == ([], "search returned no usable links")


def test_text_search_leaves_out_brave(monkeypatch):
    """The text search names its ddgs engines; "auto" would include Brave."""
    import types
    seen = {}

    class DDGS:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def text(self, q, **kw):
            seen.update(kw)
            return []

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=DDGS))
    websearch._ddg("q", 5, None, False)
    assert "brave" not in seen["backend"] and "duckduckgo" in seen["backend"]
