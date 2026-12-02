"""The live Reddit feed is one slow, question-independent page.

Demo sweep 6 (2026-11-30): "Live Reddit" timed out on 7 of 48 questions.
releasetrain's /api/reddit/query/positive took 18-24 s on every call
(2026-12-01, 1.4 MB, 500 posts) against a 15 s timeout, and the same page was
fetched again for every question.
"""
import multiagent_rag_v3 as marag


class _Reply:
    status_code = 200

    def json(self):
        return {"data": [{"title": "Firefox 140 broke my tabs", "subreddit": "firefox",
                          "created_utc": "2026-11-30T10:00:00"}]}


def _counting_get(calls):
    def get(url, timeout=None, **kw):
        calls.append(timeout)
        return _Reply()
    return get


def test_the_timeout_outlasts_the_feed(monkeypatch):
    calls = []
    monkeypatch.setattr(marag.requests, "get", _counting_get(calls))
    marag.fetch_live_reddit("firefox tabs")
    assert calls and calls[0] >= 30


def test_the_page_is_fetched_once_per_window(monkeypatch):
    calls = []
    monkeypatch.setattr(marag.requests, "get", _counting_get(calls))
    first = marag.fetch_live_reddit("firefox tabs")
    second = marag.fetch_live_reddit("firefox broke")
    assert first and second and len(calls) == 1


def test_a_failed_fetch_is_not_cached(monkeypatch):
    def down(*a, **k):
        raise RuntimeError("HTTP 502")
    monkeypatch.setattr(marag.requests, "get", down)
    outages = []
    assert marag.fetch_live_reddit("firefox", outages=outages) == []
    assert outages and outages[0][0] == "Live Reddit"
    calls = []
    monkeypatch.setattr(marag.requests, "get", _counting_get(calls))
    assert marag.fetch_live_reddit("firefox tabs") and len(calls) == 1
