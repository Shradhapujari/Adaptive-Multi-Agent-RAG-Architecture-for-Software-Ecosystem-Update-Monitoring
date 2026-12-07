"""CISA KEV and the press feeds are not held up by releasetrain's Reddit calls.

One "Shared sources" step fetched news, Reddit and CISA KEV together, and
`_gather` returns only when its slowest call does. Live (2026-12-06, "Is
Python 3.8.0 safe?"): KEV answered in 0.2 s and Google News in 0.4 s, while
releasetrain's /api/reddit/query/positive dripped for 5,629 s. Under the 10 s
step deadline (#294) the whole step was dropped on nearly every question: no
press rows arrived, the query-word KEV rows were lost (only the CVE step's
by-name KEV read was left), and the late step marked CVE evidence unread.
The security feeds now run as their own step beside the Reddit one.

No network: the fetchers and `gather_sources` are stubbed.
"""
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("streamlit")

import app_1  # noqa: E402
import multiagent_rag_v3 as marag  # noqa: E402
import rerank  # noqa: E402
from app_1 import Rewrite  # noqa: E402

FETCHERS = ["fetch_vendor_releases", "fetch_vendor_reddit", "fetch_live_releases",
            "fetch_apple_rss", "fetch_cisa_kev", "fetch_circl_apple", "fetch_live_cve",
            "fetch_llm_releases", "fetch_live_reddit", "fetch_google_news", "fetch_news_feed"]


@pytest.fixture
def called(monkeypatch):
    seen = []
    for name in FETCHERS:
        monkeypatch.setattr(marag, name, lambda *a, _n=name, **k: seen.append(_n) or [])
    monkeypatch.setattr(marag, "news_mode", lambda: "both")
    return seen


def test_the_security_kinds_fetch_only_the_security_feeds(called):
    marag.gather_sources("is windows safe", vendors=["windows"], kinds=app_1.SECURITY_KINDS)
    # fetch_live_cve feeds the "cve" pool beside KEV: left in the Reddit half,
    # a late Reddit call dropped those rows with only community marked unread.
    assert set(called) == {"fetch_cisa_kev", "fetch_circl_apple", "fetch_live_cve",
                           "fetch_google_news", "fetch_news_feed"}


def test_the_other_kinds_fetch_everything_else(called):
    marag.gather_sources("is windows safe", vendors=["windows"], kinds=app_1.REDDIT_KINDS)
    assert "fetch_vendor_reddit" in called and "fetch_vendor_releases" in called
    assert not {"fetch_cisa_kev", "fetch_circl_apple", "fetch_live_cve",
                "fetch_google_news", "fetch_news_feed"} & set(called)


def test_no_kinds_is_every_source_as_before(called):
    marag.gather_sources("is windows safe", vendors=["windows"])
    assert {"fetch_cisa_kev", "fetch_vendor_reddit", "fetch_google_news"} <= set(called)


KEV = {"title": "[CISA KEV] Microsoft Windows Print Spooler privilege escalation — Windows",
       "subreddit": "CISA", "sentiment": "Negative", "score": 0, "source": "cisa_kev",
       "url": "kev1", "date": "20261201", "cve_id": "CVE-2026-1111",
       "detail": "Microsoft Windows Print Spooler contains a privilege escalation flaw."}
EMPTY = {"vendor_reddit": [], "gen_reddit": [], "gen_news": [], "gen_cve": [],
         "gen_cisa": [], "gen_circl": [], "vendor_releases": [], "gen_releases": [],
         "gen_apple": [], "gen_llm": []}


def test_a_dripping_reddit_feed_does_not_cost_the_kev_row(monkeypatch):
    def gather(*a, kinds=None, **k):
        if kinds is not None and "cisa" in kinds:
            return dict(EMPTY, gen_cisa=[KEV])
        time.sleep(2)   # releasetrain's Reddit query, dripping
        return dict(EMPTY)
    monkeypatch.setattr(marag, "gather_sources", gather)
    monkeypatch.setattr(marag, "extract_vendor", lambda q: ["windows"])
    monkeypatch.setattr(app_1, "STEP_TIMEOUT", 0.5)
    monkeypatch.setattr(rerank, "DEFAULT_SPEC", "bm25")
    monkeypatch.setattr(app_1, "union_fetch", lambda fn, p, limit, tr=None: [])
    monkeypatch.setattr(app_1, "rewrite_query", lambda q: Rewrite("windows safe", "rule-based"))
    monkeypatch.setattr(app_1, "get_store", lambda: None)
    import nvd
    monkeypatch.setattr(nvd, "fetch", lambda *a, **k: [])
    monkeypatch.setattr(marag, "fetch_cisa_kev", lambda *a, **k: [])   # the CVE step's own KEV read
    monkeypatch.setattr(nvd, "lookup_cpes", lambda *a, **k: None, raising=False)
    results = app_1.run_pipeline("Is Windows safe to update?", show_steps=False,
                                 limit=5, web_fallback=False)
    assert "kev1" in [d.get("url") for d in results["cve"]]
    assert results["timeouts"] == ["Shared sources (Reddit, releases)"]
    # Late Reddit leaves community evidence unread, not the advisories.
    assert app_1._unchecked(results["errors"]) == {"community"}
