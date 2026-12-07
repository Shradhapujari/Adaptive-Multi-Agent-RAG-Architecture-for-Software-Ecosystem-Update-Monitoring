"""The open web search gets the software context and the resolved month.

Demo sweep 7 (2026-12-01): "What broke in September?" was searched as typed
and DuckDuckGo returned "September in History" pages (thisday.info,
almanac.com, historyplace.com). "software update ... September 2026" returns
the month's Windows update problems instead.
"""
from datetime import date

import pytest

import websearch


@pytest.mark.parametrize("q,window,has_product,want", [
    ("What broke in September?", (date(2026, 9, 1), date(2026, 9, 30)), False,
     "What broke in September September 2026 software update"),
    # A product names the domain already; nothing to add without a window.
    ("Why is Firefox crashing?", None, True, "Why is Firefox crashing"),
    # A one-day window is not a month; the month is not added.
    ("Any critical Linux updates today?", (date(2026, 12, 2), date(2026, 12, 2)), True,
     "Any critical Linux updates today"),
    # A window across months names no single month.
    ("What broke in the last 60 days?", (date(2026, 10, 3), date(2026, 12, 2)), False,
     "What broke in the last 60 days software update"),
])
def test_fallback_query(q, window, has_product, want):
    assert websearch.fallback_query(q, window, has_product) == want


def test_the_pipeline_searches_the_built_query(monkeypatch):
    """With an empty lake the evidence is ABSENT and the fallback fires."""
    import app_1
    from app_1 import Rewrite
    import nvd, live_sources, datetime as dt
    monkeypatch.setenv("MARAG_NOW", "2026-12-02")
    monkeypatch.setattr(app_1, "union_fetch", lambda *a, **k: [])
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [], "cve": []}, []))
    monkeypatch.setattr(app_1, "rewrite_query", lambda q: Rewrite(q, "rule-based"))
    monkeypatch.setattr(app_1, "get_store", lambda: None)
    monkeypatch.setattr(nvd, "fetch", lambda *a, **k: [])
    monkeypatch.setattr(websearch, "trusted", lambda *a, **k: ([], {"used": True}))
    seen = []
    monkeypatch.setattr(websearch, "fallback",
                        lambda q, **k: (seen.append(q), ([], {"used": True}))[1])
    app_1.run_pipeline("What broke in September?", show_steps=False, web_fallback=True)
    assert seen == ["What broke in September September 2026 software update"]
