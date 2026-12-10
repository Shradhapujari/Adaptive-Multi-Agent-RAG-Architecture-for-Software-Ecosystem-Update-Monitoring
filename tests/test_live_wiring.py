"""The console routes outage, EOL, comparison, how-to and package questions to
live sources, behind the web-search toggle. Offline: every source is stubbed."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("streamlit")

import answer_agent  # noqa: E402
import app_1  # noqa: E402
import live_sources  # noqa: E402
import websearch  # noqa: E402
from app_1 import Rewrite  # noqa: E402

CVE_TEXT = ("requests 2.31.0: GHSA-9wx4-h78v-vm56 (CVE-2024-35195) Requests Session "
            "object does not verify requests after the first request. Fixed in 2.32.0.")
VERDICT_DOC = {"title": "GHSA-9wx4-h78v-vm56", "text": CVE_TEXT, "body": CVE_TEXT,
               "url": "https://osv.dev/vulnerability/GHSA-9wx4-h78v-vm56",
               "source": "cve", "is_cve": True, "date": "2024-05-20"}
ANSWER_DOC = {"title": "GHSA-9wx4-h78v-vm56", "text": "[untrusted:community] x [/untrusted]",
              "url": VERDICT_DOC["url"], "source": "live", "label": "OSV - GHSA-9wx4-h78v-vm56",
              "date": "2024-05-20", "host": "osv.dev"}
PKG_META = {"kind": "package_safety", "source": "OSV via PyPI, requests 2.31.0", "n": 1,
            "error": None, "resolved": True}


@pytest.fixture
def empty_lake(monkeypatch):
    monkeypatch.setattr(app_1, "union_fetch", lambda *a, **k: [])
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [], "cve": []}, []))
    monkeypatch.setattr(app_1, "rewrite_query", lambda q: Rewrite(q, "rule-based"))
    monkeypatch.setattr(app_1, "get_store", lambda: None)
    import nvd
    monkeypatch.setattr(nvd, "fetch", lambda *a, **k: [])
    monkeypatch.setattr(websearch, "trusted",
                        lambda *a, **k: ([], {"backend": True, "n": 0, "used": True, "hosts": [], "error": None}))
    monkeypatch.setattr(websearch, "fallback",
                        lambda *a, **k: ([], {"backend": True, "n": 0, "used": True, "error": None}))
    monkeypatch.setattr(live_sources, "package_safety", lambda q: {
        "verdict_docs": [dict(VERDICT_DOC)], "answer_docs": [dict(ANSWER_DOC)], "meta": dict(PKG_META)})
    monkeypatch.setattr(live_sources, "fetch", lambda k, q: (
        [{"title": "status", "text": "[untrusted:community] ok [/untrusted]", "url": "https://www.githubstatus.com",
          "source": "live", "label": "Status page - githubstatus.com", "date": "", "host": "githubstatus.com"}],
        {"kind": k, "source": "GitHub status page", "n": 1, "error": None, "resolved": True}))


def test_osv_fixed_advisory_moves_the_verdict(empty_lake):
    r = app_1.run_pipeline("Is requests 2.31.0 safe? (pip)", show_steps=False, web_fallback=True)
    assert r["live"]["kind"] == "package_safety"
    assert r["decision"]["verdict"] == "patch_urgently"
    assert any(d.get("label") == "OSV - GHSA-9wx4-h78v-vm56" for d in r["web"])


def test_firefox_safety_stays_on_the_feed_path(empty_lake, monkeypatch):
    monkeypatch.setattr(live_sources, "package_safety", lambda q: pytest.fail("OSV on a feed question"))
    r = app_1.run_pipeline("Is it safe to update Firefox right now?", show_steps=False, web_fallback=True)
    assert r["live"] is None


def test_web_off_means_no_live_calls(empty_lake, monkeypatch):
    monkeypatch.setattr(live_sources, "fetch", lambda *a: pytest.fail("live read with web off"))
    monkeypatch.setattr(live_sources, "package_safety", lambda *a: pytest.fail("live read with web off"))
    r = app_1.run_pipeline("Is GitHub down?", show_steps=False, web_fallback=False)
    assert r["live"] is None


def test_trusted_and_live_docs_both_kept(empty_lake, monkeypatch):
    page = {"title": "vendor page", "text": "t", "url": "https://github.blog/x", "source": "web_trusted"}
    monkeypatch.setattr(websearch, "trusted",
                        lambda *a, **k: ([page], {"backend": True, "n": 1, "used": True, "hosts": [], "error": None}))
    r = app_1.run_pipeline("Is GitHub down?", show_steps=False, web_fallback=True)
    assert r["live"]["kind"] == "down_now"
    assert [d["url"] for d in r["web"]] == ["https://www.githubstatus.com", "https://github.blog/x"]


def test_live_label_is_used_as_evidence_label():
    w = {"title": "GitHub status", "text": "[untrusted:community] ok [/untrusted]",
         "url": "https://www.githubstatus.com", "source": "live",
         "label": "Status page - githubstatus.com", "date": ""}
    ev = answer_agent.collect_evidence({"web": [w]})
    assert ev[0].label == "Status page - githubstatus.com"


def test_resolved_live_source_passes_vendor_gate(monkeypatch):
    monkeypatch.setattr(answer_agent.vendor, "catalog_is_full", lambda: True)
    g = type("G", (), {"vendors": []})()
    q = "Is the Leftpad 1.3.0 package safe?"
    assert answer_agent.unresolved_products(q, {"grounding": g}) != []   # gate declines today
    assert answer_agent.unresolved_products(q, {"grounding": g, "live": {"resolved": True}}) == []


def test_eol_question_skips_fast_path(monkeypatch):
    monkeypatch.setattr(app_1.graph, "route_query", lambda q: ("fast", "single-product version lookup"))
    monkeypatch.setattr(app_1, "run_fast", lambda *a, **k: pytest.fail("fast path on a live question"))
    monkeypatch.setattr(app_1, "run_pipeline", lambda q, **kw: {"original_query": q, "route": None})
    monkeypatch.setattr(app_1, "present_answer", lambda *a, **k: None)
    app_1.ask("Is Python 3.9 still supported?", checks={"web_search": True})


def test_feed_question_keeps_the_fast_path(monkeypatch):
    called = []
    monkeypatch.setattr(app_1.graph, "route_query", lambda q: ("fast", "single-product version lookup"))
    monkeypatch.setattr(app_1, "run_fast", lambda *a, **k: called.append(1) or None)
    monkeypatch.setattr(app_1, "run_pipeline", lambda q, **kw: {"original_query": q, "route": None})
    monkeypatch.setattr(app_1, "present_answer", lambda *a, **k: None)
    app_1.ask("What is the latest Linux version?", checks={"web_search": True})
    assert called


def test_answer_only_question_shows_no_verdict(empty_lake, monkeypatch):
    """Only package safety gets a verdict; "Is GitHub down?" must not read "Patch now"."""
    adv = {"title": "GitHub Enterprise CVE-2026-9999", "notes": "CVE-2026-9999 in GitHub Enterprise Server",
           "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-9999", "is_cve": True, "product": "github"}
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [], "cve": [adv]}, []))
    r = app_1.run_pipeline("Is GitHub down?", show_steps=False, web_fallback=True)
    assert r["live"]["kind"] == "down_now" and r["decision"] is None


def test_live_docs_lead_the_web_pool(empty_lake, monkeypatch):
    pages = [{"title": f"vendor {i}", "text": "t", "url": f"https://python.org/{i}",
              "source": "web_trusted"} for i in range(4)]
    monkeypatch.setattr(websearch, "trusted",
                        lambda *a, **k: (pages, {"backend": True, "n": 4, "used": True, "hosts": [], "error": None}))
    r = app_1.run_pipeline("Is Python 3.9 still supported?", show_steps=False, web_fallback=True)
    ev = answer_agent.collect_evidence(r)
    assert "Status page - githubstatus.com" in [e.label for e in ev]   # the stubbed live doc


def test_live_answer_headline_is_the_answer_not_an_abstention(monkeypatch):
    """Live check 2026-11-19: "Is Python 3.9 still supported?" cited endoflife.date
    and still read "Not enough evidence — no document is about the asked product"."""
    from answer_agent import PresentedAnswer
    shown = []
    for fn in ("markdown", "write", "caption"):
        monkeypatch.setattr(app_1.st, fn, lambda s, *a, **k: shown.append(str(s)))
    app_1._tab_short({"decision": None, "original_query": "Is Python 3.9 still supported?",
                      "live": {"kind": "eol", "source": "endoflife.date", "n": 1, "error": None,
                               "resolved": True, "answer_only": True}},
                     PresentedAnswer("Python 3.9 reached end of life on 2025-10-31 [S1].", "llm"))
    assert shown[1] == "### Python 3.9 reached end of life on 2025-10-31."   # headlines drop [S1]
    assert any("End of life question → endoflife.date" in s for s in shown)
    assert not any("Not enough evidence" in s or "Which product" in s for s in shown)


@pytest.mark.parametrize("q", ["Is requests 2.31.0 safe? (pip)", "How do I fix EACCES on npm install?"])
def test_package_ecosystem_questions_pass_the_entry_gate_when_live(q):
    """Live check 2026-11-19: both were declined as "Not a software update question"."""
    assert app_1._off_topic_note(q, live=True) is None


def test_web_off_pip_question_still_declined():
    assert app_1._off_topic_note("Is requests 2.31.0 safe? (pip)") is not None


def test_web_off_npm_question_names_a_product():
    # npm became a product (vendor._ALIASES, 2026-11-22), so it is a software
    # question with web search off too, not "Not a software update question".
    assert app_1._off_topic_note("How do I fix EACCES on npm install?") is None


def test_off_topic_how_to_stays_declined_when_live():
    assert app_1._off_topic_note("How do I bake bread?", live=True)


def test_osv_rows_are_attributed_to_osv_in_sources(monkeypatch):
    """Live check 2026-11-19: OSV advisories were listed as "CISA KEV / NVD"."""
    monkeypatch.setattr(live_sources, "_get_json", lambda url, post=None, timeout=10: (
        ({"vulns": [{"id": "GHSA-x", "aliases": ["CVE-2024-1"], "summary": "s",
                     "affected": [{"ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.32.0"}]}]}]}]}, None)
        if post else ({"info": {"version": "2.34.2"}}, None)))
    pkg = live_sources.package_safety("Is requests 2.31.0 safe? (pip)")
    rows = app_1._source_rows({"decision_advisories": pkg["verdict_docs"]})
    assert [r["Tier"] for r in rows] == ["OSV"]



def test_an_advisory_in_two_pools_is_one_source(monkeypatch):
    """Live capture 2026-12-02: "Is requests 2.25.0 safe? (pip)" listed
    "Sources (8)" for 4 advisories -- each once as the verdict's OSV row and
    once as the paragraph's web row, same URL."""
    monkeypatch.setattr(live_sources, "_get_json", lambda url, post=None, timeout=10: (
        ({"vulns": [{"id": "GHSA-x", "aliases": ["CVE-2024-1"], "summary": "s",
                     "affected": [{"ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.32.0"}]}]}]}]}, None)
        if post else ({"info": {"version": "2.34.2"}}, None)))
    pkg = live_sources.package_safety("Is requests 2.31.0 safe? (pip)")
    from eval_harness.generators import doc_id
    res = {"decision_advisories": pkg["verdict_docs"], "web": pkg["answer_docs"],
           "decision": {"evidence_doc_ids": [doc_id(pkg["verdict_docs"][0])]}}
    monkeypatch.setattr(app_1, "_answer_urls", lambda results, presented=None: {pkg["answer_docs"][0]["url"]})
    rows = app_1._source_rows(res)
    assert [(r["Tier"], r["Verdict"], r["Answer"]) for r in rows] == [("OSV", "cited", "cited")]


def test_cve_question_keeps_its_verdict_with_web_on(empty_lake, monkeypatch):
    """Review #1: "fix" made this a how-to, and "Patch now" disappeared."""
    adv = {"title": "Chrome CVE-2024-1234", "notes": "CVE-2024-1234 use after free in Google Chrome",
           "url": "https://nvd.nist.gov/vuln/detail/CVE-2024-1234", "is_cve": True, "product": "chrome"}
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [], "cve": [adv]}, []))
    r = app_1.run_pipeline("Does Chrome 131 fix CVE-2024-1234?", show_steps=False, web_fallback=True)
    assert r["decision"] is not None and not r["live"]["answer_only"]
    assert r["web"][-1]["url"] == "https://www.githubstatus.com"   # appended, not leading


def test_clean_package_result_carries_no_verdict(empty_lake, monkeypatch):
    """Review #10: with no OSV hit the feed pool is unscoped, and its "safe" would be a false green."""
    monkeypatch.setattr(live_sources, "package_safety", lambda q: {
        "verdict_docs": [], "answer_docs": [dict(ANSWER_DOC)], "meta": dict(PKG_META)})
    r = app_1.run_pipeline("Is the requests package safe to use?", show_steps=False, web_fallback=True)
    assert r["decision"] is None and r["live"]["answer_only"]


def test_clean_package_answer_cites_only_osv(empty_lake, monkeypatch):
    """Sweep 5 (2026-11-25): OSV found no advisories against requests 2.34.2,
    and the model answered "not explicitly stated to be safe" from a Stack
    Overflow page about HTTPS that web search added beside it."""
    clean = dict(ANSWER_DOC, label="OSV - requests 2.34.2", url="https://osv.dev/list?q=requests")
    page = {"title": "Is requests safe?", "text": "use https", "source": "web_trusted",
            "url": "https://stackoverflow.com/q/1", "label": "Web - stackoverflow.com",
            "host": "stackoverflow.com"}
    monkeypatch.setattr(live_sources, "package_safety", lambda q: {
        "verdict_docs": [], "answer_docs": [clean], "meta": dict(PKG_META)})
    monkeypatch.setattr(websearch, "trusted", lambda *a, **k: (
        [dict(page)], {"backend": True, "n": 1, "used": True, "hosts": [], "error": None}))
    r = app_1.run_pipeline("Is the requests package safe?", show_steps=False, web_fallback=True)
    assert [d["label"] for d in r["web"]] == ["OSV - requests 2.34.2"]


def test_package_with_a_fixed_cve_keeps_its_web_pages(empty_lake, monkeypatch):
    page = {"title": "requests advisory", "text": "t", "url": "https://github.com/psf/requests/x",
            "source": "web_trusted", "host": "github.com"}
    monkeypatch.setattr(websearch, "trusted", lambda *a, **k: (
        [dict(page)], {"backend": True, "n": 1, "used": True, "hosts": [], "error": None}))
    r = app_1.run_pipeline("Is requests 2.31.0 safe? (pip)", show_steps=False, web_fallback=True)
    assert not r["live"]["answer_only"]
    assert any(d["url"] == page["url"] for d in r["web"])


@pytest.mark.parametrize("web", [True, False])
def test_package_question_thread_must_name_the_package(empty_lake, monkeypatch, web):
    """Live 2026-11-28: "Is the requests package safe?" led with an r/aws
    comment on RDS MySQL 8.4, matched on "package"/"safe" alone."""
    import yesno
    seen = {}
    monkeypatch.setattr(yesno, "find_thread", lambda q, **k: seen.update(k))
    app_1.run_pipeline("Is the requests package safe?", show_steps=False, web_fallback=web)
    assert "requests" in seen["must_name"]


def test_npm_package_question_is_not_scoped_to_the_npm_cli(empty_lake, monkeypatch):
    """"npm" and "lodash" are catalog names, so the feeds and the gate were
    scoped to them: "Is lodash npm safe?" read npm CLI release notes."""
    text = ("lodash 4.17.15: GHSA-p6mc-m468-83gw (CVE-2020-8203) Prototype Pollution in lodash. "
            "Fixed in 4.17.19.")
    doc = dict(VERDICT_DOC, title="GHSA-p6mc-m468-83gw", text=text, body=text, product="lodash",
               url="https://osv.dev/vulnerability/GHSA-p6mc-m468-83gw")
    monkeypatch.setattr(live_sources, "package_safety", lambda q: {
        "verdict_docs": [doc], "answer_docs": [dict(ANSWER_DOC)], "meta": dict(PKG_META)})
    r = app_1.run_pipeline("Is lodash 4.17.15 safe? (npm)", show_steps=False, web_fallback=True)
    assert r["live"]["kind"] == "package_safety"
    assert r["grounding"].vendors == []
    assert r["decision"]["verdict"] == "patch_urgently"


def test_a_vendorless_question_gets_only_on_subject_community_posts(empty_lake, monkeypatch):
    # The community feed ignores `q`; the subject filter only ran when a
    # catalog vendor was detected, so this question got the whole global feed.
    posts = [{"title": "Edge hijacked by organization", "subreddit": "MicrosoftEdge"},
             {"title": "CrowdStrike outage took down our fleet", "subreddit": "sysadmin"}]
    # Reddit posts come from the Reddit half of the shared fetch only.
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, kinds=None, **k: (
                            {"community": [] if kinds == app_1.SECURITY_KINDS
                             else [dict(p) for p in posts], "releases": [], "cve": []}, []))
    q = "Any news on the CrowdStrike outage?"
    import grounding
    assert grounding.ground(q).vendors == []          # precondition: no catalog vendor
    r = app_1.run_pipeline(q, show_steps=False, web_fallback=False)
    assert [p["title"] for p in r["community"]] == ["CrowdStrike outage took down our fleet"]


@pytest.mark.parametrize("q", ["Is GitHub down?", "Is Python 3.9 still supported?",
                               "Is the requests library safe to use?", "Is requests 2.31.0 safe? (pip)"])
def test_outage_and_eol_questions_decline_when_web_search_is_off(q):
    """Live check 2026-11-20: with web search off, "Is GitHub down?" got a
    patch_urgently verdict from unrelated GitHub Actions advisories."""
    assert "haven't searched" in app_1._needs_live_note(q, live=False)  # the console adds the Search-the-web button
    assert app_1._needs_live_note(q, live=True) is None


@pytest.mark.parametrize("q", ["Is it safe to update Firefox?", "Is zoom better or teams?",
                               "Latest Node.js version?"])
def test_feed_questions_are_not_declined_for_a_live_source(q):
    assert app_1._needs_live_note(q, live=False) is None


def test_a_vendorless_question_gets_only_on_subject_reddit_cve_posts(empty_lake, monkeypatch):
    # /api/reddit/query/cve matches `q` loosely in post bodies; _scope_cve
    # returned every row untouched when no catalog vendor was detected.
    cve = [{"title": "Edge CVE-2025-1234 exploited in the wild", "subreddit": "MicrosoftEdge"},
           {"title": "CrowdStrike CVE-2024-5678 outage fallout", "subreddit": "sysadmin"},
           {"title": "KEV: Acme Widget RCE", "kev_vendor": "Acme", "url": "https://cisa.gov/x",
            "source": "kev"}]
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [],
                                          "cve": [dict(c) for c in cve]}, []))
    q = "Any news on the CrowdStrike outage?"
    import grounding
    assert grounding.ground(q).vendors == []          # precondition: no catalog vendor
    r = app_1.run_pipeline(q, show_steps=False, web_fallback=False)
    titles = [c["title"] for c in r["cve"]]
    assert "Edge CVE-2025-1234 exploited in the wild" not in titles
    assert "CrowdStrike CVE-2024-5678 outage fallout" in titles
    assert "KEV: Acme Widget RCE" in titles           # advisory records are not forum posts


# Live answer-only questions (sweep 2026-11-21): the Long Answer cited the feeds
# instead of the live source -- "Is GitHub down?" listed GitHub CVEs, "Postgres
# or MySQL?" listed MySQL advisories. The feeds did not answer these questions;
# the verdict over them is already dropped, so the paragraph drops them too.
STATUS = {"title": "GitHub status", "url": "https://www.githubstatus.com", "source": "live",
          "body": "[untrusted:community] GitHub status: All Systems Operational. [/untrusted]",
          "label": "Status page - githubstatus.com", "date": "2026-11-21"}
FEED = {"releases": [{"product": "github", "version": "3.23.0", "is_cve": True,
                      "title": "CVE-2026-131800", "url": "https://nvd.example/1",
                      "notes": "flaw in github", "date": "2026-11-18"}],
        "cve": [{"title": "GitHub Actions CVE", "url": "https://reddit.example/2", "date": "2026-11-18"}],
        "community": [{"title": "r/github thread", "url": "https://reddit.example/3"}]}


def test_answer_only_evidence_is_the_live_source():
    ev = answer_agent.collect_evidence(FEED | {"web": [STATUS], "live": {"answer_only": True}})
    assert [e.label for e in ev] == ["Status page - githubstatus.com"]


def test_feed_question_keeps_feed_evidence():
    ev = answer_agent.collect_evidence(FEED | {"web": [STATUS], "live": {"answer_only": False}})
    assert len(ev) > 1 and ev[-1].label == "Status page - githubstatus.com"


def test_rule_based_answer_quotes_the_live_source():
    ev = answer_agent.collect_evidence({"web": [STATUS], "live": {"answer_only": True}})
    text = answer_agent.deterministic_paragraph("Is GitHub down?", ev)
    assert "All Systems Operational" in text and "[Status page - githubstatus.com]" in text
    assert "No release notes matched" not in text and "untrusted" not in text


# ─────────────────────────────────────────────── general software questions

@pytest.mark.parametrize("q", ["What happened to Microsoft recently?", "What is Kubernetes?"])
def test_general_questions_need_web_search(q):
    assert "haven't searched" in app_1._needs_live_note(q, live=False)  # the console adds the Search-the-web button
    assert app_1._needs_live_note(q, live=True) is None


def test_update_question_is_not_sent_to_web_search():
    assert app_1._needs_live_note("Is it safe to update Chrome?", live=False) is None


@pytest.mark.parametrize("q,want", [("Is zoom better or teams?", "compare"),
                                    ("What happened to Microsoft recently?", "news")])
def test_general_question_gets_no_update_verdict(empty_lake, monkeypatch, q, want):
    """Before this, both read an act/hold verdict off the vendor's advisories."""
    adv = {"title": "Zoom Workplace CVE-2026-9998", "notes": "CVE-2026-9998 in Zoom and Microsoft Teams",
           "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-9998", "is_cve": True, "product": "zoom"}
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [], "cve": [adv]}, []))
    r = app_1.run_pipeline(q, show_steps=False, web_fallback=True)
    assert r["live"]["kind"] == want and r["decision"] is None


def test_productless_general_question_is_declined_not_sent_to_web_search():
    """Turning web search on would not help: the off-topic gate declines it then too."""
    q = "What is a race condition?"
    assert app_1._needs_live_note(q, live=False) is None
    assert app_1._off_topic_note(q, live=True) is not None


def test_feed_tiles_hidden_when_the_live_source_is_the_answer():
    """"Is zoom better or teams?" showed Latest release v26288… above a
    comparison answer that read no feed row (2026-11-21)."""
    g = type("G", (), {"vendors": ["zoom"]})()
    assert app_1._show_feed_tiles({"grounding": g})
    assert not app_1._show_feed_tiles({"grounding": g, "live": {"answer_only": True}})
    assert app_1._show_feed_tiles({"grounding": g, "live": {"answer_only": False}})
    assert not app_1._show_feed_tiles({"grounding": type("G", (), {"vendors": []})()})


def test_comparison_shows_no_verdict_with_web_off(empty_lake, monkeypatch):
    """Sweep 2026-11-22: "Which is more stable, Teams or Zoom?" read "Patch now:
    5 advisories ... I cannot find that information" with web search off."""
    adv = {"title": "Zoom CVE-2026-1111", "notes": "CVE-2026-1111 in Zoom Workplace for Windows",
           "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-1111", "is_cve": True, "product": "zoom"}
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [], "cve": [adv]}, []))
    r = app_1.run_pipeline("Which is more stable, Teams or Zoom?", show_steps=False, web_fallback=False)
    assert r["live"] is None and r["decision"] is None
    assert r["verdictless_kind"] == "compare"


def test_cve_question_keeps_its_verdict_with_web_off(empty_lake, monkeypatch):
    adv = {"title": "Chrome CVE-2024-1234", "notes": "CVE-2024-1234 use after free in Google Chrome",
           "url": "https://nvd.nist.gov/vuln/detail/CVE-2024-1234", "is_cve": True, "product": "chrome"}
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [], "cve": [adv]}, []))
    r = app_1.run_pipeline("Does Chrome 131 fix CVE-2024-1234?", show_steps=False, web_fallback=False)
    assert r["decision"] is not None


def test_a_question_naming_no_product_gets_no_verdict(empty_lake, monkeypatch):
    # Sweep 2026-11-21: "Any issues reported by Reddit users this week?" was
    # "Safe to update" -- decide ran with no vendor over a booking-plugin
    # release and two Chrome posts: "release note present, no advisory".
    rel = {"product": "booking", "version": "2.8.5", "date": "2026-11-20", "source": "releases",
           "title": "booking v2.8.5", "notes": "Users reported issues with sign-in; fixed.",
           "url": "https://example.org/b"}
    monkeypatch.setattr(app_1, "terminal_sources",
                        lambda *a, **k: ({"community": [], "releases": [dict(rel)], "cve": []}, []))
    q = "Any issues reported by Reddit users this week?"
    import grounding
    assert grounding.ground(q).vendors == []          # precondition: no catalog vendor
    r = app_1.run_pipeline(q, show_steps=False, web_fallback=False)
    assert r["decision"] is None


@pytest.mark.parametrize("q,named,not_named", [
    # Demo sweep 7 (2026-12-01): "kernel" grounds Linux by alias, so an r/Android
    # LineageOS thread naming Linux was quoted as the top answer to a Fedora question.
    ("Did the latest Fedora 44 update delete your kernel and grub?", {"fedora"}, {"linux", "kernel"}),
    # With no product named outright, the alias is all there is, and it stays.
    ("Did the latest kernel update break wifi?", {"kernel"}, set()),
])
def test_thread_must_name_the_product_the_question_names(empty_lake, monkeypatch, q, named, not_named):
    import yesno
    seen = {}
    monkeypatch.setattr(yesno, "find_thread", lambda q, **k: seen.update(k))
    app_1.run_pipeline(q, show_steps=False, web_fallback=False)
    assert named <= set(seen["must_name"]) and not (not_named & set(seen["must_name"]))


# A catalog library asked about at a version also asks OSV, beside its feeds.
# lodash's last release is from 2021 and its CVEs are older than the CVE
# window, so "Is lodash 4.17.20 safe?" read "I cannot find that information"
# while OSV lists four fixed advisories (2026-12-03).
LODASH_TEXT = ("lodash 4.17.20: GHSA-35jh-r3h4-6jhm (CVE-2021-23337) Command Injection "
               "in lodash. Fixed in 4.17.21.")
LODASH_DOC = {"title": "GHSA-35jh-r3h4-6jhm", "text": LODASH_TEXT, "body": LODASH_TEXT,
              "notes": LODASH_TEXT, "url": "https://osv.dev/vulnerability/GHSA-35jh-r3h4-6jhm",
              "product": "lodash", "version": "4.17.20", "source": "cve", "is_cve": True,
              "date": "2021-02-15", "tier": "OSV"}


@pytest.mark.parametrize("q, vendors, want", [
    ("Is lodash 4.17.20 safe?", ["lodash"], True),
    ("Is the lodash package 4.17.20 safe?", ["lodash"], True),
    ("Is lodash safe?", ["lodash"], False),                       # no version to check
    ("What changed in lodash 4.17.21?", ["lodash"], False),       # not a safety question
    ("Is lodash 4.17.20 safe?", [], False),                       # kind() routes those
    ("Is it safe to update Firefox right now?", ["firefox"], False),
])
def test_catalog_package(q, vendors, want):
    assert live_sources.catalog_package(q, vendors) is want


def test_a_catalog_library_at_a_version_also_asks_osv(empty_lake, monkeypatch):
    import multiagent_rag_v3 as marag          # an empty catalogue, not a dead one
    monkeypatch.setattr(marag, "_kev_catalog", lambda bucket: [])
    asked = []
    monkeypatch.setattr(live_sources, "package_safety", lambda q: asked.append(q) or {
        "verdict_docs": [dict(LODASH_DOC)], "answer_docs": [dict(ANSWER_DOC)],
        "meta": {"kind": "package_safety", "source": "OSV via npm, lodash 4.17.20", "n": 1,
                 "error": None, "resolved": True}})
    r = app_1.run_pipeline("Is lodash 4.17.20 safe?", show_steps=False, web_fallback=True)
    assert asked == ["Is lodash 4.17.20 safe?"]
    # The feeds keep their product scope; OSV's advisory reaches the verdict.
    assert [v.name for v in r["grounding"].vendors] == ["lodash"]
    assert r["live"]["kind"] == "package_safety" and not r["live"]["answer_only"]
    assert r["decision"]["verdict"] == "patch_urgently"


def test_a_version_no_registry_released_leaves_the_feed_answer_alone(empty_lake, monkeypatch):
    import multiagent_rag_v3 as marag
    monkeypatch.setattr(marag, "_kev_catalog", lambda bucket: [])
    monkeypatch.setattr(live_sources, "package_safety", lambda q: {
        "verdict_docs": [], "answer_docs": [],
        "meta": {"kind": "package_safety", "source": "OSV", "n": 0,
                 "error": "firefox 128.0 not found on PyPI or npm", "resolved": False}})
    r = app_1.run_pipeline("Is Firefox 128.0 safe?", show_steps=False, web_fallback=True)
    assert r["live"] is None
    assert [v.name for v in r["grounding"].vendors] == ["firefox"]


def test_web_off_asks_no_osv_for_a_catalog_library(empty_lake, monkeypatch):
    monkeypatch.setattr(live_sources, "package_safety", lambda *a: pytest.fail("live read with web off"))
    r = app_1.run_pipeline("Is lodash 4.17.20 safe?", show_steps=False, web_fallback=False)
    assert r["live"] is None
