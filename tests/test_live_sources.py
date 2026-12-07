"""live_sources: question types the feeds can't answer, each from a fixed live
source. Console only; offline here (every fetch is substituted)."""
import os
import pathlib
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_sources as L  # noqa: E402
import websearch  # noqa: E402


# ─────────────────────────────────────────────── Task 2: classifier

@pytest.mark.parametrize("q,want", [
    ("Is the requests package safe to use?", "package_safety"),
    ("is lodash npm safe", "package_safety"),
    ("Is requests 2.31.0 safe? (pip)", "package_safety"),
    ("Is GitHub down?", "down_now"),
    ("is openai down right now", "down_now"),
    ("What was the Microsoft outage about?", "incident"),
    ("Is Azure down?", "incident"),            # no status host -> incident
    ("Is Python 3.9 still supported?", "eol"),
    ("When is Node 20 end of life?", "eol"),
    ("Should I use Postgres or MySQL for a new project?", "compare"),
    ("Does Django 5 support Python 3.13?", "compat"),
    ("How do I fix EACCES on npm install?", "howto"),
    ("What is the latest Linux version?", None),
    ("Any critical CVEs in Chrome?", None),
    ("Is zoom better or teams?", "compare"),
    ("What happened to Microsoft recently?", "news"),
    ("Any news about Slack?", "news"),
    ("What's going on with Blockify?", "news"),
    ("What is Kubernetes?", "general"),
    ("How does Upsert work?", "general"),
    ("Why does Linux not need anti-virus software?", "general"),
    ("What is the latest Chrome version?", None),          # release intent
    ("What is CVE-2024-1234?", None),                      # update cue
    ("Why is Chrome not updating?", None),                 # update cue
    ("iOS 26.3 WiFi/RAM issues?", None),                   # update report, no general cue
    ("Latest Node.js version?", None),                     # release intent
    ("What happened during the GitHub outage?", "incident"),  # precedence
    # Review 2026-11-22: security and breakage reports phrased without the
    # classifier's cues must keep the feed verdict, not become news/general.
    ("Was Chrome hacked recently?", None),
    ("What happened with the Chrome 0day?", None),
    ("Any news on the OpenSSL bug?", None),
    ("Why is Windows Defender flagging Chrome?", None),
    ("What happened to Chrome passwords?", None),
    ("Recently installed Ubuntu 26.04 and wifi broke", None),
    ("Any recent problems with iOS 26.1?", None),
    ("Recent Chrome issues?", None),
    ("Is Chrome broken lately?", None),
    ("Why is Windows 11 so slow lately?", None),
    ("Why is Windows 11 24H2 breaking printers?", None),
    ("What is the Windows 11 24H2 bug?", None),
    ("Why is Firefox crashing?", None),
    ("What is Chrome 131?", None),
    ("What are the changes in Chrome 131?", None),
])
def test_kind(q, want):
    assert L.kind(q) == want


def test_package_safety_never_fires_for_a_catalog_vendor():
    assert L.kind("Is the firefox package safe?", vendors=["firefox"]) != "package_safety"


@pytest.mark.parametrize("q,vendors", [
    ("Is lodash npm safe?", ["npm", "lodash"]),        # live 2026-11-28: npm release notes
    ("Is left-pad npm safe?", ["npm"]),                # "npm" is a catalog product (the CLI)
    ("npm install express safe?", ["npm", "express"]),
])
def test_an_ecosystem_cue_makes_it_a_package_question_despite_catalog_names(q, vendors):
    assert L.kind(q, vendors=vendors) == "package_safety"


@pytest.mark.parametrize("q", ["Is npm 10 safe to update?", "Is npm 10.2.0 safe to update?"])
def test_npm_itself_is_still_a_product(q):
    assert L.kind(q, vendors=["npm"]) != "package_safety"


def test_safe_to_update_without_package_cue_is_not_package_safety():
    assert L.kind("Is it safe to update Firefox right now?") is None


def test_precedence_down_now_over_compare():
    assert L.kind("Is GitHub down, should I switch to GitLab?") == "down_now"


@pytest.mark.parametrize("q,want", [
    ("Is the requests package safe to use?", ("requests", None, None)),
    ("Is requests 2.31.0 safe? (pip)", ("requests", "PyPI", "2.31.0")),
    ("npm install left-pad 1.3.0 safe?", ("left-pad", "npm", "1.3.0")),
    ("Is it safe?", None),
    # A version just before the cue was read as the package's name, so the
    # lookup failed with "4.17.20 not found on npm" (2026-12-02).
    ("Is lodash 4.17.20 npm safe?", ("lodash", "npm", "4.17.20")),
    ("Is the lodash v4.17.20 package safe?", ("lodash", None, "4.17.20")),
    ("Is requests 2.31.0 pip safe?", ("requests", "PyPI", "2.31.0")),
])
def test_package_ref(q, want):
    assert L.package_ref(q) == want


def test_frozen_paper_modules_do_not_import_live_sources():
    root = pathlib.Path(L.__file__).parent
    frozen = ["graph.py", "decide.py", "intent.py", "grounding.py", "multiagent_rag_v3.py",
              *[str(p.relative_to(root)) for p in (root / "eval_harness").rglob("*.py")]]
    for f in frozen:
        assert not re.search(r"\bimport live_sources\b|\bfrom live_sources\b",
                             (root / f).read_text()), f


# ─────────────────────────────────────────────── Task 3: answer-only fetchers

def _search_returns(monkeypatch, hits, err=None, seen=None):
    def fake(q, limit=5, timelimit=None, news=False):
        if seen is not None:
            seen.append({"q": q, "timelimit": timelimit, "news": news})
        return list(hits), err
    monkeypatch.setattr(websearch, "search", fake)


def _json_by_url(monkeypatch, table):
    """Stub _get_json: table maps a URL substring to (data, error)."""
    def fake(url, post=None, timeout=10):
        for key, val in table.items():
            if key in url:
                return val
        return None, "HTTP 404"
    monkeypatch.setattr(L, "_get_json", fake)


def test_down_now_reads_status_page(monkeypatch):
    _json_by_url(monkeypatch, {"githubstatus.com": ({"status": {"description": "Partial Outage"},
        "incidents": [{"name": "Actions delayed", "status": "investigating",
                       "updated_at": "2026-11-19T10:00:00Z"}]}, None)})
    docs, meta = L.fetch("down_now", "Is GitHub down?")
    assert meta["resolved"] and meta["error"] is None and meta["source"] == "GitHub status page"
    assert "Partial Outage" in docs[0]["text"] and "Actions delayed" in docs[0]["text"]
    assert docs[0]["label"] == "Status page - githubstatus.com"
    assert docs[0]["text"].startswith("[untrusted:community]")


def test_status_page_failure_falls_back_to_incident(monkeypatch):
    _json_by_url(monkeypatch, {"githubstatus.com": (None, "HTTP 503")})
    _search_returns(monkeypatch, [{"title": "GitHub outage", "body": "b", "url": "https://n.com/a",
                                   "date": "2026-11-19T09:00:00+00:00", "source": "N"}])
    docs, meta = L.fetch("down_now", "Is GitHub down?")
    assert docs and "HTTP 503" in meta["error"]


def test_incident_newest_first_with_dates(monkeypatch):
    seen = []
    _search_returns(monkeypatch, [
        {"title": "old", "body": "b", "url": "https://a.com/1", "date": "2026-11-01T00:00:00+00:00", "source": "A"},
        {"title": "new", "body": "b", "url": "https://v.com/2", "date": "2026-11-17T22:01:21+00:00", "source": "The Verge"},
    ], seen=seen)
    docs, meta = L.fetch("incident", "What was the Microsoft outage about?")
    assert [d["title"] for d in docs] == ["new", "old"]
    assert docs[0]["label"] == "News - The Verge, 2026-11-17" and docs[0]["date"] == "2026-11-17"
    assert seen[0] == {"q": "What was the Microsoft outage about?", "timelimit": "m", "news": True}
    assert meta["source"] == "DuckDuckGo news, last month" and not meta["resolved"]


def test_incident_undated_hit_sorts_last(monkeypatch):
    _search_returns(monkeypatch, [
        {"title": "undated", "body": "b", "url": "https://a.com/1", "source": "A"},
        {"title": "dated", "body": "b", "url": "https://b.com/2", "date": "2026-11-10T00:00:00+00:00", "source": "B"},
    ])
    docs, _ = L.fetch("incident", "Microsoft outage")
    assert [d["title"] for d in docs] == ["dated", "undated"]
    assert docs[1]["label"] == "News - A"


def test_incident_falls_back_to_text_when_news_is_empty(monkeypatch):
    seen = []
    def fake(q, limit=5, timelimit=None, news=False):
        seen.append(news)
        return ([] if news else [{"title": "t", "body": "b", "href": "https://w.org/x"}]), None
    monkeypatch.setattr(websearch, "search", fake)
    docs, _ = L.fetch("incident", "Microsoft outage")
    assert seen == [True, False] and docs[0]["label"] == "Web - w.org"


def test_incident_falls_back_to_text_when_no_news_is_inside_the_window(monkeypatch):
    # Live 2026-12-03: "Why did AWS go down in October 2025?" -- the news
    # search returned five December 2026 AWS stories, all outside the window,
    # so the text search with the actual post-mortems was never run.
    def fake(q, limit=5, timelimit=None, news=False):
        if news:
            return [{"title": "AWS Trainium chips", "body": "AWS news", "url": "https://n.com/1",
                     "date": "2026-12-03T00:00:00+00:00", "source": "N"}], None
        return [{"title": "What Caused the AWS Outage", "body": "AWS DNS failure",
                 "href": "https://builtin.com/aws"}], None
    monkeypatch.setattr(websearch, "search", fake)
    docs, _ = L.fetch("incident", "Why did AWS go down in October 2025?")
    assert [d["label"] for d in docs] == ["Web - builtin.com"]


PY = [{"cycle": "3.10", "eol": "2026-10-31", "latest": "3.10.19"},
      {"cycle": "3.9", "eol": "2025-10-31", "latest": "3.9.25"}]


def test_eol_reads_cycle(monkeypatch):
    L._eol_slugs.cache_clear()
    _json_by_url(monkeypatch, {"all.json": (["python", "nodejs"], None), "/python.json": (PY, None)})
    docs, meta = L.fetch("eol", "Is Python 3.9 still supported?")
    assert meta["resolved"] and meta["source"] == "endoflife.date"
    assert "Python 3.9: support ended 2025-10-31 (" in docs[0]["text"]
    assert "latest 3.9.25" in docs[0]["text"]
    assert docs[0]["label"] == "endoflife.date - python 3.9"


def test_eol_alias_postgres(monkeypatch):
    L._eol_slugs.cache_clear()
    asked = []
    def fake(url, post=None, timeout=10):
        asked.append(url)
        if url.endswith("all.json"):
            return ["postgresql"], None
        return [{"cycle": "13", "eol": "2025-11-13", "latest": "13.22"}], None
    monkeypatch.setattr(L, "_get_json", fake)
    docs, meta = L.fetch("eol", "Is Postgres 13 still supported?")
    assert asked[-1] == "https://endoflife.date/api/postgresql.json" and meta["resolved"]


def test_eol_unknown_slug_falls_back_to_web(monkeypatch):
    L._eol_slugs.cache_clear()
    _json_by_url(monkeypatch, {"all.json": (["python"], None)})
    seen = []
    _search_returns(monkeypatch, [{"title": "Bun EOL", "body": "b", "href": "https://bun.sh/x"}], seen=seen)
    docs, meta = L.fetch("eol", "Is Bun 1.2 still supported?")
    assert seen[0]["q"] == "bun end of life" and not meta["resolved"] and docs


def test_search_error_reaches_meta(monkeypatch):
    _search_returns(monkeypatch, [], err="search failed: RuntimeError")
    docs, meta = L.fetch("howto", "How do I fix EACCES on npm install?")
    assert docs == [] and meta["error"] == "search failed: RuntimeError"


def test_compat_searches_last_year(monkeypatch):
    seen = []
    _search_returns(monkeypatch, [], seen=seen)
    L.fetch("compat", "Does Django 5 support Python 3.13?")
    assert seen[0]["timelimit"] == "y"


def test_news_searches_news_last_month(monkeypatch):
    seen = []
    _search_returns(monkeypatch, [{"title": "t", "body": "b", "href": "https://n.com/x",
                                   "date": "2026-11-20", "source": "N"}], seen=seen)
    docs, meta = L.fetch("news", "What happened to Microsoft recently?")
    assert seen[0] == {"q": "What happened to Microsoft recently?", "timelimit": "m", "news": True}
    assert meta["kind"] == "news" and docs[0]["label"].startswith("News - ")


def test_news_error_reaches_meta(monkeypatch):
    _search_returns(monkeypatch, [], err="search failed: RatelimitException")
    _, meta = L.fetch("news", "Any news about Slack?")
    assert meta["kind"] == "news" and meta["error"] == "search failed: RatelimitException"


def test_general_is_a_plain_search(monkeypatch):
    seen = []
    _search_returns(monkeypatch, [], seen=seen)
    _, meta = L.fetch("general", "What is Kubernetes?")
    assert seen[0]["news"] is False and seen[0]["timelimit"] is None and meta["kind"] == "general"


def test_news_and_general_replace_the_verdict():
    assert L.answer_only("news", "What happened to Microsoft recently?")
    assert L.answer_only("general", "What is Kubernetes?")


# ─────────────────────────────────────────────── Task 4: package safety (OSV)

REQ = "Is requests 2.31.0 safe? (pip)"


def osv(*vulns):
    return {"vulns": list(vulns)}


FIXED = {"id": "GHSA-9wx4-h78v-vm56", "aliases": ["CVE-2024-35195"], "summary": "Session verify bypass",
         "affected": [{"ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.32.0"}]}]}]}
UNFIXED = {"id": "GHSA-aaaa", "aliases": ["CVE-2026-1"], "summary": "x",
           "affected": [{"ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}]}]}]}
NO_CVE = {"id": "PYSEC-2026-1", "aliases": [], "summary": "y",
          "affected": [{"ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.32.0"}]}]}]}
OLD_FIX = {"id": "GHSA-old", "aliases": ["CVE-2018-1"], "summary": "z",   # fix older than the asked version
           "affected": [{"ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.20.0"}]}]}]}


@pytest.fixture
def stub(monkeypatch):
    """Stub _get_json by URL substring; `stub.table` is editable, `stub.posts` records OSV bodies."""
    class S:
        table = {"pypi.org/pypi/requests/json": ({"info": {"version": "2.34.2"}}, None),
                 "api.osv.dev": (osv(), None)}
        posts = []

    def fake(url, post=None, timeout=10):
        if post is not None:
            S.posts.append(post)
        for key, val in S.table.items():
            if key in url:
                return val
        return None, "HTTP 404"
    monkeypatch.setattr(L, "_get_json", fake)
    return S


def test_fixed_cve_advisory_reaches_verdict(stub):
    stub.table["api.osv.dev"] = (osv(FIXED), None)
    r = L.package_safety(REQ)
    assert [d["title"] for d in r["verdict_docs"]] == ["GHSA-9wx4-h78v-vm56"]
    v = r["verdict_docs"][0]
    assert v["text"].startswith("requests 2.31.0: ") and "CVE-2024-35195" in v["text"]
    assert "Fixed in 2.32.0." in v["text"] and v["source"] == "cve"
    assert v["url"] == "https://osv.dev/vulnerability/GHSA-9wx4-h78v-vm56"


def test_one_cve_filed_twice_is_one_advisory(stub):
    """Live 2026-11-28: OSV returns a GHSA and a PYSEC entry per CVE, so
    "Is requests 2.31.0 safe?" read "6 advisory document(s)" for 3 CVEs."""
    twin = dict(FIXED, id="PYSEC-2026-1873", aliases=["CVE-2024-35195"])
    stub.table["api.osv.dev"] = (osv(FIXED, twin, NO_CVE), None)
    r = L.package_safety(REQ)
    assert [d["title"] for d in r["verdict_docs"]] == ["GHSA-9wx4-h78v-vm56"]
    assert [d["label"] for d in r["answer_docs"]] == ["OSV - GHSA-9wx4-h78v-vm56", "OSV - PYSEC-2026-1"]


def test_unfixed_advisory_stays_out_of_verdict(stub):
    stub.table["api.osv.dev"] = (osv(UNFIXED), None)
    r = L.package_safety(REQ)
    assert r["verdict_docs"] == []
    assert "requests 2.31.0: unfixed advisory GHSA-aaaa, no fixed release yet" in r["answer_docs"][0]["text"]


def test_fix_older_than_checked_version_is_not_a_fix(stub):
    stub.table["api.osv.dev"] = (osv(OLD_FIX), None)
    r = L.package_safety(REQ)
    assert r["verdict_docs"] == [] and "no fixed release yet" in r["answer_docs"][0]["text"]


def test_no_cve_advisory_is_shown_only(stub):
    stub.table["api.osv.dev"] = (osv(NO_CVE), None)
    r = L.package_safety(REQ)
    assert r["verdict_docs"] == [] and r["answer_docs"][0]["label"] == "OSV - PYSEC-2026-1"


def test_clean_result_is_not_a_green_light(stub):
    r = L.package_safety("Is the requests package safe?")
    assert r["verdict_docs"] == []
    assert "OSV: no known advisories against requests 2.34.2" in r["answer_docs"][0]["text"]
    assert r["meta"]["resolved"] and r["meta"]["error"] is None


def test_question_version_is_checked_not_latest(stub):
    L.package_safety(REQ)
    assert stub.posts[-1] == {"version": "2.31.0", "package": {"name": "requests", "ecosystem": "PyPI"}}


def test_no_ecosystem_checks_every_registry_with_the_name(stub):
    # Was "prefers PyPI": that checked PyPI's placeholder for npm names
    # (tests/test_osv_ecosystem.py).
    stub.table["registry.npmjs.org/requests/latest"] = ({"version": "0.3.0"}, None)
    r = L.package_safety("Is the requests package safe?")
    assert r["meta"]["source"] == "OSV via PyPI, requests 2.34.2; npm, requests 0.3.0"
    assert [p["package"]["ecosystem"] for p in stub.posts[-2:]] == ["PyPI", "npm"]


def test_npm_when_only_npm_knows_it(stub):
    stub.table = {"registry.npmjs.org/left-pad/latest": ({"version": "1.3.0"}, None),
                  "api.osv.dev": (osv(), None)}
    r = L.package_safety("Is the left-pad package safe?")
    assert r["meta"]["source"] == "OSV via npm, left-pad 1.3.0"


def test_unknown_package_is_unresolved(stub):
    stub.table = {"api.osv.dev": (osv(), None)}
    r = L.package_safety("Is the zzqq package safe?")
    assert not r["meta"]["resolved"] and r["verdict_docs"] == [] and r["meta"]["error"]
    assert not any("no known advisories" in d["text"] for d in r["answer_docs"])


def test_osv_failure_is_an_error_not_clean(stub):
    stub.table["api.osv.dev"] = (None, "timeout")
    r = L.package_safety("Is the requests package safe?")
    assert r["meta"]["error"] == "timeout" and r["verdict_docs"] == []
    assert not any("no known advisories" in d["text"] for d in r["answer_docs"])


def test_lowest_newer_fix_is_named_in_version_order(stub):
    two = {"id": "GHSA-two", "aliases": ["CVE-2026-2"], "summary": "s",
           "affected": [{"ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.10.0"}]},
                                    {"type": "ECOSYSTEM", "events": [{"introduced": "2.31.0"}, {"fixed": "2.9.0"}]}]}]}
    stub.table["api.osv.dev"] = (osv(two), None)
    r = L.package_safety("Is requests 2.8.0 safe? (pip)")
    assert "Fixed in 2.9.0." in r["verdict_docs"][0]["text"]


def test_bare_a_or_b_is_a_comparison():
    assert L.kind("Postgres or MySQL for a new project?") == "compare"
    assert L.kind("React or Vue in 2026?") == "compare"


# ─────────────────────────────────────────────── final review fixes

def test_git_commit_fix_is_not_a_fixed_release(stub):
    """Review #2: PYSEC ranges carry GIT commits; a SHA is not a release."""
    git_only = {"id": "PYSEC-2026-9", "aliases": ["CVE-2026-9"], "summary": "s",
                "affected": [{"ranges": [{"type": "GIT", "repo": "https://github.com/psf/requests",
                                          "events": [{"introduced": "0"},
                                                     {"fixed": "74ea7cf7a6a27a4eeb2ae24e162bcc942a6706d5"}]}]}]}
    stub.table["api.osv.dev"] = (osv(git_only), None)
    r = L.package_safety(REQ)
    assert r["verdict_docs"] == [] and "no fixed release yet" in r["answer_docs"][0]["text"]


def test_fix_for_another_package_does_not_count(stub):
    other = {"id": "GHSA-o", "aliases": ["CVE-2026-8"], "summary": "s",
             "affected": [{"package": {"name": "requests-toolbelt", "ecosystem": "PyPI"},
                           "ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "9.0"}]}]}]}
    stub.table["api.osv.dev"] = (osv(other), None)
    assert L.package_safety(REQ)["verdict_docs"] == []


def test_verdict_row_names_its_cve_and_fix_in_the_paragraph(stub):
    """Review #3: the row behind "Yes, update now" reached the paragraph blank."""
    import answer_agent
    stub.table["api.osv.dev"] = (osv(FIXED), None)
    r = L.package_safety(REQ)
    ev = answer_agent.collect_evidence({"decision_advisories": r["verdict_docs"]})
    assert "CVE-2024-35195" in ev[0].label and "Fixed in 2.32.0" in ev[0].detail


def test_news_publisher_name_is_scrubbed_and_capped(monkeypatch):
    """Review #4: the publisher field sits outside the [untrusted] wrapper."""
    _search_returns(monkeypatch, [{"title": "t", "body": "b", "url": "https://n.com/a",
                                   "date": "2026-11-19T00:00:00+00:00", "source": "Evil\u200b" * 50}])
    docs, _ = L.fetch("incident", "Microsoft outage")
    label = docs[0]["label"]
    assert "\u200b" not in label and len(label) <= len("News - ") + 60 + len(", 2026-11-19")


def test_eol_never_answers_for_a_stray_word(monkeypatch):
    """Review #5: "go" in "should I go with Deno" picked Go, stated as fact."""
    L._eol_slugs.cache_clear()
    _json_by_url(monkeypatch, {"all.json": (["go", "python"], None)})
    seen = []
    _search_returns(monkeypatch, [{"title": "Bun EOL", "body": "b", "href": "https://bun.sh/x"}], seen=seen)
    docs, meta = L.fetch("eol", "Is Bun 1.2 still supported or should I go with Deno?")
    assert not meta["resolved"] and seen[0]["q"] == "bun end of life"


def test_eol_site_down_is_reported_not_called_missing(monkeypatch):
    L._eol_slugs.cache_clear()
    _json_by_url(monkeypatch, {"all.json": (None, "HTTP 503")})
    _search_returns(monkeypatch, [])
    _, meta = L.fetch("eol", "Is Python 3.9 still supported?")
    assert "endoflife.date unreachable" in meta["source"] and "HTTP 503" in meta["error"]


@pytest.mark.parametrize("q,want", [
    ("Is GitHub down?", True), ("Is Python 3.9 still supported?", True),
    ("Does Django 5 support Python 3.13?", True), ("Postgres or MySQL for a new project?", True),
    ("Does Chrome 131 fix CVE-2024-1234?", False),
    ("What does the latest Chrome update fix?", False),
    ("Kernel panic after update - how to fix?", False),
    ("Is Docker Desktop 4.36 safe to update? My container went down", False),
    ("VS Code updated and keeps freezing", False),
])
def test_answer_only_needs_no_update_or_security_words(q, want):
    """Review #1: an update/CVE question that also reads as how-to keeps its verdict."""
    assert L.answer_only(L.kind(q), q) is want



# ─────────────────────────────────────────────── deferred minors

def test_incident_text_hits_clear_the_news_error(monkeypatch):
    def fake(q, limit=5, timelimit=None, news=False):
        return (([], "search failed: RuntimeError") if news
                else ([{"title": "t", "body": "b", "href": "https://w.org/x"}], None))
    monkeypatch.setattr(websearch, "search", fake)
    docs, meta = L.fetch("incident", "Microsoft outage")
    assert docs and meta["error"] is None


def test_incident_reports_the_news_error_when_nothing_came_back(monkeypatch):
    def fake(q, limit=5, timelimit=None, news=False):
        return ([], "search failed: RuntimeError") if news else ([], None)
    monkeypatch.setattr(websearch, "search", fake)
    docs, meta = L.fetch("incident", "Microsoft outage")
    assert docs == [] and meta["error"] == "search failed: RuntimeError"


@pytest.mark.parametrize("q,want", [
    ("Should I use Postgres or MySQL for a new project?", "Postgres vs MySQL"),
    ("Which is better, Rust or Go?", "Rust vs Go"),
    ("is Postgres better than MySQL", "Postgres vs MySQL"),
    ("React vs. Vue in 2026?", "React vs Vue"),
    ("Which one should I pick for a new project?", "Which one should I pick for a new project?"),
])
def test_compare_searches_a_vs_b(monkeypatch, q, want):
    seen = []
    _search_returns(monkeypatch, [], seen=seen)
    L.fetch("compare", q)
    assert seen[0]["q"] == want


@pytest.mark.parametrize("q,want", [("npm install left-pad", True), ("Is the requests package safe?", True),
                                    ("How do I bake bread?", False)])
def test_has_package_cue(q, want):
    assert L.has_package_cue(q) is want


@pytest.mark.parametrize("pkg", ["lodash", "express", "django"])
def test_catalog_vendors_with_a_bare_package_cue_stay_on_the_feeds(pkg):
    assert L.kind(f"Is the {pkg} package safe?", vendors=[pkg]) != "package_safety"


@pytest.mark.parametrize("pkg", ["lodash", "express", "django"])
def test_catalog_vendors_named_with_their_registry_reach_osv(pkg):
    """lodash and express have no feed rows: "the feeds answer them" was npm
    CLI release notes (2026-11-28). A named registry is OSV's question."""
    assert L.kind(f"Is the {pkg} npm package safe?", vendors=[pkg]) == "package_safety"


# ─────────────────────────────────────────────── typo suggestions

def test_suggestion_only_names_resolve_typos_without_becoming_known():
    import vendor
    assert vendor.suggest("What happended to miscrosoft recently?") == "microsoft"
    assert vendor.suggest("Is Slaack down?") == "slack"          # insertion typo
    assert vendor.suggest("Is Zooom down?") == "zoom"
    assert not {"microsoft", "zoom", "teams", "slack"} & set(vendor.known_products())


def test_eol_states_past_and_future_against_today(monkeypatch):
    # The presenter can't tell "eol 2025-10-31" is past; the doc must say so.
    import datetime as dt
    L._eol_slugs.cache_clear()
    _json_by_url(monkeypatch, {"all.json": (["python"], None), "/python.json": (PY, None)})
    today = dt.date(2026, 11, 23)
    docs, _ = L._eol("Is Python 3.9 still supported?", today=today)
    assert "Python 3.9: support ended 2025-10-31 (1 year ago, as of 2026-11-23)" in docs[0]["text"]
    docs, _ = L._eol("Is Python 3.10 still supported?", today=dt.date(2026, 10, 1))
    assert "Python 3.10: supported until 2026-10-31 (30 days left, as of 2026-10-01)" in docs[0]["text"]


@pytest.mark.parametrize("q", [
    "Is Stack Overflow down?", "What about tears of the kingdom update?",
    "Is Snack safe?", "Read the terms of service", "Is Texas Instruments safe?",
    "Should I tease the new build?", "Is Smack a good XMPP library?",
])
def test_english_words_near_slack_or_teams_get_no_suggestion(q):
    """One substitution in a five-letter name scores 0.8, the general cutoff:
    "stack" -> Slack and "tears" -> Teams (review, 2026-11-22). The four
    suggestion-only names need a closer match."""
    import vendor
    assert vendor.suggest(q) not in vendor._SUGGEST_ONLY


# ─────────────────────────────────────────────── "Is X down?" (sweep 2026-11-25)

def test_stack_overflow_reads_its_status_page(monkeypatch):
    # "Is Stack Overflow down?" had no status host and was answered with AI
    # coding news that never named Stack Overflow.
    assert L.kind("Is Stack Overflow down?") == "down_now"
    _json_by_url(monkeypatch, {"stackstatus.net": ({"status": {"description": "All Systems Operational"},
                                                    "incidents": []}, None)})
    docs, meta = L.fetch("down_now", "Is Stack Overflow down?")
    assert meta["resolved"] and meta["source"] == "Stack Overflow status page"
    assert "All Systems Operational" in docs[0]["text"]


def test_is_x_down_news_must_name_x(monkeypatch):
    _search_returns(monkeypatch, [
        {"title": "Satya Nadella admits VS Code faded", "body": "IDEs...", "url": "https://w.com/1",
         "date": "2026-11-23T00:00:00+00:00", "source": "Windows Latest"},
        {"title": "Azure outage hits Europe", "body": "b", "url": "https://v.com/2",
         "date": "2026-11-22T00:00:00+00:00", "source": "The Verge"},
    ])
    docs, _ = L.fetch("incident", "Is Azure down?")
    assert [d["title"] for d in docs] == ["Azure outage hits Europe"]


def test_is_x_down_with_nothing_naming_x_says_so(monkeypatch):
    _search_returns(monkeypatch, [{"title": "Unrelated AI study", "body": "b", "url": "https://b.com/1",
                                   "date": "2026-11-24T00:00:00+00:00", "source": "B"}])
    docs, meta = L.fetch("incident", "Is Foobarqux down?")
    assert docs == [] and "Foobarqux" in meta["error"]


def test_about_subject_keeps_only_docs_naming_the_service():
    docs = [{"title": "Downdetector - Check real-time service problems", "text": "generic"},
            {"title": "Zorblaxio status", "text": "All good"}]
    assert L.about_subject("Is Zorblaxio down?", docs) == docs[1:]
    assert L.about_subject("What was the Microsoft outage about?", docs) == docs


def test_status_page_is_dated_when_read_not_when_last_edited(monkeypatch):
    # page.updated_at is when the page's settings last changed (stackstatus.net:
    # 2026-03-11). Dating the reading with it read as "was down as of 2026-03-11"
    # on an All Systems Operational page (sweep 6, 2026-11-30).
    _json_by_url(monkeypatch, {"stackstatus.net": ({"status": {"description": "All Systems Operational"},
        "incidents": [], "page": {"updated_at": "2026-03-11T07:34:53-07:00"}}, None)})
    docs, _ = L.fetch("down_now", "Is Stack Overflow down?")
    assert docs[0]["date"] == L._dt.date.today().isoformat()


# ─────────────────────────────────────────────── first-party incident tier

_GH_HISTORY = {"incidents": [
    {"name": "Disruption with Actions", "impact": "major", "status": "resolved",
     "created_at": "2026-11-20T10:00:00.000Z", "resolved_at": "2026-11-20T12:30:00.000Z",
     "shortlink": "https://stspg.io/abc",
     "incident_updates": [
         {"status": "postmortem", "body": "A configuration change exhausted the runner pool."},
         {"status": "resolved", "body": "This incident has been resolved."},
         {"status": "investigating", "body": "We are investigating delays in Actions."}]},
    {"name": "Pages degraded", "impact": "minor", "status": "resolved",
     "created_at": "2026-10-05T08:00:00.000Z", "resolved_at": "2026-10-05T09:00:00.000Z",
     "incident_updates": [{"status": "resolved", "body": "Pages builds have recovered."}]},
]}
_PRESS = {"title": "GitHub outage hits developers", "body": "b", "url": "https://n.com/a",
          "date": "2026-11-20T13:00:00+00:00", "source": "N"}


def test_incident_reads_the_status_history_before_the_press(monkeypatch):
    _json_by_url(monkeypatch, {"githubstatus.com/api/v2/incidents.json": (_GH_HISTORY, None)})
    _search_returns(monkeypatch, [_PRESS])
    docs, meta = L.fetch("incident", "What was the GitHub outage about?")
    first = docs[0]
    assert first["first_party"] and first["tier"] == L.FIRST_PARTY_TIER
    assert first["label"] == "Status page - githubstatus.com, 2026-11-20"
    assert first["date"] == "2026-11-20" and first["url"] == "https://stspg.io/abc"
    # The postmortem is what says why; it leads the body.
    assert "exhausted the runner pool" in first["text"]
    assert first["text"].startswith("[untrusted:community]")      # screened and wrapped like any web doc
    assert not docs[-1].get("first_party") and docs[-1]["title"] == _PRESS["title"]
    assert meta["resolved"] and meta["first_party"] == 2 and meta["error"] is None
    assert meta["source"].startswith("GitHub status history")


def test_incident_history_keeps_the_asked_window(monkeypatch):
    monkeypatch.setenv("MARAG_NOW", "2026-12-03")
    _json_by_url(monkeypatch, {"githubstatus.com": (_GH_HISTORY, None)})
    # Dated 20 November: outside the window. A news hit only -- a text search
    # hit carries no date, so one would be kept.
    monkeypatch.setattr(websearch, "search",
                        lambda q, limit=5, timelimit=None, news=False: ([_PRESS] if news else [], None))
    docs, _ = L.fetch("incident", "What was the GitHub outage in October 2026 about?")
    assert [d["title"] for d in docs] == ["Pages degraded"]


def test_unread_status_history_is_reported_not_silent(monkeypatch):
    _json_by_url(monkeypatch, {"githubstatus.com": (None, "HTTP 503")})
    _search_returns(monkeypatch, [_PRESS])
    docs, meta = L.fetch("incident", "What was the GitHub outage about?")
    assert docs and not any(d.get("first_party") for d in docs)
    assert not meta["resolved"] and meta["first_party"] == 0
    assert meta["error"] == "GitHub status history: HTTP 503"


def test_vendor_post_incident_page_is_first_party_and_leads(monkeypatch):
    _json_by_url(monkeypatch, {})
    _search_returns(monkeypatch, [
        {"title": "Microsoft outage: what we know", "body": "b", "url": "https://v.com/1",
         "date": "2026-11-13T22:00:00+00:00", "source": "The Verge"},
        {"title": "Post Incident Review", "body": "A latent bug in a gateway update.",
         "url": "https://azure.status.microsoft/en-us/status/history/",
         "date": "2026-11-12T00:00:00+00:00", "source": "Microsoft"}])
    docs, meta = L.fetch("incident", "What was the Microsoft outage about?")
    assert [bool(d.get("first_party")) for d in docs] == [True, False]
    assert docs[0]["tier"] == L.FIRST_PARTY_TIER and docs[1].get("tier") != L.FIRST_PARTY_TIER
    assert meta["first_party"] == 1 and meta["resolved"]
    assert docs[0]["label"] == "Vendor report - azure.status.microsoft, 2026-11-12"
    assert docs[1]["label"].startswith("News - The Verge")


def test_another_vendors_page_is_not_first_party(monkeypatch):
    # Cloudflare writing about a Microsoft outage is press, not the party.
    _json_by_url(monkeypatch, {})
    _search_returns(monkeypatch, [{"title": "Microsoft outage seen from our network", "body": "b",
                                   "url": "https://blog.cloudflare.com/x", "date": "", "source": "Cloudflare"}])
    docs, meta = L.fetch("incident", "What was the Microsoft outage about?")
    assert not docs[0].get("first_party") and meta["first_party"] == 0 and not meta["resolved"]


def test_google_cloud_history_shape(monkeypatch):
    _json_by_url(monkeypatch, {"status.cloud.google.com/incidents.json": ([
        {"external_desc": "Multiple services had issues in europe-west2.", "severity": "medium",
         "begin": "2026-10-20T06:00:00+00:00", "end": "2026-10-20T12:08:00+00:00",
         "uri": "incidents/Xs2X", "service_name": "Multiple Products",
         "most_recent_update": {"text": "# Incident Report\nAn external power disruption hit one zone."}}], None)})
    _search_returns(monkeypatch, [])
    docs, meta = L.fetch("incident", "What caused the Google Cloud outage?")
    assert docs[0]["first_party"] and docs[0]["url"] == "https://status.cloud.google.com/incidents/Xs2X"
    assert docs[0]["label"] == "Status page - status.cloud.google.com, 2026-10-20"
    assert "power disruption" in docs[0]["text"]


def test_an_old_incident_is_not_searched_in_the_last_month(monkeypatch):
    monkeypatch.setenv("MARAG_NOW", "2026-12-03")
    seen = []
    _json_by_url(monkeypatch, {})
    _search_returns(monkeypatch, [
        {"title": "CrowdStrike outage anniversary", "body": "b", "url": "https://n.com/late",
         "date": "2026-07-19T00:00:00+00:00", "source": "N"},
        {"title": "CrowdStrike update crashes Windows", "body": "b", "url": "https://n.com/then",
         "date": "2024-07-19T09:00:00+00:00", "source": "N"}], seen=seen)
    docs, _ = L.fetch("incident", "What was the CrowdStrike outage in July 2024 about?")
    assert seen and all(s["timelimit"] is None for s in seen)
    # Unbounded search, so the asked window does the cutting.
    assert [d["url"] for d in docs] == ["https://n.com/then"]


@pytest.mark.parametrize("payload", [{"incidents": "maintenance"}, {"incidents": [None, 3]},
                                     {"incidents": [{"incident_updates": [None, "x"]}]}])
def test_odd_statuspage_payloads_do_not_crash(monkeypatch, payload):
    _json_by_url(monkeypatch, {"githubstatus.com": (payload, None)})
    _search_returns(monkeypatch, [])
    L.fetch("incident", "What was the GitHub outage about?")


def test_odd_google_cloud_payloads_do_not_crash(monkeypatch):
    _json_by_url(monkeypatch, {"status.cloud.google.com": (
        [None, {"most_recent_update": "text", "begin": "2026-10-20T06:00:00+00:00"}], None)})
    _search_returns(monkeypatch, [])
    docs, _ = L.fetch("incident", "What caused the Google Cloud outage?")
    assert docs[0]["first_party"]


def test_a_window_older_than_the_history_is_reported(monkeypatch):
    # Statuspage keeps the latest 50 incidents: October 2018 is not "nothing happened".
    monkeypatch.setenv("MARAG_NOW", "2026-12-03")
    _json_by_url(monkeypatch, {"githubstatus.com": (_GH_HISTORY, None)})
    _search_returns(monkeypatch, [])
    docs, meta = L.fetch("incident", "Why was GitHub down in October 2018?")
    assert not docs and meta["first_party"] == 0
    assert meta["error"].startswith("GitHub status history reaches back only to 2026-10-05")


def test_incidents_without_a_shortlink_keep_their_own_url(monkeypatch):
    rows = {"incidents": [dict(name=n, id=i, created_at="2026-11-20T10:00:00Z") for n, i in
                          (("A", "a1"), ("B", "b2"))]}
    _json_by_url(monkeypatch, {"githubstatus.com": (rows, None)})
    _search_returns(monkeypatch, [])
    docs, _ = L.fetch("incident", "What was the GitHub outage about?")
    assert {d["url"] for d in docs} == {"https://www.githubstatus.com/incidents/a1",
                                        "https://www.githubstatus.com/incidents/b2"}


def test_only_the_vendors_own_path_on_a_shared_host_is_first_party(monkeypatch):
    _json_by_url(monkeypatch, {})
    _search_returns(monkeypatch, [
        {"title": "How we survived the AWS outage", "body": "b", "date": "", "source": "AWS",
         "url": "https://aws.amazon.com/blogs/startups/how-we-survived/"},
        {"title": "Summary of the AWS Service Event", "body": "b", "date": "", "source": "AWS",
         "url": "https://aws.amazon.com/message/101925/"}])
    docs, _ = L.fetch("incident", "What caused the AWS outage?")
    assert [d["url"] for d in docs if d.get("first_party")] == ["https://aws.amazon.com/message/101925/"]


def test_first_party_evidence_is_typed_for_the_guard():
    import answer_agent
    ev = answer_agent.collect_evidence({"live": {"answer_only": True}, "web": [
        {"title": "t", "text": "b", "url": "https://stspg.io/abc", "label": "Status page - x",
         "first_party": True, "tier": L.FIRST_PARTY_TIER},
        {"title": "u", "text": "b", "url": "https://n.com/a", "label": "News - N"}]})
    assert [e.source for e in ev] == ["incident", ""]


# ─────────────────────────────────────────── past-tense outage questions

@pytest.mark.parametrize("q", [
    "Why did AWS go down in October 2025?",
    "Why did AWS go down in May 2024?",
    "Why was GitHub down in February 2018?",
    "Why did Facebook go down in October 2021?",
    "Why were Heroku apps down on June 10, 2025?",
    "Why was the Cloudflare dashboard down on 2 November 2023?",
    "Why did so many big websites go down on June 8, 2021?",
    "Why did Cloudflare go down?",
    "Why was Teams down in November 2026?",
    # A failure at a named service, anchored in time, is an outage question.
    "Why did Git operations fail on GitHub in November 2025?",
    "Why did Azure AD authentication break on February 25, 2025?",
    "Why did Cloudflare WARP fail on 12 June 2025?",
    "What happened with CrowdStrike in July 2024?",
])
def test_past_tense_outage_questions_are_incidents(q):
    assert L.kind(q) == "incident"


@pytest.mark.parametrize("q,want", [
    # An update that slowed or shut down the user's machine is a regression
    # question: it keeps the feed path and its verdict.
    ("Did Firefox 120 slow down my PC?", None),
    ("Why did my laptop shut down after the Windows update?", None),
    ("Did the 6.17 kernel break grub on Fedora?", None),
    ("Why did Chrome crash after updating?", None),
    # A present-tense failure is still a how-to, even at a status-page vendor.
    ("How do I fix EACCES on npm install?", "howto"),
    ("Why does npm install fail with EACCES?", "howto"),
    # No time anchor: one user's failure, not an outage.
    ("Why did my GitHub push fail?", None),
    # "What happened" with no past date stays news.
    ("What happened to Microsoft recently?", "news"),
    # Is it down now is still the status page.
    ("Is GitHub down?", "down_now"),
    # Review, 2026-12-03: "go down" of a metric or the asker's own machine,
    # inflected phrasals, a year on one user's failure, "may" the verb, and
    # "what happened" to something other than the service. All as on main.
    ("Did my battery life go down after the update?", None),
    ("Why was my Mac slowing down after upgrading to Sonoma?", None),
    ("Was the server shutting down after the patch?", None),
    ("Why was my PC slow  down after the update?", None),
    ("Why did my download speed go down?", None),
    ("Why were my FPS going down in Windows 11?", None),
    ("Why did my GitHub push fail in March 2025?", None),
    ("Why did my npm install fail with EACCES in 2025?", "howto"),
    ("Why did my GitHub Actions job fail, I may have a bad token?", None),
    ("What happened to Microsoft's stock in 2024?", None),
])
def test_outage_cues_leave_regression_and_howto_questions_alone(q, want):
    assert L.kind(q) == want


# ─────────────────────────────────────────── products and regions name the vendor

@pytest.mark.parametrize("q,vendor", [
    ("Why were GCS uploads failing in us-central1?", "google cloud"),
    ("Why was europe-west2 down?", "google cloud"),
    ("Why did EC2 in ap-northeast-1 go down in 2019?", "aws"),
    ("Why did Seamless SSO and Entra Connect Sync fail in 2025?", "azure"),
    ("Why did the 1.1.1.1 DNS resolver stop working on 14 July 2025?", "cloudflare"),
    ("Why were Jira and Confluence sites down for weeks?", "atlassian"),
    ("Why did the Outlook.com sign-in break in 2024?", "microsoft"),
    # The vendor's own name wins over its product's.
    ("Was the GitHub Actions outage a GitHub problem?", "github"),
])
def test_a_product_or_region_names_its_vendor(q, vendor):
    assert L.incident_product(q) == vendor
    assert L.kind(q) == "incident"


@pytest.mark.parametrize("q,want", [
    # The asker's own job, or no time and no place, stays where it was.
    ("Why did my S3 upload fail in us-east-1?", None),
    ("Why was my BigQuery job failing in us-central1?", None),
    ("Is Jira worth it in 2025?", None),
    ("Why did Jira crash after the update?", None),
    # Bare words that only sometimes mean the product are not aliases.
    ("Why did the teams fail in 2024?", None),
])
def test_product_aliases_leave_other_questions_alone(q, want):
    assert L.kind(q) == want


def test_a_google_cloud_product_reads_the_google_cloud_history(monkeypatch):
    _json_by_url(monkeypatch, {"status.cloud.google.com/incidents.json": ([
        {"external_desc": "Cloud Storage errors in us-central1.", "begin": "2026-10-20T06:00:00+00:00",
         "uri": "incidents/abc"}], None)})
    _search_returns(monkeypatch, [])
    docs, meta = L.fetch("incident", "Why were GCS uploads failing in us-central1?")
    assert docs[0]["first_party"] and meta["source"].startswith("Google Cloud status history")
