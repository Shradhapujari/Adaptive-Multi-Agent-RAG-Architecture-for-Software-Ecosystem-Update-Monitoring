"""The console's trust fixes: a step deadline, the headline-version conflict
flag, the two-product compatibility route, the evidence line under a verdict
and the record of what the evaluator rejected."""
from __future__ import annotations

import os
import sys
import time
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import answer_agent
import app_1
import live_sources


# ── step deadline ────────────────────────────────────────────────────────
def test_a_step_past_the_deadline_returns_its_default():
    t0 = time.time()
    assert app_1._within(lambda: time.sleep(5) or "late", "gave up", seconds=0.1) == "gave up"
    assert time.time() - t0 < 2


def test_a_step_inside_the_deadline_returns_its_value_and_raises_its_error():
    assert app_1._within(lambda: 7, seconds=1) == 7
    try:
        app_1._within(lambda: 1 / 0, seconds=1)
    except ZeroDivisionError:
        return
    raise AssertionError("the step's own error was swallowed")


def test_a_step_sees_the_runs_outage_log():
    log = app_1._reset_fetch_errors()
    app_1._within(lambda: app_1._record_fetch_error("NVD", TimeoutError("x")), seconds=1)
    assert [e["agent"] for e in log] == ["NVD"]


# ── version conflict ─────────────────────────────────────────────────────
def _rel(version, day="20261101", product="chrome"):
    return {"product": product, "version": version, "date": day, "is_cve": False}


def test_a_newer_feed_build_than_the_stable_headline_is_flagged():
    head = {"product": "Chrome", "version": "157.0.8103.79", "channel": "stable"}
    res = {"releases": [_rel("159.0.8147.0"), _rel("157.0.8103.79")]}
    flags = app_1._version_conflicts(res, head, "Latest Chrome version?", today=date(2026, 12, 6))
    assert len(flags) == 1 and "v159.0.8147.0" in flags[0] and "stable channel" in flags[0]


def test_a_scheduled_release_is_flagged_as_not_shipped():
    head = _rel("27.0.0", product="node")
    res = {"releases": [_rel("27.1.0", "20261220", "node"), head]}
    flags = app_1._version_conflicts(res, head, "Latest Node.js version?", today=date(2026, 12, 6))
    assert "not shipped yet" in flags[0]


def test_an_advisory_fixed_version_above_the_headline_is_flagged():
    head = _rel("160.0.0", product="firefox")
    flags = app_1._version_conflicts({"releases": [head]}, head, "Is Firefox safe?",
                                     [{"Fixed in": "160.0.1"}, {"Fixed in": "3.2.1"}])
    assert len(flags) == 1 and "v160.0.1" in flags[0]


def test_no_flag_when_they_agree_or_the_question_names_a_version():
    head = _rel("160.0.0", product="firefox")
    res = {"releases": [head, _rel("159.0.0", product="firefox"), _rel("999.0.0", product="linux")]}
    assert app_1._version_conflicts(res, head, "Latest Firefox version?") == []
    res["releases"].append(_rel("161.0.0", product="firefox"))
    assert app_1._version_conflicts(res, head, "When was Firefox 160.0.0 released?") == []
    assert app_1._version_conflicts(res, None, "Latest Firefox version?") == []


# ── two-product compatibility ────────────────────────────────────────────
def test_two_products_and_how_they_sit_together_is_a_compatibility_question():
    pair = ["docker", "macos"]
    for q in ("Does Docker work on macOS?", "macOS plus Docker",
              "Will macOS 26 break Docker Desktop?", "Does Docker run on macOS 26?"):
        assert live_sources.kind(q, pair) == "compat", q
    # One product, or two asked about separately, is not.
    assert live_sources.kind("Does Docker work on my laptop?", ["docker"]) != "compat"
    assert live_sources.kind("Is it safe to update Chrome and Firefox?", ["chrome", "firefox"]) is None


def test_compat_scope_keeps_only_documents_naming_both():
    res = {"community": [{"title": "Docker Desktop broken after macOS 26.1"},
                         {"title": "Docker compose tips"}],
           "releases": [_rel("29.1.0", product="docker") | {"notes": "Fixes a crash on macOS."},
                        _rel("29.0.0", product="docker") | {"notes": "Linux only."},
                        _rel("26.1", product="macos") | {"notes": "Security content."}],
           "cve": []}
    cp = app_1._compat_scope(res, ["docker", "macos"])
    assert cp["both"] == 2 and len(res["community"]) == 1 and len(res["releases"]) == 1
    assert {n: r["version"] for n, r in cp["latest"].items()} == {"docker": "29.1.0", "macos": "26.1"}
    assert "Docker + macOS" in app_1._compat_caption(cp)


# ── evidence line ────────────────────────────────────────────────────────
def test_basis_line_counts_documents_and_sources():
    used = {"security": [{"CISA KEV": "yes"}] * 3 + [{"CISA KEV": ""}] * 7,
            "patches": [{}], "pages": []}
    assert app_1._basis_line(used, [1, 2]) == (
        "Based on 10 advisories from 2 sources (CISA KEV, NVD), 1 release and "
        "2 community reports.")
    assert app_1._basis_line({"security": [{"CISA KEV": ""}]}, []) == (
        "Based on 1 advisory from 1 source (NVD).")
    assert "No advisory" in app_1._basis_line({}, [])


# ── what the agents caught ───────────────────────────────────────────────
def test_agent_catches_name_the_rejection_and_what_the_retry_did():
    fixed = answer_agent.PresentedAnswer("ok", "llm", "m", rejections=["cites CVE-1 not in the sources"])
    lines = app_1._agent_catches({"mislabelled_dropped": 2, "retry": None}, fixed)
    assert any("2 feed rows" in x for x in lines)
    assert any("CVE-1" in x for x in lines) and any("Retry fixed it" in x for x in lines)
    failed = answer_agent.PresentedAnswer("ok", "rule-based", rejections=["x"])
    assert any("did not fix" in x for x in app_1._agent_catches({}, failed))
    assert app_1._agent_catches({}, answer_agent.PresentedAnswer("ok", "llm")) == []


# ── compatibility headline guardrail ─────────────────────────────────────
_UNSLOTH = ('The top-voted Reddit answer to this question says "I just had the same issue. '
            'Run this for the container and it will fix it - docker exec unsloth '
            'unsloth-llama-update then docker restart unsloth"')


def test_compat_scope_counts_release_notes_and_advisories_apart_from_posts():
    res = {"community": [{"title": "Docker Desktop broken after macOS 26.1"}],
           "releases": [_rel("29.0.0", product="docker") | {"notes": "Linux only."}],
           "cve": []}
    cp = app_1._compat_scope(res, ["docker", "macos"])
    assert cp["both"] == 1 and cp["verified"] == 0


_REL = answer_agent.Evidence("Release Notes - Docker v4.40, 2026-11-02", "release", "Docker 4.40")
_POST = answer_agent.Evidence("Reddit - unsloth container", "community", "unsloth")
_OK = "Docker Desktop 4.40 lists macOS 26 as supported in its release notes."


def _said(text, *ev):
    return answer_agent.PresentedAnswer(text, "llm", evidence=list(ev))


def test_a_community_post_never_becomes_the_compat_headline():
    # The live case (2026-12-06): one Reddit post named both, and its quote led.
    cp = {"products": ["docker", "macos"], "latest": {}, "both": 1, "verified": 0}
    line = _UNSLOTH + " on macOS"
    assert app_1._compat_headline(line, cp, _said(f"{line} [{_POST.label}].", _POST)) == ""


def test_a_forum_quote_is_not_the_headline_even_beside_a_release_note():
    # A release note naming both is in the pool, but the line is the Reddit quote.
    cp = {"products": ["docker", "macos"], "latest": {}, "both": 2, "verified": 1}
    line = _UNSLOTH + " on macOS"
    said = _said(f"{line} [{_POST.label}].", _REL, _POST)
    assert app_1._compat_headline(line, cp, said) == ""
    # Even miscited to the release note, a quoted forum post stays out.
    said = _said(f"{line} [{_REL.label}].", _REL, _POST)
    assert app_1._compat_headline(line, cp, said) == ""


def test_a_compat_headline_must_cite_a_release_note_or_advisory():
    cp = {"products": ["docker", "macos"], "latest": {}, "both": 2, "verified": 1}
    assert app_1._compat_headline(_OK, cp, _said(f"{_OK[:-1]} [{_REL.label}].", _REL)) == _OK
    # Uncited, or cited only to a post: not tied to a checked source.
    assert app_1._compat_headline(_OK, cp, _said(_OK, _REL)) == ""
    assert app_1._compat_headline(_OK, cp, _said(f"{_OK[:-1]} [{_POST.label}].", _REL, _POST)) == ""
    assert app_1._compat_headline(_OK, cp, None) == ""


def test_a_compat_headline_must_name_both_products():
    cp = {"products": ["docker", "macos"], "latest": {}, "both": 2, "verified": 1}
    line = "Docker Desktop 4.40 fixes a crash on startup."
    assert app_1._compat_headline(line, cp, _said(f"{line[:-1]} [{_REL.label}].", _REL)) == ""
    assert app_1._compat_headline("", cp, _said("", _REL)) == ""


def test_compat_fallback_does_not_deny_a_release_note_it_has():
    # verified > 0 but no usable headline: "No release note or advisory
    # covers ..." would contradict the caption beneath it.
    cp = {"products": ["docker", "macos"], "latest": {}, "both": 2, "verified": 1}
    head = app_1._compat_fallback(cp)
    assert "No release note or advisory" not in head and "Docker + macOS" in head
    cp0 = dict(cp, verified=0)
    assert "No release note or advisory covers Docker + macOS" in app_1._compat_fallback(cp0)
    assert "No feed document" in app_1._compat_fallback(dict(cp0, both=0))


def test_the_docker_starter_is_off_the_home_page():
    assert "Does Docker work on macOS?" not in app_1.EXAMPLES
    assert len(app_1.EXAMPLES) == len(set(app_1.EXAMPLES)) >= 4
