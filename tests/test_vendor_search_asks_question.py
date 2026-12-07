"""The vendor-site search asks the question when the question is how/why/what changed.

Sweep 7 (2026-12-01): every vendor-site search was "<vendor> security fixes
<Month YYYY>", so "What changed in Python 3.13?" read security posts and
"How do I roll back a Docker image?" read Docker's security announcements.
Rust had no vendor site at all: "What does the Rust 2024 edition change?"
was answered from an unrelated release note.
"""
import pytest

import websearch


@pytest.fixture
def asked(monkeypatch):
    seen = []
    monkeypatch.setattr(websearch, "available", lambda: True)
    monkeypatch.setattr(websearch, "_ddg", lambda q, *a, **k: seen.append(q) or [])
    return seen


@pytest.mark.parametrize("q, vendor, site", [
    ("What changed in Python 3.13?", "python", "python.org"),
    ("How do I roll back a Docker image to the previous tag?", "docker", "docs.docker.com"),
    ("Why is my Kubernetes pod stuck in CrashLoopBackOff?", "kubernetes", "kubernetes.io"),
    ("What does the Rust 2024 edition change?", "rust", "rust-lang.org"),
    ("What is new in Node.js 26?", "node.js", "nodejs.org"),
])
def test_an_explanatory_question_is_what_the_vendor_site_is_searched_for(asked, q, vendor, site):
    websearch.trusted(q, [vendor])
    assert asked[0] == f"{q} site:{site}"


@pytest.mark.parametrize("q", ["What bugs were fixed in Chrome recently?",
                               "Is it safe to update Chrome?",
                               "Any security vulnerabilities in Chrome?"])
def test_an_update_question_still_searches_the_months_fixes(asked, q):
    websearch.trusted(q, ["chrome"])
    assert asked[0].startswith("chrome security fixes ")


def test_an_explanatory_answer_keeps_search_rank_not_date_order(monkeypatch):
    hits = [{"title": "What's New In Python 3.13", "body": "Summary of changes.",
             "href": "https://docs.python.org/3/whatsnew/3.13.html"},
            {"title": "Python 3.13.18 released", "body": "Nov 30, 2026 · security release.",
             "href": "https://blog.python.org/2026/11/release.html"}]
    monkeypatch.setattr(websearch, "available", lambda: True)
    monkeypatch.setattr(websearch, "_ddg", lambda q, *a, **k: hits if "site:" in q else [])
    docs, _ = websearch.trusted("What changed in Python 3.13?", ["python"])
    assert "whatsnew" in docs[0]["url"]


@pytest.mark.parametrize("q, vendor", [("Why is Chrome 131 vulnerable to CVE-2026-1234?", "chrome"),
                                       ("What changed in the Firefox 161 security fix?", "firefox")])
def test_a_security_question_with_why_or_changed_still_searches_the_months_fixes(asked, q, vendor):
    websearch.trusted(q, [vendor])
    assert asked[0].startswith(f"{vendor} security fixes ")


def test_a_security_question_with_why_keeps_newest_first(monkeypatch):
    hits = [{"title": "Stable Channel Update", "body": "Oct 1, 2026 · Security fixes.",
             "href": "https://chromereleases.googleblog.com/2026/10/old.html"},
            {"title": "Stable Channel Update", "body": "Dec 2, 2026 · Security fixes.",
             "href": "https://chromereleases.googleblog.com/2026/12/new.html"}]
    monkeypatch.setattr(websearch, "available", lambda: True)
    monkeypatch.setattr(websearch, "_ddg", lambda q, *a, **k: hits if "site:" in q else [])
    docs, _ = websearch.trusted("Why is Chrome 131 vulnerable to CVE-2026-1234?", ["chrome"])
    assert "2026/12/new" in docs[0]["url"]
