"""
The rewriter must say which path produced its output.

`answer_agent` already reports whether a paragraph was written by a model or
composed by rule, and the deployment notes promise that "rule-based prose is
never presented as model output". The rewriter returned a bare string, so a
rule-based keyword expansion was rendered under the heading "Query Rewriter
Agent — Llama 3.1 local" with nothing to distinguish it from a model rewrite.

On a host with no reachable Ollama -- Streamlit Community Cloud, where the
demo is deployed -- that is every run. Reported from the live app: the rewrite
"linux software update release changelog" appeared in 0.0s under the Llama
heading, which is the fallback's dictionary substitution, not a model.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("streamlit")
import app_1  # noqa: E402


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def read(self):
        import json
        return json.dumps(self._p).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _model(monkeypatch, payload=None, exc=None):
    def urlopen(*a, **k):
        if exc is not None:
            raise exc
        return _Resp(payload)
    monkeypatch.setattr(app_1.urllib.request, "urlopen", urlopen)
    # A new transport is a new model: drop rewrites cached from the last one.
    app_1._llama_rewrite.cache_clear()


def test_a_model_rewrite_is_labelled_as_one(monkeypatch):
    _model(monkeypatch, {"response": "linux kernel security patch notes"})
    rw = app_1.rewrite_query("linux update")
    assert rw.mode == "llm"
    assert rw.model == "llama3.1"
    assert rw.query == "linux kernel security patch notes"
    assert rw.note == ""


def test_wrapping_quotes_are_stripped_from_a_model_rewrite(monkeypatch):
    _model(monkeypatch, {"response": '"linux kernel security patch notes"'})
    assert app_1.rewrite_query("linux update").query == "linux kernel security patch notes"


def test_an_unreachable_model_is_labelled_rule_based(monkeypatch):
    _model(monkeypatch, exc=OSError("connection refused"))
    rw = app_1.rewrite_query("linux update")
    assert rw.mode == "rule-based"
    assert rw.model == ""
    assert "not reachable" in rw.note
    # Still returns a usable query -- degrading, not failing.
    assert rw.query.strip()


def test_an_empty_model_rewrite_falls_back_and_says_so(monkeypatch):
    _model(monkeypatch, {"response": "   "})
    rw = app_1.rewrite_query("linux update")
    assert rw.mode == "rule-based"
    assert "empty" in rw.note
    assert rw.query.strip()


def test_the_fallback_is_the_keyword_expansion_seen_in_the_demo(monkeypatch):
    # The exact string the live app showed under the Llama heading.
    _model(monkeypatch, exc=OSError("no ollama"))
    assert app_1.rewrite_query("linux update").query == "linux software update release changelog"


def test_rule_based_output_is_never_reported_as_a_model(monkeypatch):
    _model(monkeypatch, exc=OSError("no ollama"))
    rw = app_1.rewrite_query("anything at all")
    assert rw.mode != "llm" and not rw.model


# A rewrite is fetched alongside the question, never instead of it, so a
# rewrite that loses the product costs no recall. It does cost precision: the
# rows it brings in are about bugs and patches in general, and they compete
# with the product's own rows for the same few slots.

def test_a_rewrite_that_drops_the_product_falls_back_and_says_so(monkeypatch):
    _model(monkeypatch, {"response": "browser security patch release notes CVE"})
    rw = app_1.rewrite_query("What changed in Firefox this week?")
    assert rw.mode == "rule-based" and not rw.model
    assert "firefox" in rw.note
    assert "firefox" in rw.query


def test_a_rewrite_that_drops_the_version_falls_back_and_says_so(monkeypatch):
    _model(monkeypatch, {"response": "linux kernel bug fixes release notes"})
    rw = app_1.rewrite_query("Is Linux 6.18.21 stable?")
    assert rw.mode == "rule-based"
    assert "6.18.21" in rw.note
    assert "6.18.21" in rw.query


def test_a_rewrite_that_keeps_product_and_version_is_used(monkeypatch):
    _model(monkeypatch, {"response": "Linux kernel v6.18.21 stability bug fixes"})
    rw = app_1.rewrite_query("Is Linux 6.18.21 stable?")
    assert rw.mode == "llm"
    assert rw.query == "Linux kernel v6.18.21 stability bug fixes"


def test_an_alias_may_be_rewritten_to_the_product_it_names(monkeypatch):
    # "kernel" resolves to linux; a rewrite that says "linux" kept the product.
    _model(monkeypatch, {"response": "linux security patch notes"})
    assert app_1.rewrite_query("any kernel update?").mode == "llm"


def test_the_prompt_asks_for_names_and_versions_to_be_kept(monkeypatch):
    seen = []
    monkeypatch.setattr(app_1, "_llama_rewrite", lambda p: seen.append(p) or "firefox notes")
    app_1.rewrite_query("firefox update")
    assert "product names and version numbers" in seen[0]


# From the 2026-12-10 sweep (56 questions, live llama3.1). Requiring every
# detected name fell back on four rewrites that kept the product asked about:
# the detector also finds makers ("wordpress" beside "welcart") and common
# words ("integration"). One kept name is enough.

def test_a_rewrite_that_keeps_one_of_two_products_is_used(monkeypatch):
    _model(monkeypatch, {"response": "Welcart e-Commerce plugin security advisory patch"})
    rw = app_1.rewrite_query("Do I need to patch the Welcart WordPress plugin?")
    assert rw.mode == "llm"


def test_a_rewrite_that_keeps_no_named_product_still_falls_back(monkeypatch):
    _model(monkeypatch, {"response": "browser bookmark sync bug fixes"})
    rw = app_1.rewrite_query("Did the Chrome update break Firefox bookmarks?")
    assert rw.mode == "rule-based"


# The model also adds versions nobody asked about: "error (100)" on an iPhone
# became "iOS 14.8 update failed", and a Linux v6.18.0 question was rewritten
# to ask about v6.19.0. A fetched "14.8" ranks 14.8 rows first.

def test_a_rewrite_that_adds_a_version_falls_back_and_says_so(monkeypatch):
    _model(monkeypatch, {"response": "iOS 14.8 update failed with error 100"})
    rw = app_1.rewrite_query("The iPhone could not be updated, error 100")
    assert rw.mode == "rule-based"
    assert "14.8" in rw.note
    assert "14.8" not in rw.query
