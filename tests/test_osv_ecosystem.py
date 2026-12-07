"""A package question naming no ecosystem is checked on every registry that has it.

PyPI holds placeholder or squatted packages under most popular npm names
(lodash 0.0.1, jsonwebtoken 1.0.0, minimist 0.0.2), and package_safety took
the first registry that knew the name, PyPI. "Is the jsonwebtoken package 8.5.0
safe?" was checked against PyPI jsonwebtoken and came back clean; npm
jsonwebtoken 8.5.0 has three CVE advisories (live, 2026-12-02). 17 of 30
popular npm names reached OSV that way in the app.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_sources as L  # noqa: E402

JWT_CVE = {"id": "GHSA-8cf7-32gw-wr33", "aliases": ["CVE-2022-23539"], "summary": "Insecure key types",
           "affected": [{"ranges": [{"type": "SEMVER", "events": [{"introduced": "0"}, {"fixed": "9.0.0"}]}]}]}


@pytest.fixture
def registries(monkeypatch):
    """`table`: URL substring -> data (404 when absent). `osv`: ecosystem -> vulns."""
    class S:
        table, osv, posts = {}, {}, []

    def fake(url, post=None, timeout=10):
        if post is not None:
            S.posts.append(post)
            return {"vulns": S.osv.get(post["package"]["ecosystem"], [])}, None
        for key, val in S.table.items():
            if url.endswith(key):
                return (None, val) if isinstance(val, str) else (val, None)
        return None, "HTTP 404"
    monkeypatch.setattr(L, "_get_json", fake)
    return S


def test_an_asked_version_is_checked_only_where_it_was_released(registries):
    registries.table = {"pypi/jsonwebtoken/json": {"info": {"version": "1.0.0"}},
                        "npmjs.org/jsonwebtoken/latest": {"version": "9.0.3"},
                        "npmjs.org/jsonwebtoken/8.5.0": {"version": "8.5.0"}}
    registries.osv = {"npm": [JWT_CVE]}
    r = L.package_safety("Is the jsonwebtoken package 8.5.0 safe?")
    assert [p["package"]["ecosystem"] for p in registries.posts] == ["npm"]
    assert r["meta"]["source"] == "OSV via npm, jsonwebtoken 8.5.0"
    assert [d["title"] for d in r["verdict_docs"]] == ["GHSA-8cf7-32gw-wr33"]


def test_with_no_version_every_registry_that_has_the_name_is_checked(registries):
    registries.table = {"pypi/jsonwebtoken/json": {"info": {"version": "1.0.0"}},
                        "npmjs.org/jsonwebtoken/latest": {"version": "8.5.1"}}
    registries.osv = {"npm": [JWT_CVE]}
    r = L.package_safety("Is the jsonwebtoken package safe?")
    assert sorted(p["package"]["ecosystem"] for p in registries.posts) == ["PyPI", "npm"]
    assert r["meta"]["source"] == "OSV via PyPI, jsonwebtoken 1.0.0; npm, jsonwebtoken 8.5.1"
    # The advisory is found, and every line says which registry's package it is.
    assert [d["title"] for d in r["verdict_docs"]] == ["GHSA-8cf7-32gw-wr33"]
    assert r["verdict_docs"][0]["text"].startswith("npm jsonwebtoken 8.5.1: ")
    texts = [d["text"] for d in r["answer_docs"]]
    assert any("no known advisories against PyPI jsonwebtoken 1.0.0" in t for t in texts), texts


def test_two_clean_registries_each_name_their_package(registries):
    registries.table = {"pypi/lodash/json": {"info": {"version": "0.0.1"}},
                        "npmjs.org/lodash/latest": {"version": "4.18.1"}}
    texts = [d["text"] for d in L.package_safety("Is the lodash package safe?")["answer_docs"]]
    assert any("no known advisories against PyPI lodash 0.0.1" in t for t in texts), texts
    assert any("no known advisories against npm lodash 4.18.1" in t for t in texts), texts


def test_a_version_no_registry_released_is_unresolved_not_clean(registries):
    registries.table = {"pypi/moment/json": {"info": {"version": "0.12.1"}},
                        "npmjs.org/moment/latest": {"version": "2.31.0"}}
    r = L.package_safety("Is the moment package 4.0.0 safe?")
    assert registries.posts == [] and not r["meta"]["resolved"] and r["meta"]["error"]
    assert not any("no known advisories" in d["text"] for d in r["answer_docs"])


@pytest.mark.parametrize("q, table", [
    # npm timed out, PyPI has its placeholder: not "no known advisories
    # against PyPI jsonwebtoken 1.0.0" -- npm was never read.
    ("Is the jsonwebtoken package safe?",
     {"pypi.org/pypi/jsonwebtoken/json": {"info": {"version": "1.0.0"}},
      "registry.npmjs.org/jsonwebtoken/latest": "Timeout"}),
    ("Is the jsonwebtoken package 8.5.0 safe?",
     {"pypi.org/pypi/jsonwebtoken/8.5.0/json": {"info": {"version": "8.5.0"}},
      "registry.npmjs.org/jsonwebtoken/8.5.0": "HTTP 503"}),
])
def test_an_unread_registry_is_an_outage_not_an_absence(registries, q, table):
    registries.table = table
    r = L.package_safety(q)
    assert r["meta"]["error"], r["meta"]
    assert not r["answer_docs"] and not r["verdict_docs"]
    assert not registries.posts   # nothing checked, nothing called clean
