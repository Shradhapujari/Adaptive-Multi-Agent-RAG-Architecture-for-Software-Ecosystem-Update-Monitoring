"""A package OSV cleared is stated as OSV states it, not called safe.

Sweep 7 (2026-12-01): "Is lodash npm safe?" -> "The lodash npm is safe" and
"Is the requests library safe to use?" -> "The requests library is safe to
use", from one source that says "OSV: no known advisories against lodash
4.18.1". The version and the "known" were dropped: a green light that
live_sources.package_safety says a clean result must never become.
"""
import answer_agent
import live_sources


def _clean_osv(monkeypatch, name="lodash", version="4.18.1"):
    monkeypatch.setattr(live_sources, "_latest", lambda n, e: (version if e == "npm" else None, None))
    monkeypatch.setattr(live_sources, "_get_json", lambda url, post=None: ({}, None))
    pkg = live_sources.package_safety(f"Is {name} npm safe?")
    return {"original_query": f"Is {name} npm safe?", "releases": [], "cve": [], "community": [],
            "web": pkg["answer_docs"], "decision": None,
            "live": pkg["meta"] | {"answer_only": True}}


def test_a_clean_package_is_stated_without_a_model(monkeypatch):
    results = _clean_osv(monkeypatch)
    monkeypatch.setattr(answer_agent, "unresolved_products", lambda q, r: [])
    monkeypatch.setattr(answer_agent, "_resolve_spec",
                        lambda s: (_ for _ in ()).throw(AssertionError("model called")))
    out = answer_agent.present_answer("Is lodash npm safe?", results, model_spec="ollama:llama3.1")
    assert out.text == ("No known vulnerabilities: OSV lists no advisories against "
                        "lodash 4.18.1 [OSV - lodash 4.18.1].")
    assert " is safe" not in out.text


def test_a_package_with_advisories_still_goes_to_the_presenter(monkeypatch):
    results = _clean_osv(monkeypatch)
    results["web"][0]["body"] = "lodash 4.18.1: unfixed advisory GHSA-x, no fixed release yet."
    results["web"][0]["label"] = "OSV - GHSA-x"
    called = []
    monkeypatch.setattr(answer_agent, "unresolved_products", lambda q, r: [])
    monkeypatch.setattr(answer_agent, "_resolve_spec", lambda s: called.append(s))
    answer_agent.present_answer("Is lodash npm safe?", results, model_spec="ollama:llama3.1")
    assert called
