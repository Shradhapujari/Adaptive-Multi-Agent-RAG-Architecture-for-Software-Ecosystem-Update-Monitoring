"""A question naming a version the retrieved releases do not hold says so.

Demo sweep 7 (2026-12-01): "Did rust v1.92.0 ship?" was answered "The release
notes for rust v1.99.1 do not mention rust v1.92.0", and "Is npm 10.2.0 safe to
update?" with "The latest version of npm is 12.2.3". The feed keeps about a
month per product, so neither version was there, and no answer said so.
"""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app_1  # noqa: E402
from answer_agent import PresentedAnswer  # noqa: E402


def _row(version, date, product="rust"):
    return {"title": f"{product} v{version}", "product": product, "version": version,
            "date": date, "notes": "release", "url": f"u/{version}", "is_cve": False}


RUST = [_row("1.99.1", "20261111"), _row("1.100.0", "20261126"), _row("1.100.1", "20261201")]


def _results(rows, names=("rust",), live=None):
    return {"grounding": SimpleNamespace(vendor_names=list(names), vendors=list(names)),
            "releases": rows, "live": live}


@pytest.mark.parametrize("q", ["Did rust v1.92.0 ship?", "Did rust 1.92.0 ship?"])
def test_a_v_prefixed_version_is_read_whole(q):
    # The app's own pattern read "v1.92.0" as "92.0", so the row was never picked.
    assert app_1._latest_release(RUST + [_row("1.92.0", "20251211")], q)["version"] == "1.92.0"


def test_a_missing_version_is_named_with_what_was_retrieved():
    assert app_1._missing_version_note(_results(RUST), "Did rust v1.92.0 ship?") == (
        "None of the 3 rust release(s) retrieved is 1.92.0; they run from "
        "1.99.1 (2026-11-11) to 1.100.1 (2026-12-01).")


@pytest.mark.parametrize("results, q", [
    (_results(RUST + [_row("1.92.0", "20251211")]), "Did rust v1.92.0 ship?"),  # it is there
    (_results(RUST), "Did rust ship a new release?"),                          # no version asked
    (_results([]), "Did rust v1.92.0 ship?"),                                  # nothing to compare
    # Two products: 3.9 is Python's, not Django's.
    (_results([_row("6.1.3", "20261201", "django")], ("django", "python")),
     "Is Django 5 compatible with Python 3.9?"),
    (_results(RUST, live={"answer_only": True}), "Is rust 1.92.0 still supported?"),
])
def test_no_note_when_it_would_not_be_true_or_not_be_ours(results, q):
    assert app_1._missing_version_note(results, q) == ""


def test_the_note_follows_the_verdict_lead(monkeypatch):
    dec = {"verdict": "insufficient_evidence"}
    lead = app_1.answer_agent.verdict_lead(dec)
    monkeypatch.setattr(app_1, "present_answer", lambda q, r, **kw: PresentedAnswer(
        text=f"{lead} The latest version of rust is 1.100.1.".strip(), mode="rule-based"))
    res = _results(RUST) | {"decision": dec}
    text = app_1._present_answer("Did rust v1.92.0 ship?", res).text
    note = app_1._missing_version_note(res, "Did rust v1.92.0 ship?")
    assert text.startswith(f"{lead} {note}".strip()), text
    assert text.endswith("The latest version of rust is 1.100.1.")
