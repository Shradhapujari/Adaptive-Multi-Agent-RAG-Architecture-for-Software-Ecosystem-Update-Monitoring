"""The verdict leads an answer only when the question asked for one.

Sweep 7 (2026-12-01): "Which Postgres version added logical replication?",
"What is Chrome 131?", "Why is Firefox crashing?" and "What broke printing in
the latest Windows update?" all opened "Patch now: N advisory document(s)..."
and never answered what was asked. The verdict is still computed and still
shown as a note; it is the headline only for a safety or should-I-update
question.
"""
import pytest

import answer_agent
from graph import asks_verdict

PATCH = {"verdict": "patch_urgently", "rationale": "5 advisory document(s) name this product"}


@pytest.mark.parametrize("q", [
    "Is it safe to update Firefox?",
    "Is it safe to update Firefox right now?",
    "Is npm 10.2.0 safe to update?",
    "Should I upgrade to Arch v2026.01.01?",
    "Do I need to update Chrome?",
    "Any security vulnerabilities in Python?",
    "Any security issues in Python?",
    "Any critical Linux updates today?",
    "Any WebRTC vulnerabilities in Chrome?",
    "Is iOS v4.2.0 vulnerable?",
    "What is the latest Linux CVE?",
    "Does Chrome 131 fix CVE-2024-1234?",
    "Is it worth upgrading to Node.js 26?",
    "Should I hold off on the Windows 11 update?",
])
def test_a_safety_or_update_question_asks_for_the_verdict(q):
    assert asks_verdict(q)


@pytest.mark.parametrize("q", [
    "Which Postgres version added logical replication?",
    "What is Chrome 131?",
    "What changed in Python 3.13?",
    "Why is Firefox crashing?",
    "What broke printing in the latest Windows update?",
    "Windows 11 update broke printing?",
    "Did the latest Chrome update break extensions?",
    "Did the latest Fedora 44 update delete your kernel and grub?",
    "Latest Chrome version?",
    "What is the latest Linux version?",
    "What is the latest version of Node.js?",
    "What bugs were fixed in Chrome recently?",
    "Linux updates today?",
    "Did rust v1.92.0 ship?",
])
def test_a_direct_question_does_not(q):
    assert not asks_verdict(q)


def test_a_hold_answers_a_breakage_question():
    # "Hold off: 3 reports of breakage" is the answer to "did it break?".
    q = "Did the latest Chrome update break extensions?"
    assert asks_verdict(q, "hold")
    assert not asks_verdict(q, "patch_urgently")


def test_the_lead_is_dropped_when_the_verdict_was_not_asked_for():
    assert answer_agent.verdict_lead(PATCH).startswith("Patch now")
    assert answer_agent.verdict_lead(PATCH | {"asked": True}).startswith("Patch now")
    assert answer_agent.verdict_lead(PATCH | {"asked": False}) == ""


def test_the_prompt_does_not_hand_the_model_an_unasked_verdict():
    prompt = answer_agent.build_cited_prompt("What is Chrome 131?", [],
                                             decision=PATCH | {"asked": False})
    assert "Patch now" not in prompt
    assert "Patch now" in answer_agent.build_cited_prompt(
        "Is it safe to update Chrome?", [], decision=PATCH | {"asked": True})


def test_the_paragraph_is_not_prefixed_with_an_unasked_verdict(monkeypatch):
    results = {"original_query": "What is Chrome 131?", "releases": [], "cve": [],
               "community": [], "web": [], "decision": PATCH | {"asked": False}}
    monkeypatch.setattr(answer_agent, "unresolved_products", lambda q, r: [])
    out = answer_agent.present_answer("What is Chrome 131?", results, model_spec="rule-based")
    assert not out.text.startswith("Patch now")


def test_the_console_records_whether_the_verdict_was_asked_for():
    import app_1
    for q, want in (("What is Chrome 131?", False), ("Is it safe to update Chrome?", True)):
        results = {"decision": dict(PATCH)}
        app_1._mark_asked(results, q)
        assert results["decision"]["asked"] is want
    none = {"decision": None}
    app_1._mark_asked(none, "What is Chrome 131?")
    assert none["decision"] is None


# Review of #263 (2026-12-07): these ask whether the reader is exposed, which
# is what the verdict answers, but matched no safety word, so "Patch now" was
# dropped from the answer while its badge still showed.
@pytest.mark.parametrize("q", [
    "Am I affected by Chrome 131?",
    "Is my Chrome 131 patched?",
    "Has Chrome 131 been fixed?",
    "Is my server exposed?",
    "Are we still unpatched on Linux 6.8?",
])
def test_an_exposure_question_asks_for_the_verdict(q):
    assert asks_verdict(q)


@pytest.mark.parametrize("q", [
    "What bugs were fixed in Chrome recently?",
    "What was patched in Chrome 131?",
    "Which Chrome versions are affected?",
])
def test_a_what_was_fixed_question_still_does_not(q):
    assert not asks_verdict(q)
