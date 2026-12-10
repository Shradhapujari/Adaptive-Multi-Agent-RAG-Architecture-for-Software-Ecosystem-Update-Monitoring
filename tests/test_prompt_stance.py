"""The presenter prompt says what the verdict means for "is it safe to update?".

llama3.1 read "Patch now: 1 advisory document(s)..." as the reason it is NOT
safe and wrote "It is not safe to update Outlook." (live, 2026-12-10: Outlook,
Edge and Firefox). The guardrail rejected every draft, so the reader got the
rule-composed paragraph and never the model's. The prompt now states the
verdict as a yes or no.
"""
import pytest

import answer_agent
import guardrail
from answer_agent import Evidence, build_cited_prompt

EV = [Evidence(label="Security Advisory - CVE-2026-1", kind="advisory",
               title="CVE-2026-1", detail="Outlook flaw fixed by the update.")]
Q = "Is it safe to update Outlook?"


def prompt(verdict, rationale="1 advisory document(s) with a CVE id name this product"):
    return build_cited_prompt(Q, EV, decision={"verdict": verdict, "rationale": rationale})


def test_patch_now_is_stated_as_yes_update():
    p = prompt("patch_urgently")
    assert "yes, update now" in p
    assert "Never write that it is “not safe to update”" in p


def test_hold_is_stated_as_not_yet():
    p = prompt("hold")
    assert "not yet, hold off on this update" in p
    assert "Never tell the reader it is safe to update" in p


@pytest.mark.parametrize("verdict", ["safe", "update_with_caveat", "insufficient_evidence", None])
def test_other_verdicts_add_no_stance(verdict):
    assert "If the question asks whether to update" not in prompt(verdict)


def test_no_decision_no_stance():
    assert "If the question asks whether to update" not in build_cited_prompt(Q, EV)


@pytest.mark.parametrize("verdict", ["patch_urgently", "hold"])
def test_the_stance_sentence_does_not_trip_the_guardrail(verdict):
    """The model copies the prompt's words. "not a reason to avoid updating"
    matched the don't-update pattern and failed the first live drafts."""
    answer, _never = answer_agent._STANCE_IN_WORDS[verdict]
    if verdict == "patch_urgently":
        assert not guardrail._DONT_UPDATE.search(answer)
        assert not answer_agent._DENIES_PATCH.search(answer)
    else:
        assert not guardrail._GO_UPDATE.search(answer)
