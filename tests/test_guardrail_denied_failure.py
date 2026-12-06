"""An answer may not deny the question's own word and then report the very failure it asked about.

Demo sweep 6 (2026-11-30): "Did today's (iOS) Google Authenticator update nuke
itself?" got "Today's Google Authenticator update did not nuke itself, but it
crashes on iOS 27, cutting off login codes [Web - tech-ish.com]". Every source
says 5.2.2 crashes on launch: the answer is yes. llama3.1 read the slang
literally, and no source says "nuke", so the denial had nothing behind it.
"""
import pytest

import guardrail
from answer_agent import Evidence

LABEL = "Web - tech-ish.com"
EV = [Evidence(label=LABEL, kind="web", title="Google Authenticator's latest update crashes on iOS 27",
               detail="Google Authenticator 5.2.2 crashes on iPhones running iOS 27, "
                      "cutting off login codes. Don't update yet.")]
Q = "Did today's (iOS) Google Authenticator update nuke itself?"
CITE = f" [{LABEL}]"


def codes(answer, q=Q, ev=EV):
    return [v.code for v in guardrail.check(answer, ev, q).violations]


@pytest.mark.parametrize("answer", [
    "Today's Google Authenticator update did not nuke itself, but it crashes on iOS 27, "
    "cutting off login codes." + CITE,
    "The update didn't nuke itself; however, version 5.2.2 crashes on launch on iOS 27." + CITE,
])
def test_denying_the_question_then_reporting_the_failure_fails(answer):
    assert "denied_failure" in codes(answer)


@pytest.mark.parametrize("answer,q", [
    ("Yes: Google Authenticator 5.2.2 crashes on launch on iOS 27." + CITE, Q),
    # The denied word is in a source, so the denial is grounded.
    ("The update does not crash on every iPhone, but it crashes on iOS 27." + CITE,
     "Does the Google Authenticator update crash?"),
    # A denial with no failure after it is a plain answer, not a contradiction.
    ("Python 3.9 did not reach end of life in 2024." + CITE, "Did Python 3.9 reach end of life in 2024?"),
])
def test_correct_answers_are_not_flagged(answer, q):
    assert "denied_failure" not in codes(answer, q)


def test_a_thread_titled_with_the_question_does_not_ground_the_word():
    # Live recheck 2026-12-01: the r/sysadmin thread the question came from was
    # in the evidence, titled with the question itself, so "nuke" looked sourced.
    thread = Evidence(label="Top comment - r/sysadmin, 84 upvotes", kind="community",
                      title=Q, detail="Post your credentials here and Ill see if it works for me.")
    answer = ("The Google Authenticator update did not nuke itself, but it crashed on some "
              "iPhones running iOS 27." + CITE)
    assert "denied_failure" in codes(answer, ev=[thread] + EV)


def test_the_failure_may_follow_in_a_later_line():
    # Live recheck 2026-12-01, web search empty: the denial stood alone and the
    # failure came in the list under it.
    news = Evidence(label="Community - entARABI, Tue, 01 De", kind="community",
                    title="Google fixes bug in Google Authenticator app preventing iPhone users "
                          "from accessing their accounts", detail="")
    answer = ("Google Authenticator did not nuke itself. \n1. Google fixes a bug in the Google "
              "Authenticator app that prevented iPhone users from accessing their accounts "
              "[Community - entARABI, Tue, 01 De].")
    assert "denied_failure" in codes(answer, ev=[news])


# Demo sweep 8 (2026-12-03): "Did anything break after the Tuesday patch?" got
# "The Tuesday patch did not break anything. [Community - The Register, Wed, 11
# No]" -- an all-clear from one title-only news item that says no such thing.
# The run's pool was not saved; the title below stands in for it.
REG = Evidence(label="Community - The Register, Wed, 11 No", kind="community",
               title="Microsoft fixes dozens of flaws in November Patch Tuesday", detail="")
TQ = "Did anything break after the Tuesday patch?"


@pytest.mark.parametrize("answer", [
    "The Tuesday patch did not break anything. [Community - The Register, Wed, 11 No]",
    "1. The Tuesday patch did not break anything. [Community - The Register, Wed, 11 No]",
    "No, the November update didn't break anything [Community - The Register, Wed, 11 No].",
])
def test_an_all_clear_no_source_states_fails(answer):
    assert "unsourced_all_clear" in codes(answer, TQ, [REG])


@pytest.mark.parametrize("answer,ev", [
    # A source that itself says nothing broke grounds the all-clear.
    ("The Tuesday patch did not break anything. [Community - The Register, Wed, 11 No]",
     [Evidence(label="Community - The Register, Wed, 11 No", kind="community",
               title="November Patch Tuesday didn't break anything, for once", detail="")]),
    ("The Tuesday patch did not break anything. [Community - The Register, Wed, 11 No]",
     [Evidence(label="Community - The Register, Wed, 11 No", kind="community",
               title="Patch Tuesday", detail="No reports of breakage so far this month.")]),
    # Saying the sources are silent is not an all-clear.
    ("The sources do not report anything breaking after the Tuesday patch. "
     "[Community - The Register, Wed, 11 No]", [REG]),
])
def test_a_sourced_all_clear_or_a_plain_gap_passes(answer, ev):
    assert "unsourced_all_clear" not in codes(answer, TQ, ev)


def test_a_partial_denial_with_the_failure_after_is_not_an_all_clear():
    answer = "The update does not crash on every iPhone, but it crashes on iOS 27." + CITE
    assert "unsourced_all_clear" not in codes(answer, "Does the Google Authenticator update crash?")
