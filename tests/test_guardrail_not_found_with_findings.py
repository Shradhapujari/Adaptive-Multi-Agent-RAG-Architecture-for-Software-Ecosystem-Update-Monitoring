"""An answer may not open with the not-found line and then list cited findings.

Live, 2026-12-03: "What broke in September?" got "I cannot find that
information in my source data." followed by "1. Logins were broken
[Community - Computerworld, Fri, 18 Se]." and two more cited items. The
refusal phrase made the whole answer read as an abstention, so it passed
check() with no note while its first line denied what the rest reported.
"""
import pytest

import guardrail
from answer_agent import NOT_FOUND, Evidence

CW = "Community - Computerworld, Fri, 18 Se"
REG = "Community - The Register"
EV = [Evidence(label=CW, kind="community", title="September update broke logins",
               detail="After the September update, logins were broken for many users."),
      Evidence(label=REG, kind="community", title="Printers stopped working",
               detail="Printing failed after the September patch.")]
Q = "What broke in September?"


def check(answer, ev=EV):
    return guardrail.check(answer, ev, Q)


@pytest.mark.parametrize("answer", [
    f"{NOT_FOUND}\n1. Logins were broken [{CW}].\n2. Printing failed [{REG}].",
    f"{NOT_FOUND}\n\nLogins were broken after the September update [{CW}].",
])
def test_not_found_over_cited_findings_fails(answer):
    v = check(answer)
    assert not v.ok
    assert "not_found_with_findings" in [x.code for x in v.violations]


def test_feedback_says_answer_or_reply_not_found_alone():
    v = check(f"{NOT_FOUND}\n1. Logins were broken [{CW}].")
    detail = next(x.detail for x in v.violations if x.code == "not_found_with_findings")
    assert "findings" in detail and NOT_FOUND in detail and "alone" in detail


@pytest.mark.parametrize("answer", [
    NOT_FOUND,
    f"  {NOT_FOUND}  ",
    # Findings first, an absence noted after them: no denial up front.
    f"Logins were broken after the September update [{CW}].",
])
def test_bare_not_found_or_plain_answer_passes(answer):
    assert "not_found_with_findings" not in [x.code for x in check(answer).violations]


def test_bare_not_found_still_ok():
    assert check(NOT_FOUND).ok
