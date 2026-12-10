"""Advice to update fails the guardrail when the verdict is "not enough evidence".

"Should I upgrade to Arch v2026.01.01?" was answered "You should upgrade to
Arch v2026.01.01." under an insufficient-evidence verdict in sweep 6
(2026-11-30). The cited web pages only said the release exists and which kernel
it ships, so the advice stood on nothing, and with no verdict line above the
answer no check looked at it.
"""
import pytest

import guardrail
from answer_agent import Evidence

EV = [Evidence(label="Web - linuxcompatible.org", kind="web",
               title="Arch Linux 2026.01.01", detail="The current release version is 2026.01.01."),
      Evidence(label="Web - 9to5linux.com", kind="web", title="Arch Linux 2026.01.01 released",
               detail="Powered by the Linux 6.18 LTS kernel series.")]
Q = "Should I upgrade to Arch v2026.01.01?"
FACTS = ("\n\n1. The current release version is 2026.01.01 [Web - linuxcompatible.org].\n"
         "2. It ships the Linux 6.18 LTS kernel [Web - 9to5linux.com].")


def codes(answer, verdict):
    return [v.code for v in guardrail.check(answer, EV, Q, verdict=verdict).violations]


@pytest.mark.parametrize("advice", [
    "You should upgrade to Arch v2026.01.01.",
    "It is safe to upgrade to Arch v2026.01.01.",
    "Go ahead and update to Arch v2026.01.01.",
    "I recommend upgrading to Arch v2026.01.01.",
])
def test_go_ahead_under_insufficient_evidence_fails(advice):
    assert "advice_without_verdict" in codes(advice + FACTS, "insufficient_evidence")


@pytest.mark.parametrize("advice", [
    # Live, 2026-12-10: "It is not safe to update Microsoft Outlook." passed
    # under a "Not enough evidence" headline.
    "It is not safe to upgrade to Arch v2026.01.01.",
    "Do not upgrade to Arch v2026.01.01 yet.",
])
def test_stay_put_under_insufficient_evidence_fails_too(advice):
    assert "advice_without_verdict" in codes(advice + FACTS, "insufficient_evidence")


@pytest.mark.parametrize("answer", [
    "The sources do not say whether you should upgrade to Arch v2026.01.01." + FACTS,
    "I cannot tell if it is safe to upgrade to Arch v2026.01.01." + FACTS,
    "The current release version is 2026.01.01 [Web - linuxcompatible.org].",
])
def test_reporting_without_advice_passes(answer):
    assert "advice_without_verdict" not in codes(answer, "insufficient_evidence")


@pytest.mark.parametrize("verdict", ["safe", "", None])
def test_advice_is_left_alone_when_a_verdict_backs_it(verdict):
    assert "advice_without_verdict" not in codes("You should upgrade to Arch v2026.01.01." + FACTS,
                                                 verdict)
