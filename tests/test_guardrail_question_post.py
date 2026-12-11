"""A post that only asks whether something will break is not a report that it broke.

Live 2026-12-06: "Did anything break after the Tuesday patch?" listed "2.
Syncing connections may be broken after updating to v2.0.12 [Community -
r/Syncthing, 2025-12-18]". The post was "Will Update to New Version Break
Current Connections": a user asking before updating, who reported nothing.
"""
import pytest

import guardrail
from answer_agent import Evidence

SYNC = Evidence(
    label="Community - r/Syncthing, 2025-12-18", kind="community",
    title="Will Update to New Version Break Current Connections",
    detail="I have been using Syncthing happily fo several years, without incident. I just saw "
           "a message when I logged in that there is an update to v2.0.12 If I update to that "
           "version, will it break the connection I have to my several remote devices? I don't "
           "want to mess up what is working very well right now the way it is.")
ONEDRIVE = Evidence(
    label="Community - r/sysadmin, 2026-06-10", kind="community",
    title="KB5094126 Breaking OneDrive?",
    detail="Just noticed both my Windows 11 computers can no longer access OneDrive via Windows "
           "Explorer after todays updates. Uninstalling KB5094126 returns it to normal.")
Q = "Did anything break after the Tuesday patch?"


def codes(answer, ev=(SYNC, ONEDRIVE), q=Q):
    return [v.code for v in guardrail.check(answer, list(ev), q).violations]


@pytest.mark.parametrize("answer", [
    "OneDrive access was broken after the Tuesday patch [Community - r/sysadmin, 2026-06-10].\n"
    "1. OneDrive access was broken after the Tuesday patch [Community - r/sysadmin, 2026-06-10].\n"
    "2. Syncing connections may be broken after updating to v2.0.12 [Community - r/Syncthing, 2025-12-18].",
    "Updating Syncthing to v2.0.12 breaks remote connections [Community - r/Syncthing, 2025-12-18].",
])
def test_a_question_post_cited_as_a_failure_fails(answer):
    assert "question_as_report" in codes(answer)


@pytest.mark.parametrize("answer", [
    # The OneDrive post asks in its title but reports the failure in its body.
    "OneDrive access was broken after the Tuesday patch [Community - r/sysadmin, 2026-06-10].",
    # Saying the post asks is what it says.
    "One r/Syncthing user asked whether updating to v2.0.12 would break remote connections "
    "[Community - r/Syncthing, 2025-12-18].",
])
def test_a_report_or_a_post_described_as_asking_passes(answer):
    assert "question_as_report" not in codes(answer)


def test_a_question_title_with_the_symptoms_after_it_is_a_report():
    post = Evidence(label="Community - r/chrome, 2025-07-13", kind="community",
                    title="Anyone else having Chrome issues after recent update? (Lag, black screen, freezing)")
    answer = "Chrome is freezing after the recent update [Community - r/chrome, 2025-07-13]."
    assert "question_as_report" not in codes(answer, [post], "Is Chrome freezing after the update?")


def test_a_cant_title_is_a_report():
    # benchmark_1500: "Can't upgrade EKS cluster ... due to podEvictionFailure" read
    # as a question because it starts with "Can".
    post = Evidence(label="Community - r/aws", kind="community",
                    title="Can't upgrade EKS cluster Managed Node Group minor version due to podEvictionFailure")
    assert not guardrail._asks_only(post)
    post = Evidence(label="Community - r/Ubuntu", kind="community",
                    title="Can no longer use brightness slider on 26.04, on HP laptop screen")
    assert not guardrail._asks_only(post)
