"""An answer may not blame a failure on security vulnerabilities unless a source does.

Demo sweep 7 (2026-12-01): "Why is Firefox crashing?" got "Firefox is crashing
due to several security vulnerabilities fixed in version 161", then a list of
CVEs about frame poisoning and use-after-free. No advisory reports a crash and
no crash report names a vulnerability: llama3.1 joined the question's symptom
to the Patch-now advisories on its own, and every citation was real.
"""
import pytest

import guardrail
from answer_agent import Evidence

CVE = "Security Advisory - CVE-2026-135608 (affects firefox 153.8.0)"
POST = "Community - r/firefox"
EV = [Evidence(label=CVE, kind="cve", title="CVE-2026-135608",
               detail="Frame poisoning in the Layout component. This vulnerability "
                      "affects Firefox < 161."),
      Evidence(label=POST, kind="community", title="Firefox keeps crashing on startup",
               detail="Since this morning Firefox crashes every time I open a new tab.")]
Q = "Why is Firefox crashing?"


def codes(answer, ev=EV):
    return [v.code for v in guardrail.check(answer, ev, Q).violations]


@pytest.mark.parametrize("answer", [
    f"Firefox is crashing due to several security vulnerabilities fixed in version 161 [{CVE}].",
    f"The crashes are caused by a security flaw in the Layout component [{CVE}].",
    f"Firefox crashes because of CVE-2026-135608 [{CVE}].",
])
def test_blaming_a_crash_on_an_advisory_no_source_links_to_it_fails(answer):
    assert "unsourced_cause" in codes(answer)


@pytest.mark.parametrize("answer,ev", [
    # Reports the symptom and the advisories side by side, joins nothing.
    (f"Users report Firefox crashing when opening a new tab [{POST}]. Separately, "
     f"version 161 fixes a frame-poisoning flaw [{CVE}].", EV),
    # A source does tie the crash to the vulnerability.
    (f"Firefox crashes due to a use-after-free vulnerability [{CVE}].",
     [Evidence(label=CVE, kind="cve", title="CVE-2026-135608",
               detail="A use-after-free vulnerability causes a potentially exploitable crash.")]),
    # A non-security cause is outside this check.
    (f"Firefox is crashing due to a graphics driver bug [{POST}].", EV),
])
def test_reporting_without_joining_or_with_a_source_passes(answer, ev):
    assert "unsourced_cause" not in codes(answer, ev)
