"""An answer may not call a service down when its status page says all is operational.

Demo sweep 6 (2026-11-30): "Is Stack Overflow down?" got "Stack Overflow was
down as of 2026-03-11 [Status page - stackstatus.net]" over a page reading
"Stack Overflow status: All Systems Operational." The citation was real and
the date was in the source, so nothing caught it.
"""
import pytest

import guardrail
from answer_agent import Evidence

LABEL = "Status page - stackstatus.net"
UP = [Evidence(label=LABEL, kind="web", title="Stack Overflow status",
               detail="[untrusted:community] Stack Overflow status: All Systems Operational. [/untrusted]")]
DOWN = [Evidence(label=LABEL, kind="web", title="Stack Overflow status",
                 detail="Stack Overflow status: Major System Outage. Incident: Site down - investigating.")]
CITE = f" [{LABEL}]"


def codes(answer, ev=UP, q="Is Stack Overflow down?"):
    return [v.code for v in guardrail.check(answer, ev, q).violations]


@pytest.mark.parametrize("answer", [
    "Stack Overflow was down as of 2026-12-01." + CITE,
    "Yes, Stack Overflow is currently down." + CITE,
    "Stack Overflow is experiencing an outage." + CITE,
])
def test_down_claim_over_operational_page_fails(answer):
    assert "status_conflict" in codes(answer)


@pytest.mark.parametrize("answer,ev", [
    ("Stack Overflow is not down; all systems are operational." + CITE, UP),
    ("No, Stack Overflow is up and running." + CITE, UP),
    ("Stack Overflow reports no outage." + CITE, UP),
    ("Stack Overflow is down: the status page reports a major system outage." + CITE, DOWN),
])
def test_correct_answers_are_not_flagged(answer, ev):
    assert "status_conflict" not in codes(answer, ev)
