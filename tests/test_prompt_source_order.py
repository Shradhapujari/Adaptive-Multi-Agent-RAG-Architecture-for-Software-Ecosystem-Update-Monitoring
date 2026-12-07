"""The model reads the sources the question asked about first.

Demo sweep 7 follow-up (2026-12-03): "What broke in September?" gave llama3.1
one r/MicrosoftEdge post as [S1] and five September 2026 Windows update pages
as [S2]-[S6]. It answered from S1 in 3 of 3 runs; with the pages first it used
them in 3 of 3. collect_evidence always put community before web, whatever was
asked. The order now follows the fallback paragraph's focus (#265).
"""
import pytest

import answer_agent as A
from answer_agent import Evidence


def _ev(kind):
    return Evidence(label=f"{kind} - x", kind=kind, title=kind, detail="d")


EV = [_ev(k) for k in ("answer", "release", "advisory", "cve", "community", "web")]


@pytest.mark.parametrize("q,want", [
    ("What broke in September?", ["answer", "web", "community", "release", "advisory", "cve"]),
    ("Why is Firefox crashing?", ["answer", "web", "community", "release", "advisory", "cve"]),
    ("Any CVEs in OpenSSL?", ["answer", "advisory", "cve", "release", "community", "web"]),
    ("Latest Chrome version?", ["answer", "release", "advisory", "cve", "community", "web"]),
    # A safety question is answered by releases and advisories, as in the paragraph.
    ("Is it safe to update Chrome?", ["answer", "release", "advisory", "cve", "community", "web"]),
])
def test_sources_are_ordered_by_what_the_question_asks(q, want):
    assert [e.kind for e in A.order_for_question(EV, q)] == want


def test_the_order_within_a_kind_is_kept():
    ev = [Evidence(label=f"web - {i}", kind="web", title="", detail="") for i in range(3)]
    assert A.order_for_question(ev, "What broke?") == ev


def test_the_prompt_gets_the_ordered_sources(monkeypatch):
    seen = {}
    def fake_prompt(query, evidence, *a, **k):
        seen["kinds"] = [e.kind for e in evidence]
        return "p"
    monkeypatch.setattr(A, "build_cited_prompt", fake_prompt)
    monkeypatch.setattr(A, "collect_evidence", lambda r, per_kind=4: [_ev("community"), _ev("web")])
    monkeypatch.setattr(A, "_resolve_spec", lambda s: "fake:x")

    class C:
        spec = "fake:x"
        def available(self): return True
        def generate(self, *a, **k): return ""
    import eval_harness.providers as P
    monkeypatch.setattr(P, "make_client", lambda s: C())
    A._present("What broke in September?", {"temporal": None})
    assert seen["kinds"] == ["web", "community"]
