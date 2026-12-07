"""A question asking for the latest hands the model the newest source first.

"What is the latest CVE for Linux?" (demo sweep 8, 2026-12-03) gave the model
ten advisories in feed order: [S1] dated 2026-11-20, the 2026-12-03 one [S2],
Sep and Oct entries mixed in after. llama3.1 answers from whatever is [S1].
The rule-based paragraph sorts its own list (#292); this is the prompt's order.
Sources of one kind now go newest first when the question says latest, newest
or most recent; undated ones go after the dated.
"""
import answer_agent as A
from answer_agent import Evidence


def _adv(cve, date):
    return Evidence(label=f"Security Advisory - {cve}" + (f", {date}" if date else ""),
                    kind="advisory", title=cve, detail="Linux kernel flaw.", date=date)


FEED = [_adv("CVE-2026-99635", "2026-11-20"), _adv("CVE-2026-143127", "2026-12-03"),
        _adv("CVE-2026-100018", "2026-11-30"), _adv("CVE-2026-93250", "2026-09-24"),
        _adv("CVE-2026-46300", "2026-10-28"), _adv("CVE-2026-00001", "")]
NEWEST_FIRST = ["CVE-2026-143127", "CVE-2026-100018", "CVE-2026-99635",
                "CVE-2026-46300", "CVE-2026-93250", "CVE-2026-00001"]


def test_a_latest_question_reads_advisories_newest_first():
    got = A.order_for_question(FEED, "What is the latest CVE for Linux?")
    assert [e.title for e in got] == NEWEST_FIRST


def test_newest_and_most_recent_count_too():
    for q in ("Newest Linux CVE?", "What are the most recent Linux CVEs?"):
        assert A.order_for_question(FEED, q)[0].title == "CVE-2026-143127"


def test_the_kind_order_still_comes_first():
    post = Evidence(label="Community - linux, 2026-12-03", kind="community",
                    title="post", detail="", date="2026-12-03")
    old = _adv("CVE-2020-1", "2020-01-01")
    got = A.order_for_question([post, old], "What is the latest CVE for Linux?")
    assert [e.kind for e in got] == ["advisory", "community"]


def test_without_latest_the_feed_order_is_kept():
    assert A.order_for_question(FEED, "Any CVEs in Linux?") == FEED



def test_the_prompt_numbers_the_newest_first(monkeypatch):
    seen = {}

    def fake_prompt(query, evidence, *a, **k):
        seen["labels"] = [e.label for e in evidence]
        return "p"

    monkeypatch.setattr(A, "build_cited_prompt", fake_prompt)
    monkeypatch.setattr(A, "collect_evidence", lambda r, per_kind=4: list(FEED))
    monkeypatch.setattr(A, "_resolve_spec", lambda s: "fake:x")

    class C:
        spec = "fake:x"
        def available(self): return True
        def generate(self, *a, **k): return ""

    import eval_harness.providers as P
    monkeypatch.setattr(P, "make_client", lambda s: C())
    A._present("What is the latest CVE for Linux?", {"temporal": None})
    assert seen["labels"][0].endswith("2026-12-03")
