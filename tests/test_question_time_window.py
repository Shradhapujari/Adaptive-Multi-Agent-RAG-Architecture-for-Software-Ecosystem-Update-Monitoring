"""The answer keeps to the time the question asked about.

Demo sweep 7 (2026-12-01): "What broke in September?" listed items dated
Nov 2026, May 2026 and Nov 2025 next to the one September post, and "Any
critical Linux updates today?" said "There are Linux kernel updates today"
over advisories dated Sep 16 to Nov 30. "September" resolved to no window at
all, and `ask()` never passed the window it did resolve to the presenter.
"""
from datetime import date

import pytest

import answer_agent as A
from answer_agent import Evidence
from temporal import resolve_temporal

TODAY = date(2026, 12, 2)


@pytest.mark.parametrize("q,start,end", [
    ("What broke in September?", date(2026, 9, 1), date(2026, 9, 30)),
    ("What changed in December?", date(2026, 12, 1), TODAY),
    ("Windows update from May 2025 broke wifi?", date(2025, 5, 1), date(2025, 5, 31)),
    ("Any Firefox crashes in february 2026?", date(2026, 2, 1), date(2026, 2, 28)),
])
def test_a_named_month_resolves_to_that_month(q, start, end):
    tr = resolve_temporal(q, now=TODAY)
    assert tr.window == (start, end), tr


@pytest.mark.parametrize("q", ["You may update now?", "May I update Chrome?", "What is the March of Dimes?"])
def test_a_month_word_that_is_not_a_date_resolves_to_nothing(q):
    assert resolve_temporal(q, now=TODAY).window is None


def _ev(label, date_, kind="community"):
    return Evidence(label=label, kind=kind, title=label, detail="broken", date=date_)


EV = [_ev("Community - r/chrome", "2026-05-19"),
      _ev("Community - r/MicrosoftEdge", "2026-09-29"),
      _ev("Community - r/edge", "2025-11-21"),
      _ev("Web - example.com", "")]


def test_dated_sources_outside_the_window_are_left_out_when_some_fall_inside():
    tr = resolve_temporal("What broke in September?", now=TODAY)
    kept, note, _ = A.scope_to_window(EV, {"temporal": tr})
    assert [e.label for e in kept] == ["Community - r/MicrosoftEdge", "Web - example.com"]
    assert "Sep 1, 2026" in note


def test_with_nothing_inside_the_window_all_stay_and_the_note_says_so():
    tr = resolve_temporal("Any critical Linux updates today?", now=TODAY)
    kept, note, none_inside = A.scope_to_window(EV, {"temporal": tr})
    assert kept == EV and none_inside
    assert note == "Dec 2, 2026"   # a label: the instruction goes in the prompt only


def test_undated_sources_alone_are_not_said_to_fall_outside_the_window():
    # Demo sweep 8 (2026-12-03): "Why did AWS go down in October 2025?" had
    # four on-topic web results, all undated, and the prompt said "No source
    # below is dated inside it" -- so the model refused to answer.
    tr = resolve_temporal("Why did AWS go down in October 2025?", now=TODAY)
    web = [_ev("Web - builtin.com", ""), _ev("Web - cnn.com", "")]
    kept, note, none_inside = A.scope_to_window(web, {"temporal": tr})
    assert kept == web and not none_inside
    assert note == "Oct 1, 2025 to Oct 31, 2025"


def test_the_verdicts_advisories_stay_so_the_lead_count_still_holds():
    tr = resolve_temporal("Any critical Linux updates this month?", now=TODAY)
    ev = [_ev("Security Advisory - CVE-1", "2026-11-20", kind="advisory"),
          _ev("Community - r/linux", "2026-12-01")]
    decision = {"verdict": "patch_urgently", "rationale": "1 advisory"}
    kept, _, _ = A.scope_to_window(ev, {"temporal": tr, "decision": decision})
    assert [e.label for e in kept] == [e.label for e in ev]
    assert [e.outside for e in kept] == [True, False]   # kept, but marked


def test_present_tense_words_do_not_scope_the_answer():
    tr = resolve_temporal("Is it safe to update Firefox right now?", now=TODAY)
    kept, note, _ = A.scope_to_window(EV, {"temporal": tr})
    assert kept == EV and note == ""


def test_no_window_changes_nothing():
    kept, note, _ = A.scope_to_window(EV, {"temporal": resolve_temporal("Is Chrome safe?", now=TODAY)})
    assert kept == EV and note == ""


# Demo sweep 8 (2026-12-03), and again live 2026-12-06: "Any critical security
# vulnerabilities in Linux this month?" listed five CISA KEV advisories dated
# Aug 27 to Oct 28 as the answer, never saying none was from this month. The
# verdict counts them, so they stay; the paragraph has to say where they sit.
KEV = [_ev("Security Advisory - CVE-2026-53362 (CISA US-CERT), 2026-08-27", "2026-08-27", kind="advisory"),
       _ev("Security Advisory - CVE-2026-46300 (CISA US-CERT), 2026-10-28", "2026-10-28", kind="advisory")]
MONTH = "Any critical security vulnerabilities in Linux this month?"
PATCH = {"verdict": "patch_urgently", "rationale": "2 advisory document(s) with a CVE id name this product"}


def test_with_no_advisory_inside_the_window_the_paragraph_says_so_first():
    tr = resolve_temporal(MONTH, now=TODAY)
    kept, note, _ = A.scope_to_window(KEV, {"temporal": tr, "decision": PATCH})
    assert all(e.outside for e in kept)
    text = A.deterministic_paragraph(MONTH, kept, note)
    assert text.startswith("All 2 advisory record(s) the feeds returned are dated outside "
                           "Dec 1, 2026 to Dec 2, 2026:"), text
    assert A.drop_verdict_denials(text, "patch_urgently") == text   # not cut under Patch now
    assert "advisory record(s) apply" not in text
    assert all(f"[{e.label}]" in text for e in KEV)   # the lead still counts both


def test_advisories_inside_and_outside_the_window_are_told_apart():
    tr = resolve_temporal(MONTH, now=TODAY)
    new = _ev("Security Advisory - CVE-2026-143127, 2026-12-01", "2026-12-01", kind="advisory")
    kept, note, _ = A.scope_to_window([new] + KEV, {"temporal": tr, "decision": PATCH})
    text = A.deterministic_paragraph(MONTH, kept, note)
    assert f"1 advisory record(s) apply: \u201c{new.title}\u201d [{new.label}]." in text, text
    assert "2 more advisory record(s) are dated outside Dec 1, 2026 to Dec 2, 2026:" in text, text
    assert A.drop_verdict_denials(text, "patch_urgently") == text


def test_the_prompt_marks_an_advisory_outside_the_window():
    tr = resolve_temporal(MONTH, now=TODAY)
    kept, _, _ = A.scope_to_window(KEV, {"temporal": tr, "decision": PATCH})
    assert "OUTSIDE the time frame asked about" in kept[0].line()


def test_undated_sources_alone_carry_a_no_dates_note():
    # Review of #287 (2026-12-07): with every source undated the window note
    # was dropped too, and the model dated an undated builtin.com page to
    # "October 20, 2025" because the question asked about October 2025.
    tr = resolve_temporal("Why did AWS go down in October 2025?", now=TODAY)
    web = [_ev("Web - builtin.com", ""), _ev("Web - cnn.com", "")]
    kept, note, none_inside = A.scope_to_window(web, {"temporal": tr})
    said = A.window_instruction(note, kept, none_inside)
    assert said.startswith("Oct 1, 2025 to Oct 31, 2025")
    assert "No source below carries a date" in said
    assert "No source below is dated inside it" not in said   # the refusal stays fixed


def test_dated_sources_keep_their_own_window_notes():
    tr = resolve_temporal("What broke in September?", now=TODAY)
    kept, note, none_inside = A.scope_to_window(EV, {"temporal": tr})
    assert A.window_instruction(note, kept, none_inside) == note            # one inside: bare label
    tr = resolve_temporal("Any critical Linux updates today?", now=TODAY)
    kept, note, none_inside = A.scope_to_window(EV, {"temporal": tr})
    assert "No source below is dated inside it" in A.window_instruction(note, kept, none_inside)
