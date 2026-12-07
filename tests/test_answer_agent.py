"""
Tests for the Answer Presenter agent.

Two things matter here and neither needs a model:

  1. the offline path must still cite -- an evidence-free paragraph is the
     failure this agent exists to prevent;
  2. the mode must be reported honestly, so a demo never shows rule-based
     prose while implying a model wrote it.

Offline: no network. The LLM path is exercised with a stub client injected
through the provider factory.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import answer_agent  # noqa: E402
import guardrail  # noqa: E402
from eval_harness.benchmarks import is_abstention  # noqa: E402
from answer_agent import (  # noqa: E402
    Evidence, build_cited_prompt, collect_evidence, deterministic_paragraph, present_answer,
)

RESULTS = {
    "releases": [
        {"product": "Linux", "version": "6.18.21", "date": "2026-08-28",
         "notes": "In the Linux kernel, the following vulnerability has been "
                  "resolved:\n\nnet: lwtunnel: Drop skb metadata before LWT "
                  "encapsulation",
         "security": ["SECURITY"], "url": "https://example.invalid/linux"},
        {"product": "Django", "version": "5.2.1", "date": "2026-08-20",
         "notes": "Routine bugfix release.", "security": [], "url": ""},
    ],
    "cve": [{"title": "CVE-2026-1234 discussed in r/netsec", "subreddit": "netsec",
             "date": "2026-08-30", "url": "https://example.invalid/cve"}],
    "community": [{"title": "6.18.21 upgrade went fine", "subreddit": "linux",
                   "date": "2026-08-31", "sentiment": "Positive", "url": ""}],
}


def _no_env(monkeypatch):
    for k in ("PRESENTER_MODEL", "MARAG_LLM"):
        monkeypatch.delenv(k, raising=False)


def _no_model(monkeypatch, spec=None):
    """Stand in for model_select's probe -- these tests do not touch the network."""
    monkeypatch.setattr(answer_agent, "_selected_spec", lambda: spec)


def test_evidence_labels_carry_source_name_and_date():
    ev = collect_evidence(RESULTS)
    labels = [e.label for e in ev]
    # The Linux row in RESULTS is advisory-shaped -- its notes are a kernel CVE
    # description -- so it is now labelled as one. Calling it "Release Notes -
    # Linux v6.18.21" told the reader a version by that name shipped; the
    # number in an advisory row is the *affected* version. Expectation changed
    # deliberately with vendor.classify_record. A kernel CVE carries no
    # version at all: the feed's is scraped from free text (vendor.describe_record).
    assert "Security Advisory - Linux advisory, 2026-08-28" in labels
    assert "Release Notes - Django v5.2.1, 2026-08-20" in labels
    # Rows from /api/reddit/query/cve are Reddit posts, not advisory records.
    # "CVE Feed" claimed a security feed had reported them; the endpoint
    # returns unfiltered community posts, so it is cited as a discussion.
    assert "Security Discussion - r/netsec, 2026-08-30" in labels
    assert "Community - r/linux, 2026-08-31" in labels


def test_release_notes_newlines_are_collapsed():
    # Raw kernel notes arrive with hard newlines; a citation line broken across
    # lines corrupts the bracketed prose.
    ev = collect_evidence(RESULTS)
    assert "\n" not in ev[0].detail
    assert "net: lwtunnel" in ev[0].detail


def test_deterministic_paragraph_cites_every_kind():
    ev = collect_evidence(RESULTS)
    text = deterministic_paragraph("Any critical Linux updates today?", ev,
                                   window_note="Aug 31, 2026")
    # Four kinds now, each counted on its own: a shipped release, an advisory
    # record, a Reddit security thread, and a community post. One count
    # covering the advisory and the thread overstated how much security
    # reporting existed -- an NVD record and an r/netsec post are not the same
    # kind of evidence.
    assert "[Release Notes - Django v5.2.1, 2026-08-20]" in text
    assert "1 advisory record(s) apply" in text
    assert "[Security Advisory - Linux advisory, 2026-08-28]" in text
    assert "Community security discussion adds 1 post(s)" in text
    assert "[Security Discussion - r/netsec, 2026-08-30]" in text
    assert "[Community - r/linux, 2026-08-31]" in text
    assert "Aug 31, 2026" in text
    # One paragraph, not a bullet template.
    assert "\n" not in text and "•" not in text


def test_empty_results_say_so_without_inventing():
    text = deterministic_paragraph("anything?", [])
    assert "[" not in text
    assert "no grounded answer" in text


def test_offline_mode_is_labelled_rule_based(monkeypatch):
    _no_env(monkeypatch)
    _no_model(monkeypatch)
    out = present_answer("Any critical Linux updates today?", RESULTS)
    assert out.mode == "rule-based"
    assert out.model == ""
    assert out.note == "no presenter model configured or reachable"
    assert out.evidence


def test_prompt_names_the_bracket_rule_and_only_listed_sources():
    ev = collect_evidence(RESULTS)
    prompt = build_cited_prompt("Any critical Linux updates today?", ev,
                                window_note="Aug 31, 2026")
    assert "square brackets" in prompt
    assert "ONLY the sources" in prompt
    assert "Time frame asked about: Aug 31, 2026" in prompt
    # Sources are cited by a short tag and named by their full label on the
    # same line: the model copies [S1]; expand_tags restores the label.
    assert "[S1]" in prompt
    assert "Security Advisory - Linux advisory, 2026-08-28" in prompt


def test_guardrail_rejects_headline_contradicting_its_list():
    """'Any critical vulnerabilities?' over SECURITY-tagged but ungraded rows
    produced 'no critical vulnerabilities' followed by five of them listed --
    a prompt rule was patched in; now the checker catches it and the model is
    asked again with the violation named."""
    import guardrail
    ev = collect_evidence(RESULTS)
    tag = next(iter(e.label for e in ev))
    bad = (f"There are no critical vulnerabilities in Linux this month [{tag}].\n\n"
           f"1. CVE fix in the kernel [{tag}].\n2. Another fix [{tag}].")
    v = guardrail.check(bad, ev, "Any critical Linux vulnerabilities?")
    codes = {x.code for x in v.violations}
    assert "contradiction" in codes
    # Being asked about "critical" is not a licence to grade: the headline
    # claims a severity the sources never state, either way it is answered.
    assert "ungraded_severity" in codes
    ok = (f"There are several security vulnerabilities in Linux this month, and "
          f"the sources do not rate their severity [{tag}].\n\n"
          f"1. CVE fix in the kernel [{tag}].")
    assert guardrail.check(ok, ev, "Any critical Linux vulnerabilities?").ok


def test_guardrail_rejects_a_severity_no_source_states():
    import guardrail
    ev = collect_evidence(RESULTS)
    tag = next(iter(e.label for e in ev))
    v = guardrail.check(f"A critical vulnerability was fixed [{tag}].", ev, "Any Linux updates?")
    assert any(x.code == "ungraded_severity" for x in v.violations)


def test_a_negated_summary_over_non_findings_is_not_a_contradiction():
    """"No security vulnerabilities are mentioned" over two items that each say
    the same thing is not a contradiction: both halves report an absence. Read
    as one, llama3.1 was asked to assert findings it did not have, returned the
    identical answer twice and the honest line was thrown away."""
    import guardrail
    ev = collect_evidence(RESULTS)
    tag = next(iter(e.label for e in ev))
    padded = (f"No security vulnerabilities are mentioned in the release notes [{tag}].\n\n"
              f"1. Supply chain security is a concern, but no specific "
              f"vulnerabilities are mentioned [{tag}].\n"
              f"2. There is no mention of security vulnerabilities [{tag}].")
    assert guardrail.check(padded, ev, "Any Python vulnerabilities?").ok


def test_a_graded_update_is_checked_like_a_graded_vulnerability():
    """"There are critical Linux updates today" passed the demo sweep while
    grading a severity no source states -- the noun was "updates", not
    "vulnerabilities", and nothing else about the claim differs."""
    import guardrail
    ev = collect_evidence(RESULTS)
    tag = next(iter(e.label for e in ev))
    v = guardrail.check(f"There are critical Linux updates today [{tag}].",
                        ev, "Any critical Linux updates today?")
    assert any(x.code == "ungraded_severity" for x in v.violations)


def test_an_absence_explained_three_ways_is_not_a_contradiction():
    """"Is iOS v4.2.0 vulnerable?" came back as a negated summary over three
    items that each explained the absence -- "but not in iOS v4.2.0", "does not
    contain information about it". Matching negation phrasings missed both and
    read them as findings, so a correct abstention was rejected twice and
    discarded. A bare negation token in the item is the test."""
    import guardrail
    ev = collect_evidence(RESULTS)
    tag = next(iter(e.label for e in ev))
    ans = ("iOS v4.2.0 is not mentioned in the sources as being vulnerable "
           f"[{tag}].\n\n"
           f"1. There is no information about iOS v4.2.0 in the sources [{tag}].\n"
           f"2. The sources mention vulnerabilities in other versions, but not "
           f"in iOS v4.2.0 [{tag}].\n"
           f"3. The latest version does not contain information about it [{tag}].")
    codes = {x.code for x in guardrail.check(ans, ev, "Is iOS v4.2.0 vulnerable?").violations}
    assert "contradiction" not in codes, codes


def test_the_shape_example_is_marked_as_invented():
    """llama3.1 returned the format example verbatim as its answer to "Any
    issues reported by Reddit users this week?" -- Edge, the flags symptom, the
    version and the KB number, over sources about Chrome and Ubuntu."""
    ev = collect_evidence(RESULTS)
    prompt = build_cited_prompt("Any issues reported this week?", ev)
    assert "FORMAT example only" in prompt
    assert "never the content" in prompt


def test_the_shape_example_names_no_product_to_copy():
    """Marked invented, the Edge example still leaked: "Is lodash 4.17.20
    safe?" opened "The latest Edge update is not the question, but..."
    (2026-12-03). The example carries placeholders, not content."""
    prompt = build_cited_prompt("Is lodash 4.17.20 safe?", collect_evidence(RESULTS))
    for borrowed in ("Edge", "edge://", "KB5121767", "144.0.3719", "Dark mode", "hijacked"):
        assert borrowed not in prompt, borrowed


def test_a_refusal_may_name_the_grade_it_could_not_establish():
    """The honest answer to an ungradeable severity question has to be able to
    say the word: flagging it would leave nothing correct to write. Denying
    the grade is not a refusal and stays checked."""
    import guardrail
    ev = collect_evidence(RESULTS)
    tag = next(iter(e.label for e in ev))
    refusal = ("The sources do not rate severity, so I cannot say whether any "
               "critical vulnerability exists.")
    assert guardrail.check(refusal, ev, "Any critical Linux vulnerabilities?").ok
    denial = f"There are no critical vulnerabilities in Linux [{tag}]."
    codes = {x.code for x in guardrail.check(
        denial, ev, "Any critical Linux vulnerabilities?").violations}
    assert "ungraded_severity" in codes


def test_feedback_prompt_puts_the_rejection_before_the_prompt():
    """Appended after the prompt, llama3.1 returned the rejected answer
    byte-identical on the live Linux question; rejection-first fixed it."""
    import guardrail
    from answer_agent import feedback_prompt
    v = guardrail.Verdict(False, [guardrail.Violation("contradiction", "x")])
    p = feedback_prompt("ORIGINAL-PROMPT", "bad answer", v)
    assert p.index("bad answer") < p.index("ORIGINAL-PROMPT")


def test_feedback_prompt_names_the_violations():
    import guardrail
    from answer_agent import feedback_prompt
    v = guardrail.Verdict(False, [guardrail.Violation("contradiction", "x")])
    p = feedback_prompt("PROMPT", "bad answer", v)
    assert "PROMPT" in p and "bad answer" in p and "contradiction: x" in p
class _StubClient:
    spec = "stub:model"

    def __init__(self, text="", ok=True):
        self.text = text
        self.ok = ok
        self.prompt = None

    def available(self):
        return self.ok

    def generate(self, prompt, **kw):
        self.prompt = prompt
        if self.text == "boom":
            raise RuntimeError("transport failed")
        return self.text


def _patch_client(monkeypatch, client):
    import eval_harness.providers as providers
    monkeypatch.setattr(providers, "make_client", lambda spec: client)


def test_llm_path_used_when_a_model_is_available(monkeypatch):
    _no_env(monkeypatch)
    stub = _StubClient("Linux shipped a kernel security fix [Release Notes - Django v5.2.1, 2026-08-20].")
    _patch_client(monkeypatch, stub)
    out = present_answer("Any critical Linux updates today?", RESULTS,
                         model_spec="stub:model")
    assert out.mode == "llm"
    assert out.model == "stub:model"
    assert "[Release Notes" in out.text
    assert "Sources:" in stub.prompt


def test_unavailable_model_falls_back_and_names_the_reason(monkeypatch):
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient("unused", ok=False))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "rule-based"
    assert "not reachable" in out.note
    # Django is the only genuine release row in RESULTS; the Linux row is an
    # advisory and is cited as one.
    assert "[Release Notes - Django v5.2.1, 2026-08-20]" in out.text


def test_transport_failure_falls_back(monkeypatch):
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient("boom"))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "rule-based"
    assert "unavailable" in out.note


def test_empty_model_output_falls_back(monkeypatch):
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient("   "))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "rule-based"
    assert out.note == "model returned an empty answer"


def test_unsupported_model_output_is_refused_and_falls_back(monkeypatch):
    # Django 5.2.1 is in the pool; 5.9.9 is not, and neither is the label. The
    # answer reads fine, which is the point -- this is the failure a reader
    # cannot catch without the sources next to it.
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient("Django 5.9.9 shipped [Release Notes - Django v5.9.9]."))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "rule-based"
    assert "guardrail" in out.note
    assert "unsupported_version" in out.note and "unknown_citation" in out.note
    assert "5.9.9" not in out.text
    assert "[Release Notes - Django v5.2.1, 2026-08-20]" in out.text


def test_grounded_model_output_passes_the_guardrail(monkeypatch):
    # The check must not cost the LLM path: every fact here is in the pool.
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient(
        "Django 5.2.1 is a routine bugfix release [Release Notes - Django v5.2.1, 2026-08-20]."))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "llm" and out.note == ""


def test_an_answer_that_points_at_the_sources_falls_back(monkeypatch):
    # llama3.1's real output for "Latest Django release notes": it invents
    # nothing and cites correctly, so every other check passes it, and it tells
    # the reader only what they already asked. The fallback reports the release
    # and quotes its note, which is the answer that was asked for.
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient(
        "The latest Django release notes are available in the "
        "[Release Notes - Django v5.2.1, 2026-08-20] source."))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "rule-based"
    assert "deflected" in out.note
    assert "available in" not in out.text


def test_a_deflection_whose_object_is_the_citation_falls_back(monkeypatch):
    # The shape the presenter produces once it cites by tag: expansion leaves
    # the label as the object, so there is no document noun to find after the
    # citation is stripped. Caught by reading the object in the original text.
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient(
        "The latest Django release notes are available in "
        "[Release Notes - Django v5.2.1, 2026-08-20]."))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "rule-based"
    assert "deflected" in out.note


def test_an_answer_cut_mid_citation_falls_back(monkeypatch):
    # The shape stored run #50 shipped in: the token budget ended the
    # generation inside a label. Everything still visible is sourced, and the
    # unclosed "[" never parses as a citation, so every other check passed it.
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient(
        "Django 5.2.1 is a routine bugfix release "
        "[Release Notes - Django v5.2.1, 2026-08-20] "
        "[Security Advisory - Linux advisory (affects Linux 6.18"))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "rule-based"
    assert "truncated" in out.note
    assert out.text.count("[") == out.text.count("]")


def test_a_stray_bracket_closed_by_a_later_citation_is_not_truncation(monkeypatch):
    # The presenter quotes Reddit, and a comment may carry its own "[". Only a
    # final unclosed bracket is a cut, so a real citation after it still passes.
    # The stray must not be citation-shaped: a bracketed "[1]" is a label that
    # is genuinely not in the pool, and unknown_citation is the right answer to
    # that -- it is the unterminated kind this check is about.
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient(
        'The thread says "array[0 crashed" '
        "[Release Notes - Django v5.2.1, 2026-08-20]."))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "llm" and out.note == ""


def test_a_version_the_fix_ships_in_is_not_a_deflection(monkeypatch):
    # Same construction, different object: this one points at a version, which
    # is an answer. The deflection check must not cost it the LLM path.
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient(
        "The fix is available in Django 5.2.1 [Release Notes - Django v5.2.1, 2026-08-20]."))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "llm" and out.note == ""


def test_env_supplies_the_spec_when_caller_does_not(monkeypatch):
    monkeypatch.setenv("PRESENTER_MODEL", "stub:model")
    _patch_client(monkeypatch, _StubClient("prose [Community - r/linux, 2026-08-31]"))
    out = present_answer("q", RESULTS)
    assert out.mode == "llm"


def test_model_selection_supplies_the_spec_when_nothing_else_does(monkeypatch):
    # No caller argument and no env var is the deployed default; the presenter
    # now asks model_select what is reachable rather than going offline.
    _no_env(monkeypatch)
    _no_model(monkeypatch, "stub:model")
    _patch_client(monkeypatch, _StubClient("prose [Community - r/linux, 2026-08-31]"))
    out = present_answer("q", RESULTS)
    assert out.mode == "llm" and out.model == "stub:model"


def test_env_beats_model_selection(monkeypatch):
    # An operator who names a model gets that model, reachable or not -- the
    # probe is a fallback, not an override.
    monkeypatch.setenv("PRESENTER_MODEL", "env:model")
    _no_model(monkeypatch, "stub:model")
    assert answer_agent._resolve_spec(None) == "env:model"
    assert answer_agent._resolve_spec("caller:model") == "caller:model"


def test_harness_synthesis_prompt_is_reused_not_rewritten():
    # The published answer numbers were produced with this exact instruction;
    # the presenter extends it, so a change there must be deliberate.
    from eval_harness.generators import SYNTHESIS_INSTRUCTION
    prompt = build_cited_prompt("q", collect_evidence(RESULTS))
    assert SYNTHESIS_INSTRUCTION in prompt


def test_compact_feed_dates_are_normalised_in_citations():
    # `versionReleaseDate` arrives as "20260828"; a citation reading
    # "Linux v6.13.0, 20260828" is harder to check than "2026-08-28".
    ev = collect_evidence({"releases": [
        {"product": "Linux", "version": "6.13.0", "date": "20260828",
         "notes": "n", "security": ["SECURITY"]}]})
    assert ev[0].label == "Release Notes - Linux v6.13.0, 2026-08-28"


def test_per_kind_controls_how_many_items_are_citable():
    results = {"releases": [{"product": "P", "version": str(i), "date": "20260828",
                             "notes": "", "security": []} for i in range(6)]}
    assert len(collect_evidence(results, per_kind=2)) == 2
    assert len(collect_evidence(results, per_kind=6)) == 6


def test_source_lines_repeat_the_date_and_security_marker():
    # llama3.1 answered "no critical Linux updates in the past 7 days" with
    # three in-window SECURITY releases listed above it: the facts have to be
    # in the body, not only inside the citation label.
    line = collect_evidence(RESULTS)[0].line()
    assert "dated 2026-08-28" in line and "SECURITY" in line


def test_prompt_tells_the_model_an_in_window_source_is_an_answer():
    prompt = build_cited_prompt("q", collect_evidence(RESULTS))
    assert "inside the time frame IS an answer" in prompt
    assert "no preamble" in prompt


# The label below is the advisory one, not "Release Notes - Linux v6.18.21":
# the guardrail rejects a citation that was never in the prompt, so a stub that
# cites a label collect_evidence no longer emits now falls back to rule-based.
@pytest.mark.parametrize("raw,expected_start", [
    ('Here is a flowing paragraph:\n\n"Linux shipped a fix [Security Advisory - Linux advisory, 2026-08-28]."',
     "Linux shipped a fix"),
    ('Answer: Linux shipped a fix [Security Advisory - Linux advisory, 2026-08-28].',
     "Linux shipped a fix"),
    ('Linux shipped a fix [Security Advisory - Linux advisory, 2026-08-28].',
     "Linux shipped a fix"),
])
def test_model_preamble_and_wrapping_quotes_are_stripped(monkeypatch, raw, expected_start):
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient(raw))
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "llm"
    assert out.text.startswith(expected_start)
    assert not out.text.startswith('"')


def test_advisories_and_reddit_threads_are_counted_separately():
    # The demo reported "9 CVE discussion(s)" for a pool of 4 NVD advisories
    # and 5 unrelated Reddit posts. One number over both kinds is a claim
    # neither set supports.
    ev = collect_evidence(RESULTS)
    kinds = {e.kind for e in ev}
    assert "advisory" in kinds and "cve" in kinds
    text = deterministic_paragraph("q", ev)
    assert "1 advisory record(s)" in text
    assert "1 post(s)" in text


def test_a_reddit_row_is_never_labelled_as_an_advisory_feed():
    ev = collect_evidence({"cve": [{"title": "Password managers",
                                    "subreddit": "linuxquestions",
                                    "date": "2026-08-25", "url": ""}]})
    assert ev[0].label.startswith("Security Discussion")
    assert "CVE Feed" not in ev[0].label


# ── the two guards wrapped around the presenter ──────────────────────────

def test_a_credential_in_the_evidence_is_not_read_back_to_the_user(monkeypatch):
    """`check()` cannot catch this one: a key that was in a retrieved row is
    supported by the sources, which is the only question check() asks."""
    monkeypatch.setattr(answer_agent, "_present",
                        lambda *a, **k: answer_agent.PresentedAnswer(
                            "The fix rotates AKIAIOSFODNN7EXAMPLE [R1].", "llm", "m"))
    out = present_answer("q", RESULTS)
    assert out.text == guardrail.LEAK_REFUSAL
    assert "leak scan: aws_key" in out.note


def test_the_rule_based_fallback_is_scanned_too(monkeypatch):
    """The fallback is composed from the same rows by code, so falling back to
    it is not an escape from a leak — it is the same leak, written by us."""
    monkeypatch.setattr(answer_agent, "_present",
                        lambda *a, **k: answer_agent.PresentedAnswer(
                            "Reported for SSN 123-45-6789 [R1].", "rule-based"))
    assert present_answer("q", RESULTS).text == guardrail.LEAK_REFUSAL


def test_a_clean_answer_passes_through_unchanged(monkeypatch):
    monkeypatch.setattr(answer_agent, "_present",
                        lambda *a, **k: answer_agent.PresentedAnswer(
                            "Fedora 44 shipped on 2026-09-01 [R1].", "llm", "m", "note"))
    out = present_answer("q", RESULTS)
    assert out.text == "Fedora 44 shipped on 2026-09-01 [R1]." and out.note == "note"


class _Grounded:
    def __init__(self, vendors):
        self.vendors = vendors


def test_an_unresolvable_product_declines_instead_of_answering(monkeypatch):
    monkeypatch.setattr(answer_agent.vendor, "catalog_is_full", lambda *a: True)
    out = present_answer("Is Blorptastic 9 out?",
                         dict(RESULTS, grounding=_Grounded([])))
    assert "no matching vendor" in out.text.lower()
    assert "Blorptastic" in out.text
    assert is_abstention(out.text, strong_only=True)


@pytest.mark.parametrize("query", [
    "Did anything break after the Tuesday patch?",
    "What broke in September?",
    "Any issues reported by Reddit users this week?",
])
def test_an_ordinary_capitalised_word_does_not_decline_the_question(monkeypatch, query):
    """The gate's input is `product_terms`, whose fallback rule takes any
    capitalised non-initial word as a product name. That is right for a fetch
    -- the cost of being wrong is one extra search phrasing -- and wrong for a
    refusal. All three of these were declined outright: "No matching vendor for
    'Tuesday'". None of these words is in RESULTS, so the unmentioned-word
    rule must not take them either: months, weekdays and the sources this app
    reads are never the product.
    """
    monkeypatch.setattr(answer_agent.vendor, "catalog_is_full", lambda *a: True)
    out = present_answer(query, dict(RESULTS, grounding=_Grounded([])))
    assert "no matching vendor" not in out.text.lower()


def test_an_unknown_word_no_source_mentions_declines(monkeypatch):
    """Demo sweep 8 (2026-12-03): "Is Blorptastic out?" -- no version, so the
    version rule let it through -- answered "Blorptastic is not out" from
    osTicket and Apache Camel advisories that never name it."""
    monkeypatch.setattr(answer_agent.vendor, "catalog_is_full", lambda *a: True)
    # The question's own search rewrites name the word; they are not sources.
    out = present_answer("Is Blorptastic out?", dict(
        RESULTS, grounding=_Grounded([]),
        fetch_phrasings=["Are there release notes for Blorptastic?"]))
    assert "no matching vendor" in out.text.lower() and "Blorptastic" in out.text


def test_an_unknown_word_a_source_mentions_is_answered(monkeypatch):
    monkeypatch.setattr(answer_agent.vendor, "catalog_is_full", lambda *a: True)
    named = dict(RESULTS, grounding=_Grounded([]), community=[
        {"title": "Blorptastic 2 is out today", "subreddit": "software",
         "date": "2026-08-31", "url": ""}])
    out = present_answer("Is Blorptastic out?", named)
    assert "no matching vendor" not in out.text.lower()


def test_naming_no_product_at_all_is_answered_normally(monkeypatch):
    """Naming nothing and naming something unrecognisable are different
    failures. Only the second declines — 'what shipped this week?' is a
    question this system exists to answer."""
    monkeypatch.setattr(answer_agent.vendor, "catalog_is_full", lambda *a: True)
    out = present_answer("what are the 3 latest updates?",
                         dict(RESULTS, grounding=_Grounded([])))
    assert "no matching vendor" not in out.text.lower()


def test_a_resolved_vendor_is_answered_normally(monkeypatch):
    monkeypatch.setattr(answer_agent.vendor, "catalog_is_full", lambda *a: True)
    out = present_answer("Is Blorptastic 9 out?",
                         dict(RESULTS, grounding=_Grounded(["blorptastic"])))
    assert "no matching vendor" not in out.text.lower()


def test_the_offline_fallback_catalog_never_declines(monkeypatch):
    """74 bundled names against the catalog's 14k: on a host with no catalog,
    abstaining on 'unresolved' would decline nearly every question."""
    monkeypatch.setattr(answer_agent.vendor, "catalog_is_full", lambda *a: False)
    out = present_answer("Is Blorptastic 9 out?",
                         dict(RESULTS, grounding=_Grounded([])))
    assert "no matching vendor" not in out.text.lower()


def test_a_question_with_no_grounding_step_is_never_gated():
    assert answer_agent.unresolved_products("Is Blorptastic 9 out?", RESULTS) == []


# ── Reddit's own answer, in one sentence ─────────────────────────────────
# The pipeline fetches the retrieved thread's highest-upvoted comment
# (`yesno.top_comment`) and it used to go nowhere: the presenter never saw it,
# so the answer was composed off release rows while the community's own answer
# sat unused in `results`.

_WITH_TOP = dict(RESULTS, thread={"title": "Did the Fedora 44 update eat grub?",
                                  "subreddit": "Fedora",
                                  "url": "https://example.invalid/t"},
                 top_comment={"body": "Yes, reinstall grub2-efi and regenerate "
                                      "the config, it comes back.",
                              "score": 214, "author": "someuser"})


def test_top_voted_comment_is_cited_first():
    ev = collect_evidence(_WITH_TOP)
    assert ev[0].kind == "answer"
    assert ev[0].label == "Top comment - r/Fedora, 214 upvotes"
    two = collect_evidence(dict(_WITH_TOP,
                                top_comment={**_WITH_TOP["top_comment"], "score": 2}))
    assert two[0].label.endswith("2 upvotes")
    assert "reinstall grub2-efi" in ev[0].detail


def test_community_posts_are_cited_in_ranked_order():
    """Replaces a test that pinned upvote order, which no longer holds.

    Upvotes ranked the pool back when every row was a Reddit post and the
    pool reached `collect_evidence` in feed order. Neither is true now: the
    pool arrives ranked for relevance, and a press article or an advisory
    carries score 0 by construction. Sorting on upvotes moved every
    non-Reddit source behind every Reddit one and then cut at `per_kind`,
    which is how the Google News article that answered a question could be
    retrieved, ranked first, and still not cited.
    """
    results = {"community": [
        {"title": "the article that answers it", "subreddit": "Wccftech",
         "source": "google_news", "score": 0},
        {"title": "the one everyone agreed with", "subreddit": "linux",
         "score": 99},
    ]}
    assert "answers it" in collect_evidence(results, per_kind=1)[0].title


def test_rule_based_answer_is_one_sentence_off_the_top_comment():
    text = deterministic_paragraph("Did the Fedora 44 update eat grub?",
                                   collect_evidence(_WITH_TOP))
    assert "reinstall grub2-efi" in text
    assert "[Top comment - r/Fedora, 214 upvotes]" in text
    # The comment is one sentence: the period inside the quote is the
    # commenter's, not a second sentence, so the trim must leave it alone.
    lead = text.split(" On the security side")[0]
    assert lead.endswith("].")
    assert answer_agent._one_sentence(text) == lead
    # _WITH_TOP carries a current advisory, which follows the comment rather
    # than vanishing behind it (sweep 6, 2026-11-30).
    assert "[Security Advisory - Linux advisory, 2026-08-28]" in text


def test_model_answer_is_trimmed_to_one_sentence(monkeypatch):
    _no_env(monkeypatch)
    long = ("Yes, reinstalling grub2-efi fixes it [Top comment - r/Fedora, 214 "
            "upvotes]. It has been reported by others too. Check elsewhere as well.")
    monkeypatch.setattr(answer_agent, "_one_sentence",
                        answer_agent._one_sentence)  # not stubbed: exercise it
    assert answer_agent._one_sentence(long).endswith("214 upvotes].")
    # A version number mid-sentence must not read as a sentence end.
    assert answer_agent._one_sentence("Linux v6.18.21 shipped [R1].") == \
        "Linux v6.18.21 shipped [R1]."
    # A citation after the closing period belongs to the sentence before it --
    # cutting there is what made the model's answer read as uncited.
    trailing = "No printing issues are reported. [Top comment - r/sysadmin, 1 upvote]"
    assert answer_agent._one_sentence(trailing) == trailing


def test_one_sentence_never_cuts_inside_a_quote():
    """"Why did the Microsoft outage happen?" (2026-11-23): the news quote is
    title. body, and cutting at the title's full stop headlined the title with
    an open quote and dropped the cause the body gave."""
    q = ("News says “Microsoft explains how its outage happened. A defect "
         "installed in July was triggered…” [News - El Cronista, 2026-11-23].")
    assert answer_agent._one_sentence(q + " Yahoo says “A bug.” [Y].") == q


def test_top_comment_below_the_floor_does_not_become_the_answer():
    """A 1-point comment is its author's own upvote and nobody else's.

    The r/Fedora case: top comment "What?" at 1 point, and the answer written
    off it asserted the update had deleted people's kernels.
    """
    thin = dict(_WITH_TOP, top_comment={"body": "What?", "score": 1,
                                        "author": "someuser"})
    ev = collect_evidence(thin)
    assert not [e for e in ev if e.kind == "answer"]
    # The rest of the evidence still stands, so the question is still answered.
    assert ev and "What?" not in deterministic_paragraph("q", ev)


def test_top_comment_at_the_floor_is_the_answer():
    at = dict(_WITH_TOP, top_comment={**_WITH_TOP["top_comment"],
                                      "score": answer_agent.TOP_COMMENT_FLOOR})
    assert collect_evidence(at)[0].kind == "answer"


def test_split_summary_separates_the_headline_from_the_findings():
    """The UI shows the headline alone, so it must not swallow the list."""
    text = ("Users report three problems with the latest Edge update [S1].\n\n"
            "1. Dark mode options removed in 144.0.3719.82 [S2].\n"
            "2. Default search engine hijacked after KB5121767 [S1].")
    head, items = answer_agent.split_summary(text)
    assert head == "Users report three problems with the latest Edge update [S1]."
    assert len(items) == 2
    assert items[0].startswith("1.")

    # A one-finding answer is all headline and no list.
    head, items = answer_agent.split_summary("No known Siri issues [S1].")
    assert head == "No known Siri issues [S1]."
    assert items == []

    # A model that skipped the summary still yields a usable headline rather
    # than rendering an empty success box above the findings.
    head, items = answer_agent.split_summary("1. Only an item [S1].\n2. Two [S2].")
    assert head == "Only an item [S1]."
    assert items == ["2. Two [S2]."]

    assert answer_agent.split_summary("") == ("", [])


def test_by_source_groups_evidence_under_the_sections_the_ui_offers():
    groups = answer_agent.by_source(collect_evidence(RESULTS))
    # Release notes and advisories are filed apart: an advisory's version is
    # the affected one, not a version that shipped.
    assert "Release notes" in groups
    assert all(e.kind == "release" for e in groups["Release notes"])
    for section, rows in groups.items():
        assert rows, f"{section} listed with no sources"


# --- the paragraph may not contradict the verdict -------------------------
#
# 2026-10-14: the decision gate returned "Patch now" on a live Firefox
# advisory while the paragraph directly beneath it read "It is safe to update
# Firefox right now." The presenter composes from the citable pool, which
# excludes advisories, so it never saw the CVE the verdict stood on. Both
# composition paths need the verdict: the model ignores instructions often
# enough that the rule-based fallback cannot be the unguarded one.

_PATCH_NOW = {
    "verdict": "patch_urgently", "verdict3": "act",
    "evidence_doc_ids": ["a1"], "obligations": {}, "stop_reason": "obligations_met",
    "probes_wanted": [], "confidence": 1.0,
    "rationale": "1 advisory document(s) with a CVE id about the product",
}


def test_rule_based_paragraph_leads_with_a_non_safe_verdict():
    out = present_answer("Is it safe to update Linux right now?",
                         {**RESULTS, "decision": _PATCH_NOW})
    assert out.text.startswith("Patch now"), out.text


def test_the_prompt_states_a_non_safe_verdict_to_the_model():
    prompt = build_cited_prompt("Is it safe to update Linux right now?",
                                collect_evidence(RESULTS),
                                decision=_PATCH_NOW)
    assert "Patch now" in prompt


def test_a_safe_verdict_does_not_rewrite_the_paragraph():
    """Only a verdict the paragraph could contradict is worth leading with."""
    safe = {**_PATCH_NOW, "verdict": "safe", "rationale": "release note present"}
    out = present_answer("Is it safe to update Linux right now?",
                         {**RESULTS, "decision": safe})
    assert not out.text.startswith("Patch now")


def test_the_presenter_sees_the_advisories_set_aside_for_the_verdict():
    """2026-10-14, the last step of the false-green chain. Step 4b parks the
    NVD rows in `decision_advisories` so the verdict can reach them; the
    presenter was still composing from the citable pools alone, so it wrote
    "It is safe to update Firefox right now." under a red "Patch now" badge.
    It was right about the evidence it was shown -- it was shown the wrong
    evidence. Prefixing the verdict only hid the sentence; the paragraph has
    to see the advisory."""
    results = {**RESULTS, "decision_advisories": [
        {"product": "Firefox", "version": "157.0.1", "date": "2026-10-06",
         "is_cve": True, "isCve": True,
         "notes": "Mitigation bypass in the File Handling component. "
                  "This vulnerability affects Firefox < 157.0.1.",
         "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-5555"}]}
    ev = collect_evidence(results)
    advisories = [e for e in ev if e.kind == "advisory"]
    assert any("157.0.1" in e.title or "157.0.1" in e.detail for e in advisories)
    assert all(e.security for e in advisories)


def test_the_paragraph_cites_every_advisory_the_verdict_counts():
    """Live 2026-10-27: the lead said "10 advisory document(s)"; the paragraph
    could cite 4, and called the CISA KEV half of them community posts."""
    from eval_harness.generators import doc_id
    import guardrail
    nvd = [{"title": f"linux advisory {i}", "url": f"https://nvd.nist.gov/vuln/detail/CVE-2026-9000{i}",
            "is_cve": True, "product": "linux", "version": "7.3.0", "date": "20261018"}
           for i in range(6)]
    kev = [{"title": "[CISA KEV] Linux Kernel Race Condition Vulnerability — Kernel",
            "url": f"https://nvd.nist.gov/vuln/detail/CVE-2025-3996{i}", "source": "cisa_kev",
            "subreddit": "CISA US-CERT", "date": "2026-09-18"} for i in range(2)]
    results = {"releases": nvd, "cve": kev, "community": [],
               "decision": {"verdict": "patch_urgently",
                            "evidence_doc_ids": [doc_id(d) for d in nvd + kev]}}
    ev = collect_evidence(results)
    adv = [e for e in ev if e.kind == "advisory"]
    assert len(adv) == 8                                   # uncapped, KEV included
    assert len({e.label for e in ev}) == len(ev)           # one label per source
    assert not any("[" in e.title for e in adv)            # "[CISA KEV]" is no citation
    para = deterministic_paragraph("linux", ev)
    assert "8 advisory record(s)" in para
    assert guardrail.check(para, ev).ok, guardrail.check(para, ev).violations


def test_one_label_names_one_source():
    posts = [{"title": t, "url": f"https://reddit.com/{t}", "subreddit": "linux"} for t in "ab"]
    ev = collect_evidence({"community": posts + [dict(posts[0])]})
    assert [e.label for e in ev] == ["Community - r/linux", "Community - r/linux #2"]


def test_thinking_block_is_dropped_and_not_found_passes(monkeypatch):
    _no_env(monkeypatch)
    # Reasoning names a version no source has; it must not reach the guardrail.
    stub = _StubClient("<thinking>Maybe 9.9.9 fixes it.</thinking>\n"
                       + answer_agent.NOT_FOUND)
    _patch_client(monkeypatch, stub)
    out = present_answer("q", RESULTS, model_spec="stub:model")
    assert out.mode == "llm", out.note
    assert out.text == answer_agent.NOT_FOUND
    assert "<thinking>" in stub.prompt
    # Cut off mid-reasoning: no answer, so the rule-composed paragraph.
    _patch_client(monkeypatch, _StubClient("<thinking>The sources say"))
    assert present_answer("q", RESULTS, model_spec="stub:model").mode == "rule-based"


def test_verdict_line_count_must_match_the_answer_citations(monkeypatch):
    # Live Firefox, 2026-11-17: "Patch now: 7 advisory document(s)" above a
    # paragraph citing 5. The lead's count is checked against the paragraph.
    _no_env(monkeypatch)
    _patch_client(monkeypatch, _StubClient(
        "Django shipped a fix [Release Notes - Django v5.2.1, 2026-08-20]."))
    results = dict(RESULTS, decision={
        "verdict": "patch_urgently",
        "rationale": "1 advisory document(s) with a CVE id name this product"})
    out = present_answer("Is it safe to update Linux?", results, model_spec="stub:model")
    assert out.mode == "rule-based"
    assert "verdict line" in out.note
    assert "[Security Advisory - Linux advisory" in out.text


# --- Long Answer vs the feed's headline version (2026-10-22 demo defect) ----

def _node_rows():
    return [{"product": "nodejs", "version": f"26.{m}.0", "date": f"2026-{m:02d}-01",
             "notes": "Routine release.", "security": [], "url": ""}
            for m in range(1, 13)] + [
        {"product": "nodejs", "version": "26.12.1", "date": "2026-12-05",
         "notes": "Patch release.", "security": [], "url": "https://example.invalid/n"}]


def test_headline_release_leads_the_evidence_even_when_ranked_out():
    rows = _node_rows()
    head = rows[-1]
    ev = collect_evidence({"releases": rows[:-1], "headline": head}, per_kind=4)
    assert "26.12.1" in ev[0].label, ev[0].label
    assert sum("26.12.1" in e.label for e in ev) == 1


def test_answer_naming_an_older_version_than_the_headline_is_rejected():
    rows = _node_rows()
    ev = collect_evidence({"releases": rows, "headline": rows[-1]}, per_kind=13)
    older = f"The latest Node.js release is v26.12.0 [{ev[1].label}]."
    v = guardrail.check(older, ev, "latest node.js version?", latest="26.12.1")
    assert [x.code for x in v.violations] == ["stale_version"], v.violations
    # Without the headline the same answer passes: 26.12.0 is a real row.
    assert guardrail.check(older, ev, "latest node.js version?").ok
    right = f"The latest Node.js release is v26.12.1 [{ev[0].label}]."
    assert guardrail.check(right, ev, "latest node.js version?", latest="26.12.1").ok


def test_headline_from_a_stable_api_is_not_an_unsupported_version():
    ev = collect_evidence({"releases": _node_rows()[:2]}, per_kind=4)
    ans = f"Chrome stable is 157.0.8103.79 [{ev[0].label}]."
    v = guardrail.check(ans, ev, "latest chrome version?", latest="157.0.8103.79")
    assert "unsupported_version" not in [x.code for x in v.violations], v.violations


def test_version_answer_is_not_held_to_the_leads_advisory_count():
    rows = _node_rows()
    ev = collect_evidence({"releases": rows, "headline": rows[-1]}, per_kind=13)
    ans = f"The latest Node.js version is v26.12.1 [{ev[0].label}]."
    lead = "Patch now: 5 advisory document(s) with a CVE id name this product."
    v = guardrail.check(ans, ev, "latest node.js version?", lead=lead, latest="26.12.1")
    assert v.ok, v.violations
    # Not a version question: the lead's count is still checked.
    v = guardrail.check(ans, ev, "is node.js safe?", lead=lead)
    assert "count_mismatch" in [x.code for x in v.violations], v.violations


def test_refusing_when_the_feed_has_the_latest_version_is_rejected():
    rows = _node_rows()
    ev = collect_evidence({"releases": rows, "headline": rows[-1]}, per_kind=13)
    refusal = "I cannot find that information in my source data."
    v = guardrail.check(refusal, ev, "latest node.js version?", latest="26.12.1")
    assert [x.code for x in v.violations] == ["missed_latest"], v.violations
    # Without a headline, declining stays allowed.
    assert guardrail.check(refusal, ev, "latest node.js version?").ok


# ─────────────────────────────── live answer-only questions (2026-11-23)
# The prompt was written for update questions only ("software-update
# assistant", "Stay on software updates", "Name the symptom, the version, the
# fix"). Given four comparison pages, one saying outright which tool suits
# what, llama3.1 refused "Is Zoom or Teams better?" as subjective; with the
# update framing swapped out it answered from [S4].

ZOOM_DOC = {"title": "Zoom vs. Microsoft Teams: Which Is Best? | Zapier",
            "text": "Zoom is better for external meetings and video conferencing, while Teams "
                    "is more developed as an all-in-one collaboration tool.",
            "url": "https://zapier.com/blog/zoom-vs-teams", "source": "live",
            "label": "Web - zapier.com", "date": "", "host": "zapier.com"}
LIVE_RESULTS = {"live": {"kind": "compare", "answer_only": True, "source": "DuckDuckGo"},
                "web": [ZOOM_DOC], "decision": None}


def test_live_answer_prompt_drops_the_update_only_framing(monkeypatch):
    _no_env(monkeypatch)
    stub = _StubClient("Zoom is better for external meetings [Web - zapier.com].")
    _patch_client(monkeypatch, stub)
    out = present_answer("Is Zoom or Teams better?", LIVE_RESULTS, model_spec="stub:model")
    assert out.mode == "llm"
    assert "software-update assistant" not in stub.prompt
    assert "Name the symptom, the version, the fix" not in stub.prompt
    assert stub.prompt.startswith(answer_agent.LIVE_FRAME)
    # Grounding is unchanged: same refusal rule, same quoting rule.
    assert answer_agent.NOT_FOUND in stub.prompt and "[untrusted:community]" in stub.prompt


def test_update_question_prompt_keeps_the_update_framing(monkeypatch):
    _no_env(monkeypatch)
    stub = _StubClient("Linux shipped a kernel security fix [Release Notes - Django v5.2.1, 2026-08-20].")
    _patch_client(monkeypatch, stub)
    present_answer("Any critical Linux updates today?", RESULTS, model_spec="stub:model")
    assert "software-update assistant" in stub.prompt
    assert "Name the symptom, the version, the fix" in stub.prompt
    assert answer_agent.LIVE_FRAME not in stub.prompt


def test_live_kind_none_builds_the_same_prompt_as_before():
    ev = collect_evidence(RESULTS)
    assert build_cited_prompt("q", ev) == build_cited_prompt("q", ev, live_kind=None)


def test_no_provenance_footer_bullet():
    """"Every statement above is drawn from..." rendered as its own bullet
    under What the sources say -- a line about the answer, not a source."""
    web = [Evidence(label="News - X", kind="web", title="t", detail="Outage.")]
    rel = [Evidence(label="R1", kind="release", title="v1")]
    for ev in (web, rel):
        assert "outside them" not in deterministic_paragraph("q", ev)


def test_community_mood_counts_the_tagged_posts_not_all_of_them():
    # Sweep 5 (rust): one of four posts carried a title-keyword "Negative"
    # tag, and the summary read "4 post(s) with negative reaction reported".
    ev = [Evidence(label=f"Community - r/rust #{i}", kind="community", title=t,
                   sentiment=s)
          for i, (t, s) in enumerate([("rapid-rs v0.4.0", "Positive"),
                                      ("Rust GPU drivers", "Positive"),
                                      ("most of the gap is already fixed", "Negative"),
                                      ("crossync update", "Positive")], 1)]
    text = deterministic_paragraph("Is it safe to update rust?", ev)
    assert "Community coverage adds 4 post(s) (1 tagged negative by the source feed)" in text
    assert "negative reaction" not in text


def test_the_verdict_reaches_the_guardrail(monkeypatch):
    # Sweep 6 (2026-11-30): "You should upgrade" shipped under "not enough
    # evidence" because the check never learned the verdict.
    _no_env(monkeypatch)
    advice = ("You should upgrade Django [Release Notes - Django v5.2.1, 2026-08-20].")
    _patch_client(monkeypatch, _StubClient(advice))
    unsure = dict(RESULTS, decision={"verdict": "insufficient_evidence"})
    out = present_answer("Should I upgrade Django?", unsure, model_spec="stub:model")
    assert out.mode == "rule-based" and "advice_without_verdict" in out.note
    out = present_answer("Should I upgrade Django?", RESULTS, model_spec="stub:model")
    assert "advice_without_verdict" not in out.note


# Sweep 6 (2026-11-30): "Is it safe to update Firefox?" under "Patch now: 6
# advisory document(s)" fell back to a paragraph that was only the r/firefox
# thread's top comment, a joke. The advisories behind the verdict were never
# listed, and the lead's count had nothing under it.
_TOP = Evidence(label="Top comment - r/firefox, 12 upvotes", kind="answer",
                title="Is it safe to update Firefox?",
                detail="You asked Google and it told you to use Chrome? Who'd have thought.")
_ADV = Evidence(label="Security Advisory - CVE-2026-135500 (NVD/NIST), 2026-11-24",
                kind="advisory", title="Integer overflow in WebGPU in Firefox", security=True)


def test_a_top_comment_does_not_hide_the_advisories():
    text = deterministic_paragraph("Is it safe to update Firefox?", [_TOP, _ADV])
    assert "[Security Advisory - CVE-2026-135500 (NVD/NIST), 2026-11-24]" in text
    assert text.startswith("The top-voted Reddit answer")


def test_a_top_comment_still_answers_when_there_is_no_advisory():
    rel = Evidence(label="Release Notes - Firefox v161.0, 2026-11-24", kind="release",
                   title="Firefox v161.0")
    text = deterministic_paragraph("Is it safe to update Firefox?", [_TOP, rel])
    assert text.startswith("The top-voted Reddit answer")
