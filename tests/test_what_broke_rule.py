"""A "what broke" question is answered with the problems, not the update.

Demo sweep 7 follow-up (2026-12-03): "What broke in September?" had five
September 2026 Windows update pages first. llama3.1 opened with the first
page's KB and build numbers, or a fix-count roundup, or an unrelated Edge
post; the page saying "AMD cards still crash and domain sign-ins fail" sat
second or third. On two saved source sets, that page first plus a prompt rule
that a KB, build or fix count is not what broke named the AMD crash and the
sign-in failure in 6 of 6 runs (0 of 3 before on the live set). Moving every
problem-titled source first instead promoted the Edge post and did worse.
"""
import answer_agent as A
from answer_agent import Evidence


def test_the_prompt_says_an_update_number_is_not_what_broke():
    ev = [Evidence(label="Web - techdows.com", kind="web",
                   title="Windows 11 September 2026 update: KB, build and fixes",
                   detail="The September update is KB5124008, build 26200.9445.")]
    p = A.build_cited_prompt("What broke in September?", ev, "")
    assert "asks what broke" in p
    assert "as many different sources as report one" in p
    assert "KB number, build number or count of fixes is not what broke" in p


def _web(title, detail=""):
    return Evidence(label=f"Web - {title[:10]}", kind="web", title=title, detail=detail)


FIXES = _web("Windows 11 September 2026 update: KB, build and fixes",
             "The update is KB5124008, build 26200.9445.")
ROUNDUP = _web("September 2026 Patch Tuesday fixes a record 966 flaws",
               "Two zero-days that attackers are exploiting.")
PROBLEMS = _web("September 2026 Windows Update: Known Problems and Fixes",
                "AMD cards still crash and domain sign-ins fail.")
POST = Evidence(label="Community - r/MicrosoftEdge", kind="community",
                title="Copilot scrolling completely broken", detail="")


def test_a_what_broke_question_reads_the_page_that_reports_a_problem_first():
    got = A.order_for_question([FIXES, ROUNDUP, PROBLEMS, POST], "What broke in September?")
    assert got == [PROBLEMS, FIXES, ROUNDUP, POST]


def test_a_community_post_is_not_moved_ahead_of_the_web_pages():
    got = A.order_for_question([POST, FIXES, PROBLEMS], "What broke in September?")
    assert [e.kind for e in got] == ["web", "web", "community"]


def test_other_questions_keep_the_web_order():
    assert A.order_for_question([FIXES, PROBLEMS], "What changed in September?") == [FIXES, PROBLEMS]
