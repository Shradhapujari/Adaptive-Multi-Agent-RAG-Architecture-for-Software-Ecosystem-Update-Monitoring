"""The rule-composed fallback leads with what the question asked about.

Sweep 7 (2026-12-01): "Why is my Kubernetes pod stuck in CrashLoopBackOff?"
fell back to "The release feed returned 4 matching release(s)..." with five
vendor pages in hand and none quoted; "Latest Chrome version?" listed five
releases and ten advisories and never said which version is the latest.
"""
from answer_agent import Evidence, deterministic_paragraph

REL = Evidence("Release Notes - kubernetes v1.38.0, 2026-12-01", "release", "kubernetes v1.38.0")
ADV = Evidence("Security Advisory - CVE-2026-1, 2026-11-30", "advisory", "CVE-2026-1")
WEB = Evidence("Vendor page - kubernetes.io", "web", "Debug Pods",
               "A pod in CrashLoopBackOff is restarting; read kubectl logs --previous.")
COM = Evidence("Reddit - r/kubernetes, 2026-11-30", "community", "Pods crash after 1.38 upgrade")


def test_a_how_or_why_question_leads_with_the_pages_that_answer_it():
    text = deterministic_paragraph("Why is my Kubernetes pod stuck in CrashLoopBackOff?",
                                   [REL, WEB])
    assert text.startswith("Vendor page says")
    assert "kubectl logs --previous" in text
    assert text.index(WEB.label) < text.index(REL.label)
    assert "No release notes matched" not in deterministic_paragraph("Why does it crash?", [WEB, COM])


def test_a_report_question_leads_with_the_community_posts():
    text = deterministic_paragraph("Any issues reported by Reddit users this week?", [REL, COM])
    assert text.index(COM.label) < text.index(REL.label)


def test_a_security_question_leads_with_the_advisories():
    text = deterministic_paragraph("Any security vulnerabilities in Kubernetes?", [REL, ADV, WEB])
    assert text.index(ADV.label) < text.index(REL.label)


def test_a_version_question_states_the_version():
    head = {"product": "Chrome", "version": "158.0.8127.107", "channel": "stable",
            "source": "stable channel (Google version history)"}
    rel = Evidence("Release Notes - Chrome v158.0.8127.107, 2026-12-01", "release",
                   "Chrome v158.0.8127.107")
    old = Evidence("Release Notes - Chrome v159.0.8154, 2026-11-24", "release", "Chrome v159.0.8154")
    text = deterministic_paragraph("Latest Chrome version?", [old, rel, ADV], headline=head)
    assert text.startswith(f"The latest stable Chrome release is v158.0.8127.107 [{rel.label}].")
    # Order is unchanged for a version question: releases, then advisories.
    assert text.index(old.label) < text.index(ADV.label)


def test_a_safety_question_keeps_releases_and_advisories_ahead_of_the_posts():
    text = deterministic_paragraph("Is it safe to update Kubernetes?", [COM, REL, ADV])
    assert text.index(REL.label) < text.index(ADV.label) < text.index(COM.label)


def test_only_a_stable_channel_is_named():
    head = {"product": "linux", "version": "7.3.0", "channel": "minor"}
    text = deterministic_paragraph("What is the latest Linux version?", [REL], headline=head)
    assert text.startswith("The latest linux release is v7.3.0.")


def _adv(n, date):
    return Evidence(f"Security Advisory - CVE-2026-{n}, {date}", "advisory", f"CVE-2026-{n}", date=date)


def test_a_latest_cve_question_names_the_newest_and_lists_newest_first():
    # Sweep 8 (2026-12-03): "What is the latest Linux CVE?" listed ten advisories
    # in feed order (Nov 20, Dec 3, Nov 30, Sep 24...) and never said which.
    rows = [_adv(1, "2026-11-20"), _adv(2, "2026-12-03"), _adv(3, "2026-09-24"),
            _adv(4, "2026-12-03"), _adv(5, "")]
    text = deterministic_paragraph("What is the latest Linux CVE?", rows)
    assert text.startswith("The newest advisories, dated 2026-12-03, are "
                           "“CVE-2026-2” [Security Advisory - CVE-2026-2, 2026-12-03] and "
                           "“CVE-2026-4” [Security Advisory - CVE-2026-4, 2026-12-03].")
    order = sorted(rows, key=lambda r: text.index(f"[{r.label}]", text.index("record(s) apply")))
    assert [r.title for r in order] == ["CVE-2026-2", "CVE-2026-4", "CVE-2026-1", "CVE-2026-3", "CVE-2026-5"]


def test_one_newest_advisory_is_named_alone():
    text = deterministic_paragraph("Newest Linux CVE?", [_adv(1, "2026-11-20"), _adv(2, "2026-12-03")])
    assert text.startswith("The newest advisory is “CVE-2026-2” "
                           "[Security Advisory - CVE-2026-2, 2026-12-03], dated 2026-12-03.")


def test_a_security_question_not_asking_for_the_newest_gets_no_newest_line():
    text = deterministic_paragraph("Any security vulnerabilities in Linux?",
                                   [_adv(1, "2026-11-20"), _adv(2, "2026-12-03")])
    assert "newest" not in text
    assert text.index("CVE-2026-2, 2026-12-03]") < text.index("CVE-2026-1, 2026-11-20]")
