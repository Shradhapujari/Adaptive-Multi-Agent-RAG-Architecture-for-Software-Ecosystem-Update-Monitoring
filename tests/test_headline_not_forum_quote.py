"""The headline is never a raw Reddit quote; a maker named only by its own
site in the catalogue ("www.synology.com") is still detected; CISA KEV
descriptions read as flaws, not as "Google Chromium contains ..."."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import answer_agent
import app_1
import vendor

QUOTE = ("The top-voted Reddit answer to this question says “Just update, it's fine.” "
         "[Top comment - r/firefox, 5 upvotes].")


def test_a_reddit_quote_is_not_the_headline():
    nxt = QUOTE + " On the security side, 2 advisory record(s) apply: “CVE-1 foo” [NVD - CVE-1]."
    assert app_1._one_line(nxt) == "On the security side, 2 advisory record(s) apply: “CVE-1 foo”."
    assert app_1._one_line(QUOTE) == app_1.FORUM_ONLY
    # Under a verdict the verdict's reason leads instead of the note.
    assert app_1._answer_line({"decision": {"verdict": "safe"}}, QUOTE) == ""


def test_other_quotes_and_plain_answers_are_kept():
    page = "Microsoft's status page says “All services are running normally” [Web - status.microsoft.com]."
    assert app_1._one_line(page).startswith("Microsoft's status page says")
    mixed = ("Reddit users report crashes after 161 on Wayland, and the release notes list "
             "a fix in 161.0.1 for “a crash on Wayland” [Release Notes - Firefox v161.0.1].")
    assert app_1._one_line(mixed).startswith("Reddit users report crashes")


CATALOG = ["synology active backup", "synology assistant", "www.synology.com",
           "smart slider", "smart manager", "medium.com", "windows", "wordpress"]


def test_a_maker_known_by_its_site_keeps_its_vendor():
    for q in ("Is it safe to update Synology NAS?", "Synology NAS update problems"):
        assert [v.name for v in vendor.detect_vendors(q, CATALOG)] == ["synology"], q
    assert [v.name for v in vendor.detect_vendors(
        "Wordpress fails to update - Synology NAS", CATALOG)] == ["wordpress", "synology"]


def test_ordinary_words_are_not_makers():
    for q in ("What's new in Smart Window", "Medium post says Windows update broke it"):
        assert "smart" not in [v.name for v in vendor.detect_vendors(q, CATALOG)]
        assert "medium" not in [v.name for v in vendor.detect_vendors(q, CATALOG)]


def test_kev_descriptions_read_as_flaws():
    kev = ("Google Chromium V8 contains a type confusion vulnerability that allows a "
           "remote attacker to execute arbitrary code")
    assert answer_agent._flaw(kev, "") == "type confusion vulnerability"


def test_a_two_sentence_advisory_reads_as_one_flaw():
    moz = ("Use-after-free in the XML component. This vulnerability was fixed in "
           "Firefox 161, Firefox ESR 115.46.")
    assert answer_agent._flaw(moz, "Firefox") == "use-after-free in the XML component"
