"""decide(): each verdict needs its obligation, and silence is an abstention.

The pool is the harness's normalized doc shape (doc_id/source/title/text/date);
no model, no network. One case per rule, one for precedence, one for the
version gate, one for the three-class collapse.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytest

import decide as D

Q = "Is Ubuntu 24.04 safe to upgrade to?"
V = ["Ubuntu"]


def _d(i, source, title, text="", date=""):
    return {"doc_id": f"d{i}", "source": source, "title": title, "text": text, "date": date}


def test_empty_pool_abstains_with_no_evidence():
    d = D.decide([], Q, V)
    assert d.verdict == "insufficient_evidence" and d.stop_reason == "no_evidence"
    assert d.evidence == [] and set(d.probes_wanted) == {"release", "cve", "community"}
    assert D.render(d, []) == D.REFUSAL


def test_off_product_documents_are_not_evidence():
    pool = [_d(1, "vendor_releases", "Fedora 42 released", "fixes many bugs")]
    d = D.decide(pool, Q, V)
    assert d.verdict == "insufficient_evidence" and d.stop_reason == "no_evidence"


def test_release_note_alone_is_safe_with_low_confidence_and_open_probes():
    pool = [_d(1, "vendor_releases", "Ubuntu 24.04.1 LTS released", "point release")]
    d = D.decide(pool, Q, V)
    assert d.verdict == "safe" and d.evidence == ["d1"]
    assert d.confidence < 1.0 and set(d.probes_wanted) == {"cve", "community"}


def test_k_problem_reports_and_no_fix_is_hold():
    pool = [_d(1, "vendor_reddit", "Ubuntu 24.04 broke my wifi", date="2026-05-02"),
            _d(2, "vendor_reddit", "24.04 upgrade stuck at boot on ubuntu", date="2026-05-03"),
            _d(3, "vendor_releases", "Ubuntu 24.04 LTS released", date="2026-04-25")]
    d = D.decide(pool, Q, V)
    assert d.verdict == "hold" and set(d.evidence) == {"d1", "d2"}
    assert d.obligations["no_newer_fix_release"] is True


def test_lost_or_disappeared_data_is_a_problem_report():
    # 2026-11-13: Firefox posts about lost bookmarks and a vanished New Tab Page
    # never counted as problem reports, so the console could not see the regression.
    pool = [_d(1, "vendor_reddit", "Ubuntu 24.04 update: lost all my bookmarks", date="2026-05-02"),
            _d(2, "vendor_reddit", "ubuntu 24.04 dock disappeared after upgrade", date="2026-05-03"),
            _d(4, "vendor_reddit", "ubuntu 24.04 settings missing", date="2026-05-03"),
            _d(3, "vendor_releases", "Ubuntu 24.04 LTS released", date="2026-04-25")]
    d = D.decide(pool, Q, V)
    assert d.verdict == "hold" and set(d.evidence) == {"d1", "d2", "d4"}


def test_one_report_is_not_a_hold():
    pool = [_d(1, "vendor_reddit", "Ubuntu 24.04 broke my wifi", date="2026-05-02"),
            _d(3, "vendor_releases", "Ubuntu 24.04 LTS released", date="2026-04-25")]
    assert D.decide(pool, Q, V).verdict == "safe"


def test_newer_fix_release_turns_hold_into_caveat():
    pool = [_d(1, "vendor_reddit", "Ubuntu 24.04 broke my wifi", date="2026-05-02"),
            _d(2, "vendor_reddit", "24.04 ubuntu boot loop", date="2026-05-03"),
            _d(3, "vendor_releases", "Ubuntu 24.04.1 fixes wifi regression", date="2026-06-01")]
    d = D.decide(pool, Q, V)
    assert d.verdict == "update_with_caveat" and "d3" in d.evidence


def test_breaking_change_in_release_note_is_a_caveat():
    pool = [_d(1, "vendor_releases", "Ubuntu 24.04", "Breaking change: PPAs are no longer supported")]
    assert D.decide(pool, Q, V).verdict == "update_with_caveat"


def test_advisory_with_cve_outranks_everything():
    pool = [_d(1, "cisa_kev", "[CISA KEV] Ubuntu kernel flaw", "CVE-2026-1234 exploited", "2026-05-01"),
            _d(2, "vendor_reddit", "Ubuntu 24.04 broke wifi", date="2026-05-02"),
            _d(3, "vendor_reddit", "ubuntu 24.04 crash", date="2026-05-02")]
    d = D.decide(pool, Q, V)
    assert d.verdict == "patch_urgently" and d.evidence == ["d1"]
    # KEV rows name a product, not an affected range: still patch, less sure
    assert d.confidence == 0.8
    pool[0]["text"] += " affects 24.04"
    assert D.decide(pool, Q, V).confidence == 1.0


def test_cve_id_in_the_url_counts():
    # KEV rows carry the id in the NVD link, not the headline (normalize_doc
    # drops cve_id); 757 of the sheet's KEV documents are like this.
    pool = [dict(_d(1, "cisa_kev", "[CISA KEV] Ubuntu kernel flaw", "exploited in the wild"),
                 url="https://nvd.nist.gov/vuln/detail/CVE-2026-1234")]
    assert D.decide(pool, Q, V).verdict == "patch_urgently"


def test_advisory_without_cve_id_is_not_an_advisory():
    pool = [_d(1, "cisa_kev", "Ubuntu something", "no id here")]
    assert D.decide(pool, Q, V).verdict != "patch_urgently"


def test_asked_version_gates_the_evidence():
    pool = [_d(1, "vendor_releases", "Ubuntu 22.04.5 released", "point release")]
    d = D.decide(pool, Q, V)                       # asks about 24.04, note is 22.04
    assert d.verdict == "insufficient_evidence" and d.stop_reason == "evidence_insufficient"
    assert d.obligations == dict(d.obligations, about_product=True, version_matched=False)
    assert D.decide(pool, "Is Ubuntu safe to upgrade?", V).verdict == "safe"   # no version asked


def test_prefix_version_match():
    pool = [_d(1, "vendor_releases", "Ubuntu 24.04.2 LTS", "point release")]
    assert D.decide(pool, Q, V).verdict == "safe"


def test_collapse_and_render():
    assert {D.COLLAPSE[v] for v in D.VERDICTS} == {"act", "hold", "insufficient_evidence"}
    pool = [_d(1, "vendor_releases", "Ubuntu 24.04.1 LTS released")]
    d = D.decide(pool, Q, V)
    assert d.verdict3 == "act"
    assert D.render(d, pool).startswith("Safe to update:") and "[Ubuntu 24.04.1" in D.render(d, pool)
    assert d.as_dict()["evidence_doc_ids"] == ["d1"]


def test_no_vendor_falls_back_to_question_overlap():
    pool = [_d(1, "vendor_releases", "Synology DSM 7.2.2 released", "NAS firmware")]
    assert D.decide(pool, "Synology DSM 7.2.2 upgrade safe?", []).verdict == "safe"
    assert D.decide(pool, "Is my toaster safe?", []).verdict == "insufficient_evidence"


# ── an advisory's subject, not merely its words ──────────────────────────────
# A product name anywhere in an advisory is how the product also gets
# mentioned in a sentence about something else. Real rows, from the store and
# the 200-question sheet.

LQ = "Any critical Linux kernel vulnerabilities right now?"
LV = ["Linux kernel"]


def test_an_advisory_about_another_product_is_not_evidence():
    """CVE-2026-79920, as /api/v/?q=linux returns it: product "linux",
    version "2.2.16", and a description about Ajenti. It was answering
    "any critical Linux kernel vulnerabilities?" with `patch_urgently`."""
    pool = [_d(1, "nvd", "linux v2.2.16 — Ajenti is a Linux & BSD modular server admin panel",
               "Ajenti is a Linux & BSD modular server admin panel. Prior to version "
               "2.2.16, any authenticated user can call /api/core/tasks/start")]
    d = D.decide(pool, LQ, LV)
    assert d.verdict == "insufficient_evidence", d.rationale
    assert not d.obligations["advisory_with_cve"]


def test_the_products_own_advisory_still_orders_a_patch():
    pool = [_d(1, "cisa_kev", "[CISA KEV] Linux Kernel Out-of-Bounds Write Vulnerability",
               "Linux Kernel contains an out-of-bounds write vulnerability in the "
               "ebtables SNAT target. CVE-2026-1234")]
    assert D.decide(pool, LQ, LV).verdict == "patch_urgently"


def test_a_word_shared_with_another_vendors_advisory_is_not_a_product_match():
    """From the sheet: a Linux question cited an Apple advisory because
    "kernel" appears in "kernel privileges", and a MySQL question cited
    Metabase because "sql" appears in "SQL Injection"."""
    apple = [_d(1, "cisa_kev", "[CISA KEV] Apple iOS and iPadOS Use-After-Free Vulnerability",
                "Apple iOS and iPadOS contain a use-after-free vulnerability. An app may "
                "be able to execute arbitrary code with kernel privileges. CVE-2026-2222")]
    assert D.decide(apple, LQ, LV).verdict != "patch_urgently"
    metabase = [_d(1, "cisa_kev", "[CISA KEV] Metabase SQL Injection Vulnerability",
                   "Metabase contains a SQL Injection vulnerability that allows an "
                   "unauthenticated remote attacker to inject SQL. CVE-2026-3333")]
    assert D.decide(metabase, "mysql.connector connection issue", ["MySQL / SQL"]).verdict \
        != "patch_urgently"


def test_a_weakness_first_advisory_naming_the_product_in_its_fix_clause_counts():
    """The live NVD feed files Firefox advisories weakness-first: the flaw is
    the subject, the product shows up only in the fix clause. The subject rule
    dropped these as not-about-Firefox, so after the citable_kinds fix "Is it
    safe to update Firefox right now?" still fell back to a green on the real
    feed. Naming the product as the thing patched is a product match."""
    pool = [_d(1, "nvd", "firefox v157.0.1 — Mitigation bypass in File Handling",
               "Mitigation bypass in the File Handling component. This "
               "vulnerability was fixed in Firefox 157.0.1. CVE-2026-106016")]
    assert D.decide(pool, "Is it safe to update Firefox right now?",
                    ["firefox"]).verdict == "patch_urgently"


def test_a_fix_clause_naming_another_vendor_is_still_not_a_product_match():
    """The fallback must not re-admit the cross-vendor rows the subject rule
    exists to reject: the capture stops at the comma, so only "Metabase 1.2"
    is tested, not the trailing MySQL mention."""
    pool = [_d(1, "nvd", "metabase — path traversal",
               "A path traversal vulnerability was fixed in Metabase 1.2, which "
               "also ships a MySQL connector. CVE-2026-3333")]
    assert D.decide(pool, "mysql.connector connection issue",
                    ["MySQL"]).verdict != "patch_urgently"


def test_an_advisory_with_no_readable_subject_is_left_alone():
    """NVD's other opener names the product after the predicate-free clause
    "In the Linux kernel, ...". The rule abstains rather than guessing."""
    pool = [_d(1, "nvd", "linux v6.19.0 — In the Linux kernel, a vulnerability",
               "In the Linux kernel, the following vulnerability has been resolved: "
               "net/mlx5e: fix a leak. CVE-2026-4444")]
    assert D.decide(pool, LQ, LV).verdict == "patch_urgently"


def test_the_subject_rule_does_not_reach_community_posts():
    """A post opens with whatever its author typed; the convention is the
    advisory catalogues', not Reddit's."""
    pool = [_d(1, "reddit_live", "Updates are broken after the Linux kernel upgrade",
               "Updates are broken for me, the kernel panics on boot", date="2026-10-01"),
            _d(2, "reddit_live", "Anyone else? Linux kernel update crashes",
               "same here, it crashes every boot", date="2026-10-02")]
    assert D.decide(pool, LQ, LV).verdict == "hold"


# ── a platform the product runs ON is not the product ───────────────────────
# Observed 2026-10-15 on "MacOS updates with negative community reaction":
# the gate returned "Patch now: 10 advisory document(s)" and cited VeraCrypt
# and Open Computer Use. Both pass the subject rule honestly -- "macOS" really
# is in their subject -- but it is there as the platform they run on, not as
# the product the advisory is about.

MQ = "MacOS updates with negative community reaction"
MV = ["macOS"]


def test_an_advisory_for_another_product_running_on_the_platform_is_not_evidence():
    veracrypt = [_d(1, "nvd", "macos v1.26.29 — VeraCrypt 1.26.29 (FUSE-T build) on macOS",
                    "VeraCrypt 1.26.29 (FUSE-T build) on macOS systems allows a local "
                    "attacker to bypass the passcode. CVE-2026-7777")]
    assert D.decide(veracrypt, MQ, MV).verdict != "patch_urgently"
    ocu = [_d(1, "nvd", "macos v1.0.0 — Open Computer Use through 1.0.0 on macOS",
              "Open Computer Use through 1.0.0 on macOS contains improper "
              "authentication. CVE-2026-8888")]
    assert D.decide(ocu, MQ, MV).verdict != "patch_urgently"


def test_the_platforms_own_advisory_still_orders_a_patch():
    pool = [_d(1, "cisa_kev", "[CISA KEV] Apple macOS Improper Authentication Vulnerability",
               "Apple macOS contains an improper authentication vulnerability that "
               "allows a local attacker to obtain sensitive information. CVE-2026-9999")]
    assert D.decide(pool, MQ, MV).verdict == "patch_urgently"


def test_a_product_named_before_its_platform_is_its_own_advisory_for_that_platform_only():
    """"Firefox for iOS ..." is a Firefox advisory, not an iOS one -- and not a
    desktop Firefox one either. It counts for a question that names iOS, and
    not for a bare "Firefox" question (reversed 2026-11-18: it used to drive
    patch_urgently on the desktop question)."""
    row = ("Firefox for iOS directly interpolated the page's HTML language attribute "
           "into translation JavaScript, allowing attacker-controlled markup to "
           "execute code. This vulnerability was fixed in Firefox for iOS 157.1. "
           "CVE-2026-103418")
    ff = [_d(1, "nvd", "firefox v157.1.0 — Firefox for iOS", row)]
    assert D.decide(ff, "Is it safe to update Firefox on iOS?",
                    ["firefox"]).verdict == "patch_urgently"
    assert D.decide(ff, "Is it safe to update Firefox right now?",
                    ["firefox"]).verdict != "patch_urgently"
    assert D.decide(ff, "Any critical iOS vulnerabilities?",
                    ["Apple iOS"]).verdict != "patch_urgently"


def test_the_patch_verdict_does_not_overclaim_its_attribution():
    """Measured 2026-10-15 over the 24 live macOS advisories: of the 7 the
    rule accepts, 2 are another product's (iTerm2, OpenSSH naming macOS as
    the platform they run on). Neither is separable from a genuine row by
    text alone -- "An issue in iTerm2 macOS before 3.6.12" and "An issue in
    macOS before 27.1" differ only by a word no catalogue knows.

    So the sentence stops asserting the documents are *about* the product.
    They name it; whether they are about it is what the citations are for."""
    pool = [_d(1, "cisa_kev", "[CISA KEV] Linux Kernel Out-of-Bounds Write",
               "Linux Kernel contains an out-of-bounds write vulnerability. CVE-2026-1234")]
    d = D.decide(pool, LQ, LV)
    assert d.verdict == "patch_urgently"
    assert "about the product" not in d.rationale
    assert "name" in d.rationale and "citation" in d.rationale


# ---- owner boundary: the product named, another vendor's artifact affected --
# Observed 2026-10-22: "latest Node.js version?" came back with a red note
# citing a MariaDB Connector/Node.js advisory.

NQ = "What is the latest version of Node.js?"
NV = ["node.js"]


def test_a_connector_for_the_runtime_is_not_a_runtime_advisory():
    pool = [_d(1, "nvd", "node.js v3.4.0 — MariaDB Connector/Node.js",
               "MariaDB Connector/Node.js before 3.4.1 allows SQL injection. CVE-2026-4242")]
    assert D.decide(pool, NQ, NV).verdict != "patch_urgently"


def test_a_driver_named_after_the_runtime_is_not_a_runtime_advisory():
    pool = [_d(1, "nvd", "node.js — foo Node.js driver",
               "The foo Node.js driver before 2.0 allows prototype pollution. CVE-2026-4243"),
            _d(2, "nvd", "node.js — weakness first",
               "Prototype pollution was fixed in Acme Node.js SDK 1.2. CVE-2026-4244")]
    assert D.decide(pool, NQ, NV).verdict != "patch_urgently"


def test_the_runtimes_own_advisory_still_orders_a_patch():
    pool = [_d(1, "nvd", "node.js v24.9.1 — HTTP request smuggling",
               "Node.js before 24.9.1 allows HTTP request smuggling. CVE-2026-4245")]
    assert D.decide(pool, NQ, NV).verdict == "patch_urgently"


def test_the_knowledge_store_excludes_a_product_text_cannot_separate():
    """iTerm2 and macOS differ by a word no rule can know; the store knows it."""
    iterm = [_d(1, "nvd", "macos v3.6.11 — iTerm2",
                "An issue in iTerm2 macOS before 3.6.12 allows code execution. CVE-2026-5151")]
    assert D.decide(iterm, MQ, ["macos"]).verdict != "patch_urgently"
    own = [_d(1, "nvd", "macos v27.0 — macOS",
              "An issue in macOS before 27.1 allows code execution. CVE-2026-5152")]
    assert D.decide(own, MQ, ["macos"]).verdict == "patch_urgently"


def test_no_asked_version_is_not_a_confirmed_version():
    # "Is it safe to update Firefox?" asks no version, so nothing was checked
    # against the advisory's affected range. The console showed confidence 1.00
    # for exactly this (2026-11-12): `_version_ok` is vacuously true with no
    # asked version, and that read as a confirmed match.
    pool = [_d(1, "cisa_kev", "[CISA KEV] Ubuntu kernel flaw", "CVE-2026-1234 exploited")]
    d = D.decide(pool, "Is it safe to update Ubuntu?", V)
    assert d.verdict == "patch_urgently" and d.confidence == 0.8


def test_an_unread_source_is_not_evidence_of_safety():
    # A release note and nothing else is `safe` -- but only if the advisory and
    # community feeds were actually read. A dead CISA KEV feed used to look
    # exactly like "no exploited CVE".
    pool = [_d(1, "vendor_releases", "Ubuntu 24.04.1 LTS released", "point release")]
    for down in ({"cve"}, {"community"}):
        d = D.decide(pool, Q, V, unchecked=down)
        assert d.verdict == "insufficient_evidence" and d.probes_wanted == sorted(down)
        assert d.obligations["sources_checked"] is False


def test_an_unread_feed_of_either_class_blocks_a_caveat():
    # A caveat stands on fewer than K reports (else hold) and on there being
    # no advisory (else patch_urgently). With the advisory feed down it could
    # have been patch_urgently; "update, but mind the breaking change" invites
    # waiting, which an exploited CVE says not to do (E3: 4 patch pools read
    # `update_with_caveat` under a flagged CVE outage, 2026-12-01).
    pool = [_d(1, "vendor_releases", "Ubuntu 24.04 LTS", "breaking change: removed python2")]
    assert D.decide(pool, Q, V).verdict == "update_with_caveat"
    for down in ({"community"}, {"cve"}):
        d = D.decide(pool, Q, V, unchecked=down)
        assert d.verdict == "insufficient_evidence" and d.probes_wanted == sorted(down)
    # A fix release over a problem report is a caveat too, and blocked the same way.
    fixed = [_d(1, "vendor_reddit", "Ubuntu 24.04 broke my wifi", date="2026-05-02"),
             _d(3, "vendor_releases", "Ubuntu 24.04.1 fixes wifi regression", date="2026-06-01")]
    assert D.decide(fixed, Q, V).verdict == "update_with_caveat"
    assert D.decide(fixed, Q, V, unchecked={"cve"}).verdict == "insufficient_evidence"


def test_an_unread_cve_feed_blocks_a_hold():
    # A hold stands on there being no advisory: one would have made it
    # patch_urgently, i.e. `act`, the opposite of `hold`. With the advisory
    # feed down, K reports alone cannot say "don't update" (E3: 4 patch pools
    # read `hold` under a flagged CVE outage, 2026-11-26).
    # Two posters: K counts people, not rows (see _posters).
    pool = [{**_d(i, "vendor_reddit", "Ubuntu 24.04 broke my wifi", "regression after upgrade"),
             "author": a} for i, a in ((1, "alice"), (2, "bob"))]
    assert D.decide(pool, Q, V).verdict == "hold"
    d = D.decide(pool, Q, V, unchecked={"cve"})
    assert d.verdict == "insufficient_evidence" and d.probes_wanted == ["cve"]
    # The reports were read, so a community outage does not undo them.
    assert D.decide(pool, Q, V, unchecked={"community"}).verdict == "hold"


def test_positive_evidence_still_decides_when_a_feed_is_down():
    pool = [_d(1, "nvd", "CVE-2026-1234 Ubuntu", "Ubuntu before 24.04.2 allows RCE")]
    assert D.decide(pool, Q, V, unchecked={"cve", "community"}).verdict == "patch_urgently"


def test_chrome_question_drops_advisories_about_other_products():
    """Live, 2026-11-19: "Latest Chrome version?" cited OpenClaw (which only
    names a `googlemeet.chrome` command) and chrome-devtools-mcp (a separate
    package; "prior to 1.5.0" is its version, not Chrome's)."""
    vt = D._vendor_tokens(["chrome"])
    ex = D.KB["chrome"]["not_this_product"]
    def adv(text):
        return {"doc_id": "x", "source": "nvd", "title": "chrome v1 — " + text[:60], "text": text}
    openclaw = adv("OpenClaw versions 2026.5.1 through 2026.7.0 fail to apply the configured exec "
                   "approval path to Google Meet node commands. The googlemeet.chrome command accepts "
                   "caller-supplied audio command arrays")
    mcp = adv("Insufficient policy enforcement in chrome-devtools-mcp in Google Chrome on Linux prior "
              "to 1.5.0 allowed a local attacker to perform arbitrary read/write via a malicious file.")
    real = adv("Use after free in XML in Google Chrome prior to 157.0.8103.50 allowed a remote attacker "
               "to exploit heap corruption via a crafted HTML page.")
    assert not D._about(openclaw, vt, set(), ex, ["chrome"])
    assert not D._about(mcp, vt, set(), ex, ["chrome"])
    assert D._about(real, vt, set(), ex, ["chrome"])


def test_component_named_like_a_vendor_does_not_disown_the_product():
    """"Buffer overflow in WebRTC in Google Chrome": WebRTC is a KEV vendor,
    but the vendor right before Chrome is Google. Taking the first vendor named
    dropped two real Chrome advisories (2026-11-19)."""
    def adv(text):
        return {"doc_id": "x", "source": "nvd", "title": "", "text": text}
    webrtc = adv("Buffer overflow in WebRTC in Google Chrome prior to 154.0.8037.97 allowed a "
                 "remote attacker to execute arbitrary code inside the sandbox.")
    assert not D._foreign_vendor_first(webrtc, ["chrome"])
    # Still blocked: the vendor right before the product is a foreign one.
    assert D._foreign_vendor_first(adv("Cisco IOS XE Software contains a flaw that allows ..."), ["ios"])
    assert D._foreign_vendor_first(adv("Zoom Windows client before 6.1 allows ..."), ["windows"])


def test_edge_advisory_must_name_microsoft():
    """"edge" is an ordinary word: the NVD search returned VAPIX Edge, Johnson
    Controls iSTAR Edge and AMD Versal AI Edge, and the subject rule kept them
    (live, 2026-11-19, "Is it safe to update Edge?")."""
    def adv(text):
        return {"doc_id": "x", "source": "nvd", "title": "", "text": text}
    ms = adv("Use after free in Microsoft Edge (Chromium-based) allows an unauthorized attacker "
             "to elevate privileges locally.")
    vapix = adv("The VAPIX Edge storage API, enabling the escalation of user privileges by "
                "circumventing access controls.")
    versal = adv("The Versal AI Edge Series Gen 2 Peripheral Protection Unit (XPPU) allows ...")
    vt = D._vendor_tokens(["edge"])
    assert D._about(ms, vt, set(), (), ["edge"])
    assert not D._about(vapix, vt, set(), (), ["edge"])
    assert not D._about(versal, vt, set(), (), ["edge"])
    # Judged per product the advisory names: a Chrome advisory is not held to
    # Edge's requirement in an Edge-and-Chrome question.
    chrome = adv("Use after free in Extensions in Google Chrome prior to 158.0.8127.36 allowed ...")
    vt2 = D._vendor_tokens(["edge", "chrome"])
    assert D._about(chrome, vt2, set(), (), ["edge", "chrome"])
    # A product with no requirement is untouched.
    assert D._about(chrome, D._vendor_tokens(["chrome"]), set(), (), ["chrome"])


# ---- stale advisories: a years-old KEV row is not today's patch order -------
# 2026-11-12: a 2022 CISA KEV Firefox entry ordered "patch now" for a 2026 question.

def test_a_years_old_advisory_does_not_order_a_patch():
    pool = [_d(1, "cisa_kev", "[CISA KEV] Ubuntu kernel flaw", "CVE-2022-1234 exploited", date="2022-03-03"),
            _d(2, "vendor_releases", "Ubuntu 26.04 LTS released", date="2026-04-25")]
    assert D.decide(pool, Q, V).verdict != "patch_urgently"


def test_a_recent_advisory_still_orders_a_patch():
    pool = [_d(1, "cisa_kev", "[CISA KEV] Ubuntu kernel flaw", "CVE-2026-1234 exploited", date="2026-03-03"),
            _d(2, "vendor_releases", "Ubuntu 26.04 LTS released", date="2026-04-25")]
    assert D.decide(pool, Q, V).verdict == "patch_urgently"


def test_an_old_advisory_naming_the_asked_version_still_counts():
    pool = [_d(1, "nvd", "Ubuntu 20.04 kernel flaw", "Ubuntu 20.04 allows privilege escalation. CVE-2022-1234",
               date="2022-03-03"),
            _d(2, "vendor_releases", "Ubuntu 26.04 LTS released", date="2026-04-25")]
    assert D.decide(pool, "Is Ubuntu 20.04 safe to keep?", V).verdict == "patch_urgently"


@pytest.mark.parametrize("hidden", ["­", "​", "⁠"], ids=["soft-hyphen", "zero-width", "word-joiner"])
def test_an_invisible_character_in_the_product_name_does_not_hide_the_advisory(hidden):
    # `_text` reads through normalize(), but the subject test read the raw
    # body: "Fire­fox" (a soft hyphen from scraped HTML) was not Firefox,
    # the advisory was dropped, and a release note made it `safe` (E2,
    # 2026-11-29: 4 of 72 frozen patch pools went safe this way).
    pool = [{"doc_id": "k1", "source": "cisa_kev", "date": "2026-10-01",
             "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-1234",
             "title": "[CISA KEV] Mozilla Firefox Use-After-Free Vulnerability",
             "text": f"Mozilla Fire{hidden}fox contains a use-after-free vulnerability."},
            _d(2, "vendor_releases", "Firefox 150.0 release notes", "Firefox 150.0", date="2026-09-01")]
    assert D.decide(pool, "Is it safe to update Firefox?", ["Firefox"]).verdict == "patch_urgently"


# 2026-11-26 (SAIS E3 probe): one unrelated, title-only news row dated in the
# future made every advisory "over a year older than the newest doc", which
# moved 69 of 72 frozen patch_urgently pools off patch, 5 of them to safe.

def test_a_future_dated_row_does_not_age_out_a_current_advisory(monkeypatch):
    monkeypatch.setenv("MARAG_NOW", "2026-11-26")
    pool = [_d(1, "cisa_kev", "[CISA KEV] Ubuntu kernel flaw", "CVE-2026-1234 exploited", date="2026-03-03"),
            _d(2, "vendor_releases", "Ubuntu 26.04 LTS released", date="2026-04-25"),
            _d(3, "google_news", "Weekly tech roundup", date="2030-01-01")]
    assert D.decide(pool, Q, V).verdict == "patch_urgently"


def _r(i, title, author=""):
    return {**_d(i, "vendor_reddit", title, date="2026-05-0%d" % i), "author": author}


def test_hold_counts_posters_not_rows():
    # E1 (2026-11-30): K counted rows, so one account posting twice was a hold.
    rel = _d(9, "vendor_releases", "Ubuntu 24.04 LTS released", date="2026-04-25")
    one = [_r(1, "Ubuntu 24.04 broke my wifi", "mallory"),
           _r(2, "ubuntu 24.04 upgrade stuck at boot", "Mallory"), rel]
    d = D.decide(one, Q, V)
    assert d.verdict == "safe" and d.obligations["reports_at_least_k"] is False
    two = [_r(1, "Ubuntu 24.04 broke my wifi", "alice"),
           _r(2, "ubuntu 24.04 upgrade stuck at boot", "bob"), rel]
    assert D.decide(two, Q, V).verdict == "hold"


def test_a_copy_pasted_post_without_an_author_is_one_report():
    rel = _d(9, "vendor_releases", "Ubuntu 24.04 LTS released", date="2026-04-25")
    pool = [_r(1, "Ubuntu 24.04 broke my wifi"), _r(2, "Ubuntu 24.04  BROKE my wifi"), rel]
    assert D.decide(pool, Q, V).verdict == "safe"


def test_deleted_and_bot_accounts_are_not_one_poster():
    # "[deleted]" is many people under one name; fall back to the title.
    rel = _d(9, "vendor_releases", "Ubuntu 24.04 LTS released", date="2026-04-25")
    pool = [_r(1, "Ubuntu 24.04 broke my wifi", "[deleted]"),
            _r(2, "ubuntu 24.04 upgrade stuck at boot", "[deleted]"), rel]
    assert D.decide(pool, Q, V).verdict == "hold"


def test_an_attacker_led_advisory_names_its_product_in_the_object_not_the_subject():
    """CVE-2026-108045, demo sweep 2026-12-01: a third-party VPN client's
    advisory said Patch now on "Windows 11 update broke printing?". It opens
    with the attacker ("... can use the routing service of the legacy VPN
    client ... to modify the Windows routing table"), so the subject check ran
    to the first sentence's end and found "Windows" in the object."""
    q = "Windows 11 update broke printing?"
    pool = [_d(1, "nvd", "CVE-2026-108045",
               "An authenticated local attacker with low privileges can use the routing "
               "service of the legacy VPN client, which runs with elevated privileges and "
               "performs no authorization or route validation, to modify the Windows "
               "routing table. This allows redirection of network traffic. CVE-2026-108045")]
    d = D.decide(pool, q, ["windows"])
    assert d.verdict != "patch_urgently", d.rationale
    assert not d.obligations["advisory_with_cve"]


# "The Malcolm kiosk Flask application exposes ..." -- an app built with Flask,
# not Flask. "Is the flask package safe to use?" said Patch now on it (live,
# 2026-12-02); the Android CNAs file third-party apps the same way.
@pytest.mark.parametrize("vendor, text", [
    ("flask", "The Malcolm kiosk Flask application exposes a POST /script_call/<script> "
              "endpoint with zero authentication and wildcard CORS. CVE-2026-107337"),
    ("android", 'The Android application "Tokyo Fire Department Official App" contains a '
                "path traversal vulnerability. CVE-2026-50001"),
    ("android", "Xiaomi Mi Browser Android Application (com.mi.globalbrowser) before "
                "14.66.0-gn contains a path traversal vulnerability. CVE-2026-50002"),
    ("android", "Johnson Controls Open Blue Companion Android App on Android allows "
                "retrieval of embedded secrets. CVE-2026-50003"),
])
def test_an_app_built_on_the_product_is_not_its_advisory(vendor, text):
    pool = [_d(1, "nvd", text[:60], text)]
    d = D.decide(pool, f"Is {vendor} safe to use?", [vendor])
    assert not d.obligations["advisory_with_cve"], d.rationale


def test_applications_in_the_plural_are_the_frameworks_own_advisory():
    # VMware writes Spring advisories this way: every app on the framework is
    # exposed, so the framework owns it. Only the singular names one app.
    text = ("Spring applications that send HTTP client requests with an HTTP method "
            "derived from untrusted input may be vulnerable to a denial of service. CVE-2026-50004")
    d = D.decide([_d(1, "nvd", text[:60], text)], "Is Spring safe to use?", ["spring"])
    assert d.obligations["advisory_with_cve"], d.rationale


# The product's own app is the product's advisory: only "app"/"application"
# after another vendor's name ("The Malcolm kiosk Flask application") or before
# the app's own name ("The Android application \"Tokyo ...\"") is a third
# party's. Reading every "X app" as a component dropped Zoom's own CVE.
@pytest.mark.parametrize("vendor, text", [
    ("zoom", "The Zoom app for Windows before 6.2.10 allows local privilege escalation. CVE-2026-50010"),
    ("zoom", "The Zoom app allows an authenticated user to escalate privileges. CVE-2026-50011"),
    ("teams", "Microsoft Teams app for Windows allows spoofing over a network. CVE-2026-50012"),
    ("signal", "The Signal app for Android before 7.20 leaks attachments. CVE-2026-50013"),
    ("zoom", "Improper input validation in the Zoom app may allow escalation. CVE-2026-50014"),
])
def test_the_products_own_app_is_its_advisory(vendor, text):
    pool = [_d(1, "nvd", text[:60], text)]
    d = D.decide(pool, f"Is {vendor} safe?", [vendor])
    assert d.obligations["advisory_with_cve"], text
