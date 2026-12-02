"""
Tests for vendor grounding: catalog, detection, record type, filtering.

The catalog is injected in every case rather than downloaded, so the suite is
offline and a test that passes today still passes when upstream adds a product.
The record-type cases carry real rows from `/api/v/?q=Linux` (2026-09-01),
because the bug they pin is a property of the live data and a synthetic row
would not have caught it.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vendor import (  # noqa: E402
    VendorMatch,
    advisory_id,
    describe_record,
    doc_kind,
    classify_record,
    detect_vendors,
    disambiguate,
    filter_by_vendor,
    filter_community,
    is_release_record,
    load_catalog,
    subreddit_vendor,
    vendor_terms,
)

CATALOG = ["linux", "chrome", "firefox", "python", "visual studio code",
           "code", "chromium-bsu", "linuxcnc", "go", "node.js", "openssl"]


# ── Detection ────────────────────────────────────────────────────────────

def test_detects_a_catalog_product():
    assert [v.name for v in detect_vendors("latest Chrome release", CATALOG)] == ["chrome"]


def test_longest_name_wins_over_its_substring():
    # "visual studio code" contains "code", which is also a catalog entry. The
    # shorter name must not also fire, or the question retrieves two products.
    names = [v.name for v in detect_vendors("Visual Studio Code update", CATALOG)]
    assert names == ["visual studio code"]


def test_alias_resolves_to_the_catalog_spelling():
    v = detect_vendors("latest kernel version", CATALOG)[0]
    assert (v.name, v.matched, v.via_alias) == ("linux", "kernel", True)


def test_substring_of_another_product_is_not_a_match():
    # chromium-bsu is a game. A Chrome question must not retrieve it, and this
    # is the case the old capitalisation heuristic got wrong.
    assert [v.name for v in detect_vendors("chromium-bsu crash", CATALOG)] == ["chromium-bsu"]


def test_no_product_named_is_no_match():
    assert detect_vendors("What are the 3 latest updates?", CATALOG) == []


def test_numeric_and_stopword_catalog_entries_are_never_matchable():
    # /api/c/names really contains "3", "4.20", "the" and "latest"; matching
    # them turns ordinary question words into product filters.
    junk = load_catalog(path="/nonexistent-catalog.json", fetch=False)
    assert "3" not in junk and "latest" not in junk and "version" not in junk


def test_catalog_falls_back_when_no_cache_and_no_network():
    names = load_catalog(path="/nonexistent-catalog.json", fetch=False)
    assert "linux" in names and "chrome" in names


def test_vendor_terms_are_the_fetch_phrasings():
    vs = detect_vendors("Chrome and Firefox updates", CATALOG)
    assert set(vendor_terms(vs)) == {"chrome", "firefox"}


# ── Disambiguation ───────────────────────────────────────────────────────

def test_linux_is_disambiguated_to_the_kernel():
    q = "What is the latest Linux version?"
    vs = detect_vendors(q, CATALOG)
    assert disambiguate(q, vs) == "What is the latest Linux kernel version?"


def test_disambiguation_is_idempotent():
    q = "What is the latest Linux kernel version?"
    vs = detect_vendors(q, CATALOG)
    assert disambiguate(q, vs) == q


def test_unambiguous_product_is_left_alone():
    q = "Any Python security fixes?"
    assert disambiguate(q, detect_vendors(q, CATALOG)) == q


# ── Record type ──────────────────────────────────────────────────────────
# Real rows, verbatim from /api/v/?q=Linux on 2026-09-01.

ADVISORY = {"product": "Linux", "version": "25.642087.0", "date": "20260828",
            "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-80688",
            "isCve": True,
            "notes": "In the Linux kernel, the following vulnerability has been resolved:"}

RELEASE = {"product": "linux", "version": "7.1.0", "date": "20260719",
           "url": "https://github.com/torvalds/linux", "isCve": False,
           "notes": "Linux 7.2-rc4"}


def test_cve_row_is_an_advisory_not_a_release():
    # The bug this whole module exists for: 25.642087.0 is an NVD
    # affected-version string, and answering "latest version" with it is wrong.
    assert classify_record(ADVISORY) == "advisory"
    assert not is_release_record(ADVISORY)


def test_shipped_version_is_a_release():
    assert classify_record(RELEASE) == "release"
    assert is_release_record(RELEASE)


def test_nvd_url_alone_marks_an_advisory_when_the_flag_is_missing():
    row = dict(ADVISORY)
    del row["isCve"]
    assert classify_record(row) == "advisory"


def test_latest_release_is_chosen_over_a_newer_advisory():
    # The advisory is 40 days newer. Sorting by date without classifying first
    # is exactly how the demo answered with 25.642087.0.
    rows = [ADVISORY, RELEASE]
    releases = [r for r in rows if is_release_record(r)]
    assert [r["version"] for r in releases] == ["7.1.0"]


# ── Vendor filtering ─────────────────────────────────────────────────────

def test_filter_keeps_only_the_named_product():
    rows = [{"product": "linux"}, {"product": "LinuxCNC"}, {"product": "chrome"}]
    kept = filter_by_vendor(rows, [VendorMatch("linux", "linux")])
    assert kept == [{"product": "linux"}]


def test_filter_is_exact_not_substring():
    rows = [{"product": "chromium-bsu"}]
    assert filter_by_vendor(rows, [VendorMatch("chrome", "chrome")]) == []


def test_rows_without_a_product_survive():
    # Community posts carry no product; dropping them would empty the pool.
    rows = [{"title": "a post"}]
    assert filter_by_vendor(rows, [VendorMatch("linux", "linux")]) == rows


def test_no_vendor_detected_filters_nothing():
    rows = [{"product": "linux"}, {"product": "chrome"}]
    assert filter_by_vendor(rows, []) == rows


# ── Community filtering ──────────────────────────────────────────────────

COMMUNITY = [
    {"title": "Chrome crashes on launch", "subreddit": "chrome"},
    {"title": "Edge borders are back", "subreddit": "MicrosoftEdge"},
    {"title": "How to limit battery charge?", "subreddit": "linuxquestions"},
    {"title": "Anyone else?", "subreddit": "sysadmin"},
]


def test_community_filtered_by_subreddit():
    kept = filter_community(COMMUNITY, [VendorMatch("chrome", "chrome")])
    assert [r["subreddit"] for r in kept] == ["chrome"]


def test_general_forum_is_not_attributed_to_a_product():
    # r/sysadmin discusses everything; counting it as Linux evidence would
    # attribute an unrelated complaint to whatever was asked about.
    assert subreddit_vendor("sysadmin") == ""
    kept = filter_community(COMMUNITY, [VendorMatch("linux", "linux")])
    assert all(r["subreddit"] != "sysadmin" for r in kept)


def test_product_named_in_a_title_counts_even_off_topic_subreddit():
    rows = [{"title": "Chrome broke my setup", "subreddit": "sysadmin"}]
    assert filter_community(rows, [VendorMatch("chrome", "chrome")]) == rows


def test_right_subreddit_wrong_subject_is_not_this_question_s_evidence():
    # The reported bug: asked whether a Fedora update deleted a kernel and
    # grub, r/linuxquestions' "How to limit battery charge?" survived on the
    # subreddit alone and was cited as the community evidence.
    rows = COMMUNITY + [{"title": "Fedora 44 update ate my grub",
                         "subreddit": "linuxquestions"}]
    kept = filter_community(rows, [VendorMatch("linux", "kernel", True),
                                   VendorMatch("fedora", "fedora")],
                            terms=["fedora", "update", "kernel", "delete", "grub"])
    assert [r["title"] for r in kept] == ["Fedora 44 update ate my grub"]


def test_subject_narrowing_may_empty_the_pool():
    # Every product-matched row is off subject. Returning the battery post
    # anyway is what put a wrong citation in the answer, so an empty pool is
    # the right result: a thin pool beats a false one.
    assert filter_community(COMMUNITY, [VendorMatch("linux", "linux")],
                            terms=["grub", "kernel"]) == []


def test_subject_narrowing_needs_terms_to_narrow_on():
    # No terms supplied: the product match is all there is, and it stands.
    kept = filter_community(COMMUNITY, [VendorMatch("linux", "linux")])
    assert [r["subreddit"] for r in kept] == ["linuxquestions"]


def test_no_vendor_and_no_term_match_is_an_empty_pool():
    # /api/reddit/query/positive ignores `q`, so the fallback handed every
    # vendor-less question ("Any news on the CrowdStrike outage?") the same 50
    # global posts as its community evidence. A thin pool beats a false one.
    assert filter_community(COMMUNITY, [], terms=["kubernetes"]) == []


def test_a_term_must_start_a_word():
    # "install" inside "reinstall" kept a Chrome post for an npm question.
    rows = [{"title": "Can't reinstall chrome after update", "subreddit": "chrome"},
            {"title": "npm install fails with EACCES", "subreddit": "node"}]
    kept = filter_community(rows, [], terms=["fix", "EACCES", "npm", "install"])
    assert [r["title"] for r in kept] == ["npm install fails with EACCES"]
    assert filter_community(rows, [], terms=["install"]) == rows[1:]


def test_a_term_still_matches_its_plural():
    rows = [{"title": "Fedora updates broke grub", "subreddit": "Fedora"}]
    assert filter_community(rows, [VendorMatch("fedora", "fedora")],
                            terms=["update"]) == rows


# ── How a row is named when cited ────────────────────────────────────────

def test_advisory_is_named_by_its_cve_not_its_version_string():
    # "Linux v25.642087.0" invites the reader to believe a version by that
    # name shipped. It did not; that is an NVD affected-version field.
    # The affected-version field is junk here (second component 642087), so
    # it is not printed at all; a plausible one still is.
    assert describe_record(ADVISORY) == "CVE-2026-80688"
    other = {**ADVISORY, "notes": "Use after free in the Linux kernel before 7.2.1 allows a crash."}
    assert describe_record({**other, "version": "7.2.0"}) == "CVE-2026-80688 (affects Linux 7.2.0)"
    # A version the CVE's text never states is the feed's guess, not printed;
    # the product, which the text does name, still is.
    assert describe_record({**other, "version": "153.0.8010.52"}) == "CVE-2026-80688 (affects Linux)"


def test_kernel_cve_prints_no_version():
    # The feed read "Tested-on: WCN6855 hw2.1" as linux 2.1.0 (CVE-2026-97442,
    # sweep 2026-11-23); a kernel CVE's text never states the affected range.
    row = {**ADVISORY, "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-97442",
           "notes": "In the Linux kernel, the following vulnerability has been resolved:\n\n"
                    "wifi: ath11k: fix invalid data access\n\nTested-on: WCN6855 hw2.1 PCI"}
    for v in ("2.1.0", "7.2.0", "2.00.0"):
        assert describe_record({**row, "version": v}) == "CVE-2026-97442"


def test_feed_guessed_product_is_not_printed():
    # The feed's mitre bot guesses the product from the CVE text: "3" for
    # phpBB, "vulnerability" for a radio's web UI. "CVE-2026-134927 (affects 3
    # 3.3.19)" reached a demo answer (sweep, 2026-11-23). Notes as in the feed.
    junk = [
        ("3", "3.3.19", "CVE-2026-134927",
         "A weakness has been identified in phpBB up to 3.3.19. Affected by this vulnerability is the function phpbb_get_user_rank."),
        ("vulnerability", "4.9.0", "CVE-2026-94252",
         "An unauthenticated stored and reflected cross-site scripting (XSS) vulnerability in the embedded web interface of Frontier Smart Technologies Venice X FS2340 running IR4.9 allows a network attacker to inject JavaScript."),
        ("vulnerability", "1.2.5", "CVE-2026-135078",
         "A vulnerability has been found in KeudellCoding User Location Map up to 1.2.5. Affected by this issue is some unknown functionality."),
        ("booking", "2.8.5", "CVE-2026-131761",
         "Missing Authorization vulnerability in Magepeople inc. Booking and Rental Manager booking-and-rental-manager-for-woocommerce allows Exploiting Incorrectly Configured Access Control Security Levels.This issue affects Booking and Rental Manager: from n/a through 2.8.5."),
        ("postgresql", "42.7.15", "CVE-2026-134848",
         "pgjdbc, the PostgreSQL JDBC Driver, does not refuse a NUL character in a startup parameter. All versions before 42.7.15 are affected, and 42.7.15 fixes the problem."),
    ]
    for product, version, cve, notes in junk:
        row = {"product": product, "version": version, "isCve": True, "notes": notes,
               "url": f"https://nvd.nist.gov/vuln/detail/{cve}"}
        assert describe_record(row) == cve, product


def test_product_named_by_the_cve_is_still_printed():
    # Not a WordPress plugin: "<plugin> WordPress plugin before 3.5.1" is the
    # plugin's version, which is not WordPress's (#231).
    row = {"product": "mattermost", "version": "11.7.0", "isCve": True,
           "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-19531",
           "notes": "Mattermost versions 11.7.x <= 11.7.13, 11.10.x <= 11.10.3, 11.11.x <= 11.11.3 fail to verify the request."}
    assert describe_record(row) == "CVE-2026-19531 (affects mattermost 11.7.0)"


def _cve(product, version, cve, notes):
    return {"product": product, "version": version, "isCve": True, "notes": notes[:200],
            "notes_full": notes, "url": f"https://nvd.nist.gov/vuln/detail/{cve}"}


def test_version_the_cve_does_not_state_for_the_product_is_not_printed():
    # Sweep 2026-11-30: "What is the latest Node.js version?" cited
    # "CVE-2026-123872 (affects node.js 1.2.0)". The feed takes the first
    # version-like string in the CVE text: "TLS 1.2", an IP literal, another
    # package's version. Text as in the feed (/api/v/, 2026-12-01).
    junk = [
        ("node.js", "1.2.0", "CVE-2026-123872",
         "A client certificate authentication bypass in Node.js TLS lets a client change the servername during TLS 1.2 renegotiation to reach endpoints it was not authorized for. This vulnerability affects Node.js 26.x, 24.x, and 22.x."),
        ("node.js", "0127.0.0", "CVE-2026-106069",
         "A flaw in Node.js TLS hostname verification can cause a server certificate to be validated against a different IP address than the one the client connected to, when the host is a non-canonical IPv4 literal with a leading zero, such as `0127.0.0.1`."),
        ("node.js", "0.0.1", "CVE-2026-105483",
         "A flaw in Node.js TLS hostname verification allows a certificate without a matching IP address SAN to authenticate a connection to an IPv4 address."),
        ("node.js", "3.11.6", "CVE-2026-92937",
         "vm2 3.11.6 is vulnerable to a sandbox escape leading to remote code execution in the host Node.js process."),
        ("nginx", "1.3.0", "CVE-2026-132779",
         "When NGINX Plus or NGINX Open Source is configured to use TLS 1.3 early data, a crash can occur."),
        ("macos", "26.7.2", "CVE-2026-120001",
         "The issue was addressed with improved input validation. This issue is fixed in iOS 26.7.2 and iPadOS 26.7.2."),
        ("wordpress", "1.4.0", "CVE-2026-120002",
         "The To Do List Member WordPress plugin from 1.4 to 1.6 does not sanitise a parameter."),
        ("git", "1.0.2", "CVE-2026-120003", "Grav Git Sync 1.0.2 leaks the repository password."),
    ]
    for product, version, cve, notes in junk:
        # Which product the label may name is advisory_names_vendor's call;
        # this test pins only that the feed's version is never printed.
        assert describe_record(_cve(product, version, cve, notes)) in (
            cve, f"{cve} (affects {product})"), (product, version)


def test_version_the_cve_states_for_the_product_is_printed():
    ok = [
        ("node.js", "26.9.0", "CVE-2026-123874",
         "A use-after-free in Node.js HTTP/2 lets an unauthenticated client corrupt server memory, over both TLS and cleartext, when the server serves files with respondWithFile() or respondWithFD(). This vulnerability affects Node.js 26.x (since 26.9.0) and 24.x (since 24.22.0)."),
        ("chrome", "158.0.8127", "CVE-2026-120004",
         "Use after free in DeviceBoundSessionCredentials in Google Chrome prior to 158.0.8127.36 allowed a remote attacker to execute code."),
        ("firefox", "115.46.0", "CVE-2026-120005",
         "This vulnerability was fixed in Firefox 161, Firefox ESR 115.46, and Thunderbird 161."),
        ("wordpress", "7.1.0", "CVE-2026-120006",
         "Stored XSS. This issue affects WordPress versions 7.1 before 7.1.2."),
        ("mattermost", "11.7.0", "CVE-2026-19531",
         "Mattermost versions 11.7.x <= 11.7.13, 11.10.x <= 11.10.3 fail to verify the request."),
    ]
    for product, version, cve, notes in ok:
        assert describe_record(_cve(product, version, cve, notes)) == f"{cve} (affects {product} {version})"


def test_release_is_named_by_its_version():
    assert describe_record(RELEASE) == "linux v7.1.0"


def test_advisory_id_read_from_the_url():
    assert advisory_id(ADVISORY) == "CVE-2026-80688"


def test_release_has_no_advisory_id():
    assert advisory_id(RELEASE) == ""


def test_advisory_without_a_cve_id_still_names_itself_honestly():
    row = {"product": "Linux", "version": "1.2.3", "isCve": True}
    assert describe_record(row) == "Linux advisory (affects Linux 1.2.3)"


# ── Document kind, for intent-based citability ───────────────────────────

def test_release_feed_row_is_a_release_even_though_it_carries_a_subreddit():
    # RetrieverAgent reuses the `subreddit` field to carry a release's brand
    # ("torvalds"). Testing subreddit before source labelled every kernel
    # release a community post, which emptied the release pool.
    row = {"title": "torvalds v7.1.0 — Linux 7.2-rc4", "subreddit": "torvalds",
           "source": "vendor_releases", "url": "https://github.com/torvalds/linux"}
    assert doc_kind(row) == "release"


def test_reddit_row_is_community():
    row = {"title": "Chrome broke", "subreddit": "chrome", "source": "vendor_reddit",
           "url": "https://reddit.com/r/chrome/comments/x"}
    assert doc_kind(row) == "community"


def test_advisory_row_is_cve_whatever_its_source():
    row = {"title": "Linux v4.0.0", "source": "vendor_releases",
           "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-80662"}
    assert doc_kind(row) == "cve"


def test_doc_kind_matches_the_names_citable_kinds_uses():
    import intent
    kinds = {doc_kind({"source": "vendor_releases", "url": "https://github.com/x"}),
             doc_kind({"source": "vendor_reddit", "url": "https://reddit.com/x"}),
             doc_kind({"source": "cve", "url": "https://nvd.nist.gov/vuln/detail/CVE-2026-1"})}
    assert kinds <= set(intent.citable_kinds(intent.classify("hello")))


@pytest.mark.parametrize("product,expected", [
    ("Edge", "edge"), ("iOS", "ios"), ("Chrome", "chrome"), ("Node.js", "node.js"),
    ("Windows", "windows"), ("macOS", "macos"), ("Firefox", "firefox"),
])
def test_is_it_safe_names_only_the_product(tmp_path, product, expected):
    # /api/c/names has a real "safe" entry, so every "is it safe to update X?"
    # grounded to [X, "safe"] -- two vendors, which kept it off the
    # single-product fast path and put "safe" in decide()'s vendor tokens.
    from grounding import ground
    cache = tmp_path / "names.json"
    cache.write_text('["safe", "edge", "ios", "chrome", "node.js", "windows", '
                     '"macos", "firefox"]')
    catalog = load_catalog(path=str(cache), fetch=False)
    assert ground(f"Is it safe to update {product}?",
                  catalog=catalog).vendor_names == [expected]


def test_generic_catalogue_words_do_not_crowd_out_the_product(tmp_path):
    # A real Reddit question from the decision sheet: "weather", "settings" and
    # "new tab page" are catalogue rows, and they were detected instead of
    # Firefox, so the real Firefox documents stopped counting as on-topic.
    cache = tmp_path / "names.json"
    cache.write_text('["firefox", "weather", "settings", "new tab page", "server", "pro"]')
    catalog = load_catalog(path=str(cache), fetch=False)
    q = ("Firefox 151: Weather from New Tab Page disappeared and there's no "
         "option in settings anymore. How to get it back?")
    assert [v.name for v in detect_vendors(q, catalog)] == ["firefox"]


def test_printing_is_not_a_second_product():
    # "What broke printing in the latest Windows update?" grounded to
    # ["printing", "windows"], so Chrome's and Oracle's printing CVEs passed the
    # subject screen and made Windows "Patch now" (sweep 5, 2026-11-23).
    cat = ["windows", "printing"]
    assert [v.name for v in detect_vendors(
        "What broke printing in the latest Windows update?", cat)] == ["windows"]


def test_a_component_named_in_a_known_product_is_not_a_second_product():
    """"Any WebRTC vulnerabilities in Chrome?" asked about webrtc too, which let
    a Mozilla WebRTC advisory answer a Chrome question (2026-11-19)."""
    cat = ["chrome", "google chrome", "webrtc", "node.js", "ubuntu", "nvidia", "debian"]
    names = lambda q: [v.name for v in detect_vendors(q, catalog=cat)]
    assert names("Any WebRTC vulnerabilities in Chrome?") == ["chrome"]
    assert names("WebRTC bugs in Google Chrome") == ["google chrome"]
    assert names("Any WebRTC vulnerabilities?") == ["webrtc"]
    # A known product in another stays: the question is about both.
    assert set(names("Is Node.js in Ubuntu 24.04 outdated?")) == {"node.js", "ubuntu"}
    # More than one word between is not a component reading.
    assert set(names("Why are NVIDIA drivers not available in Debian Sid?")) == {"nvidia", "debian"}


def test_a_dropped_component_is_kept_as_a_part_of_its_product():
    cat = ["chrome", "webrtc", "node.js", "ubuntu"]
    got = detect_vendors("Any WebRTC vulnerabilities in Chrome?", catalog=cat)
    assert [(v.name, v.parts) for v in got] == [("chrome", ("webrtc",))]
    got = detect_vendors("Is Node.js in Ubuntu 24.04 outdated?", catalog=cat)
    assert all(v.parts == () for v in got)


def test_component_after_the_product_or_behind_its_maker():
    for q in ("Edge WebRTC vulnerability", "WebRTC advisories in Microsoft Edge",
              "Chrome WebRTC vulnerability"):
        names = [v.name for v in detect_vendors(q)]
        assert "webrtc" not in names, q
        assert any(v.parts == ("webrtc",) for v in detect_vendors(q)), q


def test_bare_adjacency_is_not_a_component():
    # Without a security word these stay two products: Debian installer,
    # Docker image, Linux Mint.
    assert [v.name for v in detect_vendors("Debian installer has drives labeled wrong?")] == ["installer", "debian"]
    assert "mint" in [v.name for v in detect_vendors("How to dual boot Windows w/ Linux Mint?")]


def test_maker_before_its_product_is_not_a_second_product():
    for q in ("WebRTC advisories in Microsoft Edge", "Is Microsoft Edge safe to update?"):
        assert "microsoft" not in [v.name for v in detect_vendors(q)], q
    # still asked about when it stands alone
    assert "microsoft" in [v.name for v in detect_vendors("Microsoft security updates this week")]
