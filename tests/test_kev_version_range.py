"""An advisory NVD files for other versions than the one asked does not say Patch now.

"Is react 16.0.0 safe?" said Patch now on CVE-2025-55182 (2026-12-03). CISA's
KEV row names Meta's React Server Components and carries no version range; NVD
files the CVE against facebook:react 19.0.0, 19.1.0, 19.1.1 and 19.2.0 only.
When NVD lists the asked product and none of its entries covers the asked
version, the row is marked `unaffected` and the verdict does not count it.
NVD listing nothing for the product, an unparseable version or a failed
lookup leaves the row counting, as before.
"""
import app_1
import decide
import nvd
from answer_agent import Evidence, deterministic_paragraph

REACT = [{"product": "react", "version": v} for v in ("19.0.0", "19.1.0", "19.1.1", "19.2.0")]
NEXT = [{"product": "next.js", "version": "*",
         "versionStartIncluding": "15.0.0", "versionEndExcluding": "15.0.5"}]


def _cve(cpes):
    return {"id": "CVE-2025-55182", "published": "2025-12-03T00:00",
            "descriptions": [{"lang": "en", "value": "RSC flaw"}],
            "configurations": [{"nodes": [{"cpeMatch": [
                {"vulnerable": True, "criteria": f"cpe:2.3:a:x:{c['product']}:{c['version']}:*:*:*:*:*:*:*",
                 **{k: c[k] for k in c if k.startswith("version") and k != "version"}}
                for c in cpes] + [
                {"vulnerable": False, "criteria": "cpe:2.3:o:linux:linux_kernel:-:*:*:*:*:*:*:*"}]}]}]}


def test_the_nvd_row_keeps_its_vulnerable_cpe_entries():
    row = nvd._row({"cve": _cve(REACT + NEXT)})
    assert [c["product"] for c in row["cpe"]] == ["react"] * 4 + ["next.js"]


def test_affects_reads_exact_versions_and_ranges():
    cpes = nvd._row({"cve": _cve(REACT + NEXT)})["cpe"]
    assert nvd.affects(cpes, "react", "16.0.0") is False
    assert nvd.affects(cpes, "react", "19.1.0") is True
    assert nvd.affects(cpes, "next.js", "15.0.4") is True
    assert nvd.affects(cpes, "next.js", "15.0.5") is False
    # Not listed for the product, or not a version: unknown.
    assert nvd.affects(cpes, "vue", "3.0.0") is None
    assert nvd.affects(cpes, "react", "not-a-version") is None
    # Every version of the product.
    assert nvd.affects([{"product": "react", "version": "*"}], "react", "16.0.0") is True


def _kev_row():
    return {"title": "[CISA KEV] Meta React Server Components Remote Code Execution — React Server Components",
            "source": "cisa_kev", "url": "https://nvd.nist.gov/vuln/detail/CVE-2025-55182",
            "date": "2025-12-05", "detail": "Meta React Server Components contains a flaw.",
            "cve_id": "CVE-2025-55182", "kev_vendor": "Meta", "kev_product": "React Server Components"}


def test_a_kev_row_outside_the_listed_versions_is_marked(monkeypatch):
    seen = []
    monkeypatch.setattr(nvd, "lookup_cpes", lambda cve: seen.append(cve) or nvd._row({"cve": _cve(REACT)})["cpe"])
    rows = [_kev_row()]
    app_1._mark_unaffected(rows, ["react"], ["16.0.0"])
    assert rows[0]["unaffected"] == "16.0.0"
    assert seen == ["CVE-2025-55182"]


def test_an_in_range_version_and_a_failed_lookup_leave_the_row_counting(monkeypatch):
    monkeypatch.setattr(nvd, "lookup_cpes", lambda cve: nvd._row({"cve": _cve(REACT)})["cpe"])
    rows = [_kev_row()]
    app_1._mark_unaffected(rows, ["react"], ["19.1.0"])
    assert "unaffected" not in rows[0]
    monkeypatch.setattr(nvd, "lookup_cpes", lambda cve: None)
    rows = [_kev_row()]
    app_1._mark_unaffected(rows, ["react"], ["16.0.0"])
    assert "unaffected" not in rows[0]


def test_an_nvd_row_uses_its_own_entries_without_a_lookup(monkeypatch):
    monkeypatch.setattr(nvd, "lookup_cpes", lambda cve: (_ for _ in ()).throw(AssertionError("fetched")))
    rows = [nvd._row({"cve": _cve(REACT)})]
    app_1._mark_unaffected(rows, ["react"], ["16.0.0"])
    assert rows[0]["unaffected"] == "16.0.0"


def test_no_asked_version_looks_nothing_up(monkeypatch):
    monkeypatch.setattr(nvd, "lookup_cpes", lambda cve: (_ for _ in ()).throw(AssertionError("fetched")))
    rows = [_kev_row()]
    app_1._mark_unaffected(rows, ["react"], [])
    assert "unaffected" not in rows[0]


def _pool_row(**extra):
    return {"doc_id": "k1", "source": "cisa_kev", "date": "2025-12-05",
            "title": "[CISA KEV] Meta React Server Components RCE — React Server Components",
            "text": "Meta React Server Components contains a flaw (CVE-2025-55182)",
            "kev_vendor": "Meta", "kev_product": "React Server Components", **extra}


def test_the_verdict_does_not_count_an_unaffected_advisory():
    q = "Is react 16.0.0 safe?"
    assert decide.decide([_pool_row()], q, vendors=["react"]).verdict == "patch_urgently"
    assert decide.decide([_pool_row(unaffected="16.0.0")], q, vendors=["react"]).verdict != "patch_urgently"


def test_the_decide_pool_carries_the_mark():
    results = {"grounding": None, "cve": [{**_kev_row(), "unaffected": "16.0.0"}]}
    assert app_1._decide_pool(results)[0]["unaffected"] == "16.0.0"


def test_the_paragraph_names_it_as_not_applying():
    ev = [Evidence(label="Security Advisory - CVE-2025-55182, 2025-12-05", kind="advisory",
                   title="Meta React Server Components RCE", date="2025-12-05",
                   security=True, unaffected="16.0.0")]
    text = deterministic_paragraph("Is react 16.0.0 safe?", ev)
    assert "record(s) apply:" not in text
    assert "16.0.0" in text and "[Security Advisory - CVE-2025-55182, 2025-12-05]" in text
    assert "not affect" in Evidence.line(ev[0])


# The advisory's own text. "Is Firefox 161.0 safe?" said Patch now on five
# November CVEs NVD had not analysed yet (no CPE entries), each reading "This
# vulnerability was fixed in Firefox 161, ..." (live, 2026-12-06).
FF = ("Sandbox escape due to use-after-free in the Audio/Video: cubeb component. This "
      "vulnerability was fixed in Firefox 161, Firefox ESR 153.8, Thunderbird 161, and "
      "Thunderbird 153.8.")


def _nvd_text_row(text):
    return {"title": "[NVD] CVE-2026-135501", "source": "nvd", "cve_id": "CVE-2026-135501",
            "date": "2026-11-24", "detail": text[:300], "text": text, "cpe": []}


def test_the_text_says_which_versions_a_fix_landed_in():
    assert app_1._text_affects(FF, "firefox", "161.0") is False
    assert app_1._text_affects(FF, "firefox", "162.1") is False
    assert app_1._text_affects(FF, "firefox", "160.0.2") is True
    # "Firefox ESR 153.8" is another product line, not a Firefox bound.
    assert app_1._text_affects(FF, "firefox", "153.9") is True
    assert app_1._text_affects(FF, "chrome", "161.0") is None
    assert app_1._text_affects("Use after free in Google Chrome prior to 156.0.8078.47 allowed ...",
                               "chrome", "156.0.8078.47") is False
    assert app_1._text_affects("Use after free in Google Chrome prior to 156.0.8078.47 allowed ...",
                               "chrome", "120.0.6099.109") is True
    assert app_1._text_affects("Node.js 26.13.0 and earlier are affected.", "node.js", "26.13.1") is False
    assert app_1._text_affects("Node.js 26.13.0 and earlier are affected.", "node.js", "26.13.0") is True


def test_every_branch_named_in_a_fix_list_must_be_passed():
    # Fixed on three branches: 3.1.2 is still affected (its fix is 3.1.7),
    # so reading only the first number would be a false green.
    t = "This issue was fixed in OpenSSL 3.0.15, 3.1.7 and 3.2.3."
    assert app_1._text_affects(t, "openssl", "3.1.2") is True
    assert app_1._text_affects(t, "openssl", "3.6.0") is False


def test_a_fresh_cve_fixed_in_the_asked_version_is_marked_without_a_lookup(monkeypatch):
    monkeypatch.setattr(nvd, "lookup_cpes", lambda cve: (_ for _ in ()).throw(AssertionError("fetched")))
    rows = [_nvd_text_row(FF), {**_nvd_text_row(FF), "cpe": None, "source": "cisa_kev"}]
    app_1._mark_unaffected(rows, ["firefox"], ["161.0"])
    assert [r.get("unaffected") for r in rows] == ["161.0", "161.0"]
    rows = [_nvd_text_row(FF)]
    app_1._mark_unaffected(rows, ["firefox"], ["160.0"])
    assert "unaffected" not in rows[0]


def test_nvd_saying_affected_beats_the_text(monkeypatch):
    row = {**_nvd_text_row(FF), "cpe": [{"product": "firefox", "version": "*",
                                         "versionEndExcluding": "163.0"}]}
    app_1._mark_unaffected([row], ["firefox"], ["161.0"])
    assert "unaffected" not in row


def test_a_bound_on_another_branch_still_counts():
    # The product name anchors only the first bound; the 20.x line is fixed in
    # 20.12.1, so 20.5.0 is affected. Reading the anchored bound alone cleared it.
    t = "Node.js before 18.20.1, 20.x before 20.12.1, and 21.x before 21.7.2 allow request smuggling."
    assert app_1._text_affects(t, "node.js", "20.5.0") is True
    assert app_1._text_affects(t, "node.js", "26.13.1") is False
    # "through" is inclusive: 3.1.6 is affected, 3.1.7 is not.
    t = "OpenSSL before 3.0.15, and 3.1.0 through 3.1.6, mishandle a QUIC frame."
    assert app_1._text_affects(t, "openssl", "3.1.6") is True
    assert app_1._text_affects(t, "openssl", "3.1.7") is False


def test_the_project_name_vendor_kb_lists_reads_as_the_product(monkeypatch):
    # "Is Python 3.14.0 safe?" said Patch now on a CVE reading "In CPython 3.13
    # and earlier" (live, 2026-12-06); vendor_kb.json lists "cpython" as
    # Python's project name.
    monkeypatch.setattr(nvd, "lookup_cpes", lambda cve: (_ for _ in ()).throw(AssertionError("fetched")))
    text = ("In CPython 3.13 and earlier, the tarfile module's data and tar extraction "
            "filters are vulnerable to crafted archives.")
    rows = [{**_nvd_text_row(text), "cve_id": "CVE-2026-82049"}]
    app_1._mark_unaffected(rows, ["python"], ["3.14.0"])
    assert rows[0]["unaffected"] == "3.14.0"
    rows = [{**_nvd_text_row(text), "cve_id": "CVE-2026-82049"}]
    app_1._mark_unaffected(rows, ["python"], ["3.13.5"])
    assert "unaffected" not in rows[0]


def test_an_inclusive_bound_covers_its_whole_line():
    assert app_1._text_affects("In CPython 3.13 and earlier, ...", "cpython", "3.13.5") is True
    assert app_1._text_affects("OpenSSL 3.0.0 through 3.1, ...", "openssl", "3.1.9") is True
    assert app_1._text_affects("OpenSSL 3.0.0 through 3.1, ...", "openssl", "3.2.0") is False


def test_the_text_saying_affected_beats_nvd_saying_not():
    # NVD's CPE list for a CVE can be partial: here it lists node.js 18.20.0
    # only, while the text bounds the 20.x line too. 20.5.0 is affected by the
    # text, so NVD's "not listed" must not clear the row.
    t = "Node.js before 18.20.1, 20.x before 20.12.1 allow request smuggling."
    row = {**_nvd_text_row(t), "cpe": [{"product": "node.js", "version": "18.20.0"}]}
    app_1._mark_unaffected([row], ["node.js"], ["20.5.0"])
    assert "unaffected" not in row
