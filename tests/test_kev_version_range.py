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
