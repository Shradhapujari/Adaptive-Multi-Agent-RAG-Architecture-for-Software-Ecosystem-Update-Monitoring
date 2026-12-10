"""A question naming only a maker ("Is it safe to update Microsoft?") gets
"Which product?" before any search, not a verdict built from every advisory
the maker owns (Dr. Berhe, 2026-11-16: CVE-2026-124194, Microsoft Outlook).
A named product ("Microsoft Teams") answers as before."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("streamlit")

import app_1  # noqa: E402
import grounding  # noqa: E402
import vendor  # noqa: E402

MICROSOFT = ["edge", "windows", "microsoft outlook", "Teams", "Office"]
CATALOG = ["adobe", "cisco", "vmware", "vmware esxi", "samsung", "acrobat",
           "microsoft", "microsoft teams", "microsoft outlook", "microsoft office",
           "google", "firefox", "docker", "edge", "windows", "www.synology.com",
           "synology assistant", "www.qnap.com", "about.gitlab.com"]


def _makers(q):
    return vendor.makers_only(vendor.detect_vendors(q, CATALOG), q)


@pytest.mark.parametrize("q", ["Is it safe to update Microsoft?",
                               "Any Microsoft security issues this month?"])
def test_vendor_alone_is_a_maker_with_its_products(q):
    assert _makers(q) == {"microsoft": MICROSOFT}


@pytest.mark.parametrize("q, maker", [
    ("Any Adobe security issues?", "adobe"), ("Is it safe to update Cisco?", "cisco"),
    ("Is it safe to update VMware?", "vmware"), ("Is it safe to update Samsung?", "samsung")])
def test_a_maker_with_no_product_on_file_is_asked_too(q, maker):
    # Listed under `makers` in vendor_kb.json, with examples to offer.
    assert list(_makers(q)) == [maker] and _makers(q)[maker]


def test_patch_tuesday_is_about_the_whole_release():
    assert _makers("Microsoft Patch Tuesday issues?") == {}
    assert _makers("Any problems with this month's Microsoft patch tuesday?") == {}


def test_bare_outlook_is_the_microsoft_product():
    names = lambda q: [v.name for v in vendor.detect_vendors(q, CATALOG)]
    assert names("Is it safe to update Outlook?") == ["microsoft outlook"]
    assert names("Is it safe to update Microsoft Outlook?") == ["microsoft outlook"]
    assert names("What's the outlook for Windows 12?") == ["windows"]


def test_microsoft_365_is_a_product():
    assert [v.name for v in vendor.detect_vendors("Is it safe to update Microsoft 365?", CATALOG)] \
        == ["microsoft 365"]


@pytest.mark.parametrize("q", [
    "Is it safe to update Microsoft Teams?", "Is it safe to update Microsoft Outlook?",
    "Is it safe to update Microsoft Office?", "Is Microsoft Edge safe?",
    "Is it safe to update Microsoft 365?", "Is it safe to update Outlook?",
    "Is it safe to update Adobe Photoshop?", "Is it safe to update Adobe Acrobat?",
    "Is it safe to update Cisco Webex?", "Is it safe to update VMware ESXi?",
    "Is it safe to update my Samsung Galaxy?",
    "Microsoft and Firefox updates?", "Is it safe to update Docker?",
    # Matched by their site in the catalogue: these keep answering as today.
    "Is it safe to update Synology NAS?", "Is it safe to update QNAP?",
    "Is it safe to update GitLab?"])
def test_a_named_product_is_not_maker_only(q):
    assert _makers(q) == {}


# ---- the app -----------------------------------------------------------

@pytest.fixture
def no_search(monkeypatch):
    monkeypatch.setattr(app_1, "ground", lambda q: grounding.ground(q, catalog=CATALOG))
    searched = []

    def rewrite(q):
        raise RuntimeError("searched")
    monkeypatch.setattr(app_1, "rewrite_query", rewrite)
    monkeypatch.setattr(app_1, "get_store", lambda: None)
    monkeypatch.setattr(app_1, "caching_fetch",
                        lambda *a, **k: (lambda q, **kw: searched.append(q) or []))
    return searched


def test_pipeline_asks_which_product_before_searching(no_search):
    results = app_1.run_pipeline("Is it safe to update Microsoft?", show_steps=False)
    assert no_search == []
    assert results["makers"] == {"microsoft": MICROSOFT}
    presented = app_1._no_product_answer(results)
    assert presented.text.startswith("Microsoft makes many products")
    assert "Edge, Windows, Outlook, Teams, Office" in presented.text
    assert app_1._present_answer(results["original_query"], results).text == presented.text


def test_fast_path_escalates_without_fetching(no_search):
    assert app_1.run_fast("Latest Microsoft version?") is None
    assert no_search == []


def test_live_answer_only_question_still_runs(no_search):
    # "Is Microsoft down?" is about the service, not a product's advisories.
    with pytest.raises(RuntimeError, match="searched"):
        app_1.run_pipeline("Is Microsoft down?", show_steps=False)


def test_patch_tuesday_question_still_runs(no_search):
    with pytest.raises(RuntimeError, match="searched"):
        app_1.run_pipeline("Microsoft Patch Tuesday issues?", show_steps=False)


def test_product_question_still_runs(no_search):
    with pytest.raises(RuntimeError, match="searched"):
        app_1.run_pipeline("Is it safe to update Microsoft Teams?", show_steps=False)
