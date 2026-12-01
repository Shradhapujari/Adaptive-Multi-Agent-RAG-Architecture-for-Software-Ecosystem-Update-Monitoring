""""Did today's (iOS) Google Authenticator update nuke itself?" was answered
"Yes, update now" from a miniOrange WordPress plugin, a PrestaShop module,
gVisor and an iOS KEV entry (live check, 2026-11-30). The catalogue has no
Google Authenticator, so the maker's catch-all `google` entry stood in for it,
and "(iOS)" -- the phone the app runs on -- was asked about as a second
product."""
import pytest

from vendor import detect_vendors

CATALOG = ["google", "apple", "microsoft", "ios", "android", "windows", "edge",
           "firefox", "google chrome", "microsoft teams"]


def names(q):
    return [v.name for v in detect_vendors(q, catalog=CATALOG)]


@pytest.mark.parametrize("q, want", [
    ("Did today's (iOS) Google Authenticator update nuke itself?", ["google authenticator"]),
    ("Is Google Authenticator safe to update?", ["google authenticator"]),
    ("iOS Google Authenticator lost all my codes", ["google authenticator"]),
    ("Apple Maps keeps crashing after the update", ["apple maps"]),
    ("(Android) Firefox keeps crashing since the update", ["firefox"]),
])
def test_unlisted_product_of_a_maker_is_its_own_product(q, want):
    assert names(q) == want


@pytest.mark.parametrize("q, want", [
    ("Is Google Chrome safe to update?", ["google chrome"]),      # catalogued
    ("Is Microsoft Teams safe to update?", ["microsoft teams"]),  # catalogued
    ("Is Microsoft Edge safe to update?", ["edge"]),              # maker dropped
    ("Any Google security updates this week?", ["google"]),
    ("Google Security Bulletin for December", ["google"]),        # not a product word
    ("Is iOS 27.2 safe to update?", ["ios"]),
    ("Should I update iOS and Firefox?", ["firefox", "ios"]),     # not adjacent
])
def test_unchanged(q, want):
    assert sorted(names(q)) == sorted(want)


@pytest.mark.parametrize("q", [
    "Anyone know what iPad model this is",          # "model" is a catalogue name
    "Can a Docker container on macOS read the host's RAM?",
])
def test_platform_kept_before_a_common_word(q):
    found = [v.name for v in detect_vendors(q, catalog=CATALOG + ["model", "read", "macos", "docker"])]
    assert {"ios", "macos"} & set(found)


def test_title_case_headline_is_not_read_as_a_product_name():
    assert "google pushes" not in names("Google Pushes Emergency Fix For Firefox Users")
