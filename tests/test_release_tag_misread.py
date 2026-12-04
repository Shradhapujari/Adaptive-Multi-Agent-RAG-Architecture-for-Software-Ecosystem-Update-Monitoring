"""A release whose GitHub tag states a different version than the one it is
labelled with was misread by the feed, and must not reach the release panel.

Live 2026-12-03: "Is npm 10.2.0 safe to update?" said npm releases "run from
0.6.0 to 14.0.0" -- releasetrain read the npm/cli monorepo tags
libnpmpack-v8.0.6 and config-v10.14.0 as npm 0.6.0 and npm 14.0.0.
"""
from app_1 import _one_row_per_release


def _raw(number, notes, url=""):
    return {"versionProductName": "npm", "versionNumber": number,
            "versionReleaseNotes": notes, "versionUrl": url, "isCve": False}


def _app(number, notes, url=""):
    return {"product": "npm", "version": number, "notes": notes, "url": url,
            "is_cve": False}


def _versions(rows):
    return [r.get("versionNumber") or r.get("version") for r in _one_row_per_release(rows)]


def test_a_sub_package_tag_read_as_the_product_version_is_dropped():
    for row in (_raw, _app):
        rows = [row("0.6.0", "https://github.com/npm/cli/releases/tag/libnpmpack-v8.0.6"),
                row("14.0.0", "https://github.com/npm/cli/releases/tag/config-v10.14.0"),
                row("12.2.3", "npm 12.2.3", url="https://en.wikipedia.org/wiki/Npm")]
        assert _versions(rows) == ["12.2.3"], row.__name__


def test_a_misread_tag_is_dropped_even_when_nothing_is_left():
    assert _versions([_raw("0.6.0", "https://github.com/npm/cli/releases/tag/libnpmpack-v8.0.6")]) == []


def test_a_tag_that_states_the_same_version_is_kept():
    for number, tag in [("7.3.0", "v7.3.0"), ("5.60.0", "svelte%405.60.0"),
                        ("1.100.1", "1.100.1"), ("26.0", "v26.0.0"),
                        # live Node.js tag: the suffix is not the version
                        ("27.0.0", "v27.0.0-alpha.0.2.0")]:
        rows = [_raw(number, "notes", url=f"https://github.com/o/r/releases/tag/{tag}")]
        assert _versions(rows) == [number], tag
