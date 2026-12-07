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
                        ("6.18.0", "release-6.18.0")]:
        rows = [_raw(number, "notes", url=f"https://github.com/o/r/releases/tag/{tag}")]
        assert _versions(rows) == [number], tag


def test_a_pre_release_tag_labelled_as_the_release_is_dropped():
    # Live 2026-12-03: three Node.js rows labelled "27.0.0", channel "major",
    # each a v27.0.0-alpha tag -- "The latest Node.js release is v27.0.0".
    for tag in ("v27.0.0-alpha.0.2.0", "v7.4.0-rc3", "2.0.0-beta.1", "v1.2.0.pre"):
        rows = [_raw("26.13.1", "n", url="https://github.com/nodejs/node/releases/tag/v26.13.1"),
                _raw(tag.lstrip("v").split("-")[0].removesuffix(".pre"), "n",
                     url=f"https://github.com/nodejs/node/releases/tag/{tag}")]
        assert _versions(rows) == ["26.13.1"], tag


def test_a_tag_linked_in_the_notes_does_not_drop_a_row_whose_own_url_agrees():
    # Node's v26.13.1 post links the v26.13.0 tag in its notes; the row's own
    # link is the blog post, which carries no tag.
    notes = ("Changes since https://github.com/nodejs/node/releases/tag/v26.13.0 "
             "include a security fix.")
    for row in (_raw, _app):
        rows = [row("26.13.1", notes, url="https://nodejs.org/en/blog/release/v26.13.1")]
        assert _versions(rows) == ["26.13.1"], row.__name__


def test_prose_notes_that_link_another_tag_do_not_drop_a_row_with_no_url():
    notes = "Follows https://github.com/nodejs/node/releases/tag/v26.13.0 with fixes."
    assert _versions([_raw("26.13.1", notes)]) == ["26.13.1"]
