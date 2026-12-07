"""An answer may not say a product does or does not support a feature no source mentions.

"Does Node.js 22 support require() of ES modules?" with web search off got
"Node.js 22 does not support require() of ES modules. [Release Notes - Node.js
v26.13.1]" on two runs (2026-12-03). The cited row is a release title, and no
source line mentions require, modules or ESM. Node 22.12.0 enabled require(esm)
by default (nodejs.org), so the claim was false, and every version and
citation in it was real, so nothing else here caught it.
"""
import pytest

import guardrail
from answer_agent import Evidence

REL = "Release Notes - Node.js v26.13.1, 2026-11-11"
NEWS = "Community - The Hacker News, Thu, 22 Oc"
EV = [Evidence(label=REL, kind="release", title="Node.js v26.13.1",
               detail="https://github.com/nodejs/node/releases/tag/v26.13.1"),
      Evidence(label=NEWS, kind="community", title="Node.js patches HTTP/2 flaw",
               detail="A use-after-free in Node.js HTTP/2 lets an unauthenticated client corrupt server memory.")]
Q = "Does Node.js 22 support require() of ES modules?"


def codes(answer, ev=EV, q=Q):
    return [v.code for v in guardrail.check(answer, ev, q).violations]


@pytest.mark.parametrize("answer", [
    f"Node.js 22 does not support require() of ES modules [{REL}].",
    f"Node.js 22 doesn't support ES modules in require() [{REL}].",
    f"Node.js now supports require() of ES modules [{REL}].",
])
def test_a_support_claim_about_a_feature_no_source_mentions_fails(answer):
    assert "unbacked_support" in codes(answer)


VENDOR = "Vendor page - nodejs.org, 2026-11-11"
DOCS = Evidence(label=VENDOR, kind="vendor", title="Node.js v22.12.0",
                detail="require(esm) is now enabled by default: require() can load ES modules "
                       "without the --experimental-require-module flag.")


@pytest.mark.parametrize("answer,ev,q", [
    # A source names the feature.
    (f"Node.js 22 supports require() of ES modules [{VENDOR}].", EV + [DOCS], Q),
    (f"Since 22.12.0 Node.js no longer requires a flag, and now supports require() "
     f"of ES modules [{VENDOR}].", EV + [DOCS], Q),
    # Passive "no longer supported" names no feature after it: outside this check.
    (f"Node.js v26.13.1 is no longer supported on old systems [{REL}].", EV, "Is Node.js 26 supported?"),
    # No support claim at all.
    (f"Node.js v26.13.1 fixes an HTTP/2 use-after-free [{NEWS}].", EV, "What changed in Node.js?"),
])
def test_a_backed_or_absent_support_claim_passes(answer, ev, q):
    assert "unbacked_support" not in codes(answer, ev, q)


def test_one_feature_word_in_an_unrelated_source_does_not_back_the_claim():
    # Live, 2026-12-03: "modules" matched this post and the false claim passed.
    decoy = Evidence(label="Community - shattered.io, Mon, 15 Ju", kind="community",
                     title="Node.js Crypto Module: 12 Steps, 30 Min [2026]", detail="")
    assert "unbacked_support" in codes(
        f"Node.js 22 does not support require() of ES modules [{REL}].", EV + [decoy])
