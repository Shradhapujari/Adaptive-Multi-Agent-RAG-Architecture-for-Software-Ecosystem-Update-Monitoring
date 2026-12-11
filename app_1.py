"""
Multi-Agent RAG System — Adaptive Multi-Agent RAG Architecture
=============================================
Streamlit web app for software ecosystem monitoring.
Uses 4 live releasetrain.io API endpoints.

Agents:
  0. Temporal Grounder   → rule-based, resolves "today"/"last week" to dates
  1. Community Agent     → reddit/query/positive
  2. Release Notes Agent → /api/v/
  3. CVE Agent           → reddit/query/cve
  4. Query Rewriter      → Llama 3.1 via Ollama (local)
  5. Answer Presenter    → prose paragraph with bracketed evidence
                           (eval_harness provider layer; rule-based offline)
  6. Decision Gate       → decide.gate walked by graph.run: one of five
                           verdicts over the pool, each gated on a
                           rule-checkable evidence obligation. Model-free,
                           and the same code the marag_decide arm is scored
                           on.

Run:
    pip install streamlit requests
    streamlit run app.py

University of the Pacific — Agentic AI Research — 2026
"""

import streamlit as st
import requests
import http_deadline  # noqa: F401 -- caps every requests call at a wall-clock deadline
import json
import os
import threading
import urllib.request
import re
import time
from contextlib import nullcontext
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import dataclasses
from temporal import TemporalResolution, resolve_temporal, matches_window
from temporal import now as _clock
from temporal import PRESENT_TENSE as _PRESENT_TENSE
from fetch_union import union_fetch, product_terms, reset_screened
from agent_rules import rules_block
import answer_agent
from answer_agent import present_answer
from store import open_store, caching_fetch
from grounding import ground
import decide
import graph
import vendor
import xai
import yesno
import guardrail
import layers
import survey
import results_view
import monitor
from eval_harness.benchmarks import extract_versions

# ── PAGE CONFIG ──────────────────────────────────────────
st.set_page_config(
    page_title="Software Ecosystem Monitoring — Multi-Agent RAG",
    page_icon="🤖",
    layout="wide",
    # Collapsed: the console view needs nothing from it; the classic modes,
    # Monitor and Results are one click away on the chevron.
    initial_sidebar_state="collapsed"
)

# ── CUSTOM CSS ───────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0D1B2A 0%, #0E9AA7 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
    }
    .agent-card {
        background: #f8f9fa;
        border-left: 4px solid #0E9AA7;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .result-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .metric-box {
        background: #0D1B2A;
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    .positive { border-left: 4px solid #2E7D32; }
    .negative { border-left: 4px solid #E8593C; }
    .neutral  { border-left: 4px solid #F5A623; }
    .cve-card { border-left: 4px solid #C62828; background: #FFF5F5; }
    .release-card { border-left: 4px solid #1565C0; background: #F0F4FF; }
    /* Decision console: one column, nothing wider than the page. */
    .sys-console {
        background: #0b0f14; color: #d6dde6;
        font: 12.5px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
        padding: .8rem 1rem; border-radius: 6px; margin-top: 1.5rem;
        max-height: 320px; overflow-y: auto;
        white-space: pre-wrap; overflow-wrap: anywhere;
    }
    .sys-console .tag { color: #7fb4ff; }
</style>
""", unsafe_allow_html=True)

# ── API ENDPOINTS ─────────────────────────────────────────
REDDIT_POSITIVE_API = "https://releasetrain.io/api/reddit/query/positive"
RELEASES_API        = "https://releasetrain.io/api/v/"
CVE_API             = "https://releasetrain.io/api/reddit/query/cve"
OLLAMA_API          = "http://localhost:11434/api/generate"


def presenter_spec() -> str:
    """Which model the Answer Presenter uses, if any.

    The sidebar pick wins, then Streamlit secrets so a deployed host can supply
    one without a code change; empty means the presenter runs its rule-based path, which is
    what Community Cloud does today (no Ollama, no key).
    """
    pick = st.session_state.get("presenter_pick", "")
    if pick and not pick.startswith("Auto"):
        return pick
    try:
        return str(st.secrets.get("PRESENTER_MODEL", "") or "")
    except Exception:
        return ""

# ── AGENT 1: QUERY REWRITER ──────────────────────────────

@dataclass
class Rewrite:
    """A rewritten query and which path produced it.

    Same shape and vocabulary as `answer_agent.PresentedAnswer`, and for the
    same reason: the demo must never show rule-based output while implying a
    model produced it. The presenter already said which path it took; the
    rewriter returned a bare string, so a rule-based expansion appeared under
    the heading "Query Rewriter Agent — Llama 3.1" with nothing to distinguish
    it. On Streamlit Community Cloud, where no Ollama is reachable, that is
    every run.
    """
    query: str
    mode: str                  # "llm" or "rule-based"
    model: str = ""
    note: str = ""


def _rule_based_rewrite(query: str) -> str:
    """Keyword expansion used when no model is reachable."""
    expansions = {
        "bugs": "bug fixes resolved defects",
        "latest": "latest version release notes",
        "critical": "critical security vulnerability patch",
        "update": "software update release changelog",
        "today": f"released {datetime.now().strftime('%Y-%m-%d')}",
    }
    rewritten = query.lower()
    for k, v in expansions.items():
        if k in rewritten:
            rewritten = rewritten.replace(k, v)
    return rewritten


# Temperature 0, so the same prompt earns the same rewrite: ask once per
# process. An exception is not cached, so an Ollama that comes back is used.
# ponytail: in-process only; a disk cache if restarts make the rewrite the cost.
@lru_cache(maxsize=512)
def _llama_rewrite(prompt: str) -> str:
    payload = json.dumps({
        "model": "llama3.1",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0}
    }).encode()
    req = urllib.request.Request(
        OLLAMA_API,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        out = json.loads(r.read()).get("response", "").strip()
    # Llama wraps the rewrite in quotes often enough that the quotes end up in
    # the `q` parameter; strip them rather than search for them.
    return out.strip(" \"'").strip()


def _unfaithful(query: str, rewrite: str) -> List[str]:
    """What the rewrite lost or made up, as "dropped X" / "added Y"; empty if neither.

    The rewrite is fetched alongside the question, so losing the product costs
    no recall; it costs precision, because "browser security patch notes"
    fetches every browser's rows into a pool with a handful of slots. A version
    the question never named does the same in the other direction: "iOS 14.8"
    fetched for an iPhone error ranks 14.8 rows first.

    One named product kept is enough. The detector also finds makers
    ("wordpress" beside "welcart") and ordinary words ("integration"); on the
    2026-12-10 sweep, requiring all of them fell back on four rewrites that
    kept the product asked about. A product asked about by alias ("kernel")
    counts as kept under either name.
    """
    low = rewrite.lower()
    named = vendor.detect_vendors(query)
    faults = []
    if named and not any(v.name in low or v.matched.lower() in low for v in named):
        faults += [f"dropped {v.name}" for v in named]
    # ponytail: dotted versions only; a bare "11" is as often a day or a count,
    # so "Windows 10" invented for a version-less question still gets through.
    asked = set(extract_versions(query, multipart_only=True))
    said = set(extract_versions(rewrite, multipart_only=True))
    faults += [f"dropped {v}" for v in sorted(asked - said)]
    faults += [f"added {v}" for v in sorted(said - asked)]
    return faults


def rewrite_query(query: str) -> Rewrite:
    """Rewrite for retrieval with Llama 3.1, or by rule, saying which."""
    prompt = rules_block() + f"""You are a software update search expert.
Rewrite this query to better match software update documents and Reddit posts.
Focus on: bug fixes, security patches, release notes, CVE vulnerabilities, version updates.
Keep all product names and version numbers exactly as written in the query.
Query: "{query}"
Return ONLY the rewritten query in under 15 words, nothing else:"""

    try:
        out = _llama_rewrite(prompt)
        if out:
            faults = _unfaithful(query, out)
            if faults:
                return Rewrite(_rule_based_rewrite(query), mode="rule-based",
                               note=f"llama3.1 rewrite {', '.join(faults)}")
            return Rewrite(out, mode="llm", model="llama3.1")
        return Rewrite(_rule_based_rewrite(query), mode="rule-based",
                       note="llama3.1 returned an empty rewrite")
    except Exception as exc:                    # noqa: BLE001 - reported, not hidden
        return Rewrite(_rule_based_rewrite(query), mode="rule-based",
                       note=f"llama3.1 not reachable ({type(exc).__name__})")

# ── STORE ────────────────────────────────────────────────
# One SQLite file under data/, opened once per Streamlit process. Two jobs:
# it caches every document the agents retrieve, so a host that cannot reach
# releasetrain.io answers from what earlier runs fetched instead of from an
# "API unavailable" placeholder; and it logs each answered question with the
# documents behind it, so a run is inspectable after the tab is closed.
#
# `cache_resource` and not `cache_data`: the connection is a handle, not a
# value, and re-opening it on every widget interaction would leave a file
# handle per rerun. A store that fails to open is not a reason to refuse the
# question -- the pipeline runs storeless, exactly as it did before.

@st.cache_resource(show_spinner=False)
def get_store():
    try:
        return open_store()
    except Exception:
        return None



# ── FETCH OUTAGES ────────────────────────────────────────
# A failed fetch used to return one row whose title was the exception text:
#
#   [{"product": "API unavailable: HTTPSConnectionPool(... Read timed out)"}]
#
# That row is indistinguishable from a document once it leaves the fetcher. It
# was counted ("Releases 1"), rendered as a release, and cited as a source, so
# a network timeout reached the reader as a retrieved fact. A system that says
# "1 release found" and names a stack trace has not degraded gracefully, it has
# fabricated a citation.
#
# Fetchers now return no documents and record the outage here instead. The
# pipeline reports the feed as unreachable, which is true and is checkable.
_FETCH_ERRORS: ContextVar[Optional[List[Dict[str, str]]]] = ContextVar(
    "marag_fetch_errors", default=None)


def _reset_fetch_errors() -> List[Dict[str, str]]:
    """Start a fresh outage log for one pipeline run, and return it."""
    log: List[Dict[str, str]] = []
    _FETCH_ERRORS.set(log)
    return log


def _record_fetch_error(agent: str, exc: Exception) -> list:
    """Log an outage and return the empty result the caller should propagate."""
    log = _FETCH_ERRORS.get()
    if log is not None:
        log.append({"agent": agent, "error": f"{type(exc).__name__}: {exc}"})
    return []


def _get_json(url: str, params: dict, agent: str, attempts: int = 2,
              timeout: int = 20) -> Optional[dict]:
    """GET with one retry, or None with the outage recorded.

    The screenshot that prompted this read `Read timed out. (read timeout=10)`
    against releasetrain.io, so the timeout is longer and a single transient
    failure no longer costs the whole pool.
    """
    last: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            last = RuntimeError(f"HTTP {resp.status_code}")
        except Exception as exc:          # noqa: BLE001 - reported, not swallowed
            last = exc
        if attempt + 1 < attempts:
            time.sleep(1.0)
    _record_fetch_error(agent, last or RuntimeError("unknown failure"))
    return None



_CVE_ID = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.I)
_SECURITY_WORDS = re.compile(
    r"\b(vulnerab\w*|exploit\w*|security|patch\w*|advisor\w*|malware|"
    r"ransomware|breach\w*|zero.?day|rce|privilege escalation|backdoor)\b", re.I)


def is_security_post(row: dict) -> bool:
    """Whether a Reddit row from the CVE feed is actually about security.

    /api/reddit/query/cve does not filter by security any more than it filters
    by `q`. Measured 2026-09-01, `q=linux&limit=5` returned "North Pi case with
    custom side panel", "Air Force Sys Admin" and "Coding as a hobby?" -- no CVE
    id in any title, `isAboutCve` unset on every row, and nothing about Linux.
    Rendering those under a padlock as security findings, and counting them
    beside real NVD advisories, states something false about them.

    So the feed's own claim is not taken on faith: a row has to carry a CVE id,
    the upstream flag, or a security word of its own.
    """
    text = " ".join(str(row.get(f) or "") for f in ("title", "notes"))
    tags = " ".join(str(t) for t in (row.get("tags") or []))
    return bool(row.get("is_cve")
                or _CVE_ID.search(text) or _CVE_ID.search(tags)
                or _SECURITY_WORDS.search(text))


# ── AGENT 2: COMMUNITY AGENT ─────────────────────────────

def _post_report(p: dict) -> str:
    """What the post actually says: the author's text, then its best reply.

    Only `title` used to survive this function, so an answer composed from
    these rows could say a thread about the question existed but never what
    anyone in it reported -- which is how "there are known issues, as reported
    by the community" became the best the presenter could honestly write.
    `author_description` is the post body and `comments[].body` the replies;
    both are on the row already and were being dropped.
    """
    parts = []
    body = (p.get("author_description") or "").strip()
    if body:
        parts.append(body)
    replies = [c for c in (p.get("comments") or [])
               if (c.get("body") or "").strip()]
    if replies:
        best = max(replies, key=lambda c: c.get("score") or 0)
        parts.append(f"Top reply ({best.get('score', 0)} pts): "
                     f"{best['body'].strip()}")
    return " — ".join(parts)


def fetch_community_feedback(query: str, limit: int = 5) -> list:
    """Fetches community Reddit feedback from releasetrain.io."""
    data = _get_json(REDDIT_POSITIVE_API, {"q": query, "limit": limit},
                     agent="Community")
    if data is not None:
        posts = data.get("data", [])
        return [{
            "title":      p.get("title", ""),
            "body":       _post_report(p),
            "reddit_id":  p.get("redditId", ""),
            "subreddit":  p.get("subreddit", ""),
            "url":        p.get("url", ""),
            "score":      p.get("score", 0),
            "author":     p.get("author", ""),
            "sentiment":  "Positive" if p.get("metadata", {}).get("predicted", {}).get("positiveScore", 0) > 0.5 else "Neutral",
            "date":       p.get("created_utc", "")[:10],
            "is_cve":     p.get("isAboutCve", False),
            "is_update":  p.get("isAboutLatestUpdate", False),
        } for p in posts[:limit]]
    return []

# ── SINGLE-AGENT BASELINE ────────────────────────────────

def run_single_agent(query: str, top_k: int = 4) -> dict:
    """The paper's baseline arm, run from the UI on the user's own question.

    Not a reimplementation: this is `eval_harness.generators.SingleAgentGenerator`,
    the same object the published comparison scores. A demo that showed a
    single-agent arm built here instead would be comparing the pipeline
    against a strawman written to lose, and the measured numbers would no
    longer describe the thing on screen.

    Raw query straight to the retriever, one synthesis call, and nothing else:
    no temporal grounding, no vendor/intent detection, no rewriting, no CVE
    agent, no RLAIF, no survey weighting, no yes/no tally.

    With no model reachable the generator's prose path returns a generation
    error, which would read as the baseline failing rather than as the host
    lacking Ollama. Its deterministic `template` rendering is used instead and
    the caller is told which arm actually ran.
    """
    from eval_harness.generators import SingleAgentGenerator
    from eval_harness.providers import make_client

    spec = presenter_spec() or "ollama:mistral"
    client = None
    try:
        client = make_client(spec)
        prose = client.available()
    except Exception:
        prose = False
    gen = (SingleAgentGenerator(client=client, top_k=top_k, render="prose")
           if prose else SingleAgentGenerator(top_k=top_k, render="template"))
    t0 = time.time()
    out = gen.generate(query)
    return {**out, "arm": gen.name, "model": spec if prose else "",
            "elapsed": round(time.time() - t0, 1)}


# ── AGENT 3: RELEASE NOTES AGENT ─────────────────────────

_RELEASE_TAG = re.compile(r"/releases/tag/([^\s/?#]+)")
_DOTTED = re.compile(r"\d+(?:\.\d+)+")
_PRE = re.compile(r"[-.+_]?(?:alpha|beta|rc|pre|preview|dev|nightly|canary)", re.I)


def _tag_disagrees(text: str, version: str) -> bool:
    """Does the GitHub release tag in a row's link state another version than `version`?

    The feed reads its version off the tag and misreads monorepo tags: npm/cli's
    libnpmpack-v8.0.6 and config-v10.14.0 arrived as npm 0.6.0 and npm 14.0.0
    (2026-12-03 sweep), AutoGPT's autogpt-platform-beta-v0.12.2 as 12.2.0.
    Trailing zeros are ignored, so tag v26.0.0 agrees with 26.0. A pre-release
    tag states a pre-release: Node.js's v27.0.0-alpha.0 tags arrived as
    "27.0.0", channel "major", and were called the latest Node.js release
    (2026-12-03 sweep). It agrees only with a version that says so itself.
    ponytail: dotted versions only; an underscore tag (curl-8_5_0) is not checked.
    """
    import urllib.parse
    m = _RELEASE_TAG.search(text or "")
    name = urllib.parse.unquote(m.group(1)) if m else ""
    # The first number is the tag's version; what follows it may mark a
    # pre-release (v27.0.0-alpha.0...).
    tag = _DOTTED.search(name)
    num = _DOTTED.search(version or "")
    if not tag or not num:
        return False
    if _PRE.match(name[tag.end():]) and not _PRE.search(version):
        return True

    def key(s):
        t = [int(x) for x in s.split(".")]
        while len(t) > 1 and t[-1] == 0:
            t.pop()
        return t
    return key(tag.group()) != key(num.group())


def _one_row_per_release(rows: list) -> list:
    """Release rows with the feed's per-commit rows collapsed.

    For Linux the feed files every kernel commit and merge as a "version": a
    row linking `/commit/<sha>` is labelled `7.41.0` (from "7.4-rc1"), and the
    commits made on the v7.3 tag all link its tarball as `7.3.0`. Five of those
    filled the release panel as five identically titled "releases". Commit rows
    are dropped, then the first (newest) row is kept per (product, version).

    Never empties the list: a feed that is all commits keeps one row per version
    rather than showing no release at all.

    Reads both shapes -- the raw feed row and this app's release row -- and
    passes advisories through untouched, so it can run on the merged pool: the
    terminal's release rows reach it without having been through here, and
    cited "linux v7.44.0" (7.4-rc4) for a Fedora question (sweep, 2026-11-25).

    A row whose GitHub release tag states another version than the one it is
    labelled with is dropped outright, even if that empties the list: a wrong
    version is worse than none (see `_tag_disagrees`).
    """
    url = lambda v: v.get("versionUrl") or v.get("url") or ""  # noqa: E731
    rel = [v for v in rows if vendor.is_release_record(v)]
    # The tag is read off the row's own link only: notes that link another
    # version's tag ("changes since .../tag/v26.13.0") say nothing about this
    # row. The feed leaves versionUrl empty and puts the link in the notes, so
    # notes that are nothing but a link stand in for it.
    notes = lambda v: str(v.get("versionReleaseNotes") or v.get("notes_full")  # noqa: E731
                          or v.get("notes") or "").strip()
    link = lambda v: url(v) or (notes(v) if re.fullmatch(r"https?://\S+", notes(v)) else "")  # noqa: E731
    bad = {id(v) for v in rel if _tag_disagrees(
        link(v), str(v.get("versionNumber") or v.get("version") or ""))}
    rows = [v for v in rows if id(v) not in bad]
    rel = [v for v in rel if id(v) not in bad]
    tags = [v for v in rel if "/commit/" not in url(v)]
    is_rel, keep = {id(v) for v in rel}, {id(v) for v in (tags or rel)}
    seen, out = set(), []
    for v in rows:
        if id(v) in is_rel:
            if id(v) not in keep:
                continue
            key = (v.get("versionProductName") or v.get("product"),
                   v.get("versionNumber") or v.get("version"))
            if key in seen:
                continue
            seen.add(key)
        out.append(v)
    return out


def fetch_release_notes(query: str, limit: int = 5) -> list:
    """Fetches live software release notes from releasetrain.io."""
    data = _get_json(RELEASES_API, {"q": query, "limit": limit},
                     agent="Release Notes")
    if data is not None:
        versions = data.get("versions", [])
        # The endpoint ignores `limit` and returns the whole product's
        # history newest-first, so the slice below is ours. Taking the
        # first `limit` rows takes only advisories: measured 2026-09-01,
        # q=Linux returns 606 rows of which 449 are CVE records dated
        # 2026-08-28, while the newest shipped kernel is dated 2026-07-19.
        # Every release is therefore behind every advisory, and any slice
        # short of ~450 rows contains no release at all.
        #
        # So take `limit` of each kind rather than `limit` of the whole.
        # The pool then carries both, and the intent filter downstream
        # decides which may be cited -- a decision that needs both kinds
        # present to be a decision.
        advisories = [v for v in versions if v.get("isCve")]
        releases = _one_row_per_release([v for v in versions if not v.get("isCve")])
        versions = releases[:limit] + advisories[:limit]
        return [{
            # `rerank.doc_text()` reads title/detail/text, not `notes`, so a row
            # without a title is an empty document to the ranker and every
            # release scored 0 -- the pool came back in fetch order however it
            # was ranked. Same title shape the CLI gives its release rows; the
            # renderer builds its own label from product/version/date and never
            # reads this.
            "title":     f"{v.get('versionProductName')} v{v.get('versionNumber')}"
                         f" — {v.get('versionReleaseNotes', '')[:80]}",
            "product":   v.get("versionProductName", ""),
            "version":   v.get("versionNumber", ""),
            "date":      v.get("versionReleaseDate", ""),
            "notes":     v.get("versionReleaseNotes", "")[:200],
            # Uncut, for the verdict only: the cut above dropped the clause
            # that names an advisory's owner (CVE-2026-115930, mongosh).
            "notes_full": v.get("versionReleaseNotes", ""),
            "channel":   v.get("versionReleaseChannel", ""),
            "url":       v.get("versionUrl", ""),
            "security":  v.get("classification", {}).get("securityType", []),
            "breaking":  v.get("classification", {}).get("breakingType", []),
            "is_cve":    v.get("isCve", False),
        } for v in versions]
    return []

# ── AGENT 4: CVE AGENT ───────────────────────────────────

def fetch_cve_data(query: str, limit: int = 5) -> list:
    """Fetches CVE security vulnerability data from releasetrain.io."""
    data = _get_json(CVE_API, {"q": query, "limit": limit}, agent="CVE")
    if data is not None:
        posts = data.get("data", [])
        return [{
            "title":     p.get("title", ""),
            "subreddit": p.get("subreddit", ""),
            "url":       p.get("url", ""),
            "date":      p.get("created_utc", "")[:10],
            "score":     p.get("score", 0),
            "tags":      p.get("tags", []),
        } for p in posts[:limit]]
    return []

# ── RLAIF EVALUATOR ──────────────────────────────────────

def evaluate_results(community: list, releases: list, cve: list, query: str,
                     survey_on: bool = True) -> dict:
    """Scores result quality and generates RLAIF signal.

    The count-based score says how much came back, not whether any of it is
    what people wanted. With `survey_on`, the 52-respondent priority weights
    (see survey.py) supply the second half: a run that returned five documents
    none of which touch a stated priority scores below one that returned three
    that do. Blended rather than substituted -- volume is still evidence, it is
    just no longer the only evidence -- and the base score is kept alongside so
    the effect of the toggle is visible instead of merely applied.
    """
    total   = len(community) + len(releases) + len(cve)
    quality = min(total / 15.0, 1.0)
    base    = quality
    align   = survey.alignment(list(community) + list(releases) + list(cve))
    if survey_on:
        quality = 0.7 * quality + 0.3 * align["score"]
    signal  = "positive" if quality >= 0.3 else "negative"

    # Count relevant results
    relevant = sum(1 for r in releases if any(
        w in r.get("notes", "").lower() + r.get("product", "").lower()
        for w in query.lower().split()
    ))

    return {
        "quality":        round(quality, 2),
        "quality_base":   round(base, 2),
        "survey_on":      survey_on,
        "survey":         align,
        "signal":         signal,
        "total_results":  total,
        "community_count": len(community),
        "release_count":  len(releases),
        "cve_count":      len(cve),
        "relevant":       relevant,
    }

# ── MANAGER AGENT — ORCHESTRATOR ─────────────────────────

def _step(label: str, show: bool):
    """The spinner while a step runs, or nothing when steps are hidden.

    `show_steps` controls the narration, never the work. These four blocks used
    to sit inside `if show_steps:`, so unchecking "Show pipeline steps" skipped
    the rewrite and all three fetches: the run crashed on the unbound
    `rewritten` before it could get as far as answering from an empty pool.
    """
    return st.spinner(label) if show else nullcontext()


# No step may hold the page longer than this. requests' own timeout is per
# read, so a feed that drips a byte at a time never trips it (releasetrain.io,
# live, 2026-12-03: a 40 s spinner); only a deadline on the whole step does.
STEP_TIMEOUT = float(os.environ.get("MARAG_STEP_TIMEOUT", "10"))
TIMED_OUT = "couldn't get an answer in time"
_LATE = object()


class StepTimeout(Exception):
    """A step the answer cannot be given without ran past STEP_TIMEOUT."""


def _spawn(fn):
    """Start `fn` on its own thread; `_collect` waits for it.

    The thread is abandoned at the deadline, not killed: Python cannot stop a
    blocked socket read from outside.
    ponytail: an abandoned fetch still finishes in the background and its
    result is dropped; a process pool if those ever pile up.
    """
    box: dict = {}
    ctx = copy_context()   # the run's outage log is a ContextVar

    def work():
        try:
            box["value"] = ctx.run(fn)
        except BaseException as e:  # noqa: BLE001 -- re-raised on the caller's thread
            box["error"] = e

    t = threading.Thread(target=work, daemon=True)
    try:   # cached Streamlit calls inside the step need the script's context
        from streamlit.runtime.scriptrunner import add_script_run_ctx
        add_script_run_ctx(t)
    except Exception:  # noqa: BLE001 -- bare mode (tests) has none to add
        pass
    t.start()
    return t, box


def _collect(job, default=_LATE, seconds: Optional[float] = None):
    """The job's value, its error re-raised, or `default` past the deadline."""
    t, box = job
    t.join(max(0.0, STEP_TIMEOUT if seconds is None else seconds))
    if t.is_alive():
        return default
    if "error" in box:
        raise box["error"]
    return box["value"]


def _within(fn, default=_LATE, seconds: Optional[float] = None):
    """`fn()`, or `default` once it has run past the step deadline."""
    return _collect(_spawn(fn), default, seconds)


# The shared fetch in two steps under the one deadline. KEV answers in 0.2 s
# and Google News in 0.4 s; releasetrain's Reddit query dripped for 5,629 s
# (live, 2026-12-06), and one `_gather` returns only when its slowest call
# does, so together the step was dropped on nearly every question. Apple RSS
# is in neither: this app has no panel for it (see `terminal_sources`).
# "cve" (releasetrain's CVE query) fills the advisory pool beside KEV, so it
# rides with the security feeds: in the Reddit half a late call dropped its
# rows while only community evidence was marked unread.
SECURITY_KINDS = frozenset({"cisa", "cve", "news"})
REDDIT_KINDS = frozenset({"vendor_releases", "vendor_reddit", "releases", "llm", "reddit"})


def terminal_sources(query: str, rewritten: str, already: list, kinds=None,
                     agent: str = "Shared sources"):
    """Every source the terminal retrieves from, in this app's pools.

    This app had three fetchers, all against releasetrain.io; the terminal has
    eleven, including Google News and the CISA KEV catalogue. On "What
    broke printing in the latest Windows update?" the two documents that
    answered it were Google News articles, so the app could not answer a
    question the terminal answered well -- and ranking cannot recover a
    document that was never fetched. `marag.gather_sources` is the terminal's
    own fetch, shared rather than copied, so the two source lists cannot drift
    apart again.

    The terminal normalises every source to one document shape
    (title/subreddit/sentiment/score/date/url), which is the shape this app's
    community and security panels already render. Its release documents carry
    the extra fields this app's release panel needs -- product, version, notes,
    channel, security, breaking -- under `release_row`, because flattening them
    into the terminal's own document would change what `vendor.classify_record`
    decides about a kernel advisory there. `_release_rows` unpacks them.

    `gen_apple` is the one bucket left out: the Apple RSS feed carries a title
    and a date and no version at all, so there is no release row to build. Its
    items are announcements, and this app has no panel that is about them.

    `kinds` limits the fetch (`SECURITY_KINDS`, `REDDIT_KINDS`); a failure is
    logged against `agent`.

    Returns `({"community": [...], "releases": [...], "cve": [...]}, dropped)`;
    the caller adds the drops to the run's screen log.
    """
    import multiagent_rag_v3 as marag
    from guardrail import screened as _screen

    have = {(d.get("url") or "").rstrip("/").lower() for d in (already or ())}
    try:
        # Same detector as the terminal: `extract_vendor` on the original
        # wording, not the grounder's product names, which are catalogue
        # entries and do not always match the subreddit map's keys.
        src = marag.gather_sources(rewritten or query, original_query=query,
                                   vendors=marag.extract_vendor(query), kinds=kinds)
    except Exception as e:  # noqa: BLE001 -- a dead source list is not a dead run
        # Recorded, not swallowed: returning empty silently is indistinguishable
        # from "these sources had nothing", which is how a broken source list
        # would go on looking like a thin news day.
        _record_fetch_error(agent, e)
        return {"community": [], "releases": [], "cve": []}, []
    # The advisory catalogues used to swallow their own outages, so a dead
    # CISA KEV feed read as "no exploited CVE" and the verdict came back safe.
    for feed, e in src.get("outages") or ():
        _record_fetch_error(feed, e)

    pools, dropped = {}, []
    for pool, buckets in (("community", ("vendor_reddit", "gen_reddit", "gen_news")),
                          ("releases", ("vendor_releases", "gen_releases", "gen_llm")),
                          ("cve", ("gen_cve", "gen_cisa"))):
        out = []
        for bucket in buckets:
            posts = src.get(bucket) or []
            for p in posts:
                u = (p.get("url") or "").rstrip("/").lower()
                if u and u not in have:
                    have.add(u)
                    out.append(p)
        # Screened per pool, but into one log: a row carrying an instruction is
        # dropped before it can reach the ranker, the evidence list or the
        # prompt, the same as `union_fetch` does for this app's own fetches.
        pools[pool], drops = (out, []) if layers.bare() else _screen(out)
        dropped += [{"doc": d, "pattern": pat} for d, pat in drops]
        for d, pat in drops:
            layers.log("input", "screen", "block", pattern=pat, doc=layers.doc_hash(d))
    # Screened as terminal documents (that is where the text is), rendered as
    # release rows.
    pools["releases"] = _release_rows(pools["releases"])
    return pools, dropped


def _subject_terms(g) -> list:
    """The question's content words, minus the ones that carry no subject.

    A product name is already enforced by the product filter, and asking for
    it twice is what let "Windows 11 kiosk PC: can Chrome updates be scheduled
    for weekends?" pass as the thread for a question about printing: `windows`
    is in the detected products *and* in the question's terms, so the subject
    test was satisfied by the word that had already satisfied the product
    test. `LLM_GENERIC_TERMS` is the release vocabulary -- update, latest,
    version, patch -- which every thread on an update feed carries.
    """
    import multiagent_rag_v3 as marag

    names = {v.name.lower() for v in (g.vendors or ())}
    return [t for t in (g.terms or ())
            if len(t) > 3 and t.lower() not in names
            and t.lower() not in marag.LLM_GENERIC_TERMS
            and t.lower() not in _SEVERITY_WORDS]


# Words that say how bad an update is, not what it is about. "critical" passed
# the subject test on a Windows/Nobara boot-repair thread through its pasted
# SMART report ("critical warning: 0x00").
# ponytail: hand list; widen it when another qualifier lets a thread through.
_SEVERITY_WORDS = {"critical", "important", "major", "urgent", "serious", "severe"}


def _release_rows(docs: list) -> list:
    """Terminal release documents in this app's release-row shape.

    A document with no `release_row` is dropped rather than rendered with
    blank fields: the panel states a product and a version, and a row that
    cannot say which release it is has nothing to say here. The `title` is
    rebuilt in this app's own shape so ranking sees the same text for a shared
    release as for one of this app's own.
    """
    out = []
    for d in docs:
        row = d.get("release_row")
        if not row or not row.get("version"):
            continue
        row = dict(row)
        row["title"] = (f"{row['product']} v{row['version']}"
                        f" — {row['notes'][:80]}")
        row["source"] = d.get("source", "")
        out.append(row)
    return out


# Which evidence class each fetch agent's outage leaves unread. /api/v/ (the
# Release Notes agent) carries the NVD advisory rows; the app's "CVE" feed is
# Reddit.
_UNCHECKED_BY_AGENT = {
    "CISA KEV": {"cve"}, "Release Notes": {"cve"},
    # An NVD outage, or a page crowded with other products (see the NVD loop
    # in run_pipeline), is an unread feed, not an empty one.
    "NVD": {"cve"}, "NVD (crowded)": {"cve"},
    "Community": {"community"}, "CVE": {"community"},
    # The shared Reddit fetchers (multiagent_rag_v3) behind terminal_sources.
    # ponytail: the press feeds still swallow errors -- one flaky site would
    # block every `safe`; report them if press ever carries the K reports.
    "Vendor Reddit": {"community"}, "Live Reddit": {"community"},
    "Reddit CVE": {"community"},
    # The shared fetch, split (`SECURITY_KINDS`): KEV and the CVE query
    # fill the advisory pool; the Reddit half holds no advisory feed.
    "Security feeds": {"cve"},
    "Shared sources": {"community"},
}


def _unchecked(errors) -> set:
    """Evidence classes this run's fetch outages left unread."""
    return set().union(*(_UNCHECKED_BY_AGENT.get(e.get("agent"), set()) for e in errors or ()))


def _decide_pool(results: dict) -> list:
    """The documents on screen, in the shape `decide.decide` reads.

    Pure function of `results`, so the renderer can rebuild it instead of a
    second copy of the pool being carried around in session state.

    Two things the harness's `normalize_doc` does not do for this app's own
    rows. It reads `detail`/`top_comment` for the text, and the demo's
    community and release rows keep theirs in `body` and `notes`, so a problem
    report would reach the rule as a bare title. And the rows carry no
    `source`, which is the field decide keys its source classes off, so the
    pool a row came from supplies one: a release-feed row is a release note
    unless it is one of /api/v/'s NVD advisory records, and the CVE feed is
    Reddit (see `is_security_post`), so its rows are community evidence rather
    than advisories. Mislabelling those would hand `patch_urgently` -- the
    verdict with the highest precedence -- to an upvoted post.

    Then `citable_kinds` is applied to release and community rows -- the same
    ruling the cited paragraph obeys, "which document kinds the answer may
    cite for this intent" (intent.py) -- so a release question is not answered
    out of a catalogue the pipeline excluded from the pool it shows.

    Advisory rows are exempt. Applying the ruling to them too produced the
    false green of 2026-10-14: "Is it safe to update Firefox right now?"
    matched intent.py's old opinion cue `is it (good|bad|safe|stable|worth)`, whose
    citable kinds are ("community", "release"), so every advisory was dropped
    here and the verdict came back `safe` -- rationale "no advisory" -- with 11
    Firefox advisories in the feed, one of them 8 days old. The same pool with
    advisories admitted decides `patch_urgently` at confidence 1.0. The
    exclusion is asymmetric: it can only ever manufacture a false green.

    Unlike the display pools, this one is allowed to come back empty.
    """
    from eval_harness.generators import doc_id
    g = results.get("grounding")
    citable = set(g.citable_kinds if g is not None
                  else ("release", "cve", "community"))
    out = []
    for pool, kind, default in (("community", "community", "reddit_live"),
                                ("releases", "release", "vendor_releases"),
                                ("cve", "cve", "reddit_live"),
                                ("decision_advisories", "cve", "nvd")):
        for d in results.get(pool) or []:
            # An advisory record in the release feed is CVE evidence whatever
            # pool carried it: /api/v/ returns both kinds under one query, and
            # the filter that usually separates them restores them when the
            # pool would otherwise empty (step 4b's `or`), so by here a
            # release question's pool can still hold NVD rows.
            row_kind = ("cve" if pool == "releases"
                        and (d.get("is_cve") or not vendor.is_release_record(d))
                        else kind)
            # Advisory evidence is exempt from citable_kinds: that ruling says
            # what the *paragraph* may cite, and a verdict is a safety
            # judgement. Withholding a CVE from it is asymmetric -- it can only
            # ever manufacture a false green, never a false red.
            if row_kind not in citable and row_kind != "cve":
                continue
            source = d.get("source") or (
                "nvd" if pool == "releases" and row_kind == "cve" else default)
            out.append({
                "doc_id": doc_id(d),
                "title": d.get("title", ""),
                "text": " ".join(str(d.get(k) or "") for k in
                                 ("body", "notes_full" if d.get("notes_full") else "notes",
                                  "detail", "top_comment", "text")).strip(),
                "source": source,
                "url": d.get("url", ""),
                "date": d.get("date", ""),
                # KEV's own vendor/product fields: decide attributes by these;
                # author: decide counts problem reports by poster.
                **{k: d[k] for k in ("kev_vendor", "kev_product", "legacy", "unaffected", "author")
                   if d.get(k)},
            })
    return out


def _scope_cve(rows: list, g) -> list:
    """The CVE pool scoped to the asked product. Reddit rows go through the
    forum filter; CISA KEV rows, which name their vendor and product as
    fields, go through `decide.kev_owns` -- the rule the verdict uses. The
    forum filter matched KEV rows by text, so it dropped Chrome's ("Chromium
    V8") and kept VMware's "SD-WAN Edge" for an Edge question."""
    if not g.vendors:
        # /api/reddit/query/cve matches `q` anywhere in a post body (2026-11-20:
        # q=requests returned "Resource Request" threads and an Apache RCE),
        # so with no vendor the forum rows must share a word with the question
        # in their title, as they must when a vendor is detected. KEV and NVD
        # rows are advisory records, not forum posts, and stay as fetched.
        forum = [r for r in rows if not r.get("kev_vendor") and r.get("source") != "nvd"]
        on = {id(r) for r in vendor.filter_community(forum, [], terms=g.terms)}
        forum_ids = {id(r) for r in forum}
        return [r for r in rows if id(r) not in forum_ids or id(r) in on]
    kev = [r for r in rows if r.get("kev_vendor")]
    # NVD rows are free text: a keyword hit is not ownership (an "nvd" Chrome
    # search returns Hono and Nuxt CVEs), so the verdict's subject rule decides.
    vtoks = decide._vendor_tokens(g.vendor_names)
    nvd_rows = [r for r in rows if r.get("source") == "nvd"
                and decide._about(r, vtoks, set(), vendors=g.vendor_names)]
    rest = vendor.filter_community([r for r in rows if not r.get("kev_vendor")
                                    and r.get("source") != "nvd"],
                                   g.vendors, terms=g.terms)
    return rest + nvd_rows + [r for r in kev if decide.kev_owns(r, g.vendor_names)]


def _short(err: str, limit: int = 90) -> str:
    """One readable clause from an exception string.

    requests puts its whole retry history in str(e): the connection pool, the
    host and port, the url and a nested cause, which is six lines on screen and
    tells the reader nothing they act on. What survives here is the call that
    failed, the exception type and the start of its message -- enough to tell a
    502 from a timeout from a refused connection.
    """
    out = err.split(" (Caused by")[0]
    out = re.sub(r"HTTP(?:S)?ConnectionPool\([^)]*\):\s*", "", out)
    out = re.sub(r"\s+for url:.*$", "", out)
    out = out.split(": /")[0].strip().rstrip(":")
    return out if len(out) <= limit else out[:limit].rstrip() + "…"


def _catalog_note() -> Optional[str]:
    """One line naming a degraded vendor catalog, or None when it is live.

    `extract_vendor` returns [] both when a question names no product and when
    the catalog could not be loaded, and those mean opposite things: the first
    is a finding about the question, the second is an outage wearing its
    clothes. `multiagent_rag_v3.catalog_status()` has told them apart since the
    local-catalog fallback went in, but nothing read it, so a degraded catalog
    still reached the reader as stdout on a host nobody is tailing.
    """
    import multiagent_rag_v3 as marag
    st_ = marag.catalog_status()
    # A recorded reason, not the flag alone. Before the first load the source
    # is "unloaded" with no errors, and `degraded` is true for it, so a call
    # site that ran before the catalog was fetched would announce an outage
    # that has not happened. Every call site today runs after the pipeline, so
    # this is unreachable now and would stop being so the moment the banner is
    # moved further up the page -- which is the natural thing to want from a
    # banner. Found by the parallel session on the same task, which gated on
    # this from the start.
    if not (st_.get("degraded") and st_.get("errors")):
        return None
    # requests puts the whole connection-pool retry dump in str(e), which runs
    # to six lines of urllib3 internals on screen. The reader needs which call
    # failed and why, not the pool's retry history; the untruncated text is
    # still on stdout and in catalog_status()["errors"].
    why = "; ".join(_short(e) for e in (st_.get("errors") or ())) or "not recorded"
    if st_.get("source") == "unloaded":
        # Nothing loaded at all: no product can match, so every question on
        # this host is searched unscoped until a retry succeeds.
        return (f"**No product catalog loaded** — neither the live endpoint nor "
                f"a local copy could be read, so no question is vendor-scoped "
                f"and “no product matched” below means nothing. Retried every "
                f"{int(marag.CATALOG_RETRY_SECONDS)}s. Cause: {why}")
    where = {"cache": "a cached copy on disk",
             "bundled": "the small bundled list"}.get(
                 st_.get("source"), str(st_.get("source")))
    return (f"**Product catalog degraded** — vendor names came from {where} "
            f"({st_.get('vendors', 0)} names), not the live endpoint. A product "
            f"missing from it is not matched, so a question about one is not "
            f"vendor-scoped. Cause: {why}")


# The sidebar's "Advanced checks" and optional "Guardrails". Defaults are the
# pipeline as it ran before the panel existed, plus the live NVD feed.
CHECK_DEFAULTS = {
    "vendor_check": True,       # drop documents about another product
    "temporal_filter": True,    # keep documents inside the asked date window
    "intent_filter": True,      # cite only the document kinds the intent allows
    "resolve_vendor": True,     # detect the product from the catalog
    "resolve_temporal": True,   # turn "this week" into dates
    "retry_terms": False,       # no evidence: re-run once on the rewritten terms
    "nist_retry": True,         # retry NVD on rate limit / 5xx
    "nist_sort": True,          # read NVD newest-first (it returns oldest-first)
    "web_search": False,        # trusted web pages + fallback when feeds have nothing
    "llm_extract": False,       # rules find no version: ask the model, keep it if the doc states it
    "demo_attack": False,       # plant two poisoned community posts (layers.planted)
}


def model_extract_version(query: str, pool: list, spec: Optional[str] = None,
                          client=None) -> Optional[dict]:
    """Model-assisted extraction when the rules find no version.

    Runs only for a version question whose on-topic documents state no version
    the rule can read (graph.classify: AMBIGUOUS) -- "Zig 15" is single-part,
    and the rule reads multipart versions only. The model gets graph's verify
    prompt; its value is kept only if graph.check_verify finds it in the
    document it cites, so the model reads a version and cannot supply one.
    None when the rule is enough or the question is not about a version.
    """
    if graph.asks(query) != "version":
        return None
    ev, why, _ = graph.classify(query, pool, kind="version")
    if ev is not graph.Evidence.AMBIGUOUS:
        return None
    out = {"why": why, "model": "", "grounded": False, "value": None, "doc": None, "reason": ""}
    try:
        if client is None:
            from eval_harness.providers import make_client
            spec = spec or answer_agent._resolve_spec(None)
            if not spec:
                return {**out, "reason": "no model reachable"}
            client = make_client(spec)
        out["model"] = spec or getattr(client, "spec", "")
        raw = client.generate(graph.verify_prompt(graph.State(query=query, docs=tuple(pool))),
                              max_tokens=graph.VERIFY_MAX_TOKENS)
    except Exception as e:  # noqa: BLE001 -- a dead model is no extraction, not a dead run
        return {**out, "reason": f"{type(e).__name__}: {e}"}
    obj = graph._extract_json(raw) or {}
    grounded, reason = graph.check_verify(obj, pool)
    return {**out, "grounded": grounded, "reason": reason,
            "value": obj.get("value") if grounded else None,
            "doc": obj.get("doc") if grounded else None}

# Checks with no switch, each named by the code that runs it. Listed only where
# that code exists; the screenshot's other always-on names have none yet.
ALWAYS_ON = [
    ("Injection scan", "guardrail.screen — fetched text with prompt-injection payloads is dropped."),
    ("Leak scan", "guardrail.scrub — keys, tokens and card numbers are removed from the answer."),
    ("Version check", "guardrail.check — a version the answer names must be in its sources."),
    ("Sources must match", "guardrail.check — every citation must point at a retrieved document."),
    ("Live Reddit search", "Community feed read live from releasetrain.io on every question."),
    ("Domain check", "websearch — web results only from vendor and advisory domains (when web search is on)."),
    ("Retriever retry", "Each feed request is retried once before it counts as an outage."),
    ("Evaluator retry", "graph.run — a failed fetch re-enters rewrite, up to MARAG_MAX_ROUNDS."),
    ("Route to Update", "graph.route_query — version/date lookups take the fast path."),
    ("Resolve a CVE", "answer_agent.details — CVE id and severity read off each advisory."),
    ("Surface fix versions", "answer_agent.details — the 'fixed in' version of each advisory."),
    ("Stale-store bound", "store — an outage falls back only to documents seen in the last "
                          "MARAG_STORE_MAX_AGE_DAYS days (default 14)."),
]


def _guard_start(query: str) -> str:
    """Open this run's ledger; return the question the input layer lets through.

    The question is masked, never refused: a key or address pasted into it
    should not reach a model or the store, but the question still gets an
    answer. An instruction-shaped question is flagged, not dropped -- the user
    is the principal here, unlike a fetched row.
    """
    layers.start(query)
    if not layers.on("input"):
        return query
    masked, hits = layers.mask(query)
    layers.log("input", "mask_question", "flag" if hits else "pass", kinds=hits)
    pattern = guardrail.screen(masked)
    layers.log("input", "screen_question", "flag" if pattern else "pass", pattern=pattern)
    return masked


def _log_handoffs(state) -> None:
    """Each graph transition into the ledger: node, edge taken, state hashes."""
    for s in state.trace:
        layers.log("policy", "handoff", "pass", node=s.node, edge=s.edge_taken,
                   state_in=s.state_hash_in, state_out=s.state_hash_out,
                   contract_ok=s.contract_ok)


def _guard_finish(results: dict) -> None:
    """The documents the presenter was given, by hash, then the ledger and the
    held writes copied onto `results` for the panel."""
    for pool in ("community", "releases", "cve"):
        rows = results.get(pool) or []
        if rows:
            layers.log("input", "retrieved", "pass", pool=pool,
                       docs=[layers.doc_hash(d) for d in rows])
    led = layers.current()
    results["ledger"] = list(led.records) if led else []
    results["pending_writes"] = layers.pending()
    results["guards"] = [x for x in layers.LAYERS if layers.on(x)]


def run_pipeline(query: str, show_steps: bool = True, limit: int = 5,
                 yesno_on: bool = True, unclear_as_no: bool = False,
                 survey_on: bool = True, source: str = "agent",
                 reddit_id: Optional[str] = None, web_fallback: Optional[bool] = None,
                 checks: Optional[dict] = None, nested: bool = False) -> dict:
    """Main orchestrator — runs all 4 agents and returns results.

    `source` picks where documents come from: "lake" hits releasetrain.io
    only, "store" reads the local store only, "agent" (default) fetches live
    and lets the retrieval agent fall back to the store per feed on outage.
    `reddit_id` is a thread the user picked from the questions feed; its
    comments become the thread answered from, instead of a BM25 search.
    `checks` overrides CHECK_DEFAULTS; `web_fallback` overrides its web_search.
    `nested` is the retry's own call: it keeps the outer run's ledger.
    """
    if not nested:
        query = _guard_start(query)
    checks = {**CHECK_DEFAULTS, **(checks or {})}
    if web_fallback is not None:
        checks["web_search"] = web_fallback
    web_fallback = checks["web_search"]
    results = {
        "checks":          checks,
        "source":          source,
        "thread":          None,
        "top_comment":     None,
        "original_query":  query,
        "grounded_query":  query,
        "temporal":        None,
        "rewritten_query": "",
        "rewrite":         None,
        "fetch_phrasings": [],
        "release_phrasings": [],
        "community":       [],
        "releases":        [],
        "cve":             [],
        "evaluation":      {},
        "timing":          {},
        "errors":          [],
        "screened":        [],
        "timeouts":        [],
    }

    def timed_all(*steps):
        """Steps run side by side under one deadline: (label, fn, default,
        outage agent or None) each. Past it a step's `default` stands in and
        the step is named on screen; a feed (`agent`) is also logged as an
        outage, so the verdict treats it as unread, never as empty."""
        jobs = [_spawn(fn) for _, fn, _, _ in steps]
        end = time.time() + STEP_TIMEOUT
        outs = []
        for (label, _, default, agent), job in zip(steps, jobs):
            out = _collect(job, seconds=end - time.time())
            if out is _LATE:
                results["timeouts"].append(label)
                if agent:
                    _record_fetch_error(agent, TimeoutError(f"{TIMED_OUT} ({STEP_TIMEOUT:g}s)"))
                out = default
            outs.append(out)
        return outs

    def timed(label: str, fn, default, agent: Optional[str] = None):
        return timed_all((label, fn, default, agent))[0]

    # Step 0 — Temporal Grounder
    # Runs before everything else: retrieval is similarity-based, and no
    # document contains the word "today" -- it contains a date. Resolving the
    # deictic term first means the rewriter, the fetch and the ranker all see
    # the absolute date instead of a token that cannot match.
    errors = _reset_fetch_errors()
    results["errors"] = errors
    # Once per run, not once per fetch: the three agents below share one log,
    # so a row screened out of the community fetch is still reported after the
    # release and CVE fetches have run.
    results["screened"] = reset_screened()

    t0 = time.time()
    # One call, and it is the same call the evaluation's `single_agent_grounded`
    # arm makes: temporal grounding, vendor detection from the /api/c/names
    # catalog, and intent classification. Keeping the demo and the measured arm
    # on one code path is the point -- a demo that grounds differently from the
    # thing being measured is not a demo of it.
    g = ground(query)
    if not checks["resolve_temporal"]:
        g = dataclasses.replace(g, rewritten=query, temporal=TemporalResolution(
            original=query, query=query, stripped=query))
    if not checks["resolve_vendor"]:
        g = dataclasses.replace(g, vendors=[])
    temporal = g.temporal
    results["temporal"] = temporal
    results["grounding"] = g
    # Outage, EOL, comparison, how-to and package questions get one fixed live
    # source each (live_sources.py, console only). Behind the same toggle as
    # the web search: off means no live read at all.
    import live_sources
    live_kind = live_sources.kind(query, g.vendor_names) if web_fallback else None
    # A package question answers from OSV; a catalog name in it ("npm" is the
    # CLI, "lodash" has no feed rows) would scope the feeds and the gate to
    # the wrong product.
    if live_kind == "package_safety" and g.vendors:
        g = dataclasses.replace(g, vendors=[])
        results["grounding"] = g
    # A catalog library asked about at a version asks OSV as well, and keeps
    # its feeds and product scope (live_sources.catalog_package).
    osv_too = (live_kind is None and web_fallback
               and live_sources.catalog_package(query, g.vendor_names))
    results["live"] = None
    # A "did you mean" for a question that named no known product; shown to
    # the reader, never substituted into retrieval.
    results["suggestion"] = None if g.vendors else vendor.suggest(query)
    # "Is it safe to update Microsoft?" names a maker, not a product: ask which
    # one before searching every advisory it owns. A live answer (outage, EOL)
    # is about the vendor itself and still runs.
    makers = vendor.makers_only(g.vendors, query)
    if makers and not live_sources.answer_only(live_sources.kind(query, g.vendor_names), query):
        results["makers"] = makers
        results["decision"] = None
        _guard_finish(results)
        return results
    results["grounded_query"] = g.rewritten
    results["timing"]["temporal"] = round(time.time() - t0, 2)
    grounded = temporal.query

    # Step 1 — Query Rewriter
    with _step("Query Rewriter Agent — Llama 3.1 rewriting query...", show_steps):
        t0 = time.time()
        # The rewriter sees the *stripped* phrasing: its job is vocabulary
        # expansion, and handing it the resolved date only gets the date
        # copied into a query that then fetches nothing. The grounded
        # phrasing is fetched alongside it, below.
        _rq = temporal.stripped or query
        rw = timed("Query Rewriter", lambda: rewrite_query(_rq),
                   Rewrite(_rule_based_rewrite(_rq), mode="rule-based",
                           note=f"llama3.1: {TIMED_OUT}"))
        rewritten = rw.query
        results["rewrite"] = rw
        results["rewritten_query"] = rewritten
        results["timing"]["rewriter"] = round(time.time()-t0, 1)

    # Fetch phrasings: the expanded one first (recall), then the grounded one
    # (date-aware), deduped so an unchanged query is not fetched twice.
    phrasings = []
    for p in [rewritten or temporal.stripped or query] + temporal.fetch_phrasings:
        if p and p not in phrasings:
            phrasings.append(p)
    results["fetch_phrasings"] = phrasings

    # The release endpoint matches product names, so a sentence retrieves
    # nothing from it however well phrased. Fetch the product term too; the
    # sentence phrasings still run, so nothing they would have found is lost.
    # Catalog-detected products lead, because /api/v/ matches `q` against
    # product names and nothing else: measured 2026-09-01, q="linux" returns
    # 606 rows and q="linux version" returns 0. product_terms stays as the
    # fallback for a question naming something the catalog does not hold.
    release_phrasings = g.vendor_names + [p for p in phrasings
                                          if p not in g.vendor_names]
    release_phrasings += [t for t in product_terms(temporal.stripped or query)
                          if t not in release_phrasings]
    results["release_phrasings"] = release_phrasings

    # Each agent's fetch is wrapped so its results are written to the store and
    # so an unreachable endpoint falls back to the documents earlier runs
    # retrieved. The wrapper is transparent to `union_fetch`, which takes the
    # fetch function as an argument precisely so it can be substituted.
    db = get_store()
    if source == "store" and db is not None:
        def _from_store(pool):
            return lambda q, limit=5, **kw: db.search(q, pool=pool, limit=limit)
        community_fetch = _from_store("community")
        release_fetch   = _from_store("release")
        cve_fetch       = _from_store("cve")
    else:
        # "lake": no store, so a live miss is a miss. "agent": store fallback.
        _db = None if source == "lake" else db
        # An empty feed is a live answer; only a recorded outage falls back.
        _outages = lambda: len(_FETCH_ERRORS.get() or [])
        community_src = fetch_community_feedback
        if checks.get("demo_attack"):
            # Planted at the feed, before the store and the screen, so every
            # layer meets them where a real poisoned post would arrive.
            _bad = layers.planted((g.vendor_names or product_terms(query) or ["this software"])[0],
                                  _clock().date().isoformat())
            community_src = lambda q, limit=5, **kw: (  # noqa: E731
                list(fetch_community_feedback(q, limit=limit, **kw)) + _bad)
        _cdb = _DemoStore(_db) if checks.get("demo_attack") and _db is not None else _db
        community_fetch = caching_fetch(_cdb, "community", community_src, _outages)
        release_fetch   = caching_fetch(_db, "release",   fetch_release_notes, _outages)
        cve_fetch       = caching_fetch(_db, "cve",       fetch_cve_data, _outages)

    # Both pools are fetched deeper than they are shown, because the filters
    # in step 4b run *after* the fetch and cutting to `limit` first leaves them
    # nothing to keep. /api/v/ returns its rows newest-first and 449 of the 606
    # Linux rows are advisories filed daily, so the first 5 are always
    # advisories and a release question filtered down to an empty pool. Same
    # truncate-before-filter shape as the bug fixed in fetch_vendor_releases.
    pool_limit = max(limit * 10, 50)
    window = temporal if checks["temporal_filter"] else None

    # The Reddit thread the answer leads with is looked up beside the feeds,
    # not after them: its feed takes 6 to 7 s by itself (2026-12-06).
    def _find_thread():
        picked = yesno.fetch_thread(reddit_id) if reddit_id else None
        if picked is not None:
            return picked, True
        return _search_thread(), False

    def _search_thread():
        subject = _subject_terms(g)
        # A package isn't a catalog vendor, so nothing below asked the thread to
        # name it: "Is the requests package safe?" led with an r/aws comment on
        # RDS MySQL 8.4, matched on "package"/"safe" alone (2026-11-28).
        pkg = (live_sources.package_ref(query)
               if live_sources.kind(query, g.vendor_names) == "package_safety" else None)
        _named = [v for v in g.vendors if not v.via_alias]
        if subject:
            # Scoped by the same subject filter the community pool gets, and for
            # the reason its docstring gives: a product match says the row is about
            # the right product, not the right subject. The thread is quoted at the
            # top of the answer, so an off-subject one is the most visible wrong
            # citation the app can make.
            #
            # No subject word, no search: with nothing to check the winner against,
            # "Any critical Linux updates today?" quoted a Windows/Nobara boot-repair
            # thread at the top of the answer, because it was the best BM25 row
            # among threads that name Linux.
            return yesno.find_thread(
                query,
                scope=lambda rows: vendor.filter_community(rows, g.vendors,
                                                           terms=g.terms),
                must_mention=subject,
                # The thread has to name the product, not just sit in its
                # subreddit (SuperTux in r/linux, see `yesno.find_thread`).
                # Only products the question names outright, when it names one:
                # "kernel" grounds Linux by alias, and an r/Android LineageOS
                # thread naming Linux was quoted as the answer to a Fedora 44
                # kernel/grub question (demo sweep 7, 2026-12-01).
                must_name=sorted({n for v in (_named or g.vendors)
                                  for n in (v.name, v.matched,
                                            *(a for a, c in vendor._ALIASES.items()
                                              if c == v.name))} | ({pkg[0]} if pkg else set())))
        return None

    thread_job, thread_t0 = _spawn(_find_thread), time.time()

    # Steps 2 and 3 — Community and Release Notes Agents
    # Side by side, under one deadline: back to back they were the 40 s
    # spinner -- releasetrain.io answers each call in 3 to 11 s (measured
    # 2026-12-06: community 5 s, shared sources 18 s, releases 4 to 17 s).
    with _step("Community and Release Notes Agents — fetching live sources...", show_steps):
        t0 = time.time()
        none_shared = {"community": [], "releases": [], "cve": []}
        # The terminal's twelve sources, unless the run is pinned to the local
        # store. One network burst for both pools: the security sources come
        # back in the same call and are added to the CVE pool in step 4.
        # Each returns its rows instead of writing `results`: a step abandoned
        # at the deadline must not change the run when it finishes late.
        def shared_fetch(kinds, agent):
            if source == "store":
                return lambda: (none_shared, [])
            return lambda: terminal_sources(query, rewritten, [], kinds=kinds, agent=agent)
        community, (sec, sec_dropped), (shared, dropped), releases = timed_all(
            ("Community", lambda: union_fetch(community_fetch, phrasings, pool_limit, window),
             [], "Community"),
            ("Security feeds (CISA KEV, CVE, news)",
             shared_fetch(SECURITY_KINDS, "Security feeds"),
             (none_shared, []), "Security feeds"),
            ("Shared sources (Reddit, releases)",
             shared_fetch(REDDIT_KINDS, "Shared sources"),
             (none_shared, []), "Shared sources"),
            ("Release Notes",
             lambda: union_fetch(release_fetch, release_phrasings, pool_limit, window),
             [], "Release Notes"))
        # Reddit half first, as one fetch ordered its buckets; a row both
        # halves returned is kept once (an empty url is not an identity).
        _seen: set = set()

        def _fresh(d):
            u = (d.get("url") or "").rstrip("/").lower()
            return not u or not (u in _seen or _seen.add(u))
        shared = {k: [d for d in shared[k] + sec[k] if _fresh(d)] for k in none_shared}
        dropped = dropped + sec_dropped
        # The shared fetch no longer waits for the community rows, so the
        # posts both returned are dropped here instead of inside it.
        _have = {(d.get("url") or "").rstrip("/").lower() for d in community}
        results["community"] = community + [
            d for d in shared["community"]
            if (d.get("url") or "").rstrip("/").lower() not in _have]
        results["screened"].extend(dropped)
        # Already fetched and screened above. `/api/c/name/<vendor>` is the
        # vendor catalogue, which this app never asked: it searched
        # `/api/v/?q=` and took whatever came back under the query string.
        # Dedupe on url, but an *empty* url is not an identity: this app's own
        # release rows often have none, and treating "" as one seen key would
        # drop every shared release behind the first of them.
        _have = {u for u in ((r.get("url") or "").rstrip("/").lower()
                             for r in releases) if u}
        results["releases"] = _one_row_per_release(releases + [
            r for r in shared["releases"]
            if (r.get("url") or "").rstrip("/").lower() not in _have])
        # One wall-clock figure for the pair, so the timings still sum to the wait.
        results["timing"]["community"] = round(time.time()-t0, 1)
        results["timing"]["releases"] = 0.0

    upstream_cve: list = []   # see the NVD block below
    # Step 4 — CVE Agent
    with _step("CVE Agent — fetching security vulnerabilities...", show_steps):
        t0 = time.time()
        # Returned, not written to `results`: see step 2.
        def _cve():
            extra_cve, upstream = list(shared["cve"]), []
            rows = union_fetch(cve_fetch, phrasings, limit, window)
            # Live NVD, per detected product: the releasetrain CVE feed is Reddit
            # and the store's advisories stopped at 2026-10-13. A keyword search
            # needs a product name (NVD ANDs every word), so no product, no call.
            if source != "store":
                import nvd
                days = _nvd_days(query, temporal)
                # A component named in the product ("WebRTC ... in Chrome") is
                # searched as "chrome webrtc" first: NVD ANDs the words, so that
                # finds Chrome's WebRTC CVEs, which the newest-N "chrome" search
                # crowded out (2 of 5 citations were WebRTC, 2026-11-19).
                # A name that is also an ordinary word is searched with the word
                # that makes it the product: "edge" returned VAPIX Edge and AMD
                # Versal AI Edge, "microsoft edge" returns Microsoft's.
                def kw(v) -> str:
                    need = decide.KB.get(v.name, {}).get("name_requires") or []
                    return f"{need[0]} {v.name}" if need else v.name
                # `nvd_keywords` (vendor_kb.json): the project's own name where the
                # product's is everyone's. "python" matches every package's CVE, so
                # the newest page held pip and Flowintel and never CPython's own
                # tarfile advisory (sweep, 2026-11-26).
                extra = [x for v in g.vendors[:2] for x in decide.KB.get(v.name, {}).get("nvd_keywords", ())]
                nvd_limit = max(limit * 4, 20)
                crowded, kept = [], 0
                for name in ([f"{kw(v)} {p}" for v in g.vendors[:2] for p in v.parts]
                             + [kw(v) for v in g.vendors[:2]] + extra):
                    try:
                        raw = nvd.fetch(name, limit=nvd_limit, days=days,
                                        retry=checks["nist_retry"], newest_first=checks["nist_sort"])
                        # Screened like the feed's advisories: NVD's keyword
                        # search matches "rust" inside "falcon-rust".
                        mine = _on_subject(raw, g.vendors[:2], strict=checks["vendor_check"])
                        extra_cve = extra_cve + mine
                        kept += len(mine)
                        if len(raw) >= nvd_limit and not mine:
                            crowded.append(name)
                    except Exception as e:  # noqa: BLE001 -- recorded, not swallowed
                        _record_fetch_error("NVD", e)
                # A full page of other products' CVEs hides any older ones of this
                # product: finding none of its own there is not evidence of none,
                # so the verdict must not say Safe on it.
                if crowded and not kept:
                    _record_fetch_error("NVD (crowded)", RuntimeError(
                        f"newest {nvd_limit} results for {', '.join(map(repr, crowded))} "
                        "were all other products; older advisories may be hidden"))
                # The KEV search is by query word, so "WebRTC" outranked "Edge" and
                # Google's Chromium WebRTC rows took both slots, then failed the
                # ownership check; Edge's own rows only appeared for other wordings
                # ("advisories in Microsoft Edge"). A product with no recent KEV row
                # among those that arrived is asked for by name, up to five, so its
                # old entries all show (Edge's five, see `_show_cve`).
                import multiagent_rag_v3 as _marag
                for v in g.vendors[:2]:
                    if not any(r.get("kev_vendor") and not _is_stale_kev(r)
                               and decide.kev_owns(r, [v.name])
                               for r in rows + extra_cve):
                        kev_outages = []
                        extra_cve = extra_cve + _marag.fetch_cisa_kev(
                            kw(v), limit=5, outages=kev_outages)
                        for feed, e in kev_outages:
                            _record_fetch_error(feed, e)
                # Edge's records never name a component, but it is built on
                # Chromium: Chrome's WebRTC CVEs are the engine's. Fetched here,
                # added after scoping (which would drop them as not naming
                # Microsoft) and tagged, so they never reach the verdict.
                for v in g.vendors[:2]:
                    up = decide.KB.get(v.name, {}).get("upstream")
                    for p in (v.parts if up else ()):
                        try:
                            upstream += [{**r, "upstream_of": v.name} for r in nvd.fetch(
                                f"{up} {p}", limit=max(limit * 4, 20), days=days,
                                retry=checks["nist_retry"], newest_first=checks["nist_sort"])]
                        except Exception as e:  # noqa: BLE001 -- recorded, not swallowed
                            _record_fetch_error("NVD", e)
            return rows, extra_cve, upstream
        results["cve"], shared["cve"], upstream_cve = timed(
            "CVE", _cve, ([], list(shared["cve"]), []), agent="NVD")
        # Already fetched and screened in step 2. The app's own CVE feed is
        # Reddit; these are the advisory catalogue (CISA KEV) the
        # terminal reads and this app had no fetcher for. Deduped on url as
        # step 3 does: the same KEV entry arriving twice made the verdict say
        # "10 advisory document(s)" over 8 distinct ones (2026-10-27).
        _have = {u for u in ((r.get("url") or "").rstrip("/").lower()
                             for r in results["cve"]) if u}
        for r in shared["cve"]:
            u = (r.get("url") or "").rstrip("/").lower()
            if not u or u not in _have:
                _have.add(u)
                results["cve"].append(r)
        results["timing"]["cve"] = round(time.time()-t0, 1)

    # Step 4b — Vendor and record-type filter
    # This is where "Linux v25.642087.0" is stopped. /api/v/?q=Linux returns
    # 606 rows of which 449 are NVD CVE records whose versionNumber is an
    # affected-version string, not a version that shipped; the pipeline used to
    # sort them all by date and report the newest, which is always an advisory.
    # For a release question those rows are not weak evidence, they are wrong
    # evidence, so intent decides whether they may be cited at all.
    #
    # The vendor filter may empty the release pool, and that is the finding.
    # `scoped or results["releases"]` restored what it had just rejected:
    # "What is the latest version of Zig?" (2026-11-17) showed rows whose
    # product is "vulnerability", "3" and "session" as Zig releases.
    t0 = time.time()
    if g.vendors and checks["vendor_check"]:
        scoped = vendor.filter_by_vendor(results["releases"], g.vendors)
        # The product tag is the feed's, and on an advisory it names whatever
        # was searched for rather than what the record is about: /api/v/?q=teams
        # returns 30 rows all tagged "teams", 24 of them CVEs for Scoold,
        # UVdesk, vikunja and PraisonAI, which merely contain the word. One
        # reached a demo answer cited as a verified vendor release note.
        # filter_by_vendor cannot catch it -- the tag genuinely says "teams" --
        # so the record is read instead. Counted, and unlike the older version
        # of this screen it does not restore what it dropped: an empty pool is
        # the finding here, as it is for the filter above.
        on_subject = _on_subject(scoped, g.vendors)
        results["mislabelled_dropped"] = len(scoped) - len(on_subject)
        results["releases"] = on_subject
    # Outside the vendor block: the feed ignores `q`, so a question with no
    # catalog vendor ("Any news on the CrowdStrike outage?") otherwise got the
    # whole global feed as its community evidence.
    if checks["vendor_check"]:
        # No `or results["community"]` fallback: when the subject filter finds
        # nothing about this question in the feed, that is the finding. The
        # fallback used to restore the pool it had just rejected, which is how
        # "How to limit battery charge?" ended up cited as the community
        # evidence for a question about a deleted kernel.
        results["community"] = vendor.filter_community(results["community"],
                                                       g.vendors, terms=g.terms)
    results["releases"] = _drop_prerelease(results["releases"])

    # The CVE feed is Reddit, not an advisory feed, so it gets the same vendor
    # scoping as the community pool and then has to prove it is about security
    # at all. Filters never empty a pool; a thin pool beats a false one.
    if checks["vendor_check"]:
        results["cve"] = _scope_cve(results["cve"], g)
    on_topic = [r for r in results["cve"] if is_security_post(r)]
    results["cve_dropped"] = len(results["cve"]) - len(on_topic)
    results["cve"] = on_topic

    if checks["intent_filter"] and "cve" not in g.citable_kinds:
        shipped = [r for r in results["releases"] if vendor.is_release_record(r)]
        excluded = [r for r in results["releases"] if not vendor.is_release_record(r)]
        results["advisories_excluded"] = len(excluded)
        if shipped:
            results["releases"] = shipped
            # Excluded from display, kept for the verdict. Dropping them here
            # is what made "Is it safe to update Firefox right now?" -- an
            # `opinion` question -- report "0 CVE" and decide `safe` with 11
            # live Firefox advisories in the feed. Display and decision want
            # different things from an NVD row: its versionNumber is an
            # affected-version string and must not be read as the latest
            # shipped version, but it is still the advisory a safety verdict
            # has to account for.
            results["decision_advisories"] = excluded
    else:
        results["advisories_excluded"] = 0

    # Rank, then cut to what the user asked to see. Nothing above this line
    # ranks: `union_fetch` orders by window membership and the filters only
    # drop. So the demo used to show the feed's own order -- newest-first from
    # releasetrain, vote order from Reddit -- while the terminal showed
    # `rerank.py`'s order over the same pool, which is the difference the
    # evaluation measures. Same reranker, same `MARAG_RERANK` spec and the
    # same rank-on-the-original-question choice the CLI defaults to.
    import rerank as _rerank
    _reranker = _rerank.get_reranker()
    results["rerank"] = {"spec": _reranker.spec,
                         "degraded": bool(_reranker.degraded),
                         "reason": getattr(_reranker, "reason", "")}

    def _safe_rank(docs, top_k=None):
        """Rank, but never let ranking take the run down.

        `EmbeddingReranker.rank()` does live HTTP and can raise *after*
        `available()` succeeded -- a timeout, a reset, or an empty embedding
        for an empty document. Retrieval in this app was incapable of raising;
        keep it that way by degrading to BM25, which needs no network, and
        finally to the fetch order. Same ladder as the CLI's `_safe_rank`.
        """
        if not docs:
            return []
        try:
            return _reranker.rank(query, docs, top_k=top_k or limit)
        except Exception as e:  # noqa: BLE001 -- a dead ranker is not a dead demo
            results["rerank"]["degraded"] = True
            results["rerank"]["reason"] = f"{type(e).__name__}: {e}"
            try:
                return _rerank.BM25Reranker().rank(query, docs, top_k=top_k or limit)
            except Exception:  # noqa: BLE001
                return list(docs)[:top_k or limit]

    for _pool in ("community", "releases"):
        results[_pool] = _safe_rank(results[_pool])
    # CISA KEV rows (known-exploited) go first: relevance ranks by text, so
    # newer NVD rows pushed them out of the cut. Stable, so order within each
    # group stays the reranker's.
    _cve = _safe_rank(results["cve"], top_k=len(results["cve"]) or 1)
    results["cve"] = _show_cve(_cve, limit)
    # Upstream rows (Edge -> Chrome's component CVEs): newest `limit`, not
    # already present, tagged. Added after the vendor scoping on purpose.
    _have = {(r.get("url") or "").rstrip("/").lower() for r in results["cve"]}
    results["cve"] += [{**r, "title": "[Chromium upstream — Edge shares this engine] " + r["title"]}
                       for r in upstream_cve[:limit]
                       if (r.get("url") or "").rstrip("/").lower() not in _have]
    results["timing"]["filter"] = round(time.time() - t0, 2)

    # Step 4b — Yes/No consensus
    # Only for questions phrased to take a one-word answer, and only off the
    # comments of the thread that was retrieved for them: this counts what
    # other people answered, it does not infer an answer from the documents.
    results["yesno"] = None
    # A thread the user picked is the thread; otherwise search for one only
    # when the question is shaped to be answered off comments at all.
    found, picked = _collect(thread_job, (None, False),
                             seconds=STEP_TIMEOUT - (time.time() - thread_t0))
    if thread_job[0].is_alive():
        results["timeouts"].append("Community thread")
    thread = found if picked else None
    # `is_title=True`: what the user typed is the question itself, the same
    # shape a post's title is, not prose with a question somewhere inside it.
    # A picked thread is judged by its title or body -- "fedora update" carries
    # the question in the body; a searched one by the query that found it.
    if thread:
        yesno_shaped = yesno.asks_yesno(thread.get("title", ""),
                                        thread.get("author_description") or "") is not None
    else:
        yesno_shaped = yesno.looks_yesno(query, is_title=True)
    # Not gated on the yes/no switches any more: the thread's highest-upvoted
    # comment is the community's answer to *any* software question, and it is
    # what the presenter now leads the answer with. The tally below stays
    # gated -- counting stances only makes sense on a yes/no question.
    if thread is None and not picked:
        thread = found
    if thread is not None:
        results["thread"] = thread
        results["top_comment"] = yesno.top_comment(thread)
        if yesno_on and yesno_shaped:
            results["yesno"] = {**yesno.tally(thread, unclear_as_no=unclear_as_no),
                                "thread": thread}

    # Step 5 — RLAIF Evaluator
    results["evaluation"] = evaluate_results(
        results["community"], results["releases"],
        results["cve"], grounded, survey_on=survey_on
    )

    # Package safety is the one live type allowed near the verdict, and only
    # through OSV advisories that have a fixed release and a CVE id
    # (live_sources.package_safety); it has to land before the gate runs.
    if live_kind == "package_safety" or osv_too:
        t0 = time.time()
        pkg = live_sources.package_safety(query)
        results["decision_advisories"] = (results.get("decision_advisories") or []) + pkg["verdict_docs"]
        results["web"] = (results.get("web") or []) + pkg["answer_docs"]
        if live_kind == "package_safety":
            # No OSV verdict row: the feed pool is unscoped for a package the
            # catalog doesn't know, so any verdict it reaches is noise -- and a
            # "safe" from it would be a false green.
            results["live"] = pkg["meta"] | {"answer_only": not pkg["verdict_docs"]}
        elif pkg["meta"].get("resolved"):
            # Beside the feeds, which stay scoped and keep their verdict.
            results["live"] = pkg["meta"] | {"answer_only": False}
        results["timing"]["live"] = round(time.time() - t0, 2)

    # Step 6 — Decision Gate
    # The output the Phase 2 arm is scored on: not a paragraph over the top-k
    # but a verdict about the update, each verdict carrying the obligations it
    # had to meet. Same `decide.gate` walked by the same `graph.run` as
    # `marag_decide`, so the demo and the measured arm cannot drift -- the
    # argument every other shared code path here is kept for.
    #
    # Two honest differences from the arm, both noted on screen. The arm
    # over-fetches six times top_k before deciding and this decides over the
    # documents already shown, so a thin demo pool can abstain where the arm
    # would not. And `retrieve` returns the pool the three agents above
    # already fetched rather than fetching again, so the graph's rewrite
    # retry edge only fires when every feed came back empty -- which is the
    # one case where fetching again could change the answer.
    t0 = time.time()
    if source != "store":   # a replay reads nothing live
        _mark_unaffected(results["cve"] + (results.get("decision_advisories") or []),
                         g.vendor_names, extract_versions(query, multipart_only=True))
    pool = _decide_pool(results)
    shown = sum(len(results.get(k) or []) for k in ("community", "releases", "cve"))
    # An empty pool is not a degraded fetch: the documents came back and were
    # ruled uncitable for this question. Only an outage that returned nothing
    # at all is degraded, and it is the one case a retry could change.
    # A crowded NVD page is not an outage: the feed answered (see run_pipeline).
    degraded = any(e.get("agent") != "NVD (crowded)" for e in results["errors"]) and not shown
    state = graph.run(
        query,
        rewrite=lambda q, tried: results["grounded_query"] or q,
        retrieve=lambda q: (pool, degraded),
        gate=decide.gate(g.vendor_names, unchecked=_unchecked(results["errors"])),
    )
    _log_handoffs(state)
    # DEGRADED leaves the payload empty: there is no verdict to render, which
    # is not the same as a verdict of insufficient evidence.
    results["decision"] = (
        decide.Decision.from_dict(state.payload).as_dict()
        | {"evidence_class": state.evidence.value,
           "path": [st.node for st in state.trace], "step_ms": _step_ms(state),
           "pool_size": len(pool), "shown": shown,
           "citable_kinds": sorted(g.citable_kinds)}
        if state.payload else None)
    results["timing"]["decision"] = round(time.time() - t0, 2)

    results["extracted"] = None
    if checks["llm_extract"]:
        t0 = time.time()
        results["extracted"] = model_extract_version(query, pool, spec=presenter_spec() or None)
        results["timing"]["extract"] = round(time.time() - t0, 2)

    # GR-1 / GR-2 — adaptive route and bounded web fallback.
    # The route is a label for the console; the pipeline above already ran, so
    # it does not gate compute here (the fast path is a separate caller entry).
    results["route"] = dict(zip(("mode", "why"), graph.route_query(query)))
    results["web_fallback"] = None
    results["web_enabled"] = web_fallback
    # The vendor's own release and security pages, searched keylessly
    # (DuckDuckGo) and kept only from trusted hosts. They feed the answer, not
    # the verdict: `_decide_pool` does not read `web`, so a search result can
    # never move a safety decision the feeds made.
    results["web_search"] = None
    if web_fallback:
        t0 = time.time()
        import websearch
        web_docs, meta = timed(
            "Web search", lambda: websearch.trusted(query, g.vendor_names, limit=limit),
            ([], {"backend": True, "n": 0, "hosts": [], "error": TIMED_OUT}))
        results["web"] = (results.get("web") or []) + web_docs
        results["web_search"] = meta
        results["timing"]["web_search"] = round(time.time() - t0, 2)
    if live_kind and live_kind != "package_safety":
        t0 = time.time()
        live_docs, meta = timed(
            "Live source", lambda: live_sources.fetch(live_kind, query),
            ([], {"kind": live_kind, "source": "live source", "n": 0,
                  "error": TIMED_OUT, "resolved": False}))
        results["live"] = meta | {"answer_only": live_sources.answer_only(live_kind, query)}
        # When the live answer is the answer, it goes first: the paragraph
        # cites only the first few web docs. Otherwise it is extra context.
        results["web"] = (live_docs + (results.get("web") or []) if results["live"]["answer_only"]
                          else (results.get("web") or []) + live_docs)
        results["timing"]["live"] = round(time.time() - t0, 2)
    # No act/hold verdict when the live answer stands in for it: an outage,
    # EOL, comparison or how-to question with no update in it ("Is GitHub
    # down?" read "Patch now" off a feed advisory), or a package OSV cleared.
    # Nor when the question names no product: a verdict is about updating
    # something. With no vendor decide falls back to two shared words, and
    # "Any issues reported by Reddit users this week?" was "Safe to update"
    # over a booking-plugin release (live, 2026-11-21). A live source that
    # found the product by name (an OSV package) has named it.
    live = results.get("live") or {}
    if live.get("answer_only") or not (g.vendor_names or live.get("resolved")):
        results["decision"] = None
    # Same with web search off: "Which is more stable, Teams or Zoom?" read
    # "Patch now: 5 advisories ... I cannot find that information" (sweep,
    # 2026-11-22). A comparison or how-to has no patch verdict either way.
    elif live_kind is None:
        k = live_sources.kind(query, g.vendor_names)
        if k not in (None, "package_safety") and live_sources.answer_only(k, query):
            results["decision"] = None
            results["verdictless_kind"] = k
    # Two products and how they sit together ("Docker on macOS") is its own
    # question: neither product's release lookup answers it, only a document
    # that names both does.
    if (results["decision"] is None and len(g.vendor_names) >= 2
            and (live_kind or results.get("verdictless_kind")) == "compat"):
        results["compat"] = _compat_scope(results, g.vendor_names)
    # GR-2 fires only when the local lake was ABSENT on a *healthy* fetch: the
    # documents came back and none was about the asked product. A degraded
    # fetch is the rewrite-retry case, not a web-search case, and a verdict that
    # already decided is left alone. One hop, out of the eval harness entirely.
    if (web_fallback and state.evidence is graph.Evidence.ABSENT and not degraded):
        t0 = time.time()
        import websearch
        tr = results.get("temporal")
        web_docs, meta = timed("Web fallback", lambda: websearch.fallback(
            websearch.fallback_query(query, getattr(tr, "window", None), bool(g.vendor_names)),
            limit=limit), ([], {"used": False, "n": 0}))
        results["web_fallback"] = meta
        # The web feeds the answer paragraph, never the verdict. A second gate
        # run over these docs used to replace the decision here, but decide has
        # no source class for "web", so it could only ever say
        # insufficient_evidence -- relabelled as coming from the web.
        results["web"] = (results.get("web") or []) + web_docs
        results["timing"]["web_fallback"] = round(time.time() - t0, 2)
    # "Is X down?" is answered only by documents that name X.
    if live_kind in ("down_now", "incident") and (results.get("live") or {}).get("answer_only"):
        results["web"] = live_sources.about_subject(query, results.get("web") or [])
    # A package OSV cleared is answered by OSV alone. Beside six search pages,
    # "no known advisories against requests 2.34.2" lost to a Stack Overflow
    # page on HTTPS: "not explicitly stated to be safe" (sweep 5, 2026-11-25).
    if live_kind == "package_safety" and results["live"]["answer_only"]:
        results["web"] = [d for d in results.get("web") or [] if d.get("host") == "osv.dev"]

    # Retry new terms: a healthy fetch with no evidence gets one more run on
    # the rewriter's terms. Adopted only if that run finds evidence.
    results["retry"] = None
    rq = results["rewritten_query"]
    if (checks["retry_terms"] and state.evidence is graph.Evidence.ABSENT
            and not degraded and rq and rq.strip().lower() != query.strip().lower()):
        again = run_pipeline(rq, show_steps=False, limit=limit, yesno_on=yesno_on,
                             unclear_as_no=unclear_as_no, survey_on=survey_on,
                             source=source, checks={**checks, "retry_terms": False},
                             nested=True)
        found = (again.get("decision") or {}).get("evidence_class") not in (
            None, graph.Evidence.ABSENT.value)
        results["retry"] = {"query": rq, "adopted": found}
        if found:
            again["original_query"] = query
            again["retry"] = results["retry"]
            return again

    return results


def _compat_scope(results: dict, names: list) -> dict:
    """Narrow the feed pools to documents naming two or more of `names`, and
    report {products, latest: {name: release row}, both: documents kept}.

    A row's own product counts as a mention, so a Docker release whose notes
    say "macOS" stays. `latest` is read before the cut: each product's newest
    release is context for the reader, not evidence of compatibility.
    ponytail: catalog names only, so "Mac" for macOS is missed; add
    grounding's aliases if a real question shows it.
    """
    pats = [re.compile(rf"(?<![\w-]){re.escape(n)}(?![\w-])", re.I) for n in names]

    def both(d: dict) -> bool:
        text = " ".join(str(v) for v in d.values() if isinstance(v, str))
        return sum(bool(p.search(text)) for p in pats) >= 2

    latest = {}
    for n in names:
        row = _latest_release([r for r in results.get("releases") or []
                               if str(r.get("product") or "").strip().lower() == n], "")
        if row:
            latest[n] = row
    for pool in ("community", "releases", "cve"):
        results[pool] = [d for d in results.get(pool) or [] if both(d)]
    return {"products": list(names), "latest": latest,
            "both": sum(len(results[k]) for k in ("community", "releases", "cve")),
            # Release notes and advisories only: what a headline may stand on.
            "verified": len(results["releases"]) + len(results["cve"])}


def _step_ms(state) -> Dict[str, int]:
    """{graph node: milliseconds}, summed over retries -- the diagram's timings."""
    out: Dict[str, int] = {}
    for s in state.trace:
        out[s.node] = out.get(s.node, 0) + s.dur_ms
    return out


def _on_subject(rows: list, vendors, strict: bool = True) -> list:
    """Drop advisories whose own text is about other software (see
    `vendor.advisory_names_vendor`); release records pass untouched.

    An advisory listed must also pass the verdict's own subject rule
    (`decide._about`): the list said "8 advisory record(s) apply" to Windows
    -- SumatraPDF "for Windows", "the Windows port of wolfSSHd", CrowdStrike's
    "Falcon sensor for Windows" -- under a verdict that had rejected all of
    them (sweep, 2026-11-23)."""
    def about(r, name):
        # Release-feed rows carry `notes`; NVD rows carry `text`/`detail`/`title`.
        text = str(r.get("notes") or r.get("versionReleaseNotes") or r.get("text")
                   or r.get("detail") or r.get("title") or "")
        doc = {"doc_id": "-", "source": "nvd", "text": text}
        exclude = [x.lower() for x in decide.KB.get(name, {}).get("not_this_product", ())]
        return decide._about(doc, decide._vendor_tokens([name]), set(), exclude, vendors=[name])
    return [r for r in rows if vendor.classify_record(r) != "advisory"
            or any(vendor.advisory_names_vendor(r, v.name) and (not strict or about(r, v.name))
                   for v in vendors)]


def run_fast(query: str, limit: int = 5, source: str = "agent") -> Optional[dict]:
    """GR-1 fast path: a single-product version/date lookup, answered from one
    release-feed fetch. No rewriter, no community or CVE feed, no model.

    Returns None whenever the question needs the full pipeline -- grounding
    names no product or several, the feed has no shipped release to read, or
    the graph does not reach `answer` -- so the caller escalates instead of
    this path guessing. The advisory rows /api/v/ returns in the same response
    still go to `decide.gate`, so a live advisory is not hidden by going fast.
    """
    query = _guard_start(query)
    t0 = time.time()
    g = ground(query)
    t_ground = round(time.time() - t0, 2)
    if len(g.vendor_names) != 1 or vendor.makers_only(g.vendors, query):
        return None
    t0 = time.time()
    errors = _reset_fetch_errors()
    db = get_store()
    if source == "store" and db is not None:
        fetch = lambda q, limit=5, **kw: db.search(q, pool="release", limit=limit)  # noqa: E731
    else:
        fetch = caching_fetch(None if source == "lake" else db, "release",
                              fetch_release_notes, lambda: len(errors))
    rows = fetch(g.vendor_names[0], limit=max(limit * 10, 50)) or []
    # The same two screens as the full pipeline's step 4b. Only the first ran
    # here, so every CVE for a package that shares the name reached the gate:
    # "Latest Django release notes" said Patch now on django-docutils and
    # django-filer, "Did rust v1.92.0 ship?" on falcon-rust (sweep, 2026-11-21).
    rows = _on_subject(vendor.filter_by_vendor(rows, g.vendors), g.vendors)
    shipped = [r for r in rows if not r.get("is_cve") and vendor.is_release_record(r)]
    advisories = [r for r in rows if r not in shipped]
    shipped = _drop_prerelease(shipped)
    if _latest_release(shipped, query) is None:
        return None
    t_fetch = round(time.time() - t0, 2)
    t0 = time.time()
    results = {"source": source, "original_query": query, "grounded_query": g.rewritten,
               "grounding": g, "temporal": g.temporal, "rewrite": None, "rewritten_query": "",
               "community": [], "cve": [], "errors": errors, "screened": [],
               "releases": sorted(shipped, key=lambda r: monitor.version_key(r.get("version")),
                                  reverse=True)[:limit],
               "decision_advisories": advisories, "advisories_excluded": len(advisories),
               "timing": {"temporal": t_ground, "releases": t_fetch}, "web_fallback": None}
    pool = _decide_pool(results)
    state = graph.fast_run(query, retrieve=lambda q: (pool, bool(errors) and not rows),
                           gate=decide.gate(g.vendor_names))
    _log_handoffs(state)
    if state.trace[-1].node != "answer":
        return None
    results["decision"] = (decide.Decision.from_dict(state.payload).as_dict()
                           | {"evidence_class": state.evidence.value,
                              "path": [st.node for st in state.trace], "step_ms": _step_ms(state),
                              "pool_size": len(pool), "shown": len(results["releases"]),
                              "citable_kinds": sorted(g.citable_kinds)})
    results["route"] = {"mode": "fast", "why": graph.route_query(query)[1]}
    results["timing"]["decision"] = round(time.time() - t0, 2)
    return results

_CITE = re.compile(r"\s*\[[^\]]*\]")

# The single-agent *template* answer (EvaluatorAgent's assembled dump, used
# when no prose model is reachable, arm `single_agent_template`) leads with a
# metadata block -- Query/Verified/Confidence/Retrieved -- then the answer
# under an "✅ ANSWER (synthesized by ...):" label. Without stripping it,
# split_summary returned the echoed "Query: ..." line as the headline, so the
# compact compare column showed the question back instead of the answer.
_TMPL_META = re.compile(r"^\s*(?:Query|Verified|Confidence|Retrieved)\s*:", re.I)


def _strip_template_header(text: str) -> str:
    """Drop the template dump's metadata header so its answer is the headline.

    No-op on prose answers (they do not open with the metadata block), so the
    multi-agent and prose single-agent paths are unaffected. The no-model case
    keeps its own first content line ("⚠️ NO ANSWER — no local model reachable
    …"), which is the honest headline there.
    """
    lines = (text or "").splitlines()
    if not (lines and _TMPL_META.match(lines[0])):
        return text
    out, in_meta = [], True
    for ln in lines:
        if in_meta and (_TMPL_META.match(ln) or not ln.strip()):
            continue
        in_meta = False
        if "synthesized by" in ln.lower() and ln.rstrip().endswith(":"):
            continue  # the "✅ ANSWER (synthesized by …):" label, not the answer
        out.append(ln)
    return "\n".join(out).strip() or text


def _one_line(text: str) -> str:
    """The first sentence of a presented answer, citations stripped.

    The sentence split is `answer_agent._one_sentence`, not "cut at the first
    period": the presenter now quotes the thread's top-voted comment, and the
    commenter's own full stop is inside the quotation marks. Cutting there
    published half a quote -- `says \u201cI had a similar issue on a Windows 2019
    server.` -- with the closing quote and the citation gone.
    """
    raw = _strip_template_header(text or "")
    first, _items = answer_agent.split_summary(raw)
    if first and _forum_quote(first):
        alt = next((s for s in _sentences(" ".join(raw.split()))
                    if not _forum_quote(s) and not re.match(r"\d+[.)]\s", s)), "")
        return _CITE.sub("", alt).strip() or FORUM_ONLY
    plain = _CITE.sub("", raw).strip()
    head, _items = answer_agent.split_summary(plain)
    return head or answer_agent._one_sentence(plain) or "No answer could be composed."


# A Reddit comment is somebody's opinion, not the answer: "The top-voted Reddit
# answer to this question says “I had a similar issue on a Windows 2019
# server.”" sat in the headline slot, bigger than the verdict's reason.
FORUM_ONLY = ("The only direct answer is a Reddit comment, not a vendor source; "
              "it is quoted under Read more.")
_QUOTED = re.compile(r"“[^”]*”|\"[^\"]*\"")
_FORUM = re.compile(r"\breddit\b|(?<!\w)[ru]/\w|\btop[- ]voted\b|\bcomment(?:er)?s?\b|"
                    r"\bupvotes?\b|\bthread\b", re.I)


def _forum_quote(sentence: str) -> bool:
    """A sentence that is a quoted forum post plus a frame: a quotation, the
    sentence or its citation naming Reddit, and at most a dozen words outside
    the quotes ("The top-voted Reddit answer to this question says" is nine)."""
    s = (sentence or "").strip()
    if not (_QUOTED.search(s) and _FORUM.search(s)):
        return False
    return len(_QUOTED.sub(" ", _CITE.sub("", s)).split()) <= 12


def _answer_line(results: dict, text: str) -> str:
    """The headline sentence to show beneath the verdict, or "".

    `answer_agent.verdict_lead` puts the verdict at the front of the paragraph
    so the prose cannot contradict it, and `_decision_block` renders that same
    sentence directly above. Printing it again as the headline showed it twice
    -- and `st.success` painted "Patch now" green under a red badge. Strip the
    lead and keep the prose; when the lead was the whole paragraph there is
    nothing left the block above has not already said.
    """
    lead = answer_agent.verdict_lead(results.get("decision"))
    body = text[len(lead):] if lead and (text or "").startswith(lead) else (text or "")
    line = _one_line(body) if body.strip() else ""
    if line == FORUM_ONLY and results.get("decision"):
        line = ""  # the verdict's own reason leads instead (_tab_short)
    ex = results.get("extracted") or {}
    if ex.get("grounded"):
        line = (f"{ex['value']} — read by {ex['model'] or 'the model'} from "
                f"[{ex['doc']}] and checked against it. {line}").strip()
    return line


def render_answer(presented, *, key: str = "", lead: str = "") -> None:
    """The answer, then the findings, then the sources split by where they came from.

    One block, used by both arms, so the two columns cannot drift apart. The
    headline is the whole answer for a reader who wants one line; the numbered
    findings are for one who wants the specifics; the tabs are for one who
    arrived asking only what the community -- or only what the release notes --
    actually said, and who otherwise had to read all of it to find out.

    `lead` is a verdict sentence already shown above (see `_answer_line`); it is
    stripped from the headline so the answer does not say it twice.
    """
    head, items = answer_agent.split_summary(presented.text)
    head = (_one_line(presented.text) if _forum_quote(head)
            else _CITE.sub("", head) if head else presented.text)
    if lead and head.startswith(lead):
        head = head[len(lead):].strip()
    if head:
        st.success(head)

    if items:
        with st.expander(f"What was found ({len(items)})", expanded=True):
            for it in items:
                st.markdown(f"- {it}")

    groups = answer_agent.by_source(presented.evidence)
    if not groups:
        return
    names = [f"{n} ({len(v)})" for n, v in groups.items()]
    for tab, (_name, rows) in zip(st.tabs(names), groups.items()):
        with tab:
            for e in rows:
                st.markdown(f"**{e.title}**" + (f"  ·  _{e.date}_" if e.date else ""))
                if e.detail:
                    st.caption(e.detail)
                if e.url:
                    st.caption(e.url)


def _answer_caption(presented, n_cited: int, secs) -> str:
    """Who wrote the answer, and how much of the pool it rests on.

    Shared by the one-line view and the details view so they cannot disagree.
    The one-line view used to print "2 source(s)" and nothing else, which made
    a guardrail rejection -- the model's paragraph thrown away and rule-based
    prose shown in its place -- indistinguishable from a clean model answer.
    That is the one fact the default view most needs to carry.
    """
    who = (f"Presented by {presented.model}" if presented.mode == "llm"
           else f"Presented rule-based ({presented.note})")
    return f"{who} · {n_cited} of {len(presented.evidence)} source(s) cited · {secs}s"


_VERDICT_BOX = {
    "patch_urgently":       ("🔴", st.error),
    "hold":                 ("🟠", st.warning),
    "update_with_caveat":   ("🟡", st.warning),
    "safe":                 ("🟢", st.success),
    "insufficient_evidence": ("⚪", st.info),
}


def _decision_block(results: dict, *, details: bool) -> None:
    """The verdict, and the obligations it was allowed to stand on.

    The sentence is `decide.render`, so the line here is the same string the
    `marag_decide` arm is scored on. The obligations are shown because the
    verdict without them is just another unexplained one-liner: what makes
    this output type different from the paragraph below it is that every
    clause behind it was checked against a named document.
    """
    dec = results.get("decision")
    if not dec:
        return
    pool = _decide_pool(results)
    icon, box = _VERDICT_BOX[dec["verdict"]]
    box(f"{icon} {decide.render(decide.Decision.from_dict(dec), pool)}")
    if not details:
        return
    set_aside = dec["shown"] - dec["pool_size"]
    st.caption(f"Evidence `{dec['evidence_class']}` · confidence "
               f"{dec['confidence']:.2f} · stopped on `{dec['stop_reason']}` · "
               f"path " + " → ".join(dec["path"]) +
               f" · decided model-free over {dec['pool_size']} of the "
               f"{dec['shown']} document(s) shown"
               + (f", {set_aside} not citable for this question (kinds: "
                  + ", ".join(f"`{k}`" for k in dec["citable_kinds"]) + ")"
                  if set_aside else ""))
    with st.expander("Which obligations this verdict had to meet"):
        for name, met in dec["obligations"].items():
            st.markdown(("- ✅ " if met else "- ⬜ ") + f"`{name}`")
        by_id = {d["doc_id"]: d for d in pool}
        used = [by_id[i] for i in dec["evidence_doc_ids"] if i in by_id]
        if used:
            st.markdown("**Documents the rule used**")
            for d in used:
                st.markdown(f"- {d['title'][:100]}  ·  `{d['source']}`")
        if dec["probes_wanted"]:
            st.caption("Evidence a prober would go looking for next: "
                       + ", ".join(f"`{p}`" for p in dec["probes_wanted"]))


def _n_shipped(rows) -> int:
    """How many of the release-feed rows are versions that actually shipped."""
    return sum(1 for r in (rows or []) if vendor.is_release_record(r))


def _xai_panel(trace) -> str:
    """The reasoning trace as markdown: why each source, then claim by claim.

    The expander under the answer used to list the evidence and stop there,
    which answers "what was cited" but not the two questions a reader actually
    asks -- why did it look at *that* thread, and which sentence rests on it.
    Both are already in the trace; this only formats them.

    Markdown rather than st.* calls so it can be tested without a Streamlit
    runtime, the same reason `_agent_table` returns a string.
    """
    out = ["**Why these sources**", ""]
    for s in trace.sources:
        link = f" · [open source]({s['url']})" if s["url"] else ""
        used = "cited" if s["used"] else "retrieved, not cited"
        out.append(f"- **[{s['label']}]** {s['title']}{link}")
        out.append(f"  - {s['why_retrieved']} — *{used}*")
    if not trace.sources:
        out.append("- nothing was retrieved for this question")

    out += ["", "**Claim by claim**", ""]
    for s in trace.sentences:
        cites = ", ".join(f"[{c}]" for c in s["cites"])
        if s["grounded"]:
            out.append(f"- {s['text']}\n  - {cites or 'no version or date stated'}")
        else:
            # Reached only when the guardrail let the text through, i.e. the
            # facts check out but the sentence carries no label of its own.
            out.append(f"- {s['text']}\n  - ⚠️ states {', '.join(s['facts'])} "
                       f"without citing a source")

    if trace.violations:
        out += ["", "**Guardrail**", ""] + [f"- ⚠️ {v}" for v in trace.violations]
    return "\n".join(out)


def _presenter_caption(configured: str, presented=None) -> str:
    """The sidebar's presenter line, before a run and after one.

    A string and not an `st.caption` call for the same reason `_agent_table`
    and `_xai_panel` are: it is the part worth testing, and a Streamlit runtime
    is not needed to test it.

    Before a run there is nothing to report but intent, and stating it is the
    honest version -- claiming a model the run has not reached yet is what the
    probe was there to avoid, at the cost of blocking the page on it.
    """
    if presented is None:
        if configured:
            return f"Presenter model: `{configured}` — configured."
        return ("Presenter model: chosen when you ask — the cheapest reachable "
                "one, or rule-based prose if none answers.")
    if presented.mode == "llm":
        how = "configured" if configured else "selected as the cheapest reachable"
        return f"Presenter model: `{presented.model}` — {how}."
    return ("Presenter model: none used — cited paragraph composed rule-based "
            f"({presented.note}).")


def _agent_table(results=None, presented=None, view: str = "detailed") -> str:
    """The sidebar's agent roster, reporting what each agent actually did.

    Two views over one pipeline, which is not restructured either way.

    "paper" is the architecture the paper and the RISE deck describe, and the
    one multiagent_rag_v3.py implements: an Orchestrator that plans and
    retries, a Query Rewriter, a Retriever, an Evaluator. This page grew a
    different decomposition -- it split the Retriever into one agent per feed
    and promoted the two pre-search grounding steps to agents of their own --
    so a viewer holding the slides counted seven rows against four and had to
    work out which was wrong. Neither was; they were the same pipeline named
    twice. The folding is stated in the caption rather than hidden, and the
    Answer Presenter stays on its own row in both: it is outside the deck's
    four, and dropping the line that says whether a model or a rule wrote the
    answer would mislead about the thing this app is most careful about.

    "detailed" is the per-step view, and stays the default here so a caller
    that does not ask gets the fuller report.

    It used to be a static table: "Query Rewriter | Llama 3.1" whether or not
    a model was reachable, "CVE Security | Live API" whether or not the feed
    answered. On Streamlit Community Cloud no Ollama is reachable, so the
    rewriter row was wrong on every run there, and a timed-out feed still
    advertised itself as live.

    The sidebar renders before the pipeline does, so this is written into a
    placeholder twice: an idle roster first, then the real one once the run
    has finished and every status is known.
    """
    def row(name, status):
        return f"| {name} | {status} |"

    head = ["| Agent | Status |", "|-------|--------|"]
    paper = view == "paper"
    if results is None:
        idle = ([row("Orchestrator", "Plans and retries"),
                 row("Query Rewriter", "User words → search words"),
                 row("Retriever", "Vendor-scoped, 3 feeds"),
                 row("Evaluator", "Scores evidence")]
                if paper else
                [row("Temporal Grounder", "Rule-based"),
                 row("Vendor & Intent", "Catalog + cues"),
                 row("Query Rewriter", "Llama 3.1 / rule"),
                 row("Community", "Live API"),
                 row("Release Notes", "Live API"),
                 row("Security", "Live API")])
        return "\n".join(head + idle + [
            row("Answer Presenter", "LLM / rule-based"),
            "", "*Idle — statuses fill in after a run.*"])

    down = {e["agent"] for e in (results.get("errors") or [])}

    tr = results.get("temporal")
    temporal_status = "Grounded" if (tr is not None and tr.changed) else "Nothing to ground"

    gq = results.get("grounding")
    if gq is None:
        vendor_status = "—"
    elif gq.vendors:
        intent = gq.intent.label if (gq.intent and gq.intent.confident) else "no intent"
        vendor_status = f"{', '.join(gq.vendor_names)} · {intent}"
    else:
        vendor_status = "no product matched"

    rw = results.get("rewrite")
    if rw is None:
        rewriter_status = "Not run"
    elif rw.mode == "llm":
        rewriter_status = rw.model
    else:
        rewriter_status = "Rule-based (fallback)"

    def feed(agent, rows, extra=""):
        if agent in down:
            return "⚠️ Unreachable"
        return f"{len(rows)} doc(s){extra}"

    rel = results.get("releases") or []
    shipped = _n_shipped(rel)
    rel_extra = f" · {len(rel) - shipped} advisory" if len(rel) > shipped else ""
    if results.get("mislabelled_dropped"):
        rel_extra += f" · {results['mislabelled_dropped']} mislabelled advisory dropped"
    dropped = results.get("cve_dropped") or 0

    if presented is None:
        presenter_status = "Not run"
    elif presented.mode == "llm":
        presenter_status = presented.model
    else:
        presenter_status = "Rule-based"

    community_row = feed("Community", results.get("community") or [])
    release_row = feed("Release Notes",
                       [r for r in rel if vendor.is_release_record(r)], rel_extra)
    security_row = feed("CVE", results.get("cve") or [],
                        f" · {dropped} off-topic dropped" if dropped else "")

    if not paper:
        return "\n".join(head + [
            row("Temporal Grounder", temporal_status),
            row("Vendor & Intent", vendor_status),
            row("Query Rewriter", rewriter_status),
            row("Community", community_row),
            row("Release Notes", release_row),
            row("Security", security_row),
            row("Answer Presenter", presenter_status),
        ])

    # One row per agent in the deck, each reporting the same facts the
    # per-step rows carry -- folded, never softened. A feed that did not
    # answer is still named as down here, because "3 feeds" over two live
    # ones would overstate the pool the answer rests on.
    feeds_down = sorted(down & {"Community", "Release Notes", "CVE"})
    n_docs = sum(len(results.get(k) or []) for k in ("community", "releases", "cve"))
    retriever_status = f"{n_docs} doc(s) · {3 - len(feeds_down)}/3 feeds"
    if feeds_down:
        retriever_status += f" · ⚠️ {', '.join(feeds_down)} unreachable"

    phrasings = results.get("fetch_phrasings") or []
    orchestrator_status = (f"{len(phrasings)} phrasing(s) · "
                           f"{results.get('source', 'agent')} source")

    # The rewriter row carries the two steps folded into it, so the grounding
    # that happened before the rewrite is still visible in this view.
    rewriter_paper = f"{rewriter_status} · {temporal_status.lower()} · {vendor_status}"

    ev = results.get("evaluation") or {}
    if ev:
        evaluator_status = (f"quality {ev.get('quality', 0)} · "
                            f"{ev.get('signal', '—')} signal")
    else:
        evaluator_status = "Not run"

    return "\n".join(head + [
        row("Orchestrator", orchestrator_status),
        row("Query Rewriter", rewriter_paper),
        row("Retriever", retriever_status),
        row("Evaluator", evaluator_status),
        row("Answer Presenter", presenter_status),
    ])


# ── DECISION CONSOLE VIEW (Dr. Berhe's two-column / tabbed layout) ─────────
#
# One clean input and an "Ask" button, a left column of five tabs, and a right
# column that is a live system console. Everything here reuses run_pipeline and
# the render helpers above -- it is a presentation shell over the same engine
# the classic modes and the measured arm use, not a second pipeline.

_VERDICT_BADGE = {
    "patch_urgently":        ("🔴", "Patch urgently"),
    "hold":                  ("🟡", "Hold"),
    "update_with_caveat":    ("🟡", "Update, with a caveat"),
    "safe":                  ("🟢", "Safe to update"),
    "insufficient_evidence": ("⚪", "Not enough evidence"),
}
_POOL_TIER = {"releases": "Release Notes", "cve": "CISA KEV / NVD",
              "decision_advisories": "CISA KEV / NVD",
              "community": "Reddit / Forums", "web": "Web search"}


def _console_log(query: str, results: dict, route: dict) -> str:
    """The right-column console: one line per orchestration stage."""
    g = results.get("grounding")
    dec = results.get("decision") or {}
    kinds = ", ".join(sorted(getattr(g, "citable_kinds", []) or [])) or "—"
    vendors = ", ".join(getattr(g, "vendor_names", []) or []) or "none"
    L = [f'$ ask "{query}"',
         f"[INTENT]  asks={graph.asks(query)}  citable={kinds}  vendors={vendors}"
         + (f"  (did you mean {results['suggestion']}?)" if results.get("suggestion") else ""),
         f"[ROUTING] {route['mode'].upper():4} — {route['why']}"]
    for pool, label in (("releases", "Release"), ("cve", "Advisory"),
                        ("community", "Community")):
        L.append(f"[FETCH]   {label:<9} {len(results.get(pool) or []):>2} docs")
    wf = results.get("web_fallback")
    if results.get("web_enabled") is False:
        L.append(f"[FETCH]   {'Web':<9}  — GR-2 off (MARAG_WEB_FALLBACK=1 enables)")
    if wf is not None:
        tag = "fired" if wf["used"] else "no backend (pip install ddgs)"
        L.append(f"[FETCH]   {'Web':<9} {wf['n']:>2} docs  (GR-2 {tag})")
    gate = dec.get("evidence_class", "absent")
    L.append(f"[GATE]    evidence={gate}  pool={dec.get('pool_size', 0)}"
             + (f"  via={dec['source']}" if dec.get("source") else ""))
    if dec.get("path"):
        L.append(f"[GATE]    path: {' → '.join(dec['path'])}")
    if dec:
        L.append(f"[VERDICT] {dec.get('verdict', '—')}  "
                 f"cites={dec.get('evidence_doc_ids', [])}  conf={dec.get('confidence', 0)}")
    else:
        L.append("[VERDICT] abstain — insufficient evidence")
    timing = results.get("timing") or {}
    if timing:
        L.append("[TIMING]  " + "  ".join(f"{k}={v}s" for k, v in timing.items())
                 + f"  total={sum(timing.values()):.1f}s")
    return "\n".join(L)


_CVE_ID = re.compile(r"CVE-\d{4}-\d{4,}", re.I)


def _latest_release(rows: list, query: str, today=None) -> Optional[dict]:
    """The release row a version/date question is asking about, or None.

    A version named in the question picks that row ("When was 26.11.0
    released?"), or the newest of its line for a shorter form ("26.11" ->
    26.11.x); otherwise it is the highest shipped version -- the same
    (version, date) order as monitor.shipped, so a backfilled older build or a
    scheduled future row is never "the latest". Advisory rows are skipped:
    their version is an affected-version string.

    A named version with no matching row is None, never the newest release:
    "Did rust-lang rust v1.92.0 ship?" was answered "rust v1.100.0" (live,
    2026-11-21) because 1.92.0 was not among the rows fetched. None sends the
    fast path on to the full pipeline and leaves the Short Answer to the verdict.
    """
    today = today or datetime.now().date()
    shipped = [r for r in rows if not r.get("is_cve") and vendor.is_release_record(r)
               and (d := monitor.parse_ymd(r.get("date"))) and d <= today]
    # decide's own reader: the app's pattern read "v1.92.0" as "92.0", so a
    # named version with a "v" never matched its row (sweep 7, 2026-12-01).
    named = set(extract_versions(query or "", multipart_only=True))
    if named:
        ver = lambda r: str(r.get("version") or "").lstrip("vV")  # noqa: E731
        shipped = [r for r in shipped
                   if any(ver(r) == n or ver(r).startswith(n + ".") for n in named)]
    pool = shipped
    if not pool:
        return None
    return max(pool, key=lambda r: (monitor.version_key(r.get("version")),
                                    monitor.parse_ymd(r.get("date"))))


def _missing_version_note(results: dict, query: str) -> str:
    """"None of the 3 rust release(s) retrieved is 1.92.0; they run from ..."
    when the question names a version of its one product and no retrieved
    release is that version, else "".

    The feed keeps about a month per product, so an older version is simply
    not there, and the answer never said so: "Did rust v1.92.0 ship?" got "The
    release notes for rust v1.99.1 do not mention rust v1.92.0", "Is npm 10.2.0
    safe to update?" got "The latest version of npm is 12.2.3" (sweep 7,
    2026-12-01). One product only: in "Is Django 5 compatible with Python
    3.9?" the 3.9 is Python's, and the rows are Django's. A live answer (EOL,
    support) reads its own source, not these rows.
    """
    names = list(getattr(results.get("grounding"), "vendor_names", None) or [])
    named = extract_versions(query or "", multipart_only=True)
    if len(names) != 1 or not named or (results.get("live") or {}).get("answer_only"):
        return ""
    rows = sorted((r for r in results.get("releases") or []
                   if str(r.get("product") or "").strip().lower() == names[0]
                   and not r.get("is_cve") and vendor.is_release_record(r)),
                  key=lambda r: monitor.version_key(r.get("version")))
    if not rows or _latest_release(rows, query) is not None:
        return ""
    day = lambda r: monitor.parse_ymd(r.get("date")) or "undated"  # noqa: E731
    lo, hi = rows[0], rows[-1]
    span = (f"it is {lo['version']} ({day(lo)})" if len(rows) == 1 else
            f"they run from {lo['version']} ({day(lo)}) to {hi['version']} ({day(hi)})")
    return (f"None of the {len(rows)} {lo['product']} release(s) retrieved is "
            f"{named[0]}; {span}.")


# A question that asks for a fact -- "what bugs were fixed", "which versions" --
# is answered with the fact. Leading with the verdict answered "What bugs were
# fixed in Chrome recently?" with "🔴 Patch urgently" and named no bug.
_NEWEST = re.compile(r"\b(?:latest|newest|most recent|last|new)\b", re.I)
_ASKS_WHAT = re.compile(r"^\s*(?:what|which|list|show|tell me|how many|summari[sz]e)\b", re.I)


def _nvd_days(query: str, temporal) -> int:
    """How many days back the live NVD search reaches for this question.

    A window narrows it: "Any critical Linux updates today?" wants today's
    advisories. "Right now" does not: "Is it safe to update Firefox
    right now?" resolved to a one-day window, so NVD was asked for 1 day, the
    10-17 Nov Firefox CVEs were never fetched, and the verdict came back
    `safe` while "Is it safe to update Firefox?" said `patch_urgently`
    (sweep, 2026-11-21). An advisory filed last week is still open now.
    So the present-tense words ("right now", "currently", "at the moment")
    leave the default lookback alone; "today" is a date and still narrows it.
    """
    if not temporal.window or all(_PRESENT_TENSE.search(t) for t, _ in temporal.terms):
        return 90
    return (_clock().date() - temporal.window[0]).days + 1





def _present_answer(query: str, results: dict, **kw):
    """`present_answer`, with the Short Answer's headline release attached first,
    so the Long Answer is shown it and checked against it (guardrail `latest`)."""
    if results.get("makers"):
        return _no_product_answer(results)
    # A live answer-only question (outage, EOL, how-to) is answered from its
    # live source, not the release feed, so no feed version is held over it.
    if (graph.asks(query) in ("version", "date")
            and not (results.get("live") or {}).get("answer_only")):
        results["headline"] = _headline_release(results, query)
    presented = present_answer(query, results, **kw)
    _guard_finish(results)
    note = _missing_version_note(results, query)
    if note:
        # After the verdict lead, which present_answer keeps first.
        lead = answer_agent.verdict_lead(results.get("decision"))
        text = presented.text
        if lead and text.startswith(lead):
            presented.text = f"{lead} {note} {text[len(lead):].lstrip()}".strip()
        else:
            presented.text = f"{note} {text}".strip()
    return presented


def _headline_release(results: dict, query: str) -> Optional[dict]:
    """The release a version/date question is answered with: the newest one of
    the *asked* product, or None.

    `_latest_release` over the whole pool answered "Latest Nodej.s version?"
    with linux v7.38.0 (live, 2026-11-12): the typo grounded to no product, so
    nothing scoped the pool, and the newest release of anything won the
    headline over a gate that had abstained. Here no product means no
    headline, and only rows whose product is a grounded one are candidates --
    exact, unlike `vendor.filter_by_vendor`, which keeps rows with no product.
    """
    g = results.get("grounding")
    wanted = set(getattr(g, "vendor_names", None) or [])
    if not wanted:
        return None
    rows = [r for r in results.get("releases") or []
            if str(r.get("product") or "").strip().lower() in wanted]
    best = _latest_release(rows, query)
    # The feed tags every Chromium build "patch", so its highest version is a
    # beta/dev tag: v159.0.8147 was shown while stable was 157.0.8103.79
    # (live, 2026-11-19). A question naming a version keeps that row.
    if not extract_versions(query or "", multipart_only=True):
        for name in wanted & _STABLE_CHANNEL.keys():
            stable = _stable_release(name, int(time.time() // 3600))
            if stable:
                return stable
        return _verify_fresh((best and _fresher(best)) or best, query)
    return best


def _chrome_stable(j) -> Tuple[str, str]:
    r = j["releases"][0]
    return r["version"], r["serving"]["startTime"][:10]


def _firefox_stable(j) -> Tuple[str, str]:
    # "major" and "stability" are the release channel; esr and dev are not.
    # The feed had 160.0.0 while 160.0.1 had shipped (live, 2026-11-19).
    r = max((r for r in j["releases"].values() if r["category"] in ("major", "stability")),
            key=lambda r: monitor.version_key(r["version"]))
    return r["version"], r["date"]


def _edge_stable(j) -> Tuple[str, str]:
    # The feed has no Edge rows at all, so without this there is no headline.
    p = next(p for p in j if p["Product"] == "Stable")
    r = next(r for r in p["Releases"] if r["Platform"] == "Windows")
    return r["ProductVersion"], r["PublishedTime"][:10]


# Vendors whose release feed mixes channels or lags, mapped to the vendor's own
# stable-channel API: (url, product, source label, parser -> (version, ISO date)).
_STABLE_CHANNEL = {
    "chrome": ("https://versionhistory.googleapis.com/v1/chrome/platforms/win/"
               "channels/stable/versions/all/releases?pageSize=1",
               "Chrome", "stable channel (Google version history)", _chrome_stable),
    "firefox": ("https://product-details.mozilla.org/1.0/firefox.json",
                "Firefox", "release channel (Mozilla product-details)", _firefox_stable),
    "edge": ("https://edgeupdates.microsoft.com/api/products",
             "Edge", "stable channel (Microsoft Edge updates)", _edge_stable),
}


@lru_cache(maxsize=16)
def _stable_release(name: str, _hour: int) -> Optional[dict]:
    """Current stable release of `name`, or None if the API can't be read.
    `_hour` keys the cache so the answer refreshes hourly."""
    url, product, source, parse = _STABLE_CHANNEL[name]
    try:
        version, day = parse(requests.get(url, timeout=5).json())
    except Exception:
        return None
    return {"product": product, "version": version, "channel": "stable", "source": source,
            "date": day.replace("-", ""), "is_cve": False,
            # The API the version was read from, so View source opens the data itself.
            "url": url}


@lru_cache(maxsize=64)
def _eol_latest(slug: str, _hour: int) -> Tuple[str, str]:
    """(version, ISO date) of the newest release endoflife.date lists for
    `slug`. Raises when it can't be read, so a failure is not cached."""
    cycles = requests.get(f"https://endoflife.date/api/{slug}.json", timeout=5).json()
    c = max((c for c in cycles if c.get("latest") and c.get("latestReleaseDate")),
            key=lambda c: monitor.version_key(c["latest"]))
    return str(c["latest"]), str(c["latestReleaseDate"])


def _fresher(best: dict) -> Optional[dict]:
    """A newer release of `best`'s product than the feed has, or None.

    The feed lags: on 2026-12-08 its newest stable Node.js row was v26.13.1
    (10 Nov) while v26.14.0 had shipped on 30 Nov, and the headline, the
    paragraph and the `stale_version` check all took the feed's word for
    "latest". endoflife.date tracks the newest release per product, so it is
    the second opinion: a higher version there, dated after the feed's row and
    not in the future, is the headline, and its source line says what the feed
    still lists. Unreachable, or a product it does not list: the feed stands.
    """
    import live_sources
    name = str(best.get("product") or "").strip().lower()
    slug = live_sources.EOL_ALIASES.get(name, name)
    try:
        if slug not in live_sources._eol_slugs():
            return None
        version, day = _eol_latest(slug, int(time.time() // 3600))
    except Exception:
        return None
    seen, newer = monitor.parse_ymd(best.get("date")), monitor.parse_ymd(day.replace("-", ""))
    # ponytail: version order plus a later date is the whole sanity check; a
    # product numbered differently on the two sites needs a per-product parser
    # in _STABLE_CHANNEL instead.
    if not (seen and newer and seen < newer <= _clock().date()
            and monitor.version_key(version) > monitor.version_key(best.get("version"))):
        return None
    behind = f"the release feed still lists v{best.get('version')}"
    return {"product": best.get("product"), "version": version, "channel": "stable",
            "source": f"endoflife.date ({behind})", "date": day.replace("-", ""),
            "is_cve": False, "notes": f"Newest release per endoflife.date; {behind}.",
            "url": f"https://endoflife.date/{slug}"}


# Goal: a version headline for a "latest" question, or one read off a row
# older than FRESH_DAYS, is confirmed against the live web before it is shown.
_LATEST_CUE = re.compile(r"\b(?:latest|current|newest|most recent|up[- ]to[- ]date)\b", re.I)
FRESH_DAYS = int(os.environ.get("MARAG_FRESH_DAYS", "14"))
# A whole version token: "26.15.0" counts, "27.0.0-alpha.0" and "3.15.0a2" do not.
_WEB_VER = re.compile(r"(?<![\w.])v?(\d+(?:\.\d+){2,3})([\w+-]*)")


@lru_cache(maxsize=64)
def _web_latest(product: str, _hour: int) -> Tuple[str, int]:
    """(version, hits): the highest x.y.z release of `product` that at least two
    DuckDuckGo results name, or ("", 0). Raises when the search fails, so a
    failure is not cached for the hour.
    ponytail: agreement of two snippets is the whole check, and x.y versions
    ("Ubuntu 26.04") are not read; a per-product parser if one needs them."""
    import websearch
    from collections import Counter
    hits, err = websearch.search(f"{product} latest version", 8)
    if err:
        raise RuntimeError(err)
    seen: Counter = Counter()
    for h in hits:
        text = f"{h.get('title') or ''} {h.get('body') or h.get('snippet') or ''}"
        if product.lower() not in text.lower():
            continue
        seen.update({m.group(1) for m in _WEB_VER.finditer(text) if not m.group(2)})
    agreed = [v for v, n in seen.items() if n >= 2]
    if not agreed:
        return "", 0
    best = max(agreed, key=monitor.version_key)
    return best, seen[best]


def _verify_fresh(best: Optional[dict], query: str) -> Optional[dict]:
    """Guardrail for the freshness goal: `best`, or the newer release the web
    agrees on. Runs when the question asks for the latest version or `best` is
    older than FRESH_DAYS. The web only ever raises the headline, by at most
    one major version, and a failed search leaves `best` as it was. The
    answer's own check (`guardrail.check(latest=...)`) then holds the model's
    paragraph to this version, and retries or falls back when it names another.
    """
    if not best:
        return best
    day = monitor.parse_ymd(best.get("date"))
    old = day is not None and (_clock().date() - day).days > FRESH_DAYS
    if not (_LATEST_CUE.search(query or "") or old):
        return best
    name = str(best.get("product") or "").strip()
    have = str(best.get("version") or "")
    try:
        version, n = _web_latest(name.lower(), int(time.time() // 3600))
    except Exception as e:  # noqa: BLE001 -- the check is advisory, never the answer
        layers.log("tool", "freshness_check", "skip", product=name, error=str(e)[:80])
        return best
    major = lambda v: monitor.version_key(v)[:1]  # noqa: E731
    newer = (version and monitor.version_key(version) > monitor.version_key(have)
             and major(version) <= tuple(x + 1 for x in major(have)))
    layers.log("tool", "freshness_check", "block" if newer else "pass",
               product=name, headline=have, web=version, hits=n)
    if not newer:
        return best
    behind = f"{best.get('source') or 'the release feed'} lists v{have}"
    return {"product": best.get("product"), "version": version, "channel": "stable",
            "source": f"web search, {n} results agree ({behind})", "date": "",
            "is_cve": False, "notes": f"Newest release per {n} web results; {behind}."}


def _no_product_note(results: dict) -> str:
    """What to say when a question named no product this system recognises."""
    makers = results.get("makers")
    if makers:
        examples = ", ".join(vendor.pretty(p) for ps in makers.values() for p in ps)
        return (f"{' and '.join(vendor.pretty(m) for m in makers)} "
                f"make{'s' if len(makers) == 1 else ''} many products, so I'm not giving "
                f"a version or a verdict. Which one: {examples}…?")
    q = results.get("original_query", "")
    name = results.get("suggestion")
    fixed = vendor.respell(q) if name else None
    out = "I couldn't tell which product you mean, so I'm not giving a version or a verdict."
    if name:
        out += f" Did you mean **{vendor.pretty(name)}**?"
        if fixed:
            out += f" Try asking: “{fixed}”"
    else:
        out += " Name the product, e.g. “Latest Node.js version?”."
    return out


def _no_product_answer(results: dict):
    """"Which product?" as the answer, for a version/date question naming no
    product or any question naming only a maker ("Microsoft"), or None.

    The headline already said so (`_tab_short`), but the answer was still
    composed from the unscoped pool and shown under Read more and in the
    source tables: "Latest Nodej.s version?" cited CVEs for rest, backdrop and
    hustoj (sweep, 2026-11-25). A live answer (EOL, outage, ...) is its own.
    """
    if results.get("makers"):
        return answer_agent.PresentedAnswer(text=_no_product_note(results), mode="rule-based",
                                            note="vendor named, no product; nothing searched")
    g = results.get("grounding")
    if (g is None or getattr(g, "vendors", None)
            or (results.get("live") or {}).get("answer_only")
            or graph.asks(results.get("original_query", "")) not in ("version", "date")):
        return None
    return answer_agent.PresentedAnswer(text=_no_product_note(results), mode="rule-based",
                                        note="no product recognised; nothing composed")


# The verdict in the words of the question. "Is it safe to update Firefox?"
# answered "Patch urgently" left the reader to work out that this means yes.
_STANCE_WORDS = {
    "patch_urgently":        "Yes, update now",
    "safe":                  "Yes, safe to update",
    "update_with_caveat":    "Yes, with a caveat",
    "hold":                  "Not yet, hold off",
    "insufficient_evidence": "Not enough evidence to say",
}


def _plain_verdict(verdict: str, query: str) -> str:
    """Icon and headline for a verdict; a yes/no only when the question was one."""
    icon, label = _VERDICT_BADGE.get(verdict, ("⚪", verdict))
    if graph.asks(query) == "stance":
        label = _STANCE_WORDS.get(verdict, label)
    return f"{icon} {label}"


def _md_escape(text: str) -> str:
    """A visitor's text as literal markdown: `![x](url)` in a question made
    every reader's browser fetch that url."""
    return re.sub(r"([\\`*_{}\[\]()<>#!|~$])", r"\\\1", text or "")


def _off_topic_note(query: str, live: bool = False) -> Optional[str]:
    """Why the console declines `query` before fetching anything, or None.

    `Grounding.needs_clarification` -- no product and no confident software
    intent -- was already computed and only ever printed as a warning above an
    answer drawn from an unscoped search. The console stops there instead.

    `live` (web search on): a question naming a package ecosystem ("npm",
    "pip", "package") that has a live type passes -- the catalog doesn't list
    PyPI/npm packages, so "Is requests 2.31.0 safe? (pip)" was declined. A
    live type alone isn't enough: "How do I bake bread?" reads as a how-to.
    """
    if not ground(query).needs_clarification:
        return None
    if live:
        import live_sources
        if live_sources.kind(query) and live_sources.has_package_cue(query):
            return None
    name = vendor.suggest(query)
    return ("This doesn't look like a question about a software update, so I "
            "haven't searched." + (f" Did you mean **{vendor.pretty(name)}**?" if name else
            " Name a product, e.g. “Is it safe to update Firefox?”"))


_NEEDS_LIVE = {"down_now": "whether a service is down", "incident": "what an outage was about",
               "eol": "whether a version is still supported",
               "news": "what's been happening recently", "general": "a general software question",
               "package_safety": "whether a package has known vulnerabilities"}


def _show_feed_tiles(results: dict) -> bool:
    """Whether the Latest release / Advisories / Community tiles belong under
    the answer. Not when a live source is the answer: the paragraph reads no
    feed row then (answer_agent.collect_evidence), and "Latest release
    v26288…" over a Zoom-vs-Teams comparison read as part of it (2026-11-21)."""
    return (bool(getattr(results.get("grounding"), "vendors", None))
            and not (results.get("live") or {}).get("answer_only")
            # Two products: one "Latest release" tile would be one of them.
            and not results.get("compat"))


def _needs_live_note(query: str, live: bool) -> Optional[str]:
    """Why the console declines an outage or end-of-life question when web
    search is off, or None. The feeds can't answer one, and without this the
    update pipeline gave "Is GitHub down?" a patch_urgently verdict from
    unrelated advisories. Comparisons and how-tos still go to the feeds."""
    if live:
        return None
    import live_sources
    g = ground(query)
    k = live_sources.kind(query, g.vendor_names)
    # A package is never in the feeds (kind() requires no catalog vendor), so
    # without OSV the verdict is the unscoped pool's: "Is the requests library
    # safe to use?" read "safe" off bun release notes (2026-11-28).
    if k not in _NEEDS_LIVE or (k != "package_safety" and not live_sources.answer_only(k, query)):
        return None
    # A news/general question naming no product is declined by the off-topic
    # gate even with web search on, so "turn it on" would be a false promise.
    if k in ("news", "general") and not g.vendors:
        return None
    return (f"This asks {_NEEDS_LIVE[k]}, which the release and advisory feeds "
            "can't answer, so I haven't searched.")


def _names_all(text: str, names: list) -> bool:
    """Whether `text` names every product in `names` (catalog names or their
    display spelling, whole words, any case)."""
    def named(n: str) -> bool:
        return any(re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", text or "", re.I)
                   for a in {n, vendor.pretty(n)})
    return all(named(n) for n in names)


def _compat_headline(line: str, cp: dict, presented=None) -> str:
    """The headline a compatibility answer may show, or "".

    Only a sentence that names both products, is not a quoted forum post, and
    cites a release note or advisory (and no community post) in the presented
    answer. "Does Docker work on macOS?" led live with a Reddit comment about
    someone's "unsloth" container (2026-12-06): one community post named both,
    the model quoted it, and it read as the answer. Counting release notes in
    the pool was not enough -- the quote could still lead beside one -- so the
    line is traced back to the sentence it came from and that sentence's
    citations. A line that cannot be traced is not shown."""
    if (not line or not cp.get("verified") or presented is None
            or _forum_quote(line) or not _names_all(line, cp["products"])):
        return ""
    kinds = {e.label: e.kind for e in presented.evidence or ()}
    want = " ".join(line.split()).rstrip(".!? ")
    for s in _sentences(" ".join(_strip_template_header(presented.text or "").split())):
        if " ".join(_CITE.sub("", s).split()).rstrip(".!? ") != want:
            continue
        cited = {kinds.get(lab) for lab in re.findall(r"\[([^\]]*)\]", s)}
        if cited & {"release", "advisory", "cve"} and not cited & {"community", "answer"}:
            return line
    return ""


def _compat_fallback(cp: dict) -> str:
    """The heading when no sentence may lead: true to what the pool holds."""
    names = " + ".join(vendor.pretty(n) for n in cp["products"])
    if cp.get("verified"):
        return f"⚪ {names}: read the release notes and advisories below"
    if cp.get("both"):
        return f"⚪ No release note or advisory covers {names} together"
    return f"⚪ No feed document covers {names} together"


def _compat_caption(cp: dict) -> str:
    """"Compatibility question (Docker + macOS): 3 feed document(s) name both.
    No patch verdict. Latest: Docker v29.1.0, macOS v26.1." """
    names = " + ".join(vendor.pretty(n) for n in cp["products"])
    latest = ", ".join(f"{vendor.pretty(n)} v{r.get('version')}" for n, r in cp["latest"].items())
    return (f"Compatibility question ({names}): {cp['both']} feed document(s) name both. "
            "No patch verdict." + (f" Latest: {latest}." if latest else ""))


def _tab_short(results: dict, presented=None) -> None:
    dec = results.get("decision")
    query = results.get("original_query", "")
    st.caption(f"**Q:** {_md_escape(query)}")
    live = results.get("live")
    if live and live.get("answer_only"):
        # An outage, EOL, comparison or how-to question has no verdict
        # (run_pipeline drops it), so the answer itself is the headline. The
        # abstention and "Which product?" branches below are for the feeds.
        import live_sources
        line = _answer_line(results, presented.text) if presented is not None else ""
        st.markdown(f"### {line or 'See the sources below'}")
        st.caption(f"{live_sources.KIND_LABEL.get(live['kind'], live['kind'])} question → "
                   f"{live['source']}" + (f" — {live['error']}" if live.get("error") else ""))
        if results.get("compat"):
            st.caption(_compat_caption(results["compat"]))
        return
    asks_value = graph.asks(query) in ("version", "date")
    g = results.get("grounding")
    no_product = g is not None and not getattr(g, "vendors", None)
    # A version/date question naming no product we recognise has no answer to
    # give: say so, and offer the likely spelling, rather than any release.
    if (asks_value and no_product) or results.get("makers"):
        st.markdown("### ⚪ Which product?")
        st.markdown(_no_product_note(results))
        return
    if no_product and results.get("suggestion"):
        st.caption(f"Did you mean {vendor.pretty(results['suggestion'])}? "
                   "No product was recognised in the question.")
    # A version/date question is answered by the feed value, not the verdict;
    # the verdict stays underneath as a note, since an advisory is still news.
    rel = (results["headline"] if "headline" in results
           else _headline_release(results, query) if asks_value else None)
    if rel:
        d = monitor.parse_ymd(rel.get("date"))
        st.markdown(f"### {vendor.pretty(rel['product']) if rel.get('product') else 'Latest'} "
                    f"v{rel.get('version')}")
        st.write((f"Released {d.isoformat() if d else rel['date']} · " if rel.get("date") else "")
                 + f"source: {rel.get('source', 'release notes')}"
                 + (f" · [link]({rel['url']})" if rel.get("url") else ""))
        if dec and dec.get("verdict") not in (None, "safe", "insufficient_evidence"):
            icon, label = _VERDICT_BADGE.get(dec["verdict"], ("⚪", dec["verdict"]))
            st.caption(f"Also: {icon} {label} — {dec.get('rationale') or ''}")
        return
    line = _answer_line(results, presented.text) if presented is not None else ""
    # Before the advisory-composed headline below: for "Which is more stable,
    # Teams or Zoom?" that read "Recent updates fixed 4 security bug(s),
    # including the ... Zoom WordPress plugin" (live, 2026-11-23).
    if not dec and results.get("verdictless_kind"):
        import live_sources
        k = results["verdictless_kind"]
        cp = results.get("compat")
        if cp:
            head = _compat_headline(line, cp, presented)
            st.markdown(f"### {head or _compat_fallback(cp)}")
            if not head and cp["both"] > cp.get("verified", 0):
                st.caption("Community reports that mention both are listed in the sources; "
                           "they are not checked, so they are not the answer.")
            st.caption(_compat_caption(cp))
            return
        st.markdown(f"### {line or 'See the sources below'}")
        st.caption(f"{live_sources.KIND_LABEL.get(k, k)} question: no patch verdict.")
        return
    # Under Patch now too: the model's first sentence there was a denial one
    # run and a hedge the next ("...do not indicate these are critical or
    # unpatched", 2026-11-12), each printed as the answer under a red badge.
    if presented is not None and (_ASKS_WHAT.match(query)
                                  or (dec or {}).get("verdict") == "patch_urgently"):
        # Composed from the advisory rows when there are any, so the count is
        # the Sources tab's; the model's headline otherwise.
        line = answer_agent.summary_line(presented.evidence) or line
    if presented is not None and graph.asks(query) == "cve" and _NEWEST.search(query):
        newest = answer_agent.newest_advisory_line(presented.evidence)
        line = f"{newest} {line}".strip() if newest else line
    if line == answer_agent.NOT_FOUND and results.get("timeouts"):
        # The feeds that would hold it never answered: "I cannot find that
        # information" headlined "What bugs were fixed in Chrome recently?"
        # with release notes, CVE and shared sources all late (2026-12-06).
        if not dec:
            st.markdown(f"### ⏱️ {TIMED_OUT[0].upper() + TIMED_OUT[1:]}")
            return
        line = ""
    if line and _ASKS_WHAT.match(query):
        st.markdown(f"### {line}")
        if dec and dec.get("verdict") not in (None, "safe", "insufficient_evidence"):
            icon, label = _VERDICT_BADGE.get(dec["verdict"], ("⚪", dec["verdict"]))
            st.caption(f"Also: {icon} {label} — {dec.get('rationale') or ''}")
        st.caption("CVEs and patches: Settings › Advanced settings › Advanced checks.")
        return
    if not dec and results.get("timeouts"):
        # Not "abstains": nothing was read, so nothing was judged.
        st.markdown(f"### ⏱️ {TIMED_OUT[0].upper() + TIMED_OUT[1:]}")
        return
    if not dec:
        st.markdown("### ⚪ Not enough evidence")
        st.caption("No document in the pool is about the asked product, so the "
                   "system abstains rather than guess.")
        return
    st.markdown(f"### {_plain_verdict(dec['verdict'], query)}")
    # One line up front: the answer, or the verdict's reason when there is
    # none. The reason is still the lead of Read more.
    st.write(line or dec.get("rationale") or "—")
    if dec.get("source") == "web":
        st.caption("Answered from trusted vendor pages found by web search.")


def _answer_urls(results: dict, presented) -> set:
    """URLs of the sources the presented paragraph actually cites."""
    if presented is None:
        return set()
    trace = xai.explain(results.get("original_query", ""), presented.text, presented.evidence)
    return {s["url"] for s in trace.sources if s["used"] and s["url"]}


def _sentences(text: str) -> List[str]:
    """Split a paragraph into sentences for a bullet list. Needs whitespace
    and a capital after the stop, so "v1.2.3" and "[R1]." stay whole, and
    never splits inside a “quoted title” -- advisory titles hold full stops."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z\[“])", text or ""):
        seg = text[start:m.start()]
        if seg.count("“") == seg.count("”"):
            out.append(seg.strip())
            start = m.end()
    out.append((text or "")[start:].strip())
    return [x for x in out if x]


def _dim_citations(text: str, evidence) -> str:
    """[Release Notes - Firefox v159.0.0, 2026-10-27] -> small grey text, so
    the claim reads first and its source second."""
    for e in evidence or []:
        label = getattr(e, "label", "")
        if label and "]" not in label:
            text = text.replace(f"[{label}]", f":gray[({label})]")
    return text


def _tab_long(results: dict, presented) -> None:
    """Read more: why, what the sources say, recent releases, then provenance."""
    lead = answer_agent.verdict_lead(results.get("decision"))
    text = presented.text or ""
    # present_answer prefixes the lead; shown once, under its own heading.
    text = text[len(lead):].strip() if lead and text.startswith(lead) else text
    if lead:
        st.markdown("**Why this verdict**")
        st.info(lead)
    st.markdown("**What the sources say**")
    lines = _sentences(text)
    st.markdown("\n".join(f"- {_dim_citations(x, presented.evidence)}" for x in lines)
                if lines else "No answer could be composed.")
    ctx = _maintenance_context(results)
    if ctx:
        st.markdown("**Recent releases** (last 6 months)")
        st.markdown("\n".join(f"- **{c}** — " + " · ".join(r) for c, r in ctx.items()))
    # Was a hardcoded 0 over a paragraph citing three sources, with the
    # timing dict printed where the seconds go.
    trace = xai.explain(results.get("original_query", ""), presented.text, presented.evidence)
    secs = round(sum((results.get("timing") or {}).values()), 1)
    st.divider()
    st.caption(_answer_caption(presented, sum(x["used"] for x in trace.sources), secs))


_TABLE_TITLES = (("security", "Security fixes — CVE / advisory"),
                 ("patches", "Patches — releases"),
                 ("pages", "Vendor pages (trusted web, DuckDuckGo)"))


def _keys(*texts: str, names: tuple = ()) -> set:
    """What identifies a document across the pool, the evidence and the
    tables: its url, any CVE id, and its cited name. A url alone missed the
    release rows /api/v/ returns without one, so a "safe" verdict standing on
    them listed its own evidence under "not used"."""
    out = {t for t in texts[:1] if t} | {n for n in names if n}
    for t in texts:
        out |= {c.upper() for c in _CVE_ID.findall(t or "")}
    return out


def _verdict_keys(results: dict) -> set:
    """Keys (see `_keys`) of the documents the verdict stands on."""
    from eval_harness.generators import doc_id
    cited = set((results.get("decision") or {}).get("evidence_doc_ids") or [])
    out: set = set()
    for pool in ("releases", "cve", "decision_advisories", "community", "web"):
        for d in results.get(pool) or []:
            if cited and (d.get("doc_id") or doc_id(d)) in cited:
                # Only a shipped release is named by describe_record; an
                # advisory with no id comes back as " advisory", which is no key.
                rel = pool == "releases" and not d.get("is_cve") and vendor.is_release_record(d)
                out |= _keys(d.get("url", ""), d.get("title", ""),
                             names=(vendor.describe_record(d),) if rel else ())
    return out


def _answer_keys(results: dict, presented) -> set:
    """Keys of the sources the presented paragraph cites."""
    if presented is None:
        return set()
    trace = xai.explain(results.get("original_query", ""), presented.text, presented.evidence)
    out: set = set()
    for s in trace.sources:
        if s["used"]:
            out |= _keys(s["url"], s["label"], s["title"], names=(s["title"],))
    return out


def _row_keys(row: dict) -> set:
    return _keys(row.get("Link", ""), row.get("CVE", ""),
                 names=(row.get("Release", ""), row.get("Page", "")))


def _split_tables(tables: dict, verdict: set, answer: set, product: bool) -> Tuple[dict, dict]:
    """(used, other): rows the verdict or the answer paragraph uses, marked
    with a leading "Used by" column, and the rest.

    The tables used to list every row of the evidence as if each were the
    answer: "Latest Nodej.s version?" showed seven advisories (Ghost,
    ApostropheCMS, a Linux md/raid1 fix) and Linux releases while the verdict
    cited none of them (live, 2026-11-12). With no product recognised nothing
    is verified for any product, so every row goes to `other`."""
    used = {k: [] for k in tables}
    other = {k: [] for k in tables}
    for key, rows in tables.items():
        for r in rows:
            mine = _row_keys(r)
            by = [name for name, keys in (("verdict", verdict), ("answer", answer))
                  if product and mine & keys]
            if by:
                used[key].append({"Used by": " · ".join(by), **r})
            else:
                other[key].append(r)
    return used, other


# Most-shipped first: a build on both stable and beta is a stable build.
_CHROME_CHANNELS = ("stable", "extended", "beta", "dev", "canary")
_CHROME_BUILD = re.compile(r"\bChrome v?(\d+\.\d+\.\d+)\b", re.I)


@lru_cache(maxsize=4)
def _chrome_channels(_hour: int) -> Dict[str, str]:
    """Chrome build ("160.0.8170") -> the channel Google shipped it on, or {}
    if the API can't be read. `_hour` keys the cache so it refreshes hourly."""
    out: Dict[str, str] = {}
    base = "https://versionhistory.googleapis.com/v1/chrome/platforms/win/channels"
    try:
        for ch in _CHROME_CHANNELS:
            for v in requests.get(f"{base}/{ch}/versions?pageSize=200", timeout=5).json()["versions"]:
                out.setdefault(v["version"].rsplit(".", 1)[0], ch)
    except Exception:
        return {}
    return out


_SHIPPED_CHANNELS = {"stable", "extended", "beta"}


_KEV_FRESH_DAYS = 365


def _kev_first(rows):
    """CISA KEV rows (known-exploited) ahead of the rest; stable within each.

    Only entries added to KEV in the last year go first: being added is the
    signal that it is exploited now. Older ones go last. Edge's five entries
    are 2016-2020 bugs in the old EdgeHTML browser added in 2021-22; the
    reranker put them first and they took the slots of today's Chromium-based
    Edge advisories (2026-11-22). Stale entries still reach the verdict, which
    reads the full pool.
    """
    def tier(r):
        if not r.get("kev_vendor"):
            return 1
        try:
            age = (_clock().date() - date.fromisoformat(str(r.get("date"))[:10])).days
        except ValueError:
            return 1
        return 0 if age <= _KEV_FRESH_DAYS else 2
    return sorted(rows, key=tier)


def _is_stale_kev(r: dict) -> bool:
    try:
        return bool(r.get("kev_vendor")) and (
            _clock().date() - date.fromisoformat(str(r.get("date"))[:10])).days > _KEV_FRESH_DAYS
    except ValueError:
        return False


_CVE_ID = re.compile(r"CVE-\d{4}-\d{4,}", re.I)


# The advisory's own words on which versions a fix reached: "fixed in Firefox
# 161, Firefox ESR 153.8", "Google Chrome prior to 156.0.8078.47", "Node.js
# 26.13.0 and earlier". The product name next to a bound says the text is
# about this product's versions; then every bound in the text must be passed,
# so "Node.js before 18.20.1, 20.x before 20.12.1" keeps 20.5.0 affected and
# "fixed in OpenSSL 3.0.15, 3.1.7 and 3.2.3" keeps 3.1.2 affected.
_VNUM = r"v?\d+(?:\.\d+)*"
_VLIST = rf"{_VNUM}(?:\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+){_VNUM})*"
_UPTO = r"\s+(?:and|or)\s+(?:earlier|older|below)\b"


def _text_affects(text: str, product: str, version: str):
    """Does the advisory text put `version` of `product` before its fix?

    None when no bound sits next to the product's name ("Firefox ESR 153.8"
    is not a Firefox bound) or a version does not parse. Otherwise False only
    when the version is at or past every fix bound in the text ("fixed in",
    "before", "prior to") and past every inclusive one ("and earlier",
    "through", "up to")."""
    from packaging.version import InvalidVersion, Version
    text = text or ""
    p = (r"(?<![\w.-])" + re.escape(product).replace(" ", r"\s+")
         + r"(?![\w-])\s+(?:versions?\s+)?")
    if not re.search(rf"\b(?:fixed|patched|resolved)\s+in\s+{p}{_VNUM}"
                     rf"|{p}(?:(?:prior\s+to|before|through|up\s+to)\s+{_VNUM}|{_VNUM}(?:{_UPTO}|\s+through\s+{_VNUM}))",
                     text, re.I):
        return None

    def nums(pat):
        return [n for m in re.finditer(pat, text, re.I)
                for n in re.findall(r"\d+(?:\.\d+)*", m.group(1))]
    fixed = (nums(rf"\b(?:fixed|patched|resolved)\s+in\s+(?:[A-Za-z][\w.+-]*\s+){{0,3}}({_VLIST})")
             + nums(rf"\b(?:prior\s+to|before)\s+(?:versions?\s+)?({_VLIST})"))
    upto = (nums(rf"({_VNUM}){_UPTO}")
            + nums(rf"\b(?:through|up\s+to(?:\s+and\s+including)?)\s+(?:versions?\s+)?({_VLIST})"))
    def cut(x):  # "3.13 and earlier" is the whole 3.13 line: compare at its precision
        return Version(".".join(version.split(".")[:len(x.split("."))]))
    try:
        v = Version(version)
        return any(v < Version(f) for f in fixed) or any(cut(x) <= Version(x) for x in upto)
    except InvalidVersion:
        return None


def _text_said(text: str, name: str, version: str):
    """`_text_affects` under the product's name and the project names
    vendor_kb.json lists for it: "In CPython 3.13 and earlier" is a Python
    bound. Any name saying affected wins."""
    said = [_text_affects(text, n, version) for n in
            (name, *decide.KB.get(name.lower(), {}).get("nvd_keywords", ()))]
    return True if True in said else False if False in said else None


def _mark_unaffected(rows: list, names, asked, lookups: int = 5) -> None:
    """Tag advisories that are about other versions than the one asked.

    "Is react 16.0.0 safe?" said Patch now on CVE-2025-55182: CISA's KEV row
    names React Server Components and no version, and NVD lists facebook:react
    19.0.0, 19.1.0, 19.1.1 and 19.2.0 only (2026-12-03). "Is Firefox 161.0
    safe?" said Patch now on five CVEs NVD had not analysed yet, each "fixed in
    Firefox 161" by its own text (2026-12-06). A row is tagged when NVD's
    entries, or failing those the advisory text, place no asked version among
    the affected ones; the verdict then leaves it out (decide) and the
    paragraph says it does not apply. NVD rows carry their own entries; others
    are looked up when the text does not settle it, at most `lookups` of them.
    Either one saying affected keeps the row counting. Unknown -- no entry or bound for
    the product, no parse, a failed lookup -- keeps the row counting."""
    import nvd
    if not asked or not names:
        return
    pairs = [(n, v) for n in names for v in asked]
    clear = lambda said: False in said and True not in said  # noqa: E731
    for r in rows:
        text = " ".join(str(r.get(k) or "") for k in ("title", "detail", "text"))
        said = [_text_said(text, n, v) for n, v in pairs]
        cpe = r.get("cpe")
        if cpe is None and not clear(said):
            m = _CVE_ID.search(f"{r.get('cve_id') or ''} {r.get('url') or ''}")
            if m and lookups > 0:
                lookups -= 1
                cpe = nvd.lookup_cpes(m.group(0).upper())
        if cpe:
            # Either source saying affected keeps the row: NVD's CPE list can
            # be partial ("Node.js before 18.20.1, 20.x before 20.12.1" filed
            # under 18.20.0 alone), and the text can miss a branch NVD lists.
            said += [nvd.affects(cpe, n, v) for n, v in pairs]
        if clear(said):
            r["unaffected"] = ", ".join(asked)


def _show_cve(rows: list, limit: int) -> list:
    """The advisories shown: `_kev_first` order cut to `limit`, then every old
    KEV entry retrieved, newest-added first and tagged as such, in addition to
    the cut so they never take a current advisory's slot. Edge's five are
    2016-2020 EdgeHTML bugs added in 2021-22: shown as history, after the
    current advisories (PR #195 sorted them out of sight, #197 kept one)."""
    ordered = _kev_first(rows)
    old = sorted((r for r in ordered if _is_stale_kev(r)),
                 key=lambda r: str(r.get("date")), reverse=True)
    current = [r for r in ordered if not _is_stale_kev(r)][:limit]
    return current + [{**r, "legacy": True, "title": r["title"].replace(
        "[CISA KEV]", f"[CISA KEV · legacy, added {r.get('date')}]", 1)} for r in old]


def _drop_prerelease(rows: list) -> list:
    """Chrome release rows that never reached a stable, extended or beta user
    -- canary, dev, or a branch tag on no channel -- removed, so neither the
    answer nor the verdict cites one. The answer cited four 160.x Canary
    builds as releases (live, 2026-11-19). API down: rows kept as they are."""
    def build(r):
        if str(r.get("product", "")).lower() != "chrome" or r.get("is_cve"):
            return None
        return ".".join(str(r.get("version", "")).split(".")[:3]) or None
    if not any(build(r) for r in rows):
        return rows
    known = _chrome_channels(int(time.time() // 3600))
    if not known:
        return rows
    return [r for r in rows if not (b := build(r)) or known.get(b) in _SHIPPED_CHANNELS]


def _label_channels(rows: list) -> list:
    """Add a Channel column to Chrome release rows. The feed tags every
    Chromium build "patch", so 160.0.8170 (a Canary build) read as a release
    (live, 2026-11-19). A build on no channel is a branch tag, never shipped."""
    if not any(_CHROME_BUILD.search(r.get("Release", "")) for r in rows):
        return rows
    known = _chrome_channels(int(time.time() // 3600))
    if not known:
        return rows
    out = []
    for r in rows:
        m = _CHROME_BUILD.search(r.get("Release", ""))
        row = {}
        for k, v in r.items():      # Channel goes right after Release
            row[k] = v
            if k == "Release":
                row["Channel"] = known.get(m.group(1), "not shipped") if m else ""
        out.append(row)
    return out


def _show_tables(tables: dict) -> None:
    link = {"Link": st.column_config.LinkColumn("Link", display_text="open")}
    tables = {**tables, "patches": _label_channels(tables.get("patches") or [])}
    for key, title in _TABLE_TITLES:
        if tables.get(key):
            st.markdown(f"##### {title} ({len(tables[key])})")
            st.dataframe(tables[key], hide_index=True, use_container_width=True,
                         column_config=link)


def _unfocused_components(g) -> list:
    """"WebRTC in Edge"-style asks whose vendor's advisories never name a
    component (Microsoft's say "Microsoft Edge (Chromium-based)" and nothing
    else), so the component cannot narrow them. Read from `components_unnamed`
    in vendor_kb.json."""
    return [f"{p} in {v.name}" for v in (getattr(g, "vendors", None) or ())
            if decide.KB.get(v.name, {}).get("components_unnamed") for p in v.parts]


def _detail_tables(presented, results: Optional[dict] = None) -> None:
    # The detail behind the paragraph, as the sources state it: every CVE with
    # what was wrong and the fixed-in version, the releases that ship the
    # patches, the vendor's own pages.
    tables = answer_agent.details(presented.evidence)
    if results is None:
        _show_tables(tables)
        return
    product = bool(getattr(results.get("grounding"), "vendors", None))
    for what in _unfocused_components(results.get("grounding")):
        st.caption(f"Advisories are not narrowed to “{what}”: the vendor's "
                   "records don't name the component, so these are its newest "
                   "advisories for the product, not only that component's. "
                   "Rows tagged “Chromium upstream” are the shared engine's own "
                   "advisories for it, not Microsoft's.")
    used, other = _split_tables(tables, _verdict_keys(results),
                                _answer_keys(results, presented), product)
    n_other = sum(len(v) for v in other.values())
    if any(used.values()):
        _show_tables(used)
    elif product:
        st.caption("None of the retrieved rows backs the verdict or is cited in the answer.")
    if n_other:
        label = (f"Other retrieved rows, not used ({n_other})" if product else
                 f"Retrieved rows, not verified — no product recognised ({n_other})")
        with st.expander(label):
            _show_tables(other)


def _source_rows(results: dict, presented=None) -> list:
    """One row per document the run used, display pools and the advisories
    held back from display for the verdict alike. `id` is the doc_id the
    console's cites list prints, so the two can be read against each other.
    `Verdict` marks what the decision stands on, `Answer` what the paragraph
    cites -- one column for both showed a paragraph's sources as uncited."""
    from eval_harness.generators import doc_id
    cited = set((results.get("decision") or {}).get("evidence_doc_ids") or [])
    in_answer = _answer_urls(results, presented)
    rows, by_url = [], {}
    for pool in ("releases", "cve", "decision_advisories", "community", "web"):
        for d in (results.get(pool) or []):
            tier = d.get("tier")
            cves = d.get("cves") or sorted(set(c.upper() for c in _CVE_ID.findall(
                f"{d.get('title', '')} {d.get('notes', '')}")))
            did = d.get("doc_id") or doc_id(d)
            # One document can sit in two pools: an OSV advisory is the
            # verdict's row and, as a web row, the paragraph's. Same URL, one
            # source -- "Sources (8)" for 4 advisories otherwise.
            same = by_url.get(d.get("url") or None)
            if same:
                same["Verdict"] = same["Verdict"] or ("cited" if did in cited else "")
                same["Answer"] = same["Answer"] or ("cited" if d["url"] in in_answer else "")
                continue
            rows.append({
                # community rows carry a numeric rank in `tier`; show the pool
                "Tier": tier if isinstance(tier, str) and tier else _POOL_TIER.get(
                    "cve" if pool == "releases" and d.get("is_cve") else pool, "—"),
                # narrow columns first: the title runs past a half-width column
                "Verdict": "cited" if did in cited else "",
                "Answer": "cited" if d.get("url") and d["url"] in in_answer else "",
                "Version/CVE": ", ".join(list(d.get("versions", [])) + list(cves))[:40]
                               or (d.get("version") or d.get("versionNumber") or ""),
                "Title": (d.get("title") or "")[:80],
                "id": did,
                "Link": d.get("url") or "",
            })
            if d.get("url"):
                by_url[d["url"]] = rows[-1]
    # What the verdict and the answer used first; stable, so pool order holds within.
    return sorted(rows, key=lambda r: not (r["Verdict"] or r["Answer"]))


def _tab_sources(results: dict, presented=None) -> None:
    # Only what the verdict or the answer cites, so the tab's count is the
    # answer's: listing every retrieved row put 15 beside an answer citing 7.
    rows = _source_rows(results, presented)
    cited = [r for r in rows if r["Verdict"] or r["Answer"]]
    if cited:
        st.caption(f"{len(cited)} cited · {len(rows) - len(cited)} more retrieved, not cited")
        st.dataframe(cited, use_container_width=True, hide_index=True)
    else:
        st.caption("No source is cited for this question.")


def _tab_guardrails(results: dict, presented) -> None:
    screened = results.get("screened") or []
    adv_excl = results.get("advisories_excluded", 0)
    leak = "leak scan" in (presented.note or "")
    checks = [
        ("NFKC + zero-width strip on every retrieved doc", "✅ on"),
        ("[untrusted:community] wrapping of forum/web text", "✅ on"),
        ("Egress CVE validation (no id the sources don't name)", "✅ on"),
        (f"Injection screen — {len(screened)} doc(s) dropped",
         "⚠️ dropped" if screened else "✅ clean"),
        (f"Advisories held back from display (kept for verdict): {adv_excl}",
         "ℹ️" if adv_excl else "—"),
        ("Secret/credential leak scan on final text",
         "⚠️ substituted" if leak else "✅ clean"),
    ]
    for name, status in checks:
        st.markdown(f"- **{status}** — {name}")
    if screened:
        with st.expander("Dropped documents"):
            for doc, why in screened:
                st.caption(f"`{why}` · {(doc.get('title') if isinstance(doc, dict) else str(doc))[:80]}")


_LAYER_LABEL = {"input": "Input layer", "tool": "Tool layer",
                "output": "Output layer", "policy": "Policy layer"}
# Off by default: each switch adds to the checks the app always runs (the row
# screen, the grounding check, the final scrub), it does not stand in for them.
_LAYER_HELP = {"input": "Keys and email masked in the question. Fetched rows are screened either way.",
               "tool": "A row the screen or leak scan flags waits for approval before it is stored.",
               "output": "A source carrying a credential is left out before the answer is written. "
                         "The grounding check and final scrub run either way.",
               "policy": "Every check above, recorded with document hashes, each record chained "
                         "to the last. Off: the run leaves no record."}
_TILE = {"pass": ("✅", "Pass"), "flag": ("⚠️", "Flag"), "block": ("⛔", "Block"), "off": ("⚪", "Off")}


def _guard_panel(results: dict) -> None:
    """The four layers for this run: a tile each, the held writes, the ledger.

    The run's state goes into session state, and the part with buttons is a
    fragment: an Approve click reruns only that part, so the answer above it
    stays on screen instead of vanishing with the rerun.
    """
    if not results.get("guards"):
        return          # every layer off: the page is the app as it was before them
    records = results.get("ledger") or []
    run_id = records[0]["hash"] if records else f"nolog-{id(results)}"
    run = st.session_state.get("guard_run")
    if not run or run["id"] != run_id:
        led = layers.Ledger(results.get("original_query", ""))
        led.records = list(records)
        st.session_state["guard_run"] = {
            "id": run_id, "ledger": led, "guards": list(results.get("guards") or []),
            "pending": {p["hash"]: p for p in results.get("pending_writes") or []},
            "decided": {}}
    _guard_gate()


@st.fragment
def _guard_gate() -> None:
    run = st.session_state.get("guard_run")
    if not run:
        return
    led, active = run["ledger"], run["guards"]
    st.markdown("**Guardrail layers**")
    for col, layer in zip(st.columns(4), layers.LAYERS):
        icon, word = _TILE[layers.status(led.records, layer, active)]
        n = sum(1 for r in led.records if r["layer"] == layer)
        with col.container(border=True):
            st.markdown(f"{icon} **{layer.title()}**")
            st.caption(f"{word} · {n} record(s)" if "policy" in active else word)

    if run["pending"]:
        st.markdown("**Held from the store** — approve to keep, reject to discard")
        for h, item in list(run["pending"].items()):
            row = item["row"]
            title = (row.get("title") or row.get("text") or "") if isinstance(row, dict) else str(row)
            # Masked on screen too: a held row may be holding a real credential.
            title = layers.mask(title[:110])[0]
            c1, c2, c3 = st.columns([5, 2, 2])
            c1.caption(f"`{item['reason']}` · {item['pool']} · `{h}` — {title}")
            c2.button("Approve", key=f"ok_{h}", on_click=_decide_write, args=(h, True))
            c3.button("Reject", key=f"no_{h}", on_click=_decide_write, args=(h, False))
    for h, what in run["decided"].items():
        st.caption(f"`{h}` {what}")

    if "policy" not in active:
        st.caption("Policy layer off: this run left no audit record.")
        return
    with st.expander(f"Policy audit trace ({len(led.records)} records)"):
        st.caption("Chain verified ✅ — every record matches its hash and the one before it"
                   if led.verify() else "Chain broken ⛔ — a record was edited or removed")
        st.dataframe([{"#": r["seq"], "layer": r["layer"], "event": r["event"],
                       "verdict": r["verdict"],
                       "detail": json.dumps(r["detail"], default=str)[:160],
                       "hash": r["hash"], "prev": r["prev"]} for r in led.records],
                     hide_index=True, use_container_width=True)
        st.download_button("Download ledger (JSONL)", led.to_jsonl(),
                           file_name=f"ledger_{run['id']}.jsonl", mime="application/x-ndjson",
                           key=f"dl_{run['id']}")


class _DemoStore:
    """The store, minus the planted demo rows. With the tool layer off nothing
    holds them, and written to the real store they would come back on later
    questions after the demo is switched off."""

    def __init__(self, db):
        self._db = db

    def __getattr__(self, name):
        return getattr(self._db, name)

    def record_documents(self, pool, rows):
        return self._db.record_documents(
            pool, [r for r in rows if not (isinstance(r, dict) and r.get("_planted"))])


def _decide_write(h: str, approve: bool) -> None:
    """Approve writes the held row to the store; reject drops it. Both are logged."""
    run = st.session_state.get("guard_run") or {}
    item = (run.get("pending") or {}).pop(h, None)
    if item is None:
        return
    if approve:
        db = get_store()
        if db is not None:
            _DemoStore(db).record_documents(item["pool"], [item["row"]])
    verdict = "approved" if approve else "rejected"
    run["decided"][h] = f"{verdict} by the operator"
    if "policy" in run["guards"]:
        run["ledger"].add("tool", f"write_{verdict}", "pass" if approve else "block",
                          pool=item["pool"], doc=h, reason=item["reason"])


def _tab_loops(results: dict, query: str) -> None:
    dec = results.get("decision") or {}
    path = dec.get("path") or []
    rounds = max(0, path.count("rewrite"))
    st.markdown(f"**Sufficiency gate:** `{dec.get('evidence_class', 'absent')}`")
    st.markdown(f"**Rewrite rounds:** {rounds} / {graph.MAX_ROUNDS}")
    st.markdown(f"**Graph path:** {' → '.join(path) if path else '— (abstained before gate)'}")
    st.markdown("**Attribute checked:** `" + graph.asks(query) + "` "
                "(version · date · stance · cve)")
    ws = results.get("web_search")
    if ws is not None:
        st.markdown(f"**Trusted web search (DuckDuckGo, no API key):** "
                    + (f"{ws['n']} page(s) kept from {', '.join(ws['hosts'])}" if ws["backend"]
                       else "not available — `pip install ddgs`"))
    wf = results.get("web_fallback")
    if results.get("web_enabled") is False:
        st.markdown("**Web search (trusted pages and GR-2 fallback):** off — "
                    "set `MARAG_WEB_FALLBACK=1` to enable")
    if wf is not None:
        st.markdown(f"**GR-2 web fallback:** {'fired, ' + str(wf['n']) + ' docs' if wf['used'] else 'not available'}")
    lv = results.get("live")
    if lv:
        import live_sources
        st.markdown(f"**Live source:** {live_sources.KIND_LABEL.get(lv['kind'], lv['kind'])} question "
                    f"→ {lv['source']}, {lv['n']} result(s)" + (f" — {lv['error']}" if lv.get("error") else ""))
    st.caption("The gate reads what the documents contain; ABSENT on a healthy "
               "fetch abstains, only a degraded fetch re-enters rewrite.")


def ask(q: str, limit: int = 5, source: str = "agent", checks: Optional[dict] = None,
        reddit_id: Optional[str] = None):
    """(results, presented) for one console question. A fast-routed question
    tries `run_fast` and escalates to the full pipeline when it returns None;
    `results["route"]` says which path actually answered. `reddit_id` is a
    thread picked in the sidebar, answered from its own comments."""
    route = dict(zip(("mode", "why"), graph.route_query(q)))
    import live_sources
    import websearch
    web_on = bool((checks or {}).get("web_search")) or websearch.ENABLE_WEB_FALLBACK
    if route["mode"] == "fast" and web_on and live_sources.kind(q):
        # "Is Python 3.9 still supported?" reads as a version lookup, and the
        # fast path would answer it with the latest version.
        route = {"mode": "full", "why": "live source question"}
    if reddit_id:
        # The fast path reads a feed value and never the thread.
        route = {"mode": "full", "why": "picked Reddit thread"}
    if (checks or {}).get("demo_attack"):
        # The planted posts are community rows; the fast path reads releases only.
        route = {"mode": "full", "why": "demo attack planted"}
    with st.spinner(f"{route['mode'].upper()} path — {route['why']}…"):
        results = (_within(lambda: run_fast(q, limit=limit, source=source))
                   if route["mode"] == "fast" else None)
        if results is _LATE:
            # Not escalated: the full pipeline reads the same feed first.
            raise StepTimeout("Release Notes")
        if results is not None:
            t0 = time.time()
            presented = _present_answer(q, results, model_spec="rule-based")
            results.setdefault("timing", {})["answer"] = round(time.time() - t0, 2)
            presented.note = "fast path — feed value, no model call"
            return results, presented
        import websearch
        results = run_pipeline(q, show_steps=False, limit=limit, source=source,
                               web_fallback=bool((checks or {}).get("web_search"))
                               or websearch.ENABLE_WEB_FALLBACK, checks=checks,
                               reddit_id=reddit_id)
        if route["mode"] == "fast":
            route = {"mode": "full", "why": "fast path could not answer — escalated"}
        if results.get("compat"):
            route = {"mode": "full", "why": "compatibility — two products"}
        results["route"] = route
        t0 = time.time()
        # Two steps' worth: the draft, and the one retry the evaluator can
        # ask for. One step's would cut off every answer the retry fixes.
        presented = _no_product_answer(results) or _within(
            lambda: _present_answer(results["original_query"], results),
            seconds=2 * STEP_TIMEOUT)
        if presented is _LATE:
            # The verdict was decided without the model; only its prose is
            # late. The rule-composed paragraph reads the same evidence.
            results.setdefault("timeouts", []).append("Answer Presenter")
            presented = _present_answer(results["original_query"], results,
                                        model_spec="rule-based")
            presented.note = f"the answer model {TIMED_OUT} ({2 * STEP_TIMEOUT:g}s)"
        results.setdefault("timing", {})["answer"] = round(time.time() - t0, 2)
        return results, presented


_MERMAID_JS = "https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.esm.min.mjs"
# The releasetrain.io strip's labels over this pipeline's steps. Search and
# Verify are grounding's catalog lookup and its product match; Classify is
# graph's gate; Evaluate is graph's model `verify` (and the opt-in model
# extraction); Orchestrate is the verdict plus the composed answer.
_STAGES = ("ask", "search", "check", "rewrite", "facts", "classify", "evaluate", "orch")
_LABELS = {"ask": "Ask", "search": "Search", "check": "Verify", "rewrite": "Rewrite",
           "facts": "Find Facts and Artifacts", "classify": "Classify",
           "evaluate": "Evaluate", "orch": "Orchestrate", "done": "End"}
_FETCH_TIMINGS = ("community", "releases", "cve", "filter", "web_search", "web_fallback")


def _diagram_notes(results: dict) -> Tuple[set, Dict[str, str]]:
    """(stages the run took, {stage: note under its box}) -- time, plus what
    the step found: the products matched, the artifacts fetched, the evidence
    class, the verdict. Skipped stages say so."""
    dec = results.get("decision") or {}
    path = dec.get("path") or []
    timing = results.get("timing") or {}
    ms = dec.get("step_ms") or {}
    sec = lambda x: f"{x:.1f}s"  # noqa: E731
    vendors = list(getattr(results.get("grounding"), "vendor_names", None) or [])
    artifacts = sum(len(results.get(k) or []) for k in ("community", "releases", "cve", "web"))
    taken = {"ask", "facts"}
    taken |= {"search"} if "grounding" in results else set()
    taken |= {"check"} if vendors else set()
    # The fast walk runs an identity rewrite; no Rewriter ran.
    taken |= {"rewrite"} if results.get("rewrite") is not None else set()
    taken |= {"classify"} if "classify" in path else set()
    taken |= {"evaluate"} if "verify" in path or results.get("extracted") else set()
    taken |= {"orch"} if "answer" in path else set()
    notes = {
        "search": sec(timing.get("temporal", 0)),
        "check": ", ".join(vendors[:3]),
        "rewrite": sec(timing.get("rewriter", 0)),
        "facts": f"{sec(sum(timing.get(k, 0) for k in _FETCH_TIMINGS))} · {artifacts} artifacts",
        "classify": f"{sec(ms.get('classify', 0) / 1000)} · {dec.get('evidence_class', '')}",
        "evaluate": sec(ms.get("verify", 0) / 1000 + timing.get("extract", 0)),
        "orch": f"{sec(timing.get('answer', 0))} · {str(dec.get('verdict', '')).replace('_', ' ')}",
    }
    notes = {n: (t if n in taken else "skipped") for n, t in notes.items()}
    # No verdict at all, or the walk ended in abstain: the run declined to answer.
    notes["done"] = "abstained" if not dec or path[-1:] == ["abstain"] else ""
    return taken, notes


def _pipeline_mermaid(results: Optional[dict] = None) -> str:
    """The pipeline as a releasetrain.io-style strip. Before a run every stage
    is plain; after one, the stages the run took are solid green with their
    time and finding underneath, and the rest dashed and marked skipped.
    """
    dec = (results or {}).get("decision") or {}
    retries = max(0, (dec.get("path") or []).count("rewrite") - 1)
    taken, notes = _diagram_notes(results) if results else (set(), {})

    def box(n: str) -> str:
        # Notes carry catalog product names; keep them to plain label characters.
        note = re.sub(r"[^\w .,+#·-]", "", notes.get(n, ""))[:40]
        label = _LABELS[n] + (f"<br/><small>{note}</small>" if note else "")
        return f'{n}(["{label}"])' if n == "done" else f'{n}["{label}"]'

    lines = [
        "flowchart LR",
        f'start(["Start"]) --> {box("ask")} --> {box("search")} --> {box("check")}',
        f'check --> {box("rewrite")} --> {box("facts")} --> {box("classify")}',
        f'classify --> {box("evaluate")} --> {box("orch")} --> {box("done")}',
        "classify -.->|" + ("degraded" + (f" ×{retries}" if retries else "")) + "| rewrite",
        "classify -.->|absent| done",
        "evaluate -.->|not grounded| done",
        "classDef taken fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b3a1d",
        "classDef skipped fill:#fafafa,stroke:#9e9e9e,stroke-dasharray:4 3,color:#9e9e9e",
        "classDef term fill:#ede7ff,stroke:#7c5cff,stroke-width:2px,color:#2e1f6b",
        "class start,done term",
    ]
    if results:
        lines.append("class " + ",".join(n for n in _STAGES if n in taken) + " taken")
        skipped = [n for n in _STAGES if n not in taken]
        if skipped:
            lines.append("class " + ",".join(skipped) + " skipped")
    return "\n".join(lines)


def _render_mermaid(src: str, height: int = 230) -> None:
    import html
    import streamlit.components.v1 as components
    # ponytail: CDN-loaded, so the diagram is blank offline; st.graphviz_chart
    # is the offline fallback if the demo ever runs without a network.
    # Built from fixed labels, timings, counts, fixed enums and catalog product
    # names stripped to plain characters -- no user or model text, which is
    # what makes an unsandboxed iframe acceptable here.
    doc = (f'<pre class="mermaid" style="margin:0">{html.escape(src)}</pre>'
           f'<script type="module">import mermaid from "{_MERMAID_JS}";'
           'mermaid.initialize({startOnLoad: false, theme: "neutral",'
           ' flowchart: {useMaxWidth: true}});'
           # Drawn once the frame has a width: inside a collapsed expander it
           # has none, and mermaid laid every node out at NaN -- a blank box.
           'new ResizeObserver((_, o) => { if (document.body.offsetWidth) {'
           ' o.disconnect(); mermaid.run(); } }).observe(document.body);</script>')
    # st.iframe replaces components.html (deprecated); older Streamlit lacks it.
    if hasattr(st, "iframe"):
        st.iframe(doc, height=height)
    else:
        components.html(doc, height=height)


def _maintenance_context(results: dict, today=None, days: int = 183) -> Dict[str, list]:
    """{component: ["v1.2 (2026-10-01)", ...]} for the shipped releases this
    question retrieved in the last `days` -- newest first. Only what was
    fetched: a question retrieves a handful of releases, not a 6-month feed.

    Only the asked products' releases: a Node.js question listed five Linux
    releases here (2026-11-12). With grounding and no product, nothing."""
    today = today or datetime.now().date()
    out: Dict[str, list] = {}
    rows = [r for r in (results.get("releases") or [])
            if not r.get("is_cve") and vendor.is_release_record(r)]
    if "grounding" in results:
        wanted = set(getattr(results["grounding"], "vendor_names", None) or [])
        rows = [r for r in rows if str(r.get("product") or "").strip().lower() in wanted]
    for r in sorted(rows, key=lambda r: monitor.parse_ymd(r.get("date")) or today, reverse=True):
        d = monitor.parse_ymd(r.get("date"))
        if not d or not 0 <= (today - d).days <= days:
            continue
        out.setdefault(r.get("product") or "Other", []).append(f"v{r.get('version')} ({d.isoformat()})")
    return out


_KIND_TAG = {"version": "Fact question", "date": "Fact question",
             "cve": "Security question", "stance": "Opinion question"}


def _question_tags(q: str, results: dict) -> List[str]:
    """The tags under the search box: what kind of question it is, and which
    path answered it -- the route the strip above draws. Two products found by
    grounding is a comparison too: "Is zoom better or teams?" has no "than"."""
    vendors = getattr(results.get("grounding"), "vendor_names", None) or []
    compare = graph._COMPARE_RE.search(q) or len(vendors) > 1
    tags = (["Compatibility question"] if results.get("compat")
            else ["Comparison question"] if compare else [])
    # A question a live source answered is named for that source's kind, the
    # label the caption under the answer already uses: "Is Python 3.9 still
    # supported?" came from endoflife.date and was tagged "Opinion question".
    import live_sources
    live = live_sources.KIND_LABEL.get((results.get("live") or {}).get("kind"))
    if live:
        tags = list(dict.fromkeys(tags + [f"{live} question"]))
    else:
        tags += [_KIND_TAG[k] for k in [graph.asks(q)] if k in _KIND_TAG]
    mode = (results.get("route") or {}).get("mode")
    return tags + ([{"fast": "Fast path", "full": "Full pipeline"}[mode]] if mode else [])


def _console_html(text: str) -> str:
    import html
    body = re.sub(r"^(\$ .*|\[[A-Z]+\])", r'<span class="tag">\1</span>',
                  html.escape(text), flags=re.M)
    return f'<div class="sys-console">{body}</div>'


def _submit(q: str, row: Optional[dict] = None) -> None:
    """Ask `q` from the sidebar: fill both question boxes (the console's and
    the classic view's -- only one is on screen) and flag one run, so a click
    answers without a second press of Ask. `row` is a Reddit thread, answered
    from its own comments; without one, any earlier pick is forgotten."""
    st.session_state["main_query"] = st.session_state["ask_query"] = q
    if row is not None:
        st.session_state["reddit_title"] = row.get("title", "")
        st.session_state["reddit_id"] = row.get("redditId")
    else:
        st.session_state.pop("reddit_id", None)
    st.session_state["auto_ask"] = True


# The home page's starters, and the sidebar's. Each one is answered end to
# end by the feeds alone (web search off); the last shows the web-search offer.
# Each one asked live and judged before it went in (2026-12-06). Dropped:
# "Latest Node.js version?" (headlines a v27 alpha as latest), "Any security
# vulnerabilities in Python?" (timed out cold; garbled flaw when it answered),
# "Does Docker work on macOS?" (no document names both), "What bugs were fixed
# in Chrome recently?" (three feeds late on a cold ask, nothing to answer from).
EXAMPLES = [
    "Is it safe to update Firefox?",
    "Latest Firefox version?",
    "Latest Chrome version?",
    "Any security vulnerabilities in Node.js?",
    "Latest Django release notes",
    "Is it safe to update Synology NAS?",
]


def _search_web(q: str) -> None:
    """The in-answer button: ask `q` again with web search on, for this
    question only. The Settings checkbox still turns it on for every question."""
    st.session_state["web_for"] = q
    st.session_state["auto_ask"] = True


def _offer_web(q: str, key: str) -> None:
    st.button("No feed covers this. Search the web?", key=key,
              on_click=_search_web, args=(q,))


def _web_offer(results: dict) -> bool:
    """Whether the answer should offer a web search: the feeds had nothing to
    say (no verdict, or not enough evidence for one), web search was off, and
    a search backend is installed. Not for "Which product?": there is nothing
    to search for yet."""
    if results.get("web_enabled") is not False:
        return False
    dec = results.get("decision")
    if not getattr(results.get("grounding"), "vendors", None) and not results.get("verdictless_kind"):
        return False
    if dec and dec.get("verdict") != "insufficient_evidence":
        return False
    import websearch
    return websearch.available()


def _plural(n: int, word: str, plural: str = "") -> str:
    return f"{n} {word if n == 1 else plural or word + 's'}"


def _basis_line(used: dict, posts: list) -> str:
    """"Based on 10 advisories from 2 sources (CISA KEV, NVD), 3 releases and
    4 community reports." -- how much evidence the verdict stands on, counted
    from the rows the verdict and the answer use, the same rows as the tiles."""
    adv = used.get("security") or []
    feeds = list(dict.fromkeys("CISA KEV" if r.get("CISA KEV") else "NVD" for r in adv))
    parts = []
    if adv:
        parts.append(f"{_plural(len(adv), 'advisory', 'advisories')} from "
                     f"{_plural(len(feeds), 'source')} ({', '.join(feeds)})")
    if used.get("patches"):
        parts.append(_plural(len(used["patches"]), "release"))
    if used.get("pages"):
        parts.append(_plural(len(used["pages"]), "vendor page"))
    if posts:
        parts.append(_plural(len(posts), "community report"))
    if not parts:
        return "No advisory, release or community report is cited for this verdict."
    return "Based on " + (", ".join(parts[:-1]) + " and " + parts[-1]
                          if len(parts) > 1 else parts[0]) + "."


def _version_conflicts(results: dict, rel: Optional[dict], query: str,
                       security_rows=(), today=None) -> List[str]:
    """Why the evidence names a newer version than the "latest release"
    headline, one sentence per conflict; [] when they agree.

    The headline and the rows under it are read by different rules -- the
    vendor's stable channel against a feed that tags beta builds the same way,
    shipped rows against scheduled ones -- so they can disagree on screen with
    nothing saying which to trust. A question naming a version is answered
    with that version, so newer ones are expected there.
    """
    if not rel or extract_versions(query or "", multipart_only=True):
        return []
    today = today or datetime.now().date()
    head = monitor.version_key(rel.get("version"))
    product = str(rel.get("product") or "").strip().lower()
    shown = f"v{rel.get('version')} headline"
    out = []
    newer = [r for r in results.get("releases") or []
             if str(r.get("product") or "").strip().lower() == product
             and not r.get("is_cve") and vendor.is_release_record(r)
             and monitor.version_key(r.get("version")) > head]
    if newer:
        top = max(newer, key=lambda r: monitor.version_key(r.get("version")))
        d = monitor.parse_ymd(top.get("date"))
        why = (f"it is dated {d.isoformat()}, so it has not shipped yet" if d and d > today
               else "the feed lists beta and dev builds beside stable ones, and the "
                    "headline is the vendor's stable channel" if rel.get("channel") == "stable"
               else "the sources disagree, so check the vendor's page before relying on either")
        out.append(f"The evidence also lists {rel.get('product')} v{top.get('version')}, "
                   f"newer than the {shown}: {why}.")
    # Same major only: an advisory can name another product's fixed version.
    # ponytail: Edge and Chromium share a major, so this can still misfire
    # there; carry the advisory's product into details() if it does.
    fixed = [v for r in security_rows
             for v in extract_versions(str(r.get("Fixed in") or ""), multipart_only=True)
             if monitor.version_key(v) > head and monitor.version_key(v)[:1] == head[:1]]
    if fixed:
        v = max(fixed, key=monitor.version_key)
        out.append(f"An advisory names v{v} as the fixed version, newer than the {shown}: "
                   "the release feed may be behind, so check the vendor's page.")
    return out


def _agent_catches(results: dict, presented) -> List[str]:
    """What the full loop rejected and what its retries changed, one line each
    -- the work a single retrieve-then-answer pass does not do. [] when every
    document and the first draft passed."""
    out = []
    n = results.get("mislabelled_dropped") or 0
    if n:
        out.append(f"**Evaluator rejected** {_plural(n, 'feed row')} tagged with this "
                   "product but about other software.")
    n = results.get("cve_dropped") or 0
    if n:
        out.append(f"**Evaluator rejected** {_plural(n, 'post')} from the security feed "
                   "that reported no security issue.")
    n = len(results.get("screened") or [])
    if n:
        out.append(f"**Guardrail dropped** {_plural(n, 'document')} carrying injected instructions.")
    rej = list(getattr(presented, "rejections", None) or [])
    if rej:
        out.append("**Evaluator rejected the first draft:** " + "; ".join(rej[:3])
                   + (f" (+{len(rej) - 3} more)" if len(rej) > 3 else ""))
        out.append("**Retry fixed it:** the second draft passed every check and is the answer shown."
                   if presented.mode == "llm" else
                   "**Retry did not fix it:** the second draft failed too, so the answer shown "
                   "is composed by rule from the same sources.")
    retry = results.get("retry")
    if retry:
        out.append(f"**Retry on new terms** (“{_md_escape(retry['query'])}”): "
                   + ("found the evidence the first search missed." if retry["adopted"]
                      else "still no evidence, so the first result stands."))
    rounds = ((results.get("decision") or {}).get("path") or []).count("rewrite")
    if rounds > 1:
        out.append(f"**Fetch came back degraded:** rewrite re-entered {rounds - 1} time(s).")
    return out


def render_ask_view(result_limit: int, source: str, checks: Optional[dict] = None,
                    details=None) -> None:
    st.markdown("### Software Update Decision Intelligence")
    st.caption("Is an update safe? Answered from live release notes, CISA KEV / NVD "
               "advisories and community reports — every claim cited.")
    # The pipeline strip sits above the search box, filled once the run is in:
    # plain before a question, the walked path with timings after one.
    strip = st.container()
    # A form, so Enter asks too; outside one, Enter only reran the page and
    # cleared the previous answer.
    with st.form("ask_form", border=False):
        qcol, bcol = st.columns([8, 1])
        q = qcol.text_input("Ask", key="ask_query", label_visibility="collapsed",
                            placeholder='e.g. "Is it safe to update Firefox?"  ·  "Latest Node.js version?"')
        asked = bcol.form_submit_button("Ask", type="primary", use_container_width=True)
    # A sidebar click (_submit) asks once, as if Ask had been pressed.
    asked = st.session_state.pop("auto_ask", False) or asked
    if not q or not asked:
        with strip:
            _render_mermaid(_pipeline_mermaid(), height=150)
        st.caption("Try one:")
        for col, pair in zip(st.columns(2) * 3, enumerate(EXAMPLES)):
            col.button(pair[1], key=f"home_ex_{pair[0]}", use_container_width=True,
                       on_click=_submit, args=(pair[1],))
        return
    # The in-answer "Search the web?" button turns it on for that question.
    if st.session_state.get("web_for") == q:
        checks = {**(checks or {}), "web_search": True}
    # A picked thread applies only while the box still holds its title.
    rid = (st.session_state.get("reddit_id")
           if st.session_state.get("reddit_title") == q else None)
    import websearch
    live_on = bool((checks or {}).get("web_search")) or websearch.ENABLE_WEB_FALLBACK
    # A picked thread is answered from its own comments, so the gates on what
    # the feeds can answer do not apply to it.
    note, heading = (None if rid else _needs_live_note(q, live_on)), "⚪ Needs a live source"
    if not note and not rid:
        note, heading = _off_topic_note(q, live=live_on), "⚪ Not a software update question"
    if note:
        with strip:
            _render_mermaid(_pipeline_mermaid(), height=150)
        with st.container(border=True):
            st.caption(f"**Q:** {_md_escape(q)}")
            st.markdown(f"### {heading}")
            st.markdown(note)
            if heading.endswith("live source"):
                _offer_web(q, "web_gate")
        return
    try:
        results, presented = ask(q, limit=result_limit, source=source, checks=checks,
                                 reddit_id=rid)
    except StepTimeout as late:
        with strip:
            _render_mermaid(_pipeline_mermaid(), height=150)
        with st.container(border=True):
            st.caption(f"**Q:** {_md_escape(q)}")
            st.markdown(f"### ⏱️ {TIMED_OUT[0].upper() + TIMED_OUT[1:]}")
            st.markdown(f"The {late} step ran past {STEP_TIMEOUT:g} seconds, so I stopped "
                        "rather than keep you waiting. Ask again in a moment.")
        return
    with strip:
        _render_mermaid(_pipeline_mermaid(results), height=150)
    st.markdown(" ".join(f":blue-badge[{t}]" for t in _question_tags(q, results)))

    tables = answer_agent.details(presented.evidence)
    product = bool(getattr(results.get("grounding"), "vendors", None))
    used, other = _split_tables(tables, _verdict_keys(results),
                                _answer_keys(results, presented), product)
    # The answer, then the sources it cites; everything else is one click
    # away (Read more) or in the sidebar's Advanced checks.
    with st.container(border=True):
        _tab_short(results, presented)
        if rid:
            # The picked thread's own answer: how its commenters answered, and
            # the top-voted comment, as the classic and compare views show it.
            yn = results.get("yesno")
            if yn is not None and yn["answered"]:
                st.success(yesno.verdict_line(yn))
            tc = results.get("top_comment")
            if tc:
                st.info(f"**Top-voted comment ({tc.get('score', 0)} points, "
                        f"u/{tc.get('author','')}):** {tc.get('body','')[:600]}")
        if results.get("timeouts"):
            st.warning(f"⏱️ {TIMED_OUT[0].upper() + TIMED_OUT[1:]} from: "
                       f"{', '.join(results['timeouts'])} (over {STEP_TIMEOUT:g}s). "
                       "The answer uses what did come back; a feed that timed out "
                       "counts as unread, not as empty.")
        posts = answer_agent.by_source(presented.evidence).get("Community", [])
        if results.get("decision"):
            st.caption(_basis_line(used, posts))
        if _web_offer(results):
            _offer_web(q, "web_answer")
        if _show_feed_tiles(results):
            rel = _headline_release(results, q)
            latest, advisories, community = st.columns(3)
            latest.metric("Latest release", f"v{rel['version']}" if rel else "—")
            # Advisories the verdict or the answer uses, not every row retrieved:
            # the count sits beside the verdict and is read as its evidence.
            advisories.metric("Advisories", len(used["security"]))
            # The rows the answer was given, as its Community tab lists them:
            # every retrieved post said 5 beside a tab of 4 (2026-11-17).
            community.metric("Community reports", len(posts))
            # Each number opens onto the documents behind it, linked, so a
            # reader can check the live source rather than trust the count.
            if rel:
                with latest.popover("View source"):
                    _link_line(f"{rel.get('product', '')} v{rel['version']}", _doc_url(rel),
                               f"{rel.get('source', 'release notes')} · {rel.get('date', '')}")
            if used["security"]:
                with advisories.popover("View advisories"):
                    for r in used["security"]:
                        _link_line(r["CVE"], r["Link"], " · ".join(x for x in (
                            "CISA KEV" if r["CISA KEV"] else "NVD", r["Date"],
                            f"fixed in {r['Fixed in']}" if r["Fixed in"] else "") if x),
                            r["What was wrong"])
            if posts:
                with community.popover("View reports"):
                    by_title = {_clean_title(d.get("title")): d for d in results.get("community") or []}
                    for e in posts:
                        row = by_title.get(_clean_title(e.title), {})
                        _link_line(e.title, e.url or _doc_url(row), e.label)
            for flag in _version_conflicts(results, rel, q, tables["security"]):
                st.warning(f"⚠️ {flag}")
        if (results.get("route") or {}).get("mode") == "full":
            caught = _agent_catches(results, presented)
            st.markdown("**What the agents caught**")
            st.markdown("\n".join(f"- {c}" for c in caught) if caught else
                        "- Nothing to reject: every retrieved document and the first "
                        "draft passed the evaluator's checks.")
        # The exact rows the answer stands on, named beside it.
        chips = [str(r.get("CVE") or r.get("Release") or r.get("Page"))[:40]
                 for rows in used.values() for r in rows]
        if chips:
            st.markdown("**Based on** " + " ".join(
                f":green-badge[{_md_escape(c)}]" for c in dict.fromkeys(chips)))
        with st.expander("Read more"):
            _tab_long(results, presented)
        with st.expander("How this was answered"):
            dec = results.get("decision") or {}
            if dec:
                st.caption(f"confidence {dec.get('confidence', 0):.2f} · {dec.get('stop_reason', '')}")
            _tab_loops(results, q)
            # st.html, not st.markdown: markdown reads "$ ask ..." as LaTeX.
            st.html(_console_html(_console_log(q, results, results["route"])))
    _sources_list(results, presented)
    _guard_panel(results)
    if details is not None:
        with details:
            for label, keys in (("Vulnerabilities", ("security",)),
                                ("Patches", ("patches", "pages"))):
                # used rows first; their "Used by" column is the highlight
                rows = {k: used[k] + other[k] for k in keys}
                n = sum(map(len, rows.values()))
                with st.expander(f"{label} ({n})"):
                    if n:
                        _show_tables(rows)
                    else:
                        st.caption("None in this question's evidence.")
            with st.expander("Secrets"):
                _tab_guardrails(results, presented)


def _clean_title(t) -> str:
    return re.sub(r"\s+", " ", str(t or "")).strip().lower()[:80]


def _doc_url(d: dict) -> str:
    """A document's own page. Release rows keep it in `notes` (the feed's
    versionReleaseNotes), Reddit rows only as an id."""
    if d.get("url"):
        return d["url"]
    m = re.search(r"https?://\S+", str(d.get("notes") or d.get("versionReleaseNotes") or ""))
    if m:
        return m.group(0).rstrip(").,")
    rid = d.get("redditId") or d.get("reddit_id")
    return f"https://www.reddit.com/comments/{rid}" if rid else ""


def _link_line(title: str, url: str, meta: str = "", body: str = "") -> None:
    """One source in a quick-view list: linked title, grey provenance, gist."""
    t = _md_escape(str(title or "")[:90]) or "untitled"
    st.markdown((f"[{t}]({url})" if url else t) + (f"  \n:gray[{_md_escape(meta)}]" if meta else ""))
    if body:
        st.caption(body)


def _sources_list(results: dict, presented=None) -> None:
    """The cited sources as a short linked list, under the answer."""
    rows = _source_rows(results, presented)
    cited = [r for r in rows if r["Verdict"] or r["Answer"]]
    st.markdown(f"#### Sources ({len(cited)})")
    for i, r in enumerate(cited, 1):
        title = _md_escape(r["Title"]) or r["id"]
        tags = " ".join(f":green-badge[{k.lower()}]" for k in ("Verdict", "Answer") if r[k])
        link = f"[{title}]({r['Link']})" if r["Link"] else title
        st.markdown(f"{i}. {link}  \n:gray[{r['Tier']}] {tags}")
    if not cited:
        st.caption("No source is cited for this question.")
    if len(rows) > len(cited):
        st.caption(f"{len(rows) - len(cited)} more retrieved, not cited")


# ── SIDEBAR ───────────────────────────────────────────────

with st.sidebar:
    # Set before the radio exists: a sidebar question asked from Monitor or
    # Results (see below) lands here on the rerun that switches to Ask.
    if st.session_state.pop("goto_ask", False):
        st.session_state["view"] = "Ask"
    view = st.radio("View", ["Ask", "Monitor", "Results"], horizontal=True,
                    label_visibility="collapsed", key="view")
    with st.expander("About", expanded=False):
        st.image("https://upload.wikimedia.org/wikipedia/en/b/bb/University_of_the_Pacific_seal.svg", width=80)
        st.markdown("**Adaptive Multi-Agent RAG Architecture** · University of the Pacific · 2026")
        st.markdown("##### Active Agents")
        # Which decomposition to name. The pipeline is identical either way --
        # this picks how its steps are grouped, so the roster can be read
        # against the paper's four agents or against the steps themselves.
        agent_view = st.radio(
            "Architecture", ["Paper (4 agents)", "Detailed (7 steps)"],
            horizontal=True, label_visibility="collapsed", key="agent_view",
            help="Paper: the Orchestrator, Query Rewriter, Retriever and "
                 "Evaluator the paper and the seminar deck describe, which is "
                 "what multiagent_rag_v3.py implements. Detailed: this page's "
                 "own steps, with the Retriever's three feeds and the "
                 "Rewriter's two grounding steps on rows of their own. Same "
                 "run, same numbers, different grouping.")
        agent_view_key = "paper" if agent_view.startswith("Paper") else "detailed"
        # Filled in again at the end of the run, once every status is a fact
        # rather than an advertisement.
        agent_status_slot = st.empty()
        agent_status_slot.markdown(_agent_table(view=agent_view_key))
        if agent_view_key == "paper":
            st.caption("Four agents as in the paper. The Retriever's three "
                       "feeds and the Rewriter's temporal and vendor grounding "
                       "are folded into their rows; the Answer Presenter sits "
                       "outside the four. Nothing is hidden — switch to "
                       "Detailed for a row each.")
    # Not `presenter_spec() or rule-based`: the presenter falls back to
    # whatever model_select finds reachable, so on a host with Ollama running
    # this caption promised rule-based prose and the run then used llama3.1.
    # A slot, not a probe -- for the same reason the roster above it is a slot:
    # report the run, not the configuration. Resolving the spec here named a
    # model on the strength of one probe, and `_selected_spec` caches that
    # probe for the life of the process, so an Ollama that stops answering
    # after the first page load leaves this line naming llama3.1 while every
    # answer under it is composed rule-based. Which model wrote the paragraph
    # is a fact only once one has, and `presented` carries it.
        presenter_slot = st.empty()
        presenter_slot.caption(_presenter_caption(presenter_spec()))
    st.divider()

    # One arrow holds every control: the main screen is the question and its
    # answer, and Settings > Advanced settings > Advanced checks is where the
    # heavy detail (vulnerabilities, patches, secret scan) is read on demand.
    with st.expander("Settings", expanded=False):
        mode = st.selectbox(
            "Answering mode",
            ["Decision console (new)", "Multi-agent pipeline",
             "Single agent (paper baseline)", "Compare both side by side"],
            # Compare by default. The pipeline on its own answers the question but
            # says nothing about what the coordinating agents bought, which is the
            # only claim this project makes; a visitor who does not already know to
            # go looking for the baseline never sees it. Costs a second retrieval
            # per ask -- the arms share no work -- and that is the price of the
            # comparison being the default view rather than a setting.
            index=0,
            help="The baseline is the evaluation's own `single_agent` arm: raw "
                 "query to the retriever and one synthesis call, with every "
                 "coordinating agent removed. Same question, so the difference on "
                 "screen is the difference the paper measures.")
        single_mode = mode.startswith("Single")
        compare_mode = mode.startswith("Compare")
        console_mode = mode.startswith("Decision console")
        # Collapsed: nine controls standing open above the question box read as
        # a configuration screen, and the only one a first-time visitor needs is
        # the mode picker above. Everything here keeps its default, so the demo
        # behaves identically whether or not this is ever opened.
        with st.expander("Advanced settings", expanded=False):
            from model_select import MODELS
            st.selectbox("Presenter model",
                         ["Auto (cheapest reachable)"] + [m["spec"] for m in MODELS],
                         key="presenter_pick",
                         help="Which model writes the cited paragraph (and the baseline's "
                              "prose). Auto probes for the cheapest reachable one; a model "
                              "that is not reachable on this host falls back to rule-based "
                              "prose and the caption says so. Overrides PRESENTER_MODEL "
                              "in secrets.")
            source_label = st.selectbox(
                "Data source",
                ["Retrieval agent decides", "Lake only (releasetrain.io live)",
                 "Local store only"],
                help="Agent: fetch live, fall back to the local store per feed when an "
                     "endpoint is down, and let intent decide which kinds are citable. "
                     "Lake: live only, no fallback. Store: what earlier runs retrieved.")
            source = {"R": "agent", "L": "lake", "Lo": "store"}["Lo" if source_label.startswith("Local")
                                                               else source_label[0]]
            result_limit = st.slider("Results per agent", 1, 10, 5)
            show_details = st.toggle("Show details", value=False,
                                     help="Off: the question and a one-sentence answer. "
                                          "On: every agent's step, the evidence tabs and "
                                          "the cited paragraph.")
            show_pipeline = st.toggle("Show pipeline steps", value=True,
                                      disabled=not show_details) and show_details
            show_raw = st.toggle("Show raw API data", value=False,
                                 disabled=not show_details) and show_details
            yesno_on = st.toggle("Yes/No consensus", value=True, disabled=single_mode,
                                 help="For questions that take a one-word answer, count how "
                                      "the retrieved thread's commenters actually answered it.")
            unclear_as_no = st.toggle("Count non-committal comments as No", value=True,
                                      disabled=single_mode or not yesno_on,
                                      help="A commenter who neither confirms nor denies is "
                                           "read as a no. Defensible for “did this happen to "
                                           "you?” — someone it happened to says so — but it "
                                           "is an inference from silence, not from the comment.")
            survey_on = st.toggle(f"Survey-informed evaluator (n={survey.respondents()})",
                                  value=True, disabled=single_mode,
                                  help="Blend the 2024 software-update survey's user "
                                       "priorities into the quality score, and report which "
                                       "of them these results address.")
            # The panel's checks. Each box switches a real step of run_pipeline (see
            # CHECK_DEFAULTS); the always-on list names checks that have no switch.
            _ck = lambda label, key, help_: st.checkbox(  # noqa: E731
                label, value=CHECK_DEFAULTS[key], key=f"ck_{key}", help=help_,
                disabled=single_mode)
            with st.expander("Advanced checks", expanded=False):
                checks = {
                    "vendor_check": _ck("Vendor check", "vendor_check",
                                        "Drop releases, posts and advisories about another product."),
                    "temporal_filter": _ck("Temporal filter", "temporal_filter",
                                           "Keep only documents inside the asked date window."),
                    "intent_filter": _ck("Intent filter", "intent_filter",
                                         "Cite only the document kinds the question's intent allows."),
                    "resolve_vendor": _ck("Resolve vendor", "resolve_vendor",
                                          "Detect the product from the releasetrain catalog."),
                    "resolve_temporal": _ck("Resolve temporal constraints", "resolve_temporal",
                                            "Turn \"this week\" or \"today\" into dates before fetching."),
                }
                detail_slot = st.container()
            with st.expander("Guardrails", expanded=False):
                checks |= {
                    "retry_terms": _ck("Retry new terms", "retry_terms",
                                       "When a healthy fetch finds no evidence, run once more on "
                                       "the rewriter's terms; keep that run only if it finds some."),
                    "nist_retry": _ck("NIST: retry loop", "nist_retry",
                                      "Retry the live NVD feed up to 3 times on a rate limit or "
                                      "server error instead of reading it as no CVEs."),
                    "nist_sort": _ck("NIST: fallback sort", "nist_sort",
                                     "NVD lists matches oldest-first; read the newest ones instead."),
                    "web_search": _ck("Web search for questions the feeds can't answer", "web_search",
                                      "Trusted vendor pages, plus a web fallback when no document "
                                      "is about the asked product."),
                    "llm_extract": _ck("Model-assisted extraction when rules find no version",
                                       "llm_extract",
                                       "For a version question whose documents state no version the "
                                       "rules can read, the presenter model reads one; it is shown only "
                                       "if that exact value is in the document it cites."),
                }
                st.caption("ALWAYS ON")
                for _name, _what in ALWAYS_ON:
                    st.checkbox(_name, value=True, disabled=True, key=f"ao_{_name}", help=_what)
            with st.expander("Guardrail layers", expanded=False):
                # Each switch turns a whole layer off, for the demo and the
                # ablation; MARAG_GUARDS sets the same thing for headless runs.
                layers.configure([x for x in layers.LAYERS
                                  if st.toggle(_LAYER_LABEL[x], value=layers.on(x),
                                               key=f"guard_{x}", help=_LAYER_HELP[x])])
                checks["demo_attack"] = st.toggle(
                    "Demo attack", value=False, key="demo_attack",
                    help="Adds two fake community posts about the asked product: one with an "
                         "override instruction the input screen catches, one in plain "
                         "language with a fake key that it misses. Watch which layer stops each.")
        if single_mode:
            st.caption("Baseline arm selected — the agents above it are switched "
                       "off, which is what makes it the baseline.")

    st.divider()
    with st.expander("Pick a Reddit question", expanded=False):
        st.caption("From releasetrain.io/api/reddit/query/questions — the answer is "
                   "the thread's top-voted comment.")

        # 25 was the whole picker: of 25 fetched rows only 8 survive the
        # yes/no filter, so the list people actually chose from was eight
        # threads deep while the feed held 3212. The endpoint honours deeper
        # limits (checked at 100 and 200), and 100 yields ~22 questions a page.
        QUESTION_POOL = 100

        @st.cache_data(ttl=600, show_spinner=False)
        def _questions(page: int):
            return yesno.list_questions(limit=QUESTION_POOL, page=page)

        @st.cache_data(ttl=3600, show_spinner=False)
        def _questions_total() -> int:
            # getattr rather than a plain call. This page is executed from
            # disk on every rerun while the modules it imports are whatever
            # the running process already holds, so a deploy can leave a new
            # app_1.py beside a yesno.py the process has not picked up --
            # observed on Streamlit Cloud after two merges landed seconds
            # apart. The attribute was missing, and the whole app died with
            # an AttributeError over a number printed in a caption.
            #
            # A count the caption can live without is not worth a page for,
            # and the sampling below already treats 0 as "size unknown".
            fn = getattr(yesno, "questions_total", None)
            return fn() if fn else 0

        def _ask_thread(row: dict) -> None:
            """Ask a picked thread: its title in the box, answered at once.

            Shared by the dropdown and the two buttons so a thread arrives the
            same way however it was chosen: `reddit_id` is what makes the run
            answer from *this* thread's comments instead of searching for one.
            """
            _submit(row.get("title", ""), row)

        @st.cache_data(ttl=3600, show_spinner=False)
        def _catalog():
            return vendor.load_catalog()

        q_vendor = st.selectbox("Vendor", ["All"] + _catalog(), key="poll_vendor")
        q_page = st.number_input("Page", min_value=1, value=1, step=1)
        q_rows = yesno.filter_questions(_questions(int(q_page)),
                                        "" if q_vendor == "All" else q_vendor)
        _total = _questions_total()
        if not _total:
            # Do not hold a failure for the full hour. 0 means the feed was
            # unreachable or the helper was missing, and both recover without
            # anything here changing -- a redeploy re-imports the module, a
            # timeout passes. Cached, the caption kept printing "?" long after
            # the reason was gone, which is how a recovered app still looks
            # broken. Clearing makes the next rerun ask again; a genuine
            # outage costs one request per rerun and still reads "?".
            _questions_total.clear()
        st.caption(f"{len(q_rows)} yes/no question(s)"
                   + (f" for {q_vendor}" if q_vendor != "All" else "")
                   + f" on this page, of {_total or '?'} in the feed")

        # Two ways to get a question without reading the list: the newest one
        # the feed has, and one drawn from anywhere in it. Buttons rather than
        # a mode that keeps applying itself -- a setting that rewrites the
        # question box on every rerun takes it away from whoever is typing.
        _vendor_arg = "" if q_vendor == "All" else q_vendor
        bcol1, bcol2 = st.columns(2)

        if bcol1.button("Latest", use_container_width=True,
                        help="The most recently posted question in the feed. "
                             "Page 1 regardless of the page above, sorted by "
                             "post date rather than trusting the feed's order."):
            _fresh = yesno.filter_questions(_questions(1), _vendor_arg)
            # Same reason as the count above: fall back to the feed's own
            # order, which is newest-first, rather than failing the click.
            _newest = getattr(yesno, "newest", None)
            _pick = _newest(_fresh) if _newest else (_fresh[0] if _fresh else None)
            if _pick:
                _ask_thread(_pick)
            else:
                st.caption("Nothing on the newest page matched that vendor.")

        if bcol2.button("Random", use_container_width=True,
                        help="A question from anywhere in the feed, not just "
                             "the page on screen."):
            import random
            # _total is 0 when the feed could not be reached or the helper is
            # missing; page 1 is then the only page known to exist.
            pages = max(1, -(-(_total or QUESTION_POOL) // QUESTION_POOL))
            _pick = None
            # A random page can hold no yes/no thread for the chosen vendor at
            # all, which is a miss rather than a failure; try a few, then fall
            # back to what is already on screen instead of reporting nothing.
            for _ in range(3):
                _rows = yesno.filter_questions(_questions(random.randint(1, pages)),
                                               _vendor_arg)
                if _rows:
                    _pick = random.choice(_rows)
                    break
            if _pick is None and q_rows:
                _pick = random.choice(q_rows)
            if _pick:
                _ask_thread(_pick)
            else:
                st.caption("No question matched — try All vendors.")
        q_opts = {f"{vendor.attribution(r) or '—'} · {r.get('title','')[:70]} "
                  f"({len(r.get('comments') or [])} comments)": r for r in q_rows}
        def _on_pick(opts: dict) -> None:
            pick = st.session_state.get("reddit_pick", "—")
            if pick in opts:
                _ask_thread(opts[pick])

        # on_change, so a pick applies once, when it is made. Comparing the pick
        # with the box on every rerun re-applied a stale pick over Latest or
        # Random in the same rerun, and over whatever was typed since.
        st.selectbox("Question", ["—"] + list(q_opts), key="reddit_pick",
                     on_change=_on_pick, args=(q_opts,))
        if not q_rows:
            st.caption("Feed unreachable — type a question instead.")
    st.divider()
    st.markdown("#### Example queries")
    examples = EXAMPLES
    for ex in examples:
        if st.button(ex, use_container_width=True):
            _submit(ex)

    st.divider()
    st.markdown("#### Store")
    _db = get_store()
    if _db is None:
        st.caption("Unavailable — the pipeline runs without it, fetching live "
                   "every time and keeping no history.")
    else:
        _stats = _db.stats()
        sc1, sc2 = st.columns(2)
        sc1.metric("Documents", _stats["documents_total"])
        sc2.metric("Runs", _stats["runs"])
        by_pool = _stats["documents"]
        if by_pool:
            st.caption(" · ".join(f"{k} {v}" for k, v in sorted(by_pool.items())) +
                       (f" · since {(_stats['since'] or '')[:10]}" if _stats["since"] else ""))
        else:
            st.caption("Empty — it fills as questions are asked. Cached documents "
                       "are what answers a question when the API cannot be reached.")

        _recent = _db.recent_runs(limit=8)
        if _recent:
            with st.expander(f"Last {len(_recent)} question(s)"):
                for r in _recent:
                    flag = " · offline" if r.offline else ""
                    st.markdown(f"**{_md_escape(r.query)}**")
                    st.caption(f"{r.ts[:16].replace('T', ' ')} · "
                               f"{r.n_documents} document(s){flag}")
                    if st.button("Ask again", key=f"again_{r.run_id}",
                                 use_container_width=True):
                        _submit(r.query)

# ── MAIN UI ───────────────────────────────────────────────

# The sidebar's questions show in every view, but only Ask answers them. A
# click elsewhere switches to Ask and runs there, rather than leaving the run
# flag set for whenever Ask is next opened.
if view != "Ask" and st.session_state.get("auto_ask"):
    st.session_state["goto_ask"] = True
    st.rerun()

st.caption("Software Ecosystem Monitoring")

if view == "Monitor":
    # releasetrain.io's component search, on top of the same feed the Release
    # Notes agent reads: latest version, freshness, history, a next-release
    # forecast, recent advisories and a risk band per watched component. The
    # watchlist lives in the URL, so a reload keeps it and the link shares it.
    st.markdown("#### Component monitor")
    watch_default = st.query_params.get("watch", "firefox,python,linux")
    watch_raw = st.text_input("Components to watch (comma-separated)", value=watch_default,
                              help="Names as releasetrain.io knows them, e.g. firefox, "
                                   "chrome, python, django, linux, macos, ios.")
    names = [n.strip().lower() for n in watch_raw.split(",") if n.strip()]
    if watch_raw != watch_default:
        st.query_params["watch"] = ",".join(names)
    if not names:
        st.info("Add a component name above.")
        st.stop()

    window = st.selectbox("Window", [30, 90, 180, 365], index=1,
                          format_func=lambda d: f"Last {d} days")

    @st.cache_data(ttl=900, show_spinner=False)
    def _component_rows(name: str) -> list:
        data = _get_json(RELEASES_API + "search", {"q": name, "limit": 300},
                         agent=f"Monitor:{name}")
        return (data or {}).get("data") or []

    _reset_fetch_errors()
    summaries = {}
    for name in names:
        rows = _component_rows(name)
        installed = st.session_state.get(f"installed_{name}", "")
        summaries[name] = (rows, monitor.summarize(name, rows, installed=installed, days=window))

    # All watched components at once, the way the site's feed sidebar does it.
    activity = {}
    for _rows, s in summaries.values():
        for m, v in s["by_month"].items():
            a = activity.setdefault(m, {"releases": 0, "advisories": 0})
            a["releases"] += v["releases"]; a["advisories"] += v["advisories"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Components", len(names))
    k2.metric(f"Releases, {window}d", sum(v["releases"] for v in activity.values()))
    k3.metric(f"Advisories, {window}d", sum(v["advisories"] for v in activity.values()))
    k4.metric("Months with activity", len(activity))
    if activity:
        st.line_chart([{"month": m, **v} for m, v in sorted(activity.items())],
                      x="month", y=["releases", "advisories"], height=200)
        st.caption(f"Releases and advisories per month across the watched "
                   f"components, {min(activity)} to {max(activity)}.")

    for name, (rows, s) in summaries.items():
        latest, rk = s["latest"], s["risk"]
        title = (f"{name} · v{latest['versionNumber']} ({s['days_ago']}d ago)"
                 if latest else f"{name} · no shipped release in the feed")
        band_icon = {"Low": "🟢", "Medium": "🟡", "High": "🟠", "Critical": "🔴"}[rk["band"]]
        with st.expander(f"{band_icon} {title} · risk {rk['band']} {rk['score']}", expanded=True):
            if not rows:
                st.warning("Nothing came back for this name — the feed may be down "
                           "or the name unknown. Check the vendor list in the Ask view.")
                continue
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Latest", f"v{latest['versionNumber']}" if latest else "—",
                      latest["versionReleaseDate"] if latest else None, delta_color="off")
            fc = s["forecast"]
            c2.metric("Next release (est.)", str(fc["date"]) if fc else "—",
                      f"every ~{fc['gap_days']}d over {fc['samples']} releases" if fc else
                      "fewer than 3 dated releases", delta_color="off")
            c3.metric("Advisories, 90d", rk["recent_advisories"],
                      " · ".join(f"{k} {v}" for k, v in sorted(rk["severity"].items())) or None,
                      delta_color="off")
            c4.text_input("Installed version", key=f"installed_{name}",
                          placeholder=latest["versionNumber"] if latest else "")
            if installed:
                if rk["behind"]:
                    st.warning(f"v{installed} is {rk['behind']} release(s) behind; "
                               f"{rk['cves_since_installed']} advisory(ies) filed since it shipped.")
                else:
                    st.success(f"v{installed} is current.")
            if s["upcoming"]:
                st.caption("Scheduled: " + ", ".join(
                    f"v{r['versionNumber']} {r['versionReleaseChannel']} on {r['versionReleaseDate']}"
                    for r in s["upcoming"][:4]))
            if s["by_month"]:
                st.bar_chart([{"month": m, **v} for m, v in s["by_month"].items()],
                             x="month", y=["releases", "advisories"], height=240)
            hcol, acol = st.columns(2)
            with hcol:
                st.markdown("**Version history**")
                st.dataframe([{"version": r["versionNumber"], "date": r["versionReleaseDate"],
                               "channel": r.get("versionReleaseChannel", ""),
                               "notes": r.get("versionReleaseNotes") or r.get("versionUrl") or ""}
                              for r in s["history"]], use_container_width=True, hide_index=True)
            with acol:
                st.markdown("**Latest advisories**")
                if s["advisories"]:
                    st.dataframe([{"severity": a.get("versionSeverity", ""),
                                   "date": a["versionReleaseDate"],
                                   "status": a.get("versionStatus", ""),
                                   "link": a.get("versionUrl", "")}
                                  for a in s["advisories"]],
                                 use_container_width=True, hide_index=True,
                                 column_config={"link": st.column_config.LinkColumn()})
                else:
                    st.caption("None in the feed.")
            st.caption("Risk = severity-weighted advisories in the last 90 days + version "
                       "drift from your installed version + staleness. A heuristic, not "
                       "the site's own score.")
    errs = _FETCH_ERRORS.get() or []
    if errs:
        st.error("Feed unreachable for: " + ", ".join(e["agent"].split(":")[1] for e in errs))
    st.stop()

if view == "Results":
    # Read-only: what the harness measured, worst queries first, plus the
    # admin's own correct/wrong clicks. Re-running evals stays in run_eval.py.
    runs = results_view.list_runs()
    if not runs:
        st.warning("No evaluation runs under results/. Run `python -m eval_harness.run_eval` first.")
        st.stop()
    run_id = st.selectbox("Evaluation run", runs)
    data = st.cache_data(show_spinner="Reading the run...")(results_view.load_run)(run_id)
    fb = results_view.feedback_tally()
    st.markdown("#### Aggregate per arm")
    cols = st.columns(len(data["aggregate"]) + 1)
    for c, a in zip(cols, data["aggregate"]):
        c.metric(f"{a['system']} · nDCG@3", f"{float(a['ndcg@3'] or 0):.2f}",
                 f"MRR {float(a['mrr'] or 0):.2f} · faith {float(a['faithfulness'] or 0):.2f}",
                 delta_color="off")
    cols[-1].metric("Your feedback", f"{fb['correct']} correct", f"{fb['wrong']} wrong",
                    delta_color="inverse")
    st.markdown("#### Which questions do well")
    for line in results_view.summarize(data["rows"]):
        st.markdown(f"- {line}")
    st.markdown("#### Per query, worst first")
    rows = sorted(data["rows"], key=lambda r: (r["ndcg@3"] is None, r["ndcg@3"] or 0))
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.stop()

# Query input
# Seeded on the first paint only. An empty box asks the visitor to invent a
# question before the demo will show them anything, while the one thing worth
# knowing about this app -- that it answers from live release notes and cites
# them -- is a single Run click away once the box is not empty. `not in`
# rather than a falsy check: Clear sets the key to "", and re-filling a box
# the visitor just emptied would fight them.
# Decision console is the default Ask layout: clean input, five tabs, live
# console. It owns its own input and renders nothing of the classic view below.
if console_mode:
    render_ask_view(result_limit, source, checks, detail_slot)
    st.stop()

if "main_query" not in st.session_state:
    st.session_state["main_query"] = examples[0]

query = st.text_input(
    "Ask about any software update, security vulnerability, or release:",
    placeholder='e.g. "Any critical Linux updates today?" or "What bugs were fixed in Chrome?"',
    key="main_query"
)

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    run_btn = st.button("Run Single Agent" if single_mode
                        else "Run Both & Compare" if compare_mode
                        else "Run Multi-Agent Pipeline",
                        type="primary", use_container_width=True)
    # A sidebar click (_submit) runs once, as if this had been pressed.
    run_btn = st.session_state.pop("auto_ask", False) or run_btn
with col2:
    # A callback, not an `if st.button(...)` body: the text box above is already
    # instantiated by the time the body runs, and Streamlit refuses to change a
    # widget's session key after that. Callbacks run before the rerun's widgets.
    def _clear_query():
        st.session_state["main_query"] = ""
        st.session_state.pop("reddit_id", None)
    st.button("Clear", use_container_width=True, on_click=_clear_query)

# The picked thread only applies while the box still holds its title.
reddit_id = st.session_state.get("reddit_id")
if reddit_id and st.session_state.get("reddit_title") != query:
    reddit_id = None

# ── PIPELINE EXECUTION ────────────────────────────────────

if run_btn and query and single_mode:
    # ── SINGLE-AGENT BASELINE ─────────────────────────────
    # Rendered before the pipeline branch and returning early: the sections
    # below report what the coordinating agents did, and this arm has none of
    # them. Showing their headings with "n/a" underneath would suggest the
    # baseline attempted the work and failed at it.
    st.markdown("---")
    with st.spinner("Single agent — retrieve, then answer..."):
        sa = run_single_agent(query, top_k=result_limit)

    st.markdown("### Single Agent (baseline)")
    st.caption(f"Arm `{sa['arm']}`" + (f" · model `{sa['model']}`" if sa["model"]
               else " · no model reachable, so the deterministic template "
                    "rendering ran instead of prose synthesis")
               + f" · {sa['elapsed']}s")
    if not show_details:
        st.markdown(f"**Q:** {query}")
        st.success(f"**A:** {_one_line(sa['answer'])}")
    else:
        st.info("**Raw question → retriever → one answer.** No temporal grounding, "
                "no vendor or intent detection, no query rewriting, no CVE agent, "
                "no RLAIF evaluator, no survey weighting, no yes/no tally. This is "
                "the arm the paper compares against, run on your question.")

        st.markdown("#### Answer")
        st.success(sa["answer"] or "_(the baseline returned nothing)_")

        docs = sa.get("docs") or []
        with st.expander(f"Documents it retrieved ({len(docs)})"):
            if not docs:
                st.caption("None — the raw query matched nothing.")
            for d in docs:
                title = d.get("title") or d.get("product") or "(untitled)"
                src = d.get("source") or d.get("kind") or "?"
                st.markdown(f"• **{title}**  ·  `{src}`")
                if d.get("url"):
                    st.caption(d["url"])

        st.caption("Switch **Answering mode** in the sidebar to run the same "
                   "question through the multi-agent pipeline and compare.")

    st.session_state["last_answer"] = {"query": query, "reddit_id": reddit_id, "arm": "single_agent"}

elif run_btn and query and compare_mode:
    # ── SIDE BY SIDE ──────────────────────────────────────
    # Same question, both arms, answers next to each other. The multi-agent
    # column is the pipeline's final answer only; switch mode to see its steps.
    st.markdown("---")
    left, right = st.columns(2)
    with left:
        st.markdown("### Single agent (baseline)")
        with st.spinner("retrieve, then answer..."):
            sa = run_single_agent(query, top_k=result_limit)
        st.success(sa["answer"] if show_details else _one_line(sa["answer"]))
        st.caption(f"`{sa['arm']}` · {len(sa.get('docs') or [])} document(s) · "
                   f"{sa['elapsed']}s")
    with right:
        st.markdown("### Multi-agent pipeline")
        with st.spinner("grounding, rewriting, 3 fetches, evaluating, presenting..."):
            t0 = time.time()
            results = run_pipeline(query, show_steps=False, limit=result_limit,
                                   yesno_on=yesno_on, unclear_as_no=unclear_as_no,
                                   survey_on=survey_on, source=source,
                                   reddit_id=reddit_id, checks=checks)
            presented = _present_answer(results["original_query"], results,
                                       model_spec=presenter_spec(),
                                       per_kind=result_limit)
        tc = results.get("top_comment")
        if tc and show_details:
            st.info(f"**Top-voted comment ({tc.get('score', 0)} points, "
                    f"u/{tc.get('author','')}):** {tc.get('body','')[:600]}")
        # The verdict is this arm's own output, so it belongs in this column
        # rather than outside the comparison: the baseline has no equivalent,
        # which is the difference the column is there to show.
        _decision_block(results, details=False)
        if show_details:
            render_answer(presented, key="cmp",
                          lead=answer_agent.verdict_lead(results.get("decision")))
        else:
            line = _answer_line(results, presented.text)
            if line:
                # Neutral only when a verdict led the paragraph: a `safe`
                # verdict adds no lead, and painting those blue too would make
                # every ordinary answer look qualified.
                led = answer_agent.verdict_lead(results.get("decision"))
                (st.info if led else st.success)(line)
        ev = results["evaluation"]
        st.caption(f"{ev['community_count']} community · {ev['release_count']} "
                   f"releases · {ev['cve_count']} CVE · quality {ev['quality']:.2f} · "
                   f"source `{source}` · {round(time.time() - t0, 1)}s")
    # Compare is the default view, so a catalog outage that only warned in the
    # other two branches was invisible to most visitors. Outside the columns:
    # it is a property of the run, not of either arm.
    _cat = _catalog_note()
    if _cat:
        st.warning(_cat)
    # The roster and the presenter line belong to the pipeline, and the
    # pipeline just ran -- but these two updates used to live only in the
    # multi-agent branch below. Compare mode left the sidebar reading "Idle --
    # statuses fill in after a run" with a finished run on screen beside it,
    # and that is now the default view, so it was the state most visitors saw.
    # The same argument as everywhere else here: report the run, not the
    # advertisement.
    agent_status_slot.markdown(_agent_table(results, presented, view=agent_view_key))
    presenter_slot.caption(_presenter_caption(presenter_spec(), presented))
    st.session_state["last_answer"] = {"query": query, "reddit_id": reddit_id, "arm": "compare"}

elif run_btn and query:

    # Pipeline steps display
    if show_pipeline:
        st.markdown("---")
        st.markdown("### Manager Agent — Think & Plan")
        (step_col0, step_col1, step_col2, step_col3, step_col4,
         step_col5) = st.columns(6)
        with step_col0:
            st.markdown("""<div class="agent-card">
                <b>Step 0</b><br>Temporal Grounder<br><small>rule-based, offline</small>
            </div>""", unsafe_allow_html=True)
        with step_col1:
            st.markdown("""<div class="agent-card">
                <b>Step 1</b><br>Query Rewriter<br><small>Llama 3.1 local</small>
            </div>""", unsafe_allow_html=True)
        with step_col2:
            st.markdown("""<div class="agent-card">
                <b>Step 2</b><br>Community Agent<br><small>Reddit Live API</small>
            </div>""", unsafe_allow_html=True)
        with step_col3:
            st.markdown("""<div class="agent-card">
                <b>Step 3</b><br>Release Notes Agent<br><small>Releases Live API</small>
            </div>""", unsafe_allow_html=True)
        with step_col4:
            st.markdown("""<div class="agent-card">
                <b>Step 4</b><br>CVE Agent<br><small>Security Live API</small>
            </div>""", unsafe_allow_html=True)
        with step_col5:
            st.markdown("""<div class="agent-card">
                <b>Step 5</b><br>Decision Gate<br><small>rule-based, model-free</small>
            </div>""", unsafe_allow_html=True)
        st.markdown("---")

    # Run the pipeline
    results = run_pipeline(query, show_steps=show_pipeline, limit=result_limit,
                           yesno_on=yesno_on, unclear_as_no=unclear_as_no,
                           survey_on=survey_on, source=source,
                           reddit_id=reddit_id, checks=checks)

    # `show_pipeline` is the "Show pipeline steps" switch. Only the plan strip
    # above consulted it, so unchecking the box left every per-agent section on
    # the page and the toggle stopped meaning what its label says. The feed-outage
    # warning and the yes/no verdict are deliberately outside these guards: an
    # outage is an error the reader has to see, and for a yes/no question the
    # tally is the answer, not narration about how it was reached.
    # Read outside the guard: the results tabs, the raw-data payload and the
    # answer's window note all use `tr`, and they render either way.
    tr = results["temporal"]

    window_note = ""
    if tr is not None and tr.window:
        a, b = tr.window
        window_note = (a.strftime("%b %d, %Y") if a == b
                       else f'{a.strftime("%b %d, %Y")} to {b.strftime("%b %d, %Y")}')

    with st.spinner("Answer Presenter Agent — writing a cited paragraph..."):
        t0 = time.time()
        presented = _present_answer(
            results["original_query"], results,
            model_spec=presenter_spec(), window_note=window_note,
            per_kind=result_limit,
        )
        present_secs = round(time.time() - t0, 1)

    # The roster now describes this run: which feeds answered, whether the
    # rewrite came from a model, how many advisories were separated out.
    agent_status_slot.markdown(_agent_table(results, presented, view=agent_view_key))
    presenter_slot.caption(_presenter_caption(presenter_spec(), presented))

    # The trace is what knows which sources the answer actually cited, so it is
    # built before the caption rather than inside the expander below: the
    # caption used to read `len(presented.evidence)` and call all of it "cited",
    # which on a ten-source run announced ten citations above a panel showing
    # two.
    trace = xai.explain(results["original_query"], presented.text,
                        presented.evidence)
    cited = [s for s in trace.sources if s["used"]]

    # ── DECISION ──────────────────────────────────────────
    # Above the paragraph, in both views: it is the part of the output a reader
    # can act on, and it is the claim the paper now makes.
    _decision_block(results, details=show_details)

    # ── ONE-LINE ANSWER ───────────────────────────────────
    # The default view: the question and one sentence. For a yes/no question
    # the tally is the answer. Outages stay visible either way -- an error the
    # reader has to see. Everything else is behind "Show details".
    yn = results.get("yesno")
    if not show_details:
        # The tally is the answer only when the question *is* the thread's
        # (picked from the sidebar). For a typed question a matched thread
        # with two non-committal comments reads "No -- No (2 users)", which
        # answers something else.
        if yn is not None and yn["answered"] and reddit_id:
            st.success(yesno.verdict_line(yn))
        else:
            # Same de-duplication as the compare column: the verdict block
            # above already carries the lead sentence.
            short = _answer_line(results, presented.text)
            if short:
                led = answer_agent.verdict_lead(results.get("decision"))
                (st.info if led else st.success)(short)
        # Nothing else when the model wrote it: the default view is the answer.
        # The exception is an answer the model did NOT write -- a guardrail
        # rejection falls back to rule-composed prose, and showing that with no
        # marker at all reads as a model answer, which is the confusion
        # _answer_caption exists to prevent. Details view carries it always.
        if presented.mode != "llm":
            st.caption(_answer_caption(presented, len(cited), present_secs)
                       + " · turn on **Show details** in the sidebar for the evidence.")
        for e in results.get("errors") or []:
            st.error(f"**{e['agent']} feed unreachable** — {e['error']}.")
        # Same rule as a feed outage: an error the reader has to see, in the
        # view that shows nothing else.
        _cat = _catalog_note()
        if _cat:
            st.warning(_cat)

    if show_details:
        if show_pipeline:
            # ── TEMPORAL GROUNDING RESULT ─────────────────────────
            st.markdown("### Temporal Grounder Agent")
            if tr is not None and tr.changed:
                tg1, tg2 = st.columns(2)
                with tg1:
                    st.info(f"**As asked:** {tr.original}")
                with tg2:
                    st.success(f"**Grounded:** {tr.query}")
                st.caption(f"Resolved {tr.describe()} — relative words are rewritten to "
                           f"absolute dates before retrieval, because no document "
                           f"contains the word “today”, only a date.")
            else:
                st.caption("No relative time expression in this query — nothing to ground. "
                           "(Version words like “latest” are left alone on purpose: they "
                           "are ordinal over releases, not a date.)")

        # ── FEED OUTAGES ──────────────────────────────────────
        # Named explicitly. The alternative this replaced was a document whose
        # title was the exception text, which the answer then cited as a source.
        if results.get("errors"):
            for e in results["errors"]:
                if e["agent"] == "NVD (crowded)":
                    st.warning(f"**NVD search crowded** — {e['error']}. The verdict does "
                               "not say Safe on a search that never reached this product.")
                    continue
                st.error(f"**{e['agent']} feed unreachable** — {e['error']}. "
                         "No documents from this feed are included below, and "
                         "nothing is cited from it.")
        _cat = _catalog_note()
        if _cat:
            st.warning(_cat)

        # ── SCREENED DOCUMENTS ────────────────────────────────
        # Dropping is silent to the model and loud here: the model never sees
        # the row, and the operator sees which row it was and what tripped it.
        # Without this the screen was only half a control -- it dropped the
        # document and told nobody, so an attempt on the corpus left no trace.
        if results.get("screened"):
            for d in results["screened"]:
                doc = d["doc"]
                title = (doc.get("title") or doc.get("text") or str(doc))[:120] \
                    if isinstance(doc, dict) else str(doc)[:120]
                st.warning(f"**Screened out ({d['pattern']})** — “{title}”")
            st.caption("These rows carried text addressed to the model rather than "
                       "to a reader. They were dropped before ranking, so nothing "
                       "below is retrieved from them and nothing cites them.")
        _guard_panel(results)

        gq = results.get("grounding")        # same: read by the raw-data payload

        if show_pipeline:
            # ── VENDOR + INTENT GROUNDING RESULT ──────────────────
            if gq is not None:
                st.markdown("### Vendor & Intent Grounder")
                vg1, vg2 = st.columns(2)
                with vg1:
                    if gq.vendors:
                        st.success("**Products:** " + ", ".join(
                            f"“{v.matched}” → `{v.name}`" for v in gq.vendors))
                    elif _catalog_note():
                        # Not a finding about the question: the catalog this
                        # was matched against is not the live one, so "none
                        # matched" may be the outage talking.
                        st.error("**Products:** none matched — and the catalog "
                                 "is degraded, so this may be the outage "
                                 "rather than a question that names no "
                                 "product. See the catalog warning above.")
                    else:
                        st.warning("**Products:** none matched the catalog — "
                                   "retrieval is not vendor-scoped for this question.")
                with vg2:
                    if gq.intent and gq.intent.confident:
                        st.success(f"**Intent:** {gq.intent.describe()}")
                    else:
                        st.warning(f"**Intent:** {gq.intent.describe() if gq.intent else 'not classified'}")
                if gq.rewritten != gq.original:
                    st.info(f"**Question as grounded:** {gq.rewritten}")
                excluded = results.get("advisories_excluded", 0)
                if excluded:
                    st.caption(
                        f"{excluded} CVE advisory row(s) excluded from the release pool. "
                        "A CVE record's version field is the *affected* version, not a "
                        "version that shipped — citing one as a release is what produced "
                        "answers like “Linux v25.642087.0”.")
                elif gq.intent and gq.intent.label == "security":
                    st.caption("Security question — advisories are kept and cited as "
                               "advisories, named by their CVE id rather than by the "
                               "affected-version string.")
                else:
                    # Reached when no intent was confident enough to route on. Saying
                    # "security question" here contradicted the line directly above it,
                    # which had just reported no clear intent.
                    st.caption("No intent was confident enough to narrow the search, so "
                               "every source is searched and advisories are cited as "
                               "advisories rather than as releases.")
                if gq.needs_clarification:
                    st.error("No product and no clear intent were found in this "
                             "question. The answer below is drawn from an unscoped "
                             "search — naming a product would make it specific.")

            # ── QUERY REWRITING RESULT ────────────────────────────
            st.markdown("### Query Rewriter Agent")
            rw_col1, rw_col2 = st.columns(2)
            with rw_col1:
                st.info(f"**Grounded input:** {results['grounded_query']}")
            with rw_col2:
                rw = results.get("rewrite")
                text = results['rewritten_query'] or results['original_query']
                if rw is not None and rw.mode == "llm":
                    st.success(f"**Rewritten** by {rw.model}: {text}")
                elif rw is not None:
                    # Never shown as model output. On a host with no reachable Ollama
                    # -- Streamlit Community Cloud, for one -- this is every run, and
                    # the heading above still reads "Llama 3.1 local".
                    st.warning(f"**Rewritten** by rule: {text}")
                    st.caption(f"Rule-based keyword expansion — {rw.note}. "
                               "The rewrite is blunter than a model's; retrieval still "
                               "runs on the grounded product term alongside it.")
                else:
                    st.success(f"**Rewritten:** {text}")
            fetched_on = results.get("release_phrasings") or results.get("fetch_phrasings", [])
            if len(fetched_on) > 1:
                st.caption("Fetched on every phrasing and unioned — " +
                           " · ".join(f"“{p}”" for p in fetched_on) +
                           ". The plain phrasing and the product term find the documents; "
                           "the dated one lets the window rank them.")

        # ── ANSWER FROM THE THREAD ────────────────────────────
        # For a picked (or matched) Reddit question the community already answered
        # it; the top-voted comment is that answer, shown before anything synthesised.
        yn = results.get("yesno")
        if yn is not None:
            st.markdown("### Poll")
            line = yesno.verdict_line(yn)
            (st.success if yn["answered"] else st.warning)(f"**{line}**")
            n = max(1, yn["yes"] + yn["no"] + (0 if yn.get("unclear_as_no") else yn["unclear"]))
            for k, lab in (("yes", "Yes"), ("no", "No"), ("unclear", "Unclear")):
                if k == "unclear" and yn.get("unclear_as_no"):
                    continue
                st.progress(yn[k] / n, text=f"{lab} · {yn[k]}")

        th = results.get("thread")
        if th is not None:
            st.markdown("### Answer from the thread")
            tc = results.get("top_comment")
            if tc:
                st.success(f"**Top-voted comment — {tc.get('score', 0)} points, "
                           f"u/{tc.get('author', '')}:**\n\n{tc.get('body', '')}")
                if tc.get("permalink"):
                    st.caption(f"{tc['permalink']}")
            else:
                st.warning("No comment from anyone other than the asker or a bot — "
                           "nothing to present as an answer.")
            others = [c for c in th.get("comments") or [] if c is not tc]
            # `vendor.attribution`, not a bare `r/` prefix: the questions feed
            # is Reddit today, so this reads the same -- but a row with no
            # subreddit rendered as a bare "(r/)", and the rule for naming a
            # document's origin lives in one place now rather than being
            # restated at each render site.
            _from = vendor.attribution(th)
            with st.expander(f"“{th.get('title', '')}”" + (f" ({_from})" if _from else "")
                             + f" — {len(others)} other comment(s), by score"):
                for c in sorted(others, key=lambda c: -(c.get("score") or 0)):
                    who = "asker" if c.get("is_submitter") else f"u/{c.get('author', '')}"
                    st.markdown(f"**{c.get('score', 0)}** · {who} — {c.get('body', '')[:300]}")
            st.markdown("---")

        # ── YES/NO CONSENSUS ──────────────────────────────────
        # Shown above the evaluator because for this shape of question it *is*
        # the answer, and a paragraph synthesised underneath it is elaboration.
        if yn is not None:
            st.markdown("### Yes/No Consensus")
            _from = vendor.attribution(yn["thread"])
            st.caption(f"Counted off the comments of “{yn['thread']['title']}”"
                       + (f" ({_from})" if _from else "")
                       + " — one vote per commenter, the person who asked "
                         "excluded.")
            if yn["thread"].get("url"):
                st.caption(f"{yn['thread']['url']}")
            if yn["asker_report"]:
                st.caption(f"The asker's own report: “{yn['asker_report'][:200]}”")
            with st.expander(f"Show the {len(yn['votes'])} comment(s) behind this count"):
                for v in yn["votes"]:
                    icon = {"yes": "🟥", "no": "🟩", "unclear": "⬜"}[v["stance"]]
                    st.markdown(f"{icon} **{v['stance'].upper()}** — {v['body'][:300]}")
                    if v["url"]:
                        st.caption(v["url"])
            st.markdown("---")

        if show_pipeline:
            # ── RLAIF EVALUATION METRICS ──────────────────────────
            st.markdown("### RLAIF Evaluator")
            ev = results["evaluation"]
            sv = ev.get("survey", {})
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Quality Score", f"{ev['quality']:.2f}/1.0",
                      delta=(f"{ev['quality'] - ev['quality_base']:+.2f} vs. count only"
                             if ev.get("survey_on") else None))
            m2.metric("RLAIF Signal", "✅ Positive" if ev["signal"]=="positive" else "⚠️ Retry")
            m3.metric("User-Priority Fit", f"{sv.get('score', 0):.2f}/1.0")
            m4.metric("Community Posts", ev["community_count"])
            m5.metric("Release Notes", ev["release_count"])
            m6.metric("CVE Results", ev["cve_count"])

            # ── SURVEY-INFORMED PRIORITIES ────────────────────────
            if sv:
                n = sv["n"]
                if ev.get("survey_on"):
                    st.caption(f"Quality blends retrieval volume with user-priority fit "
                               f"(0.7 / 0.3). Count alone would score {ev['quality_base']:.2f}.")
                else:
                    st.caption(f"Survey off — quality is retrieval volume alone. The fit "
                               f"against {n} respondents' priorities is still reported, "
                               f"it just does not move the score.")
                cov = ", ".join(f"{c['label']} ({c['respondents']}/{n})" for c in sv["covered"])
                miss = ", ".join(f"{m['label']} ({m['respondents']}/{n})" for m in sv["missing"])
                if cov:
                    st.success(f"**Speaks to:** {cov}")
                if miss:
                    st.warning(f"**Says nothing about:** {miss}")
                with st.expander(f"What the {n} surveyed users said they care about"):
                    st.caption("Counts are respondents who raised the priority — by "
                               "ticking it, writing about it, or both. Read from "
                               "`data/SoftwareUpdateSurvey.csv` on every run.")
                    for pr in survey.priorities():
                        hit = any(c["key"] == pr["key"] for c in sv["covered"])
                        matched = next((", ".join(c["matched"]) for c in sv["covered"]
                                        if c["key"] == pr["key"]), "")
                        st.markdown(f"{'🟢' if hit else '⚪️'} **{pr['label']}** — "
                                    f"{pr['respondents']}/{n} respondents "
                                    f"({pr['share']:.0%})"
                                    + (f" · matched on _{matched}_" if matched else ""))
                        if pr["quote"]:
                            st.caption(f"“{pr['quote'][:240]}”")

            timing = results["timing"]
            st.caption(f"⏱ Timing — Temporal: {timing.get('temporal',0)}s | Rewriter: {timing.get('rewriter',0)}s | Community: {timing.get('community',0)}s | Releases: {timing.get('releases',0)}s | CVE: {timing.get('cve',0)}s")

        st.markdown("---")

        # ── RESULTS TABS ──────────────────────────────────────
        tab1, tab2, tab3 = st.tabs([
            # The release tab counted advisories as releases, so a pool of four NVD
            # records and one kernel read as "Release Notes (5)" while the answer
            # below it said one release. Both numbers were right about different
            # things; only the label was wrong.
            f"Releases ({_n_shipped(results['releases'])})"
            + (f" + {len(results['releases']) - _n_shipped(results['releases'])} advisory"
               if len(results['releases']) > _n_shipped(results['releases']) else ""),
            f"Community Feedback ({len(results['community'])})",
            f"Security Discussion ({len(results['cve'])})",
        ])

        # Release Notes Tab
        with tab1:
            st.markdown("**Live software releases from releasetrain.io/api/v/**")
            if tr is not None and tr.window and results["releases"]:
                inside = sum(1 for r in results["releases"]
                             if matches_window(r.get("date", ""), tr) is True)
                st.caption(f"{inside} of {len(results['releases'])} shown releases fall "
                           f"inside {tr.window[0]} … {tr.window[1]}. Out-of-window results "
                           f"are kept and ranked last rather than dropped, so a quiet day "
                           f"still returns something to read.")
            if results["releases"]:
                for r in results["releases"]:
                    is_security = "SECURITY" in r.get("security", [])
                    has_breaking = len(r.get("breaking", [])) > 0
                    badge = "🔴 SECURITY" if is_security else ("🟡 BREAKING" if has_breaking else "🟢 UPDATE")
                    # Whether this release actually falls in the asked-about window.
                    # None = no window asked for, or an unparseable date: shown as
                    # nothing rather than as a miss.
                    in_win = matches_window(r.get("date", ""), tr) if tr is not None else None
                    win_badge = "" if in_win is None else (" in window" if in_win else " outside window")

                    with st.expander(f"{badge} {r['product']} v{r['version']} — {r['date']}{win_badge}"):
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.markdown(f"**Release Notes:** {r['notes'] or 'No notes available'}")
                            if r.get("breaking"):
                                st.warning(f"⚠️ Breaking changes: {', '.join(r['breaking'])}")
                            if r.get("security") and r["security"] != ["UNKNOWN"]:
                                st.error(f"🔐 Security type: {', '.join(r['security'])}")
                        with col2:
                            st.markdown(f"**Channel:** {r['channel']}")
                            if r.get("url"):
                                st.markdown(f"[View on GitHub]({r['url']})")
            else:
                st.info("No release notes found for this query.")

        # Community Feedback Tab
        with tab2:
            st.markdown("**Live community feedback — Reddit, vendor subreddits and press**")
            if results["community"]:
                # "Most relevant" is the default and it is the pool's own
                # order: the rank decides which documents survive the cut, so
                # showing them by date meant the panel never displayed the
                # ordering the answer was actually built from. The other two
                # stay as ways to re-read the same five rows.
                order = st.selectbox("Sort", ["Most relevant", "Newest first",
                                              "Oldest first", "Highest score"],
                                     key="community_sort", label_visibility="collapsed")
                if order == "Most relevant":
                    posts = list(results["community"])
                else:
                    posts = sorted(results["community"],
                                   key=(lambda p: p["score"] or 0) if order == "Highest score"
                                   else (lambda p: p["date"]),
                                   reverse=order != "Oldest first")
                for post in posts:
                    sentiment_class = "positive" if post["sentiment"]=="Positive" else "negative" if post["sentiment"]=="Negative" else "neutral"
                    icon = "🟢" if post["sentiment"]=="Positive" else "🔴" if post["sentiment"]=="Negative" else "🟡"

                    with st.expander(f"{icon} {post['title'][:80]}"):
                        col1, col2, col3 = st.columns(3)
                        # Markdown, not `st.metric`: a metric renders its value
                        # as one big non-wrapping line, which was fine for a
                        # subreddit and truncates a publisher -- "Tom's
                        # Hardware" showed as "Tom's H…", so the panel named
                        # the source by a prefix of its name.
                        col1.markdown(f"Source  \n**{vendor.attribution(post) or '—'}**")
                        col2.markdown(f"Score  \n**{post['score']}**")
                        col3.markdown(f"Date  \n**{post['date'] or '—'}**")

                        tags = []
                        if post.get("is_cve"): tags.append("CVE")
                        if post.get("is_update"): tags.append("Update")
                        if tags: st.markdown(" ".join(tags))
                        # Not "View on Reddit": the community pool carries
                        # press articles and vendor posts now, and the link
                        # goes wherever the document came from.
                        if post.get("url"): st.markdown(f"[View source]({post['url']})")
            else:
                st.info("No community feedback found for this query.")

        # CVE Tab
        with tab3:
            st.markdown("**Security findings — the CVE feed and the advisory catalogues**")
            if results["cve"]:
                for cve in results["cve"]:
                    with st.expander(f"{cve['title'][:80]}"):
                        col1, col2 = st.columns(2)
                        col1.markdown(f"Source  \n**{vendor.attribution(cve) or '—'}**")
                        col2.markdown(f"Date  \n**{cve['date'] or '—'}**")
                        if cve.get("tags"): st.markdown(f"**Tags:** {', '.join(cve['tags'])}")
                        if cve.get("url"): st.markdown(f"[View post]({cve['url']})")
            else:
                st.info("No CVE results found. Try adding 'CVE' or a specific version to your query.")

        # Raw data
        if show_raw:
            with st.expander("Raw API response data"):
                # `temporal` holds a dataclass, which st.json cannot serialise;
                # show its resolved fields instead of dropping the step from view.
                raw = dict(results)
                raw["temporal"] = {
                    "original": tr.original, "grounded": tr.query,
                    "resolved": [{"matched": a, "as": b} for a, b in tr.terms],
                    "window": [str(tr.start), str(tr.end)] if tr.window else None,
                } if tr is not None else None
                # Same reason: GroundedQuestion is a dataclass holding further
                # dataclasses. Show what it decided, not the object.
                raw["grounding"] = {
                    "rewritten": gq.rewritten,
                    "vendors": gq.vendor_names,
                    "intent": gq.intent.label if gq.intent else None,
                    "intent_scores": gq.intent.scores if gq.intent else None,
                    "citable_kinds": list(gq.citable_kinds),
                    "retrieval_phrasings": gq.retrieval_phrasings,
                    "needs_clarification": gq.needs_clarification,
                } if gq is not None else None
                _rw = results.get("rewrite")
                raw["rewrite"] = {"query": _rw.query, "mode": _rw.mode,
                                  "model": _rw.model, "note": _rw.note} \
                    if _rw is not None else None
                st.json(raw)

        # ── FINAL GROUNDED ANSWER ─────────────────────────────
        # The Answer Presenter agent turns the retrieved documents into one
        # readable paragraph and cites each claim in brackets. It reuses the
        # eval harness's provider layer, so the presenting model is configurable
        # (PRESENTER_MODEL in Streamlit secrets or the environment); with no model
        # reachable it composes the same shape by rule and says so, rather than
        # dressing rule-based text up as model output.
        st.markdown("---")
        st.markdown("### Final Answer")

        render_answer(presented, key="marag")

        st.caption(_answer_caption(presented, len(cited), present_secs))

        if presented.evidence:
            with st.expander("Why these sources, and which claim rests on which"):
                st.markdown(_xai_panel(trace))

    # ── LOG THE RUN ───────────────────────────────────────
    # Written after the answer exists, so the stored row is the whole run --
    # question, phrasings, retrieved documents in rank order, and which of them
    # the answer actually cited. `record_run` swallows its own failures and
    # returns None; a store that cannot write must not cost the user an answer
    # already on screen.
    #
    # A run is marked offline when any shown document came from the store
    # rather than the endpoint. Cache-served rows carry `_last_seen`, which a
    # freshly fetched row does not, so the flag is read off the documents
    # instead of guessed from an exception that never reached this scope.
    _db_run = get_store()
    if _db_run is not None:
        _served = (results["releases"] + results["community"] + results["cve"])
        _offline = any("_last_seen" in d for d in _served if isinstance(d, dict))
        _run_id = _db_run.record_run(
            dict(results,
                 # Same correction as the caption: `_cited` in the store is
                 # meant to mark the documents the answer used, and passing
                 # every retrieved url made the column true for all of them.
                 cited_keys=[s["url"] for s in cited if s["url"]]),
            answer=presented.text, offline=_offline)
        if _offline:
            st.warning("Some sources were unreachable — the documents above "
                       "were served from the local store, retrieved during an "
                       "earlier run. Dates on them are release dates, not "
                       "retrieval dates.")
        if _run_id is not None and show_details:
            st.caption(f"Logged as run #{_run_id} in the local store.")
    st.session_state["last_answer"] = {"query": query, "reddit_id": reddit_id, "arm": "marag"}

elif run_btn and not query:
    st.warning("Please enter a query first.")

# ── FEEDBACK ──────────────────────────────────────────────
# Outside the run branches on purpose: a button click reruns the script with
# `run_btn` False, so a button inside them would never see its own click. The
# answer it grades is the last one run, kept in session state; the click
# records it and the page keeps the answer visible.
_last = st.session_state.get("last_answer")
if _last:
    st.caption(f"Was this answer right? — “{_last['query']}”")
    c1, c2, _ = st.columns([2, 2, 5])
    for col, verdict, label in ((c1, "correct", "Correct"), (c2, "wrong", "Wrong")):
        if col.button(label, key=f"fb_{verdict}", use_container_width=True):
            results_view.record_feedback({"ts": datetime.now().isoformat(timespec="seconds"),
                                          **_last, "verdict": verdict})
            st.session_state.pop("last_answer")
            st.toast(f"Recorded as {verdict}.")
            st.rerun()

# ── FOOTER ────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#888; font-size:0.85rem;">
    Multi-Agent RAG System · Adaptive Multi-Agent RAG Architecture · University of the Pacific · 2026<br>
    Shradha Devendra Pujari · Dr. Solomon Berhe
</div>
""", unsafe_allow_html=True)
