"""Bounded web-search fallback (GR-2): one DuckDuckGo hop when the local lake
is ABSENT, and never otherwise.

Why this lives outside `graph.py`. The graph is network-free by construction so
the eval harness can replay it byte-for-byte; this module does live HTTP, so it
is an *orchestration-layer* escalation the caller runs only after `graph.run`
has already returned ABSENT on a healthy fetch. The escalation is bounded: at
most one search, at most `limit` results, and if the web is also empty of a
verifiable version / date / CVE the caller still abstains. The thesis is
unchanged -- "answer when the evidence exists, abstain when it does not" -- the
lake is just no longer the only place evidence can exist.

The eval harness must NOT import this: its fetches go through the recorded
corpus, and a live web read in a replay is non-reproducible. It is referenced
only from `app_1.py`'s ABSENT path.

Untrusted by default. A forum page is community text from the open web, so every
snippet is NFKC/zero-width-screened (`guardrail.screen`) and wrapped
`[untrusted:community] ... [/untrusted]` exactly like a Reddit body, and the
egress guardrail still validates any CVE id the answer cites against these very
documents. DuckDuckGo is optional: with no backend installed `available()` is
False and `fallback()` returns no documents, so the ABSENT path degrades to the
old honest abstention rather than erroring.

    pip install ddgs      # enables the live path
"""
from __future__ import annotations

import os
import re
import time
from typing import List, Optional, Tuple

import graph
import guardrail

# Off unless MARAG_WEB_FALLBACK=1. A live web read in a frozen benchmark is
# non-reproducible, and the console reads this flag rather than forcing it on.
ENABLE_WEB_FALLBACK = os.environ.get("MARAG_WEB_FALLBACK", "") == "1"

MAX_RESULTS = 5
UNTRUSTED = "[untrusted:community] {body} [/untrusted]"
_VER = re.compile(r"\bv?\d+(?:\.\d+){1,3}\b")
_CVE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I)


def available() -> bool:
    """True when a DuckDuckGo backend is importable."""
    try:
        import ddgs  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        try:
            import duckduckgo_search  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False


_sleep = time.sleep

# ddgs's "auto" text backend includes Brave, which cloaks every result link as
# "/go/v1/<token>" (decoded in the browser by WASM): no host, so `trusted()`
# dropped every Brave hit and the vendor search came back empty (ddgs 9.16.1,
# 2026-12-10). These are auto's other engines; a name a ddgs version lacks is
# skipped with a warning.
TEXT_BACKENDS = "duckduckgo,yahoo,startpage,mojeek,wikipedia,grokipedia"


def _ddg(query: str, limit: int, timelimit: Optional[str], news: bool) -> List[dict]:
    """One DuckDuckGo call. Raises on a blocked or failed search. Isolated so
    the self-check can substitute it and run offline."""
    kw = {"max_results": limit} | ({"timelimit": timelimit} if timelimit else {})
    try:
        from ddgs import DDGS  # type: ignore
        if not news:
            kw["backend"] = TEXT_BACKENDS
    except Exception:  # noqa: BLE001
        from duckduckgo_search import DDGS  # type: ignore
    with DDGS() as ddg:
        return list((ddg.news if news else ddg.text)(query, **kw))


def search(query: str, limit: int = MAX_RESULTS, timelimit: Optional[str] = None,
           news: bool = False) -> Tuple[List[dict], Optional[str]]:
    """(hits, error). DuckDuckGo throttles by raising -- the "empty" searches
    seen 2026-11-19 were exceptions the old code swallowed into [] -- so a
    failure gets one retry after 2 s. An empty result is the web having
    nothing and is returned at once: retrying it cost 2 s per genuine miss.
    `error` is None for a real miss, so the console can tell "search blocked"
    from "the web has nothing".

    A hit whose link has no host (a cloaked redirect path) can be neither
    cited nor filtered by host, so it is dropped; when that leaves nothing,
    the search says so rather than reading as a miss."""
    if not available():
        return [], "no backend"
    err = None
    for attempt in range(2):
        try:
            hits = _ddg(query, limit, timelimit, news)
            kept = [h for h in hits if _host(str(h.get("href") or h.get("url") or ""))]
            return kept, ("search returned no usable links" if hits and not kept else None)
        except Exception as e:  # noqa: BLE001 -- a dead search is reported, not raised
            err = f"search failed: {type(e).__name__}"
        if attempt == 0:
            _sleep(2)
    return [], err


def _raw_search(query: str, limit: int) -> List[dict]:
    """Raw hits from DuckDuckGo: [{title, body, href}], [] on a miss or failure."""
    return search(query, limit)[0]


def _to_doc(i: int, hit: dict) -> Optional[dict]:
    """One raw hit → a pool document, screened and tagged, or None if it
    survives nothing after screening."""
    title = str(hit.get("title") or "").strip()
    body = str(hit.get("body") or hit.get("snippet") or "").strip()
    url = str(hit.get("href") or hit.get("url") or "").strip()
    # A news body often opens with its own headline; prefixing it read it twice.
    lead = "" if body.lower().startswith(title.lower()) else f"{title}. "
    raw = guardrail.normalize(f"{lead}{body}")   # NFKC, zero-width and format chars gone
    if guardrail.screen({"title": title, "text": body}) is not None:  # tripped the injection screen
        return None
    scrubbed, _ = guardrail.scrub(raw)   # secrets redacted
    return {
        "doc_id": f"web{i}",
        "title": title,
        "text": UNTRUSTED.format(body=scrubbed),
        "url": url,
        "source": "web",
        "kind": "community",            # treated as community tier for citable_kinds
        "tier": "Web search",
        "versions": _VER.findall(raw),
        "cves": [c.upper() for c in _CVE.findall(raw)],
    }


def fallback_query(question: str, window=None, has_product: bool = True) -> str:
    """The open search for `fallback`: the question, plus the month a window
    names and "software update" when no product says what the question is
    about. "What broke in September?" as typed returned "September in
    History" pages (demo sweep 7, 2026-12-01)."""
    q = question.strip().rstrip("?").strip()
    if window and (window[0].year, window[0].month) == (window[1].year, window[1].month) \
            and window[0] != window[1]:
        q += f" {window[0]:%B %Y}"
    return q if has_product else f"{q} software update"


def fallback(query: str, limit: int = MAX_RESULTS) -> Tuple[List[dict], dict]:
    """The bounded escalation. Returns (docs, meta).

    `meta`: {"backend": bool, "n": int, "used": bool}. `used` is True whenever
    the search was attempted (so the console can say "GR-2 fired, 0 results"
    distinctly from "GR-2 not available").
    """
    if not available():
        return [], {"backend": False, "n": 0, "used": False}
    hits, err = search(query, limit)
    docs = [d for d in (_to_doc(i, h) for i, h in enumerate(hits)) if d]
    return docs, {"backend": True, "n": len(docs), "used": True, "error": err}


# ─────────────────────────────────────────────── trusted vendor pages
#
# The feeds say *that* an advisory exists; the vendor's own release post says
# what the release fixed, in the vendor's words. Those posts are on the open
# web, so they are searched the same keyless way (DuckDuckGo) and kept only
# when the host is the vendor's own or an advisory authority. Anything else a
# search returns is dropped, not ranked lower.
#
# ponytail: a hand list keyed by grounding's vendor names; extend it as
# products show up, or read it from data/vendor_kb.json if it grows past a page.
VENDOR_DOMAINS = {
    "chrome": ("chromereleases.googleblog.com", "chromium.org"),
    "firefox": ("mozilla.org",),
    "edge": ("learn.microsoft.com", "msrc.microsoft.com"),
    "windows": ("support.microsoft.com", "msrc.microsoft.com", "learn.microsoft.com"),
    "macos": ("support.apple.com",), "ios": ("support.apple.com",),
    "safari": ("support.apple.com",),
    "python": ("python.org",), "django": ("djangoproject.com",),
    "node.js": ("nodejs.org",), "nodejs": ("nodejs.org",),
    "linux": ("kernel.org",), "ubuntu": ("ubuntu.com",),
    "fedora": ("fedoraproject.org", "fedoramagazine.org"),
    "debian": ("debian.org",), "openssl": ("openssl.org",),
    "postgresql": ("postgresql.org",), "kubernetes": ("kubernetes.io",),
    "docker": ("docs.docker.com",), "android": ("source.android.com",),
    "rust": ("rust-lang.org",),
}
# How, why and what-changed questions: the vendor's site is searched for the
# question itself, and the pages keep the search's own order.
# ponytail: three cue shapes; widen when a sweep shows an explanatory question missed.
_EXPLAIN = re.compile(r"^\s*(?:how|why)\b|\bwhat(?:'s| is)? new\b|\bchang(?:e|es|ed)\b"
                      r"|\bchangelog\b", re.I)
ADVISORY_DOMAINS = ("nvd.nist.gov", "cisa.gov", "cve.org", "osv.dev")
_HOST = re.compile(r"^https?://([^/]+)", re.I)
# DuckDuckGo leads a snippet with the page date: "Oct 1, 2026 · The Stable ..."
# or, for a fresh page, "2 days ago · Here are expedited security releases".
_LEAD_DATE = re.compile(r"^\s*([A-Z][a-z]{2,8}\.? \d{1,2}, \d{4})\s*[·\-–]\s*")
_LEAD_AGO = re.compile(r"^\s*(\d+) (minute|hour|day|week)s? ago\s*[·\-–]\s*")


def _host(url: str) -> str:
    m = _HOST.match(url or "")
    return m.group(1).lower().removeprefix("www.") if m else ""


def _on(host: str, domains) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _lead_date(body: str, today=None) -> Tuple[str, str]:
    """("2026-10-01", body without the date) or ("", body)."""
    from datetime import date as _date, datetime, timedelta
    ago = _LEAD_AGO.match(body or "")
    if ago:
        n, unit = int(ago.group(1)), ago.group(2)
        days = {"minute": 0, "hour": 0, "day": n, "week": 7 * n}[unit]
        return ((today or _date.today()) - timedelta(days=days)).isoformat(), body[ago.end():]
    m = _LEAD_DATE.match(body or "")
    if not m:
        return "", body or ""
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%b. %d, %Y"):
        try:
            return datetime.strptime(m.group(1), fmt).date().isoformat(), body[m.end():]
        except ValueError:
            pass
    return "", body


def trusted(query: str, vendors, limit: int = MAX_RESULTS) -> Tuple[List[dict], dict]:
    """Vendor and advisory pages that answer `query`, newest first.

    At most two searches: one scoped to the first vendor's own site, one open
    search filtered to every trusted host. Returns (docs, meta) like
    `fallback`; meta also names the hosts searched.

    The site search is "<vendor> security fixes <Month YYYY>", not the
    question: "what bugs were fixed recently" matches the boilerplate every
    Chrome post carries ("Many of our security bugs are detected using...")
    and returned posts from 2025; the month put October's bug list first.
    A how/why/what-changed question is searched as asked instead: "What
    changed in Python 3.13?" read the month's security posts, and "How do I
    roll back a Docker image?" Docker's security announcements (sweep 7).
    ponytail: current month only; add last month if early-month runs come back thin.
    """
    from datetime import date as _date
    named = [str(v).lower() for v in (vendors or ()) if str(v).lower() in VENDOR_DOMAINS]
    own = [d for v in named for d in VENDOR_DOMAINS[v]]
    allowed = tuple(dict.fromkeys(own)) + ADVISORY_DOMAINS
    if not available():
        return [], {"backend": False, "n": 0, "used": False, "hosts": list(allowed)}
    month = _date.today().strftime("%B %Y")
    # "Why is Chrome vulnerable to CVE-..." is still a security question: it
    # wants the newest advisory, not the question's own search rank.
    explain = bool(_EXPLAIN.search(query or "")) and graph.asks(query) != "cve"
    scoped = query if explain else f"{named[0]} security fixes {month}" if own else ""
    searches = ([f"{scoped} site:{own[0]}"] if own else []) + [query]
    docs, seen, errs = [], set(), []
    for q in searches:
        hits, err = search(q, limit * 2)
        if err:
            errs.append(err)
        for hit in hits:
            url = str(hit.get("href") or hit.get("url") or "").strip()
            host = _host(url)
            if not _on(host, allowed) or url in seen:
                continue
            seen.add(url)
            date, body = _lead_date(str(hit.get("body") or hit.get("snippet") or ""))
            doc = _to_doc(len(docs), {"title": hit.get("title"), "body": body, "href": url})
            if doc:
                doc.update(source="web_trusted", tier="Vendor / official web",
                           host=host, date=date, body=guardrail.scrub(body)[0])
                docs.append(doc)
    if not explain:  # newest fixes first; an explanation keeps relevance order
        docs.sort(key=lambda d: d["date"], reverse=True)
    docs = docs[:limit]
    # An error only when every search failed: one blocked search of two is
    # still an answer from the other.
    error = errs[0] if len(errs) == len(searches) else None
    return docs, {"backend": True, "n": len(docs), "used": True, "hosts": list(allowed),
                  "error": error}


# ─────────────────────────────────────────────────────────── self-check

def _demo() -> None:
    import websearch as W
    # Offline: substitute the raw searcher so the module is exercised with no
    # network and no DDG backend installed.
    W._sleep = lambda s: None  # type: ignore
    W._ddg = lambda q, limit, timelimit, news: [  # type: ignore
        {"title": "Node.js 24.9.0 released", "body": "v24.9.0 ships 2026-10-01, fixes CVE-2026-5555.",
         "href": "https://nodejs.org/en/blog"},
        {"title": "", "body": "​zeroｗidth junk", "href": "https://example.org/x"},   # screened/scrubbed
    ]
    W.available = lambda: True  # type: ignore
    docs, meta = W.fallback("latest node version", limit=5)
    assert meta["used"] and meta["backend"] and meta["n"] == 2 and meta["error"] is None, meta
    assert docs[0]["source"] == "web" and docs[0]["kind"] == "community"
    assert docs[0]["text"].startswith("[untrusted:community]") and docs[0]["text"].endswith("[/untrusted]")
    assert "24.9.0" in docs[0]["versions"] and "CVE-2026-5555" in docs[0]["cves"]
    # The gate reads the wrapped text and still finds the version.
    import graph
    ev, _, vals = graph.classify("latest Node.js version?", docs, kind="version")
    assert ev is graph.Evidence.SUFFICIENT and "24.9.0" in vals, (ev, vals)
    # Trusted: only the vendor's own host or an advisory authority survives,
    # the page date is read off the snippet, and newest comes first.
    W._ddg = lambda q, limit, timelimit, news: [  # type: ignore
        {"title": "Stable Channel Update for Desktop", "href":
         "https://chromereleases.googleblog.com/2026/10/stable.html",
         "body": "Oct 1, 2026 · The Stable channel has been updated to 154.0.8037.97."},
        {"title": "Chrome bug megathread", "href": "https://www.reddit.com/r/chrome/x",
         "body": "Sep 3, 2026 · anyone else?"},
        {"title": "CVE-2026-1 Detail", "href": "https://nvd.nist.gov/vuln/detail/CVE-2026-1",
         "body": "Sep 9, 2026 · Use after free in Skia."},
    ]
    docs, meta = W.trusted("chrome bugs fixed", ["chrome"])
    assert [d["host"] for d in docs] == ["chromereleases.googleblog.com", "nvd.nist.gov"], docs
    assert docs[0]["date"] == "2026-10-01" and docs[0]["body"].startswith("The Stable")
    assert docs[0]["source"] == "web_trusted" and meta["n"] == 2 and meta["error"] is None
    # No backend → no documents, so the ABSENT path abstains as before.
    W.available = lambda: False  # type: ignore
    assert W.fallback("anything") == ([], {"backend": False, "n": 0, "used": False})
    print("ok — websearch")


if __name__ == "__main__":
    _demo()
