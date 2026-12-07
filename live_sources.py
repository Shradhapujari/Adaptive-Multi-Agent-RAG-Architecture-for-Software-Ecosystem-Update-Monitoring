"""Live sources for questions the feeds can't answer -- console only.

The releasetrain.io feeds answer update questions: latest version, what
changed, which CVEs. People also ask whether a service is down, what an outage
was about, whether a version is still supported, which of two tools to pick,
how to fix an error, and whether a package is safe. Each of those gets one
fixed live source here, picked by `kind()`.

Console only. The paper's code (graph, decide, intent, grounding,
multiagent_rag_v3, eval_harness) must never import this: a live read in a
frozen replay is non-reproducible. tests/test_live_sources.py enforces it.

Web text never makes a green light. Only package advisories that have a fixed
release and a CVE id may reach the verdict (`package_safety`); everything else
feeds the answer paragraph, screened and wrapped like any web document.

ponytail: the type cues are hand rules. A wording they miss falls through to
the console's existing behaviour, which is the old answer, not a wrong one.
"""
from __future__ import annotations

import datetime as _dt
import re
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import graph
import intent
import temporal
import websearch

KINDS = ("package_safety", "down_now", "incident", "eol", "compare", "compat", "howto",
         "news", "general")
KIND_LABEL = {"package_safety": "Package safety", "down_now": "Is it down",
              "incident": "Incident", "eol": "End of life", "compare": "Comparison",
              "compat": "Compatibility", "howto": "How-to", "news": "News",
              "general": "General"}

# Statuspage hosts verified 2026-11-19 (/api/v2/summary.json answered).
STATUS_HOSTS = {
    "github": "www.githubstatus.com", "npm": "status.npmjs.org",
    "cloudflare": "www.cloudflarestatus.com", "openai": "status.openai.com",
    "reddit": "www.redditstatus.com", "vercel": "www.vercel-status.com",
    "docker": "www.dockerstatus.com", "discord": "discordstatus.com",
    "atlassian": "status.atlassian.com",
    # Verified 2026-11-26. Both spellings: status_product matches whole words.
    "stack overflow": "stackstatus.net", "stackoverflow": "stackstatus.net",
}

_STATUS_NAME = {"github": "GitHub", "npm": "npm", "cloudflare": "Cloudflare",
                "openai": "OpenAI", "reddit": "Reddit", "vercel": "Vercel",
                "docker": "Docker", "discord": "Discord", "atlassian": "Atlassian",
                "stack overflow": "Stack Overflow", "stackoverflow": "Stack Overflow"}
EOL_ALIASES = {"node": "nodejs", "node.js": "nodejs", "postgres": "postgresql",
               "k8s": "kubernetes"}

_I = re.I
# Types whose answer replaces the act/hold verdict -- unless the question also
# talks about an update or a security fix, in which case the verdict stays and
# the live docs are extra context. "Does Chrome 131 fix CVE-2024-1234?" reads
# as a how-to ("fix") and lost its "Patch now" before this (review, 2026-11-19).
ANSWER_ONLY = frozenset({"down_now", "incident", "eol", "compare", "compat", "howto",
                         "news", "general"})
_UPDATE_CUE = re.compile(r"\b(?:updat\w*|upgrad\w*|patch\w*|cves?|cve-\d+-\d+|vulnerab\w*"
                         r"|exploit\w*|security|safe|releases?|released)\b", re.I)
_PKG_CUE = re.compile(r"\b(?:package|library|module|npm|pip|pypi)\b", _I)
_SAFETY = re.compile(r"\b(?:safe|unsafe|vulnerab\w*|secure|malicious|compromised|backdoor\w*|cves?)\b", _I)
_DOWN = re.compile(r"\b(?:is|are)\b.*\bdown\b|\bdown (?:right )?now\b|\bnot (?:working|loading)\b", _I)
_INCIDENT = re.compile(r"\b(?:outages?|incidents?|went down|was down|disruptions?|downtime)\b", _I)
# One clause: up to a sentence end. A dot inside a name ("1.1.1.1",
# "Outlook.com") does not end it.
_CLAUSE = r"(?:[^.?!]|\.(?=\w))"
# "Why did AWS go down?", "Why was GitHub down in 2018?": the past tense with
# words between. Gated in _service_down.
_WENT_DOWN = re.compile(r"\b(?:go|gone|went|was|were|been)\b" + _CLAUSE + r"{0,40}?\bdown\b", _I)
# A phrasal "slow down" / "shutting down" is a machine after an update, not a
# service outage: left to the feed path.
_PHRASAL_DOWN = re.compile(r"\b(?:slow|shut|break|broke|back|turn|count|calm|cool|wind|scal|cut"
                           r"|let|put|tone|narrow|track|hunt|pin|boil|close|lock)\w*\s+down\b", _I)
# "my push", "our site": one user's problem, not the vendor's outage.
_OWN = re.compile(r"\b(?:my|our|mine|i|i'm|we)\b", _I)
# "Why did Git operations fail on GitHub in November 2025?": a past failure.
# "What happened with CrowdStrike in July 2024?" needs the date right after the
# name: "What happened to Microsoft's stock in 2024?" is not an outage.
_PAST_FAILURE = re.compile(r"\b(?:did|was|were)\b" + _CLAUSE + r"*\b(?:fail\w*|break|broke|broken"
                           r"|stop(?:ped)? working|crash\w*)\b"
                           r"|\bwhat happened (?:with|to) (?:the )?[\w.]+(?: [\w.]+)? (?:in|on|during)\b", _I)
# A stated date: a year or a month name. "recently" is not one: "What happened
# to Microsoft recently?" is news. "may" counts only before a day or year.
_STATED_DATE = re.compile(r"\b(?:19|20)\d\d\b|\bmay \d|\b(?:"
                          + "|".join(m for m in temporal._MONTHS if m != "may") + r")\b", _I)
_EOL = re.compile(r"\bend[- ]of[- ]life\b|\beol\b|\bstill supported\b|\bend of support\b"
                  r"|\bsupport(?:ed)? (?:until|ends?)\b", _I)
_CHOOSE = re.compile(r"\bshould i (?:use|pick|choose|go with|learn)\b.*\bor\b"
                     r"|\bwhich (?:should|is better)\b", _I)
# "Postgres or MySQL for a new project?": two capitalised names either side of "or".
_A_OR_B = re.compile(r"\b[A-Z][\w.+#-]* or [A-Z][\w.+#-]*")
_COMPAT = re.compile(r"\bcompatib\w*|\bworks? with\b|\bdoes \S+(?: \S+)? support\b", _I)
# Two catalog products and how they sit together: "Does Docker work on macOS?",
# "macOS plus Docker", "Will macOS 26 break Docker Desktop?". Read only when
# grounding found two products, so "works on my machine" is not one. No bare
# "with"/"and": "Any issues with Chrome and Firefox?" asks about each.
_PAIR_COMPAT = re.compile(r"\b(?:on|plus|under|together|alongside|work\w*|run(?:s|ning)?"
                          r"|break\w*|broke\w*|support\w*)\b", _I)
_HOWTO = re.compile(r"\bhow (?:do|can|to|should)\b|\berror\b|\bfix\b|\bexception\b|\bfailed\b", _I)
_ERRNO = re.compile(r"\bE[A-Z]{3,}\b")          # EACCES, ENOENT: case-sensitive
# "Is zoom better or teams?": lowercase names slip past _A_OR_B.
_BETTER_OR = re.compile(r"\bbetter\b[^?]*\bor\b|\bor\b[^?]*\bbetter\b", _I)
# News and general questions need a positive cue: "no update cue" alone sent
# 145 of the 500 benchmark questions here, real update reports among them
# ("iOS 26.3 WiFi/RAM issues?"); these cues send about 20 (2026-11-21).
# Bare "recently"/"lately" are left out: "Recent Chrome issues?" is a bug report.
_NEWS = re.compile(r"\b(?:what happened|happening|going on with|news|this week)\b", _I)
_GENERAL = re.compile(r"^\s*(?:what (?:is|are)|what's|how does|explain|why (?:does|is))\b", _I)
# A security word, a breakage word or a version/build number keeps the feed
# verdict even without an intent cue: "Was Chrome hacked recently?", "Why is
# Firefox crashing?", "What is Chrome 131?" (review, 2026-11-22). Losing a
# verdict costs more than an update answer to a general question.
_ISSUE_CUE = re.compile(r"\b(?:hack\w*|0[- ]?days?|bugs?|backdoor\w*|malicious|malware|infect\w*"
                        r"|flag\w*|breach\w*|leak\w*|password\w*|issues?|problems?|broken"
                        r"|break\w*|crash\w*|slow\w*|glitch\w*|regression\w*|freez\w*|fail\w*)\b"
                        r"|\b\d+(?:\.\d+)*\b|\b\d{2}H\d\b", _I)

_VERSION = re.compile(r"\bv?(\d+(?:\.\d+)+)\b")
_NAME = r"([a-z0-9][\w.-]*[a-z0-9]|[a-z0-9])"
_NOT_A_NAME = {"the", "a", "an", "is", "it", "this", "that", "my", "any", "on", "in",
               "of", "for", "to", "use", "using", "safe"}
_INSTALL = re.compile(r"\b(pip|npm)\s+install\s+" + _NAME, _I)
_BEFORE_CUE = re.compile(_NAME + r"\s+(?:package|library|module|npm|pip|pypi)\b", _I)
_IS_VERSIONED = re.compile(r"\bis\s+(?:the\s+)?" + _NAME + r"\s+v?\d+(?:\.\d+)+", _I)


def has_package_cue(query: str) -> bool:
    """Does the question name a package ecosystem ("npm", "pip", "package")?"""
    return bool(_PKG_CUE.search(query or ""))


def status_product(query: str) -> Optional[str]:
    """The STATUS_HOSTS key the question names, if any."""
    q = query.lower()
    return next((p for p in STATUS_HOSTS if re.search(rf"\b{re.escape(p)}\b", q)), None)


def _ecosystem(query: str) -> Optional[str]:
    if re.search(r"\b(?:pip|pypi|python (?:package|library|module))\b", query, _I):
        return "PyPI"
    if re.search(r"\b(?:npm|yarn|node (?:package|module))\b", query, _I):
        return "npm"
    return None


def package_ref(query: str) -> Optional[Tuple[str, Optional[str], Optional[str]]]:
    """(name, ecosystem, version) for a package the question names, or None."""
    name = None
    for rx in (_INSTALL, _BEFORE_CUE, _IS_VERSIONED):
        for m in rx.finditer(query):
            cand = m.group(m.lastindex).lower()
            # "Is lodash 4.17.20 npm safe?": the word before the cue is the
            # version; the name is found by _IS_VERSIONED instead.
            if cand not in _NOT_A_NAME and not re.fullmatch(r"v?\d+(?:\.\d+)*", cand):
                name = cand
                break
        if name:
            break
    if not name:
        return None
    after = query[query.lower().index(name) + len(name):]
    v = _VERSION.search(after)
    return name, _ecosystem(query), v.group(1) if v else None


def _service_failed(q: str) -> bool:
    """A past failure at a service with its own incident source, at a stated
    time or in a named region, not the asker's own, with no update in the question (an update
    keeps the verdict)."""
    return bool(_PAST_FAILURE.search(q) and incident_product(q)
                and (_STATED_DATE.search(q) or _region_vendor(q))
                and not _UPDATE_CUE.search(q) and not _OWN.search(q))


def _service_down(q: str) -> bool:
    """A past "went down" at a known service or at a stated time. Not a
    phrasal "slowing down", not the asker's own machine, no update."""
    return bool(_WENT_DOWN.search(q) and (incident_product(q) or _STATED_DATE.search(q))
                and not _PHRASAL_DOWN.search(q) and not _UPDATE_CUE.search(q)
                and not _OWN.search(q))


def catalog_package(query: str, vendors: Sequence[str] = ()) -> bool:
    """Is this a safety question about a catalog product at a version, which
    may also be a PyPI or npm package?

    kind() keeps a catalog product on its feeds, which is right for "Is
    Firefox 128.0 safe?". A library's feeds are often empty, though: lodash's
    last release is from 2021 and its CVEs are older than the CVE window, so
    "Is lodash 4.17.20 safe?" read "I cannot find that information" while OSV
    lists four fixed advisories (2026-12-03). The app asks OSV beside the
    feeds. package_safety checks only registries that released the asked
    version, so a browser version that no registry has adds nothing.
    """
    q = query or ""
    ref = package_ref(q) if _SAFETY.search(q) else None
    return bool(ref and ref[2] and ref[0] in {v.lower() for v in vendors})


def answer_only(kind_: Optional[str], query: str) -> bool:
    """Does the live answer stand in for the verdict? Package safety decides
    this from its own result (no OSV verdict row -> no verdict)."""
    return kind_ in ANSWER_ONLY and not _UPDATE_CUE.search(query or "")


def kind(query: str, vendors: Sequence[str] = ()) -> Optional[str]:
    """Which live type the question is, in KINDS precedence order, or None."""
    q = query or ""
    ref = package_ref(q) if has_package_cue(q) and _SAFETY.search(q) else None
    # A bare "package" leaves a catalog product on the feeds ("Is the firefox
    # package safe?"); a named ecosystem does not. "npm" is itself a catalog
    # product, so no npm package ever reached OSV: "Is lodash npm safe?" read
    # npm CLI release notes (2026-11-28).
    if ref and (not vendors or (ref[1] and ref[0] not in ("npm", "pip", "yarn", "pypi"))):
        return "package_safety"
    if _DOWN.search(q) and status_product(q):
        return "down_now"
    if _INCIDENT.search(q) or _DOWN.search(q) or _service_down(q) or _service_failed(q):
        return "incident"
    if _EOL.search(q):
        return "eol"
    if (graph._COMPARE_RE.search(q) or _CHOOSE.search(q) or _A_OR_B.search(q)
            or _BETTER_OR.search(q)):
        return "compare"
    if _COMPAT.search(q) or (len(set(vendors)) >= 2 and _PAIR_COMPAT.search(q)):
        return "compat"
    if _HOWTO.search(q) or _ERRNO.search(q):
        return "howto"
    # Anything the classifier calls an update question keeps the feed path.
    if _UPDATE_CUE.search(q) or _ISSUE_CUE.search(q) or intent.classify(q).confident:
        return None
    if _NEWS.search(q):
        return "news"
    if _GENERAL.search(q):
        return "general"
    return None


# ─────────────────────────────────────────────────────────── fetchers

def _get_json(url: str, post: Optional[dict] = None, timeout: int = 10):
    """(data, error). Never raises: a dead source is reported, not a crash."""
    import requests
    try:
        r = (requests.post(url, json=post, timeout=timeout) if post is not None
             else requests.get(url, timeout=timeout))
        if r.status_code >= 400:
            return None, f"HTTP {r.status_code}"
        return r.json(), None
    except ValueError:
        return None, "not JSON"
    except Exception as e:  # noqa: BLE001
        return None, type(e).__name__


def _doc(hit: dict, label: str, date: str = "", host: str = "") -> Optional[dict]:
    """A hit screened and wrapped like every web doc, then labelled."""
    d = websearch._to_doc(0, hit)
    if d:
        d.update(label=label, source="live", date=date,
                 host=host or websearch._host(d["url"]))
    return d


def _web_docs(hits: List[dict], news: bool) -> List[dict]:
    out = []
    for h in hits:
        url = str(h.get("href") or h.get("url") or "")
        host = websearch._host(url)
        if news:
            date = str(h.get("date") or "")[:10]
            import guardrail
            pub = guardrail.scrub(guardrail.normalize(str(h.get("source") or "")))[0].strip()[:60] or host
            label = f"News - {pub}" + (f", {date}" if date else "")
        else:
            date, label = "", f"Web - {host}"
        d = _doc(h, label, date, host)
        if d:
            out.append(d)
    return sorted(out, key=lambda d: d["date"], reverse=True)   # undated ("") last


def _meta(kind_: str, source: str, docs: list, error, resolved: bool) -> dict:
    return {"kind": kind_, "source": source, "n": len(docs), "error": error,
            "resolved": resolved}


def _down_now(query: str):
    product = status_product(query)
    host = STATUS_HOSTS[product]
    data, err = _get_json(f"https://{host}/api/v2/summary.json")
    if err or not isinstance(data, dict):
        docs, meta = _news(query)
        meta.update(kind="down_now", error=f"{_STATUS_NAME[product]} status page: {err or 'bad reply'}"
                    + (f"; {meta['error']}" if meta["error"] else ""))
        return docs, meta
    name = _STATUS_NAME[product]
    text = f"{name} status: {(data.get('status') or {}).get('description', 'unknown')}."
    for i in data.get("incidents") or []:
        text += (f" Incident: {i.get('name', '')} - {i.get('status', '')}"
                 f" (updated {str(i.get('updated_at', ''))[:16]}).")
    short = host.removeprefix("www.")
    date = _dt.date.today().isoformat()   # read now; page.updated_at is a settings edit
    d = _doc({"title": f"{name} status", "body": text, "url": f"https://{host}"},
             f"Status page - {short}", date, short)
    docs = [d] if d else []
    return docs, _meta("down_now", f"{name} status page", docs, None, True)


# "Is Stack Overflow down?" -> "Stack Overflow". Only this shape names its
# subject plainly enough to filter on; "Microsoft outage" etc. are left alone.
_DOWN_SUBJECT = re.compile(r"\b(?:is|are)\s+(?:the\s+|my\s+)?(.+?)\s+(?:down|not (?:working|loading))\b", _I)
_SQUASH = lambda s: re.sub(r"\W+", "", str(s).lower())  # noqa: E731


def down_subject(query: str) -> str:
    """"Stack Overflow" for "Is Stack Overflow down?", else ""."""
    m = _DOWN_SUBJECT.search(query or "")
    return m.group(1) if m else ""


def about_subject(query: str, docs: List[dict]) -> List[dict]:
    """`docs` naming the service an "Is X down?" question asks about; all of
    them for any other question. A news search for "Is Stack Overflow down?"
    returned AI-coding news that never named it, and the answer quoted it; the
    web fallback's generic "is it down" checkers let the model say a made-up
    service was down (sweep / live, 2026-11-25/26)."""
    subject = _SQUASH(down_subject(query))
    if not subject:
        return docs
    return [d for d in docs
            # The url counts: a vendor's own page (github.blog) names it there.
            if subject in _SQUASH(" ".join(str(d.get(k, "")) for k in ("title", "text", "detail", "url")))]


def _news(query: str, kind_: str = "incident", timelimit: Optional[str] = "m", window=None):
    """`window` (a TemporalResolution) drops hits dated outside it before the
    news-or-text choice: five December AWS stories made the text search for
    "Why did AWS go down in October 2025?" never run (live, 2026-12-03).
    ponytail: an undated hit is kept, as on every web search."""
    subject = down_subject(query)
    keep = lambda docs: [d for d in about_subject(query, docs)  # noqa: E731
                         if window is None
                         or temporal.matches_window(d.get("date", ""), window) is not False]
    span = ", last month" if timelimit else ""
    hits, err = websearch.search(query, timelimit=timelimit, news=True)
    docs = keep(_web_docs(hits, news=True))
    if docs:
        return docs, _meta(kind_, f"DuckDuckGo news{span}", docs, None, False)
    hits2, err2 = websearch.search(query, timelimit=timelimit)
    docs = keep(_web_docs(hits2, news=False))
    # An error only when nothing came back: a failed news search the text
    # search made up for isn't worth a "search failed" beside the results.
    if not docs and subject and (hits or hits2):
        within = " in the last month" if timelimit else ""
        err2 = f"no news or web result{within} names {subject}"
    return docs, _meta(kind_, f"DuckDuckGo{span}", docs,
                       None if docs else (err2 or err), False)


# ───────────────────────────────────── first-party incident reports
#
# "What was the outage about?" has one party who knows: the vendor. Its status
# history and post-incident report are a different class of evidence from the
# press repeating them, so they are fetched first, marked `first_party`, and
# shown ahead of the news. Still web text: screened and wrapped like the rest.
FIRST_PARTY_TIER = "First-party incident report"
HISTORY_MAX = 3      # the paragraph cites four web docs; leave room for the press
GCP_HISTORY = "https://status.cloud.google.com/incidents.json"
_GCP = ("google cloud", "gcp")
# Where a vendor publishes its own account, besides a Statuspage host. A
# "host/path" entry counts only that path: aws.amazon.com also carries
# customer posts, so only its post-event summaries (/message/) are the
# vendor's. Hosts seen serving one (2026-12-03); any other host is press.
# ponytail: a hand list, like websearch.VENDOR_DOMAINS; extend it as vendors
# show up in questions.
INCIDENT_DOMAINS = {
    "microsoft": ("azure.status.microsoft",), "azure": ("azure.status.microsoft",),
    "aws": ("aws.amazon.com/message",),
    "google cloud": ("status.cloud.google.com",), "gcp": ("status.cloud.google.com",),
    "cloudflare": ("blog.cloudflare.com",),
    "crowdstrike": ("crowdstrike.com",),
    "github": ("github.blog", "blog.github.com"),
    "discord": ("discord.com/blog",),
    "atlassian": ("atlassian.com/engineering",),
}


# Products asked about by their own name: "GCS uploads", "Entra sign-in",
# "the 1.1.1.1 resolver". Each reads its vendor's incident history. Only
# names that mean the product: "Teams", "Lambda" or "Workers" alone do not.
INCIDENT_ALIASES = {
    "google cloud": ("gcs", "google cloud storage", "vertex ai", "bigquery", "gke",
                     "compute engine", "cloud run", "cloud sql"),
    "aws": ("amazon s3", "s3", "ec2", "kinesis", "cloudfront", "dynamodb", "route 53",
            "amazon web services"),
    "azure": ("entra", "azure ad", "seamless sso", "front door"),
    "microsoft": ("microsoft 365", "office 365", "m365", "outlook.com", "microsoft teams"),
    "cloudflare": ("1.1.1.1", "workers kv"),
    "atlassian": ("jira", "confluence", "bitbucket"),
    "github": ("github actions", "github pages", "copilot"),
}
# A cloud region names its vendor and places the failure: us-central1 and
# europe-west2 are Google Cloud, us-east-1 and ap-northeast-1 are AWS.
_REGIONS = (("google cloud", re.compile(
                r"\b(?:us|europe|asia|australia|northamerica|southamerica|me|africa)-[a-z]+\d\b", _I)),
            ("aws", re.compile(r"\b(?:us|eu|ap|sa|ca|me|af|il|mx)-[a-z]+-\d\b", _I)))


def _region_vendor(q: str) -> Optional[str]:
    return next((v for v, rx in _REGIONS if rx.search(q)), None)


def incident_product(query: str) -> Optional[str]:
    """The vendor with a known first-party incident source the question
    names: by its own name, by one of its products, or by one of its regions."""
    q = (query or "").lower()
    named = lambda p: re.search(rf"\b{re.escape(p)}\b", q)  # noqa: E731
    return (next((p for p in (*STATUS_HOSTS, *INCIDENT_DOMAINS) if named(p)), None)
            or next((v for v, ps in INCIDENT_ALIASES.items() if any(named(p) for p in ps)), None)
            or _region_vendor(q))


def _vendor_page(d: dict, mine: Sequence[str]) -> bool:
    """Did the vendor write this hit? Its host, or its host and path."""
    from urllib.parse import urlparse
    path = urlparse(d.get("url", "")).path
    for m in mine:
        host, _, prefix = m.partition("/")
        if websearch._on(d["host"], (host,)) and path.startswith("/" + prefix):
            return True
    return False


def _statuspage_rows(data: dict, host: str = ""):
    """(title, body, url, started) per incident."""
    incidents = data.get("incidents")
    for i in incidents if isinstance(incidents, list) else []:
        if not isinstance(i, dict):
            continue
        ups = [u for u in i.get("incident_updates") or [] if isinstance(u, dict)]
        # The postmortem says why, the resolution says what fixed it; then the rest.
        rank = {"postmortem": 0, "resolved": 1}
        said = " ".join(str(u.get("body") or "").strip()
                        for u in sorted(ups, key=lambda u: rank.get(u.get("status"), 2)))
        start, end = str(i.get("created_at") or ""), str(i.get("resolved_at") or "")
        name = str(i.get("name") or "")
        # A url per incident: citations are deduplicated by url.
        url = str(i.get("shortlink") or (f"https://{host}/incidents/{i['id']}" if i.get("id") else ""))
        yield (name, f"{name} ({i.get('impact', 'unknown')} impact), {start[:16]} to "
                     f"{end[:16] or 'unresolved'} UTC. {said}", url, start)


def _gcp_rows(data: list):
    for i in data:
        if not isinstance(i, dict):
            continue
        start, end = str(i.get("begin") or ""), str(i.get("end") or "")
        desc = str(i.get("external_desc") or "")
        last = i.get("most_recent_update")
        report = str(last.get("text") or "") if isinstance(last, dict) else ""
        uri = i.get("uri") or (f"incidents/{i['id']}" if i.get("id") else "")
        yield (desc, f"{desc} ({i.get('severity', 'unknown')} severity, {i.get('service_name', '')}), "
                     f"{start[:16]} to {end[:16] or 'unresolved'} UTC. {report}",
               f"https://status.cloud.google.com/{uri}", start)


def _history(product: Optional[str], res) -> Tuple[List[dict], str, Optional[str]]:
    """(docs, source name, error) from the vendor's own incident history, cut
    to the asked window when the question names one. ("", None) when the
    vendor has no structured history to read."""
    if product in STATUS_HOSTS:
        host, name = STATUS_HOSTS[product], _STATUS_NAME[product]
        data, err = _get_json(f"https://{host}/api/v2/incidents.json")
        rows = _statuspage_rows(data, host) if isinstance(data, dict) else None
    elif product in _GCP:
        host, name = "status.cloud.google.com", "Google Cloud"
        data, err = _get_json(GCP_HISTORY)
        rows = _gcp_rows(data) if isinstance(data, list) else None
    else:
        return [], "", None
    source = f"{name} status history"
    if rows is None:
        return [], source, f"{source}: {err or 'bad reply'}"
    short, docs, oldest = host.removeprefix("www."), [], None
    # Newest first whatever order the feed uses: HISTORY_MAX keeps the latest.
    for title, body, url, start in sorted(rows, key=lambda r: r[3], reverse=True):
        day = start[:10]
        parsed = temporal._parse_date(day) if day else None
        oldest = parsed or oldest
        # ponytail: an incident is placed by its UTC start day; one that began
        # before the window and ran into it is missed.
        if res.window and temporal.matches_window(day, res) is not True:
            continue
        d = _doc({"title": title, "body": body, "url": url or f"https://{host}"},
                 f"Status page - {short}" + (f", {day}" if day else ""), day, short)
        if d:
            docs.append(d)
        if len(docs) == HISTORY_MAX:
            break
    # The feeds hold only the latest incidents (Statuspage 50; Google Cloud
    # about a year). An older window is "we could not ask", not "nothing".
    if not docs and res.window and oldest and res.window[1] < oldest:
        return [], source, f"{source} reaches back only to {oldest.isoformat()}"
    return docs, source, None


def _incident(query: str):
    """The vendor's own account first, then the press. meta["first_party"]
    counts the documents from the vendor; an unread history is an error, so
    the reader can tell "the vendor said nothing" from "we could not ask"."""
    product = incident_product(query)
    res = temporal.resolve_temporal(query)
    own, source, herr = _history(product, res)
    # "Last month" finds nothing about July 2024.
    old = res.window and (temporal.now().date() - res.window[0]).days > 31
    # The search is cut to a month at most; the asked window is the history's cut.
    press, meta = _news(query, "incident", None if old else "m", window=res)
    mine = INCIDENT_DOMAINS.get(product, ())
    if product in STATUS_HOSTS:
        mine += (STATUS_HOSTS[product].removeprefix("www."),)
    theirs = [d for d in press if _vendor_page(d, mine)]
    docs = own + theirs + [d for d in press if d not in theirs]
    for d in theirs:
        # Found by a news search, but the vendor wrote it: "News - Microsoft"
        # would read as press to the presenter and to the reader.
        d["label"] = f"Vendor report - {d['host']}" + (f", {d['date']}" if d["date"] else "")
    for d in own + theirs:
        d.update(first_party=True, tier=FIRST_PARTY_TIER)
    n = len(own) + len(theirs)
    # "No press names GitHub" beside the vendor's own report is noise.
    errors = [e for e in (herr, None if own else meta["error"]) if e]
    meta.update(n=len(docs), first_party=n, resolved=n > 0,
                source="; ".join(x for x in (source if own else "", meta["source"]) if x),
                error="; ".join(errors) or None)
    return docs, meta


@lru_cache(maxsize=1)
def _eol_slugs() -> frozenset:
    """endoflife.date's product slugs. A failed fetch raises, so it isn't cached."""
    data, err = _get_json("https://endoflife.date/api/all.json")
    if err or not isinstance(data, list):
        raise LookupError(err or "bad reply")
    return frozenset(data)


_WORD = re.compile(r"[a-z0-9][\w.+-]*", _I)
_NAME_BEFORE_VERSION = re.compile(r"\b([a-z][\w.+-]*)\s+v?(\d+(?:\.\d+)*)\b", _I)


def _eol(query: str, today: Optional[_dt.date] = None):
    site_err = None
    try:
        slugs = _eol_slugs()
    except LookupError as e:
        slugs, site_err = frozenset(), str(e)
    m = _NAME_BEFORE_VERSION.search(query)
    # The name before the version, or (no version) a capitalised word: any
    # word at all let "should I go with Deno" pick Go and state it as fact.
    words = ([m.group(1).lower()] if m else
             [w.lower() for w in _WORD.findall(query) if w[:1].isupper()])
    slug = word = None
    for w in words:
        cand = EOL_ALIASES.get(w, w)
        if cand in slugs:
            slug, word = cand, w
            break
    if not slug:
        name = m.group(1).lower() if m else ""
        hits, err = websearch.search(f"{name} end of life" if name else query)
        docs = _web_docs(hits, news=False)
        if site_err:
            return docs, _meta("eol", "DuckDuckGo (endoflife.date unreachable)", docs,
                               f"endoflife.date: {site_err}" + (f"; {err}" if err else ""), False)
        return docs, _meta("eol", "DuckDuckGo (not on endoflife.date)", docs, err, False)
    cycles, err = _get_json(f"https://endoflife.date/api/{slug}.json")
    if err or not isinstance(cycles, list):
        return [], _meta("eol", "endoflife.date", [], err or "bad reply", True)
    vm = re.search(rf"\b{re.escape(word)}\s+v?(\d+(?:\.\d+)*)", query, _I)
    asked = vm.group(1) if vm else None
    pick = [c for c in cycles if asked and (str(c.get("cycle")) == asked
                                            or asked.startswith(f"{c.get('cycle')}."))][:1]
    pick = pick or cycles[:4]

    today = today or _dt.date.today()

    def when_(eol) -> str:
        # Settle past vs future here: the presenter isn't told today's date and
        # read "end of life 2025-10-31" as still supported a year later.
        if eol is False:
            return "still supported, no end-of-life date yet"
        if eol is True:
            return "support ended (date not given)"
        try:
            days = (_dt.date.fromisoformat(str(eol)) - today).days
        except ValueError:
            return f"end of life {eol}"
        n = abs(days)
        span = f"{n // 365} year{'s' * (n >= 730)}" if n >= 365 else f"{n} day{'s' * (n != 1)}"
        if days < 0:
            return f"support ended {eol} ({span} ago, as of {today})"
        return f"supported until {eol} ({span} left, as of {today})"

    def line(c):
        when = when_(c.get("eol"))
        return f"{word.capitalize()} {c.get('cycle')}: {when}, latest {c.get('latest', '?')}"

    text = "; ".join(line(c) for c in pick) + "."
    label = f"endoflife.date - {word}" + (f" {pick[0].get('cycle')}" if len(pick) == 1 else "")
    d = _doc({"title": f"{word} end of life", "body": text,
              "url": f"https://endoflife.date/{slug}"}, label, "", "endoflife.date")
    docs = [d] if d else []
    return docs, _meta("eol", "endoflife.date", docs, None, True)


# "Postgres or MySQL", "Rust vs. Go", "Postgres better than MySQL": the two
# names either side. "this or that" isn't a pair of products.
_PAIR = re.compile(r"\b([A-Za-z][\w.+#-]*)\s+(?:or|vs\.?|versus|compared to|better than)"
                   r"\s+([A-Za-z][\w.+#-]*)", re.I)
_NOT_A_PRODUCT = {"this", "that", "it", "them", "one", "the", "a", "an", "not", "and"}


def _compare_query(query: str) -> str:
    """"A vs B" when the question names a pair, else the question itself:
    "A vs B" pulls comparison articles, a full sentence pulls forum noise."""
    m = _PAIR.search(query)
    if m and not {m.group(1).lower(), m.group(2).lower()} & _NOT_A_PRODUCT:
        return f"{m.group(1)} vs {m.group(2).rstrip('.?,')}"
    return query


def _plain(kind_: str, query: str, timelimit: Optional[str], source: str):
    hits, err = websearch.search(query, timelimit=timelimit)
    docs = _web_docs(hits, news=False)
    return docs, _meta(kind_, source, docs, err, False)


def fetch(kind_: str, query: str) -> Tuple[List[dict], dict]:
    """(docs, meta) for one of the answer-only types. meta: kind, source, n,
    error, resolved (the product was found by name in a structured source)."""
    if kind_ == "down_now":
        return _down_now(query)
    if kind_ == "incident":
        return _incident(query)
    if kind_ == "news":
        return _news(query, kind_)
    if kind_ == "eol":
        return _eol(query)
    if kind_ == "compat":
        return _plain(kind_, query, "y", "DuckDuckGo, last year")
    if kind_ == "compare":
        return _plain(kind_, _compare_query(query), None, "DuckDuckGo")
    return _plain(kind_, query, None, "DuckDuckGo")


# ─────────────────────────────────────────────── package safety (OSV)

OSV_QUERY = "https://api.osv.dev/v1/query"
_REGISTRY = {"PyPI": ("https://pypi.org/pypi/{}/json", lambda d: (d.get("info") or {}).get("version")),
             "npm": ("https://registry.npmjs.org/{}/latest", lambda d: d.get("version"))}


def _newer(fix: str, version: str) -> bool:
    """Is `fix` a later release than `version`? An unparseable pair counts as
    a fix, so the advisory is cited as fixable rather than called unfixed."""
    from packaging.version import InvalidVersion, Version
    try:
        return Version(fix) > Version(version)
    except InvalidVersion:
        return True


def _vkey(v: str):
    """Sort key: real version order where parseable, text order after."""
    from packaging.version import InvalidVersion, Version
    try:
        return (0, Version(v), "")
    except InvalidVersion:
        return (1, Version("0"), v)


def _unread(err) -> Optional[str]:
    """A lookup error that leaves the registry unread: anything but 404."""
    return err if err and err != "HTTP 404" else None


def _latest(name: str, ecosystem: str) -> Tuple[Optional[str], Optional[str]]:
    """(latest version, error that left the registry unread)."""
    url, read = _REGISTRY[ecosystem]
    data, err = _get_json(url.format(name))
    return (read(data) if not err and isinstance(data, dict) else None), _unread(err)


# One release's own page: present only if that version was published there.
_RELEASE = {"PyPI": "https://pypi.org/pypi/{}/{}/json", "npm": "https://registry.npmjs.org/{}/{}"}


def _released(name: str, ecosystem: str, version: str) -> Tuple[bool, Optional[str]]:
    data, err = _get_json(_RELEASE[ecosystem].format(name, version))
    return (not err and isinstance(data, dict)), _unread(err)


def _registries(name: str, eco: Optional[str], asked: Optional[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """(ecosystem, version to check) for every registry the question can mean,
    and the registries that could not be read.

    A named ecosystem is the one. Otherwise every registry that has the
    package -- with an asked version, every one that released it: PyPI holds
    placeholders under most popular npm names, and taking the first registry
    that knew the name checked PyPI jsonwebtoken for "Is the jsonwebtoken
    package 8.5.0 safe?" and called it clean; npm jsonwebtoken 8.5.0 has
    three CVE advisories (live, 2026-12-02). A registry that timed out is
    unread, not absent: reading it as absent made the same question PyPI-only
    and clean whenever npm was slow.
    """
    out, unread = [], []
    for e in ([eco] if eco else ["PyPI", "npm"]):
        if asked and not eco:
            ok, err = _released(name, e, asked)
            v = asked if ok else None
        else:
            v, err = _latest(name, e)
            v = (asked or v) if v else None
        if err:
            unread.append(f"{e}: {err}")
        elif v:
            out.append((e, v))
    return out, unread


def package_safety(query: str) -> dict:
    """OSV advisories for the package the question names.

    verdict_docs: advisories with a CVE id and a fix newer than the checked
    version -- the only live evidence allowed near the verdict, because
    "Patch now" is then advice the user can follow. answer_docs: every
    advisory, unfixed and CVE-less ones included, for the paragraph. A clean
    result is stated, never turned into a green light. When the name is on
    more than one registry, each is checked and every line names its own.
    """
    out = {"verdict_docs": [], "answer_docs": []}
    ref = package_ref(query)
    if not ref:
        return out | {"meta": _meta("package_safety", "OSV", [], "no package named", False)}
    name, eco, asked = ref
    found, unread = _registries(name, eco, asked)
    if unread:
        # One unread registry is no clean answer for the others either.
        return out | {"meta": _meta("package_safety", "OSV", [], "; ".join(unread), True)}
    if not found:
        where = eco or "PyPI or npm"
        return out | {"meta": _meta("package_safety", "OSV", [],
                                    f"{name}{' ' + asked if asked else ''} not found on {where}", False)}
    source = "OSV via " + "; ".join(f"{e}, {name} {v}" for e, v in found)
    import guardrail
    for eco, version in found:
        who = f"{eco} {name}" if len(found) > 1 else name
        data, err = _get_json(OSV_QUERY, post={"version": version,
                                               "package": {"name": name, "ecosystem": eco}})
        if err or not isinstance(data, dict):
            # One unread registry is no clean answer for the others either.
            return {"verdict_docs": [], "answer_docs": [],
                    "meta": _meta("package_safety", source, [], err or "bad reply", True)}
        seen: set = set()
        before = len(out["answer_docs"])
        for v in data.get("vulns") or []:
            vid = str(v.get("id", ""))
            ids = {str(a).upper() for a in [vid, *(v.get("aliases") or [])]}
            # One flaw, several databases: OSV files each requests CVE as a GHSA
            # and a PYSEC entry, so 3 CVEs read "6 advisory document(s)" (live,
            # 2026-11-28). The first entry for a shared id stands for all of them.
            if ids & seen:
                continue
            seen |= ids
            cves = [a for a in [vid, *(v.get("aliases") or [])] if str(a).upper().startswith("CVE-")]
            # Release fixes only: GIT ranges carry commit SHAs, which aren't a
            # release anyone can install; and only this package's entries.
            fixes = [ev["fixed"] for aff in v.get("affected") or ()
                     if str((aff.get("package") or {}).get("name") or name).lower() == name.lower()
                     for rg in aff.get("ranges") or () if rg.get("type") in ("ECOSYSTEM", "SEMVER")
                     for ev in rg.get("events") or () if "fixed" in ev]
            newer = [f for f in fixes if _newer(f, version)]
            summary = guardrail.scrub(guardrail.normalize(str(v.get("summary") or v.get("details") or "")[:300]))[0]
            url = f"https://osv.dev/vulnerability/{vid}"
            date = str(v.get("published") or "")[:10]
            if newer:
                fix = min(newer, key=_vkey)
                text = (f"{who} {version}: {vid} ({', '.join(cves) or 'no CVE id'}) {summary}. "
                        f"Fixed in {fix}.")
                if cves:
                    out["verdict_docs"].append({"title": vid, "text": text, "body": text, "url": url,
                                                "notes": text, "product": name, "version": version,
                                                "source": "cve", "is_cve": True, "date": date,
                                                "tier": "OSV"})   # the Sources table's attribution
            else:
                text = f"{who} {version}: unfixed advisory {vid}, no fixed release yet. {summary}"
            d = _doc({"title": vid, "body": text, "url": url}, f"OSV - {vid}", date, "osv.dev")
            if d:
                out["answer_docs"].append(d)
        if len(out["answer_docs"]) == before:
            d = _doc({"title": f"{who} {version}", "url": f"https://osv.dev/list?q={name}",
                      "body": f"OSV: no known advisories against {who} {version}."},
                     f"OSV - {who} {version}", "", "osv.dev")
            if d:
                out["answer_docs"].append(d)
    return out | {"meta": _meta("package_safety", source, out["answer_docs"], None, True)}
