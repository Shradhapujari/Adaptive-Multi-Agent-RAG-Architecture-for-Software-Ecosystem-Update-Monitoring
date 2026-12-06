"""
Multi-Agent RAG Demo — with real Ollama LLM
============================================
Same architecture as v2 but Query Rewriter now uses
Llama 3.1 via Ollama for intelligent query rewriting.

Run:
    python multiagent_rag_v3.py          # interactive
    python multiagent_rag_v3.py demo     # all 3 demo queries
"""

import json, os, re, time, sys, urllib.request
import tokens as _tokens
from pathlib import Path
from agent_rules import rules_block

DATA_PATH = Path(__file__).parent / "data" / "enhanced_automated_sentiment_results.json"

# Live API endpoints
RELEASES_API = "https://releasetrain.io/api/v/"
REDDIT_API   = "https://releasetrain.io/api/reddit/query/positive"
CVE_API      = "https://releasetrain.io/api/reddit/query/cve"
# LLM / AI model releases. Served by the same /api/v/ collection; entries are
# distinguished by versionProductType (and by product name for providers whose
# type field is not set). See LLM_PRODUCT_TYPES / LLM_PRODUCT_NAMES below.
LLM_API      = "https://releasetrain.io/api/v/"

# Product types that identify an LLM release in the versions collection.
LLM_PRODUCT_TYPES = {"llm", "ai", "ai_model", "aimodel", "model", "genai"}

# Fallback identification by product name, for entries whose versionProductType
# is missing or generic. Matched on word boundaries against versionProductName
# -- a bare substring test classifies "Opusflow" and "Falcon Framework" as
# model releases and injects them into Tier 1 as verified AI records.
#
# Names are split by how much they can be trusted alone. A name in
# LLM_PRODUCT_NAMES_STRONG identifies a model on its own. A name in
# LLM_PRODUCT_NAMES_WEAK is a real English word or a short token that collides
# with unrelated software -- "opus" the audio codec, "falcon" the Python web
# framework and the CrowdStrike agent, "sonnet"/"haiku" the poetry forms, the
# "o1"/"o3" that appear in build strings -- so it only counts when the vendor
# brand corroborates it.
LLM_PRODUCT_NAMES_STRONG = {
    "gpt", "chatgpt", "claude",
    "gemini", "palm",
    "llama", "codellama", "llama.cpp",
    "mistral", "mixtral", "codestral",
    "deepseek", "qwen", "grok",
    "ollama", "vllm", "lmstudio",
}

LLM_PRODUCT_NAMES_WEAK = {
    "o1", "o3", "codex",
    "sonnet", "opus", "haiku",
    "gemma", "phi", "command-r", "falcon",
}

# Back-compat: the flat set some call sites still import.
LLM_PRODUCT_NAMES = LLM_PRODUCT_NAMES_STRONG | LLM_PRODUCT_NAMES_WEAK

# Vendors that ship models. Used to corroborate a weak product-name hit.
LLM_VENDOR_BRANDS = {
    "openai", "anthropic", "google", "deepmind", "google deepmind",
    "meta", "meta ai", "mistral", "mistral ai", "alibaba", "deepseek",
    "xai", "x ai", "microsoft", "tii", "cohere", "nvidia", "ai21",
    "stability", "stability ai", "hugging face", "huggingface",
}

# Generic AI vocabulary that makes a *question* worth asking the LLM feed
# about, even when it names no specific model.
LLM_QUERY_HINTS = {
    "llm", "llms", "ai", "genai", "model", "models", "foundation model",
    "language model", "chatbot", "embedding", "embeddings", "transformer",
    "inference", "frontier model",
}


def _boundary_res(names):
    """Compile word-boundary matchers for names that may contain . or -."""
    return [re.compile(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])")
            for n in sorted(names)]


_LLM_NAME_RES_STRONG = _boundary_res(LLM_PRODUCT_NAMES_STRONG)
_LLM_NAME_RES_WEAK   = _boundary_res(LLM_PRODUCT_NAMES_WEAK)
_LLM_QUERY_RES       = _boundary_res(
    LLM_PRODUCT_NAMES_STRONG | LLM_VENDOR_BRANDS | LLM_QUERY_HINTS)


def query_mentions_llm(query) -> bool:
    """True when the question plausibly concerns an LLM / AI model.

    The LLM feed is only reachable through a per-term search endpoint, so
    querying it costs one HTTP round trip per term. Running that on every
    question -- including "latest Ubuntu kernel" -- buys nothing and adds
    seconds to each retrieval, so gate on the question first.
    """
    q = (query or "").lower()
    if not q.strip():
        return False
    return any(rx.search(q) for rx in _LLM_QUERY_RES)

SYNONYMS = {
    "linux":["linux","ubuntu","debian","kernel","fedora","redhat"],
    "security":["security","vulnerability","cve","patch","exploit","advisory"],
    "bug":["bug","defect","issue","error","crash","regression"],
    "fix":["fix","patch","resolve","resolved","hotfix","bugfix"],
    "update":["update","upgrade","release","version","changelog"],
    "critical":["critical","severe","high","urgent","important","major"],
    "python":["python","pip","pypi","cpython"],
    "chrome":["chrome","chromium","browser","google"],
    "windows":["windows","microsoft","win11","win10"],
    "macos":["macos","mac","apple","osx"],
    "linux":["linux","ubuntu","debian","kernel","fedora"],
    "nodejs":["nodejs","node","npm","javascript"],
    "grafana":["grafana","monitoring","dashboard","metrics"],
    "django":["django","python","web","framework"],
    "vscode":["vscode","editor","ide","microsoft"],
}

def expand_terms(query):
    terms = set(query.lower().split())
    expanded = set(terms)
    for t in terms:
        for base,syns in SYNONYMS.items():
            if t in syns or t==base: expanded.update(syns)
    return expanded

def release_row(v: dict) -> dict:
    """The demo app's release-row shape, read off a raw `/api/v/` record.

    Carried on the ranked document as `release_row` rather than flattened into
    it, because this pipeline's own document shape is load-bearing: `notes` and
    `is_cve` at the top level would change what `vendor.classify_record` — and
    so `doc_kind`, and so an eval arm's `citable_kinds` filter — decides about
    a Linux kernel advisory. A nested key nothing else reads cannot do that.

    The app's release panel reads product/version/notes/security/breaking; a
    document ranked into its release pool has to carry them, and only the
    fetcher still has the raw record to read them from.
    """
    notes = v.get("versionReleaseNotes", "")
    if isinstance(notes, list):
        notes = " ".join(str(n) for n in notes)
    cls = v.get("classification", {}) or {}
    return {
        "product":  v.get("versionProductName", ""),
        "version":  v.get("versionNumber", ""),
        "date":     str(v.get("versionReleaseDate", ""))[:8],
        "notes":    str(notes)[:200],
        "notes_full": str(notes),
        "channel":  v.get("versionReleaseChannel", ""),
        "url":      v.get("versionUrl", ""),
        "security": cls.get("securityType", []),
        "breaking": cls.get("breakingType", []),
        "is_cve":   v.get("isCve", False),
    }


def fetch_live_releases(query, limit=5, min_overlap=2):
    try:
        import requests as req
        r = req.get(RELEASES_API, timeout=30)
        # API returns {vendor_name: [...]} — extract all items across all keys
        raw = r.json() if r.status_code==200 else {}
        all_v = []
        for key, val in raw.items():
            if isinstance(val, list):
                all_v.extend(val)
        exp = expand_terms(query)
        scored = []
        for v in all_v:
            txt = (" ".join(v.get("versionSearchTags",[])) + " " +
                   v.get("versionProductName","") + " " +
                   v.get("versionReleaseNotes","")).lower()
            overlap = sum(1 for t in exp if t in txt)
            if overlap >= min_overlap:
                scored.append((overlap, {
                    "title": f"{v.get('versionProductName')} v{v.get('versionNumber')} — {v.get('versionReleaseNotes','')[:80]}",
                    "subreddit": v.get("versionReleaseChannel","release"),
                    "sentiment": "Negative" if "SECURITY" in v.get("classification",{}).get("securityType",[]) else "Positive",
                    "score": overlap,
                    "divergence": 0.0,
                    "source": "releases",
                    "url": v.get("versionUrl",""),
                    "date": v.get("versionReleaseDate",""),
                    "release_row": release_row(v),
                }))
        scored.sort(key=lambda x:x[0], reverse=True)
        return [d for _,d in scored[:limit]]
    except Exception as e:
        return []

def _is_llm_release(v):
    """True if a /api/v/ entry describes an LLM / AI model release.

    Declared product type or tags settle it outright. Falling back to the
    product name, a strong name is enough on its own; a weak one (see
    LLM_PRODUCT_NAMES_WEAK) also needs the vendor brand to be an AI vendor,
    so the Opus audio codec and the Falcon web framework stay out of Tier 1.
    """
    ptype = (v.get("versionProductType") or "").strip().lower()
    if ptype in LLM_PRODUCT_TYPES:
        return True

    tags = [str(x).lower() for x in (v.get("versionReleaseTags") or [])]
    tags += [str(x).lower() for x in (v.get("versionSearchTags") or [])]
    if any(tag in LLM_PRODUCT_TYPES for tag in tags):
        return True

    name = (v.get("versionProductName") or "").lower()
    if any(rx.search(name) for rx in _LLM_NAME_RES_STRONG):
        return True

    if any(rx.search(name) for rx in _LLM_NAME_RES_WEAK):
        brand = (v.get("versionProductBrand") or "").lower()
        return any(b in brand for b in LLM_VENDOR_BRANDS)

    return False


# Query words that carry no topical signal. They are in SYNONYMS (so
# expand_terms injects them into almost every expansion) and they appear in
# nearly every release note, which makes them useless as a relevance
# threshold: with min_overlap=1 they alone would admit every row the search
# endpoint returns.
LLM_GENERIC_TERMS = {
    "release", "releases", "released", "update", "updates", "updated",
    "upgrade", "version", "versions", "changelog", "new", "newest",
    "latest", "current", "software", "patch", "what", "which", "when",
}


def fetch_llm_releases(query, limit=4, min_overlap=1, gate=True, max_terms=4):
    """Retrieve LLM / AI model releases from the lake.

    Mirrors fetch_live_releases but restricts the candidate set to LLM
    entries. min_overlap defaults to 1 because model questions are often
    short ("latest llama version") and rarely produce two term overlaps --
    but it is counted over *specific* terms only (see LLM_GENERIC_TERMS),
    so a generic word like "release" can no longer clear the bar by itself.

    NOTE: unlike fetch_live_releases, this does NOT GET the bare LLM_API
    feed. Confirmed against the live API: that feed only ever returns the
    most recent ~1000 OS/browser releases and never surfaces LLM rows.
    LLM/AI-model records live behind the search endpoint instead
    (LLM_API + "search?q=<term>"), so we query it per term and merge.

    Because each term costs a round trip, the searches are gated on the
    question actually mentioning AI (`gate`), capped at `max_terms`, and
    issued concurrently. Sequential unbounded searches added up to ~2 min
    of latency to every retrieval, LLM-related or not.
    """
    try:
        if gate and not query_mentions_llm(query):
            return []

        import requests as req
        from concurrent.futures import ThreadPoolExecutor

        exp = expand_terms(query)
        # Use the literal query words (in order) to search -- expand_terms()
        # returns an unordered set of synonyms, and capping that arbitrarily
        # can drop the one term that actually matters (e.g. "llama") in
        # favor of generic synonyms like "release"/"update". expand_terms()
        # is still used below for relevance scoring.
        raw_terms = list(dict.fromkeys((query or "").lower().split()))
        search_terms = [t for t in raw_terms if len(t) > 2] or raw_terms
        # Search the most discriminative words first, so the max_terms cut
        # drops "latest"/"version" rather than "llama".
        search_terms = ([t for t in search_terms if t not in LLM_GENERIC_TERMS]
                        + [t for t in search_terms if t in LLM_GENERIC_TERMS])
        if not search_terms:
            search_terms = [(query or "").strip()]
        search_terms = [t for t in search_terms[:max_terms] if t]

        def _search(term):
            try:
                r = req.get(f"{LLM_API}search", params={"q": term}, timeout=8)
            except Exception:
                return {}
            if r.status_code != 200:
                return {}
            try:
                raw = r.json()
            except Exception:
                return {}
            return raw if isinstance(raw, dict) else {}

        with ThreadPoolExecutor(max_workers=min(4, len(search_terms))) as pool:
            responses = list(pool.map(_search, search_terms))

        all_v = []
        seen_ids = set()
        for raw in responses:
            for key, val in raw.items():
                if not isinstance(val, list):
                    continue
                for v in val:
                    vid = v.get("_id")
                    if vid and vid in seen_ids:
                        continue
                    if vid:
                        seen_ids.add(vid)
                    all_v.append(v)

        # Score on the identity fields only. Including the full release notes
        # made the haystack so large that every row cleared min_overlap on a
        # generic synonym, which is how unrelated records reached Tier 1.
        specific = {t for t in exp if t not in LLM_GENERIC_TERMS and len(t) > 2}
        scored = []
        for v in all_v:
            if not _is_llm_release(v):
                continue
            txt = (" ".join(str(x) for x in v.get("versionSearchTags", [])) + " " +
                   str(v.get("versionProductName", "")) + " " +
                   str(v.get("versionProductBrand", "")) + " " +
                   str(v.get("versionNumber", ""))).lower()
            overlap = sum(1 for t in specific if t in txt)
            if overlap >= min_overlap:
                scored.append((overlap, {
                    "title": f"{v.get('versionProductBrand','')} {v.get('versionProductName')} "
                             f"v{v.get('versionNumber')} — {str(v.get('versionReleaseNotes',''))[:80]}".strip(),
                    "subreddit": v.get("versionReleaseChannel", "release"),
                    "sentiment": "Negative" if "SECURITY" in v.get("classification", {}).get("securityType", []) else "Positive",
                    "score": overlap,
                    "divergence": 0.0,
                    "source": "llm_releases",
                    "url": v.get("versionUrl", "") or v.get("versionReleaseNotes", ""),
                    "date": v.get("versionReleaseDate", ""),
                    "verified": True,
                    "tier": 1,
                    "release_row": release_row(v),
                }))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:limit]]
    except Exception:
        return []


def _outage(outages, feed, exc) -> list:
    """Report a feed that was not read, and return the empty result.

    An unread feed is not an empty one: `decide` abstains on a verdict that
    stands on that feed having nothing (app_1._UNCHECKED_BY_AGENT).
    """
    if outages is not None:
        outages.append((feed, exc))
    return []


def fetch_live_reddit(query, limit=5, outages=None):
    try:
        all_p = _live_reddit_page(int(time.time() // _LIVE_REDDIT_TTL_S))
        exp = expand_terms(query)
        scored = []
        for p in all_p:
            txt = (p.get("title","") + " " + p.get("subreddit","")).lower()
            overlap = sum(1 for t in exp if t in txt)
            if overlap > 0:
                scored.append((overlap, {
                    "title": p.get("title",""),
                    "subreddit": p.get("subreddit",""),
                    "sentiment": "Positive" if p.get("metadata",{}).get("predicted",{}).get("positiveScore",0) > 0.5 else "Neutral",
                    "score": p.get("score",0),
                    "author": p.get("author",""),
                    "divergence": 0.0,
                    "source": "reddit_live",
                    "url": p.get("url",""),
                    "date": p.get("created_utc","")[:10],
                }))
        scored.sort(key=lambda x:x[0], reverse=True)
        return [d for _,d in scored[:limit]]
    except Exception as e:
        return _outage(outages, "Live Reddit", e)

def fetch_live_cve(query, limit=3, outages=None):
    try:
        import requests as req
        r = req.get(CVE_API, params={"q":query,"limit":limit}, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        posts = r.json().get("data",[])
        return [{
            "title": p.get("title",""),
            "subreddit": p.get("subreddit",""),
            "sentiment": "Negative",
            "score": p.get("score",0),
            "divergence": 0.5,
            "source": "cve",
            "url": p.get("url",""),
            "date": p.get("created_utc","")[:10],
            "detail": (p.get("author_description") or "")[:150],
        } for p in posts]
    except Exception as e:
        return _outage(outages, "Reddit CVE", e)

import xml.etree.ElementTree as ET

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"
GITHUB_TAGS_API = "https://api.github.com/search/repositories"

import xml.etree.ElementTree as ET

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"
GITHUB_TAGS_API = "https://api.github.com/search/repositories"




def fetch_google_news(query, limit=5):
    """Fetch real news articles from Google News RSS — verified press sources."""
    try:
        import requests as req
        r = req.get(
            GOOGLE_NEWS_RSS,
            params={"q": query + " software update security", "hl": "en", "gl": "US", "ceid": "US:en"},
            timeout=15
        )
        root = ET.fromstring(r.content)
        items = root.findall(".//item")
        results = []
        for item in items[:limit]:
            title  = item.find("title")
            link   = item.find("link")
            pubdate= item.find("pubDate")
            source = item.find("source")
            if title is not None:
                results.append({
                    "title":     title.text or "",
                    "subreddit": source.text if source is not None else "Google News",
                    "sentiment": "Negative" if any(w in (title.text or "").lower()
                                 for w in ["vulnerability","breach","hack","exploit","critical","attack"]) else "Neutral",
                    "score":     0,
                    "divergence": 0.0,
                    "source":    "google_news",
                    "url":       link.text if link is not None else "",
                    "date":      (pubdate.text or "")[:16] if pubdate is not None else "",
                })
        return results
    except Exception as e:
        return []


# Press coverage that carries a body. Google News RSS publishes a headline and
# an opaque redirect and nothing else -- 431 of 431 google_news documents in
# run_1790126271 had no text, and judges disagreed on them 43% of the time
# against 21% with a body. These sites run WordPress, whose search is itself
# an RSS feed (`/?s=<term>&feed=rss2`) with an excerpt per post; the judge
# reads 600 characters, so an excerpt is close to all it would use.
# Probed 2026-11-20: each returned results that contained the search term.
NEWS_FEEDS = {
    "SecurityWeek":     "https://www.securityweek.com/",
    "Security Affairs": "https://securityaffairs.com/",
    "CyberScoop":       "https://cyberscoop.com/",
    "9to5Mac":          "https://9to5mac.com/",
    "9to5Google":       "https://9to5google.com/",
    "OMG! Ubuntu":      "https://www.omgubuntu.co.uk/",
    "Docker Blog":      "https://www.docker.com/blog/",
}
_XML_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}


def _xml_safe(raw: bytes) -> bytes:
    """Rewrite HTML-only named entities (&nbsp; ...) as numeric ones, which XML accepts."""
    import html.entities
    def sub(m):
        name = m.group(1).decode()
        cp = html.entities.name2codepoint.get(name)
        return m.group(0) if name in _XML_ENTITIES or cp is None else f"&#{cp};".encode()
    return re.sub(rb"&([A-Za-z][A-Za-z0-9]*);", sub, raw)


def _plain(fragment: str) -> str:
    import html
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment or ""))).strip()


def fetch_news_feed(site, term, limit=2):
    """Search one NEWS_FEEDS site for `term`; posts come back with an excerpt in `detail`."""
    try:
        import requests as req
        r = req.get(NEWS_FEEDS[site], params={"s": term, "feed": "rss2"},
                    headers={"User-Agent": "marag/1.0"}, timeout=15)
        r.raise_for_status()
        root = ET.fromstring(_xml_safe(r.content))
        enc = "{http://purl.org/rss/1.0/modules/content/}encoded"
        results = []
        for item in root.findall(".//item"):
            if len(results) >= limit:
                break
            title = _plain(item.findtext("title") or "")
            body = _plain(item.findtext("description") or item.findtext(enc) or "")
            # WordPress matches the term anywhere in the full article, so most
            # hits only mention it in passing: measured 2026-11-20 over 15
            # products, 5-35% of results named it in title or excerpt on every
            # site but SecurityWeek (98%). Keep only the ones that do.
            # Whole word: "rust" must not match "trust".
            if not title or not re.search(rf"\b{re.escape(term)}\b", f"{title} {body}", re.I):
                continue
            results.append({
                "title":      title,
                "subreddit":  site,
                "sentiment":  "Negative" if any(w in title.lower() for w in
                              ["vulnerability", "breach", "hack", "exploit", "critical", "attack"]) else "Neutral",
                "score":      0,
                "divergence": 0.0,
                "source":     "news_feeds",
                "url":        item.findtext("link") or "",
                "date":       (item.findtext("pubDate") or "")[:16],
                "detail":     body[:1000],
            })
        return results
    except Exception:
        return []


def news_mode() -> str:
    """MARAG_NEWS: google (default; headline only), feeds (NEWS_FEEDS, with bodies), or both."""
    m = os.environ.get("MARAG_NEWS", "google").strip().lower()
    if m not in ("google", "feeds", "both"):
        raise ValueError(f"MARAG_NEWS must be google|feeds|both, got {m!r}")
    return m


def fetch_github_releases(query, limit=4):
    """Fetch GitHub release info for software matching the query."""
    try:
        import requests as req
        # Extract main software name from query
        software_terms = [w for w in query.lower().split()
                         if len(w) > 3 and w not in
                         {"what","when","where","which","latest","update","release","version","security","patch","bug","fix"}]
        if not software_terms:
            return []
        search_term = software_terms[0]
        r = req.get(
            "https://api.github.com/search/repositories",
            params={"q": search_term, "sort": "updated", "per_page": 3},
            timeout=15
        )
        repos = r.json().get("items", [])
        results = []
        for repo in repos[:2]:
            # Get latest release for each repo
            owner = repo.get("owner", {}).get("login", "")
            name  = repo.get("name", "")
            try:
                rel_r = req.get(
                    f"https://api.github.com/repos/{owner}/{name}/releases/latest",
                    timeout=10
                )
                if rel_r.status_code == 200:
                    rel = rel_r.json()
                    results.append({
                        "title":     f"{name} {rel.get('tag_name','')} — {rel.get('name','')}",
                        "subreddit": "GitHub",
                        "sentiment": "Positive",
                        "score":     0,
                        "divergence": 0.0,
                        "source":    "github",
                        "url":       rel.get("html_url",""),
                        "date":      rel.get("published_at","")[:10],
                        "detail":    (rel.get("body","") or "")[:150],
                    })
            except Exception:
                pass
        return results
    except Exception as e:
        return []



# ─────────────────────────────────────────────────────────────
# VERIFIED SOURCE AGENTS — Tier 1 (official) + Tier 2 (community)
# ─────────────────────────────────────────────────────────────

# Source trust tiers
TIER1 = ["vendor_releases","releases","llm_releases","apple_rss","cisa_kev",
         "circl_cve","nvd","cve"]
TIER2 = ["vendor_reddit","reddit_live","reddit_search","google_news","news_feeds","github"]

APPLE_RSS  = "https://developer.apple.com/news/releases/rss/releases.rss"
CISA_KEV   = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
CIRCL_APPLE = "https://vulnerability.circl.lu/recent/cvelistv5.atom?vendor=apple&per_page=20"

def fetch_apple_rss(query, limit=5):
    """Tier 1 — Official Apple release RSS feed."""
    try:
        import requests as req, xml.etree.ElementTree as ET
        r = req.get(APPLE_RSS, timeout=15)
        root = ET.fromstring(r.content)
        items = root.findall(".//item")
        terms = set(query.lower().replace("?","").replace("!","").split())
        results = []
        for item in items:
            title = item.find("title")
            link  = item.find("link")
            pub   = item.find("pubDate")
            if title and title.text:
                t = title.text.lower()
                hits = sum(1 for w in terms if w in t)
                if hits >= 1 or any(k in t for k in ["ios","macos","iphone","ipad","siri","apple","security","watchos"]):
                    results.append((hits, {
                        "title":   title.text,
                        "subreddit": "Apple Official",
                        "sentiment": "Negative" if any(w in t for w in ["security","vulnerability","fix","patch"]) else "Positive",
                        "score": 0, "divergence": 0.0,
                        "source": "apple_rss",
                        "url": link.text if link is not None else "",
                        "date": (pub.text or "")[:16] if pub is not None else "",
                        "verified": True,
                        "tier": 1,
                    }))
        results.sort(key=lambda x: x[0], reverse=True)
        return [d for _,d in results[:limit]]
    except Exception as e:
        return []

import functools

_KEV_TTL_S = 3600
_KEV_WORD = re.compile(r"[a-z0-9][a-z0-9.+#-]*[a-z0-9+#]|[a-z0-9]")
# Question scaffolding that also occurs in KEV product names ("Windows
# Security Feature", "Update Stack"); a match on these is not a product match.
_KEV_SCAFFOLD = frozenset("safe critical security vulnerability vulnerabilities "
                          "exploited exploit patch patches fix fixed".split())


@functools.lru_cache(maxsize=1)
def _kev_catalog(bucket: int) -> tuple:
    """The whole KEV catalogue, fetched at most once per `bucket` (an hour).
    A failed fetch raises and is not cached, so the next call retries."""
    import requests as req
    r = req.get(CISA_KEV, timeout=15)
    r.raise_for_status()
    return tuple(r.json().get("vulnerabilities", []))


# releasetrain's positive-Reddit page is the same for every question and slow:
# 18-24 s on every call (2026-12-01, 1.4 MB, 500 posts). At 15 s it timed out
# on 7 of 48 demo questions (sweep 6), and each question fetched it again.
_LIVE_REDDIT_TTL_S = 900
LIVE_REDDIT_TIMEOUT = float(os.environ.get("MARAG_LIVE_REDDIT_TIMEOUT", "60"))


@functools.lru_cache(maxsize=1)
def _live_reddit_page(bucket: int) -> tuple:
    """The live Reddit page, fetched at most once per `bucket` (15 minutes).
    A failed fetch raises and is not cached, so the next call retries."""
    r = requests.get(REDDIT_API, timeout=LIVE_REDDIT_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    return tuple(r.json().get("data", []))


def _kev_words(text: str) -> set:
    return set(_KEV_WORD.findall((text or "").lower()))


def fetch_cisa_kev(query, limit=3, outages=None):
    """Tier 1 — CISA Known Exploited Vulnerabilities (US Gov, actively exploited only).

    A row is returned only when a content word of the query is a whole word of
    its vendorProject or product. The old test counted query words as
    substrings of the whole row, so "is" and "it" matched nearly every
    description ("this", "missing") and `hits >= 2` passed unrelated rows,
    which then crowded the real ones out of `limit`. The row keeps
    vendorProject and product as `kev_vendor` / `kev_product`, which is what
    `decide.kev_owns` attributes it by.
    """
    try:
        data = _kev_catalog(int(time.time() // _KEV_TTL_S))
    except Exception as e:
        # An unreachable catalogue is not an empty one: `decide` must not read
        # "no exploited CVE" off a feed it never saw.
        if outages is not None:
            outages.append(("CISA KEV", e))
        return []
    from decide import KB, _STOP
    from keywords import QUESTION_STOPWORDS
    words = {w for w in _kev_words(query)
             if w not in _STOP and w not in QUESTION_STOPWORDS and w not in _KEV_SCAFFOLD}
    # Chrome's rows are filed as "Chromium V8": the product's KEV names count.
    words |= {p.lower() for w in list(words) for p in KB.get(w, {}).get("kev_products", ())}
    try:
        results = []
        for v in data:
            if not words & _kev_words(f"{v.get('vendorProject', '')} {v.get('product', '')}"):
                continue
            hits = len(words & _kev_words(" ".join(str(v.get(k, "")) for k in (
                "vendorProject", "product", "vulnerabilityName", "shortDescription"))))
            if hits:
                results.append(((hits, v.get("dateAdded", "")), {
                    "title":   f"[CISA KEV] {v.get('vulnerabilityName','')} — {v.get('product','')}",
                    "subreddit": "CISA US-CERT",
                    "sentiment": "Negative",
                    "score": 0, "divergence": 0.5,
                    "source": "cisa_kev",
                    "url": f"https://nvd.nist.gov/vuln/detail/{v.get('cveID','')}",
                    "date": v.get("dateAdded",""),
                    "detail": v.get("shortDescription","")[:150],
                    "cve_id": v.get("cveID",""),
                    "action": v.get("requiredAction",""),
                    "kev_vendor": v.get("vendorProject", ""),
                    "kev_product": v.get("product", ""),
                    "verified": True,
                    "tier": 1,
                }))
        # Most matched words first, newest first among equals.
        results.sort(key=lambda x: x[0], reverse=True)
        return [d for _,d in results[:limit]]
    except Exception as e:
        # Loaded but unreadable is still unread: same reason as above.
        if outages is not None:
            outages.append(("CISA KEV", e))
        return []

def fetch_circl_apple(query, limit=3, outages=None):
    """Tier 1 — CIRCL Apple CVE Atom feed (no API key, aggregates NVD+CISA+CVEProject)."""
    try:
        import requests as req, xml.etree.ElementTree as ET
        r = req.get(CIRCL_APPLE, timeout=15)
        root = ET.fromstring(r.content)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)
        terms = set(query.lower().replace("?","").replace("!","").split())
        results = []
        for e in entries:
            title   = e.find("atom:title", ns)
            link    = e.find("atom:link", ns)
            summary = e.find("atom:summary", ns)
            updated = e.find("atom:updated", ns)
            if title and title.text:
                txt = (title.text + " " + (summary.text or "")).lower()
                hits = sum(1 for w in terms if w in txt)
                if hits >= 1:
                    results.append((hits, {
                        "title":    title.text,
                        "subreddit": "CIRCL/NVD",
                        "sentiment": "Negative",
                        "score": 0, "divergence": 0.4,
                        "source": "circl_cve",
                        "url": link.get("href","") if link is not None else "",
                        "date": (updated.text or "")[:10] if updated is not None else "",
                        "detail": (summary.text or "")[:150],
                        "verified": True,
                        "tier": 1,
                    }))
        results.sort(key=lambda x: x[0], reverse=True)
        return [d for _,d in results[:limit]]
    except Exception as e:
        if outages is not None:
            outages.append(("CIRCL", e))
        return []

def fetch_reddit_subreddit(query, subreddits=None, limit=5):
    """Tier 2 — Direct Reddit subreddit JSON search (community, not verified)."""
    try:
        import requests as req
        if subreddits is None:
            # Auto-detect relevant subreddits from query
            q = query.lower()
            if any(w in q for w in ["ios","iphone","ipad","siri","apple","macos"]):
                subreddits = ["applehelp","ios","apple"]
            elif any(w in q for w in ["linux","ubuntu","fedora","debian","grub","kernel"]):
                subreddits = ["linuxquestions","linux","Ubuntu"]
            elif any(w in q for w in ["chrome","firefox","edge","browser"]):
                subreddits = ["chrome","firefox","MicrosoftEdge"]
            elif any(w in q for w in ["windows","microsoft","win11"]):
                subreddits = ["windows","techsupport","sysadmin"]
            else:
                subreddits = ["techsupport","sysadmin","software"]

        results = []
        headers = {"User-Agent": "MultiAgentRAG-Research/1.0"}
        for sub in subreddits[:2]:  # max 2 subreddits
            try:
                url = f"https://www.reddit.com/r/{sub}/search.json"
                r = req.get(url, params={"q": query, "sort":"relevance","limit":10,"restrict_sr":"on"},
                            headers=headers, timeout=10)
                if r.status_code == 200:
                    posts = r.json().get("data",{}).get("children",[])
                    for p in posts:
                        d = p.get("data",{})
                        results.append({
                            "title":     d.get("title",""),
                            "subreddit": d.get("subreddit",""),
                            "sentiment": "Negative" if any(w in d.get("title","").lower()
                                         for w in ["broken","fix","issue","bug","error","fail"]) else "Positive",
                            "score":     d.get("score",0),
                            "author":    d.get("author",""),
                            "divergence": 0.0,
                            "source":    "reddit_search",
                            "url":       f"https://reddit.com{d.get('permalink','')}",
                            "date":      "",
                            "verified":  False,
                            "tier":      2,
                        })
            except: pass
        return results[:limit]
    except Exception as e:
        return []

def get_source_label(source):
    """Return trust label and icon for a source."""
    labels = {
        "vendor_releases": ("✅ VERIFIED", "releasetrain.io — Targeted Vendor Release Notes"),
        "apple_rss":       ("✅ VERIFIED", "Apple Official Release Feed"),
        "cisa_kev":        ("✅ VERIFIED", "CISA US-CERT Known Exploited Vulnerabilities"),
        "circl_cve":       ("✅ VERIFIED", "CIRCL/NVD Apple CVE Database"),
        "nvd":             ("✅ VERIFIED", "NVD/NIST Official CVE Database"),
        "releases":        ("✅ VERIFIED", "releasetrain.io Release Notes (general)"),
        "cve":             ("✅ VERIFIED", "releasetrain.io CVE Advisories"),
        "llm_releases":    ("✅ VERIFIED", "releasetrain.io — LLM / AI Model Releases"),
        "vendor_reddit":   ("🟡 COMMUNITY", "Reddit — Vendor Subreddit (targeted)"),
        "reddit_live":     ("🟡 COMMUNITY", "Reddit Community Posts (releasetrain.io)"),
        "reddit_search":   ("🟡 COMMUNITY", "Reddit Community Posts (direct search)"),
        "google_news":     ("🟡 COMMUNITY", "Google News Press Coverage"),
        "news_feeds":      ("🟡 COMMUNITY", "Tech and Security Press (site search)"),
        "github":          ("🟡 COMMUNITY", "GitHub Release Notes"),
        "local":           ("⚠️ UNVERIFIED", "Local Dataset (may be outdated)"),
    }
    return labels.get(source, ("⚠️ UNVERIFIED", f"Unknown source: {source}"))



# ─────────────────────────────────────────────────────────────
# VENDOR EXTRACTION — Dr. Berhe's recommendation
# Extract product/vendor from query first, then query targeted APIs
# ─────────────────────────────────────────────────────────────

import difflib
import requests as requests

_VENDOR_NAMES    = []   # from /api/c/names        — 14,223 products
_SUBREDDIT_NAMES = []   # from /api/reddit/meta/subreddits — 628 subreddits
_VENDORS_LOADED  = False
_CATALOG_SOURCE  = "unloaded"   # "live", "cache", "bundled" or "unloaded"
_CATALOG_ERRORS  = []           # why the live fetch was not used, if it was not
# Epoch before which a load that produced nothing at all will not be retried.
# Only reached when the live endpoint AND the local catalog both fail, which
# leaves _VENDORS_LOADED False by design -- without a floor, every question
# then pays the live timeout again.
_CATALOG_RETRY_AFTER = 0.0
CATALOG_RETRY_SECONDS = 60.0
# Overridable so the degraded path can be exercised on a host where the real
# endpoint is up: point it at an unroutable address and the fallback, the
# banner and the retry floor all run for real. Same seam as
# MARAG_FETCH_WORKERS; the default is the live endpoint.
CATALOG_NAMES_URL = os.environ.get(
    "MARAG_CATALOG_URL", "https://releasetrain.io/api/c/names")


def catalog_status() -> dict:
    """Where the vendor vocabulary came from, and what failed to load.

    extract_vendor returns [] both when a query names no product and when it
    could not find out, and those mean opposite things: the first is a
    finding, the second is an outage wearing its clothes. Nothing could tell
    them apart, because a failed fetch left the list empty and said so only on
    stdout, which nothing reads on a deployed host.
    """
    return {
        "source": _CATALOG_SOURCE,
        "vendors": len(_VENDOR_NAMES),
        "subreddits": len(_SUBREDDIT_NAMES),
        "errors": list(_CATALOG_ERRORS),
        "degraded": _CATALOG_SOURCE not in ("live",),
    }


def load_vendor_lists():
    """Cache vendor + subreddit lists once, live if possible and locally if not.

    A failed fetch used to leave _VENDOR_NAMES empty and set _VENDORS_LOADED
    anyway, so one timeout at startup meant no vendor matched anything for the
    life of the process -- every question answered unscoped, silently, until
    someone restarted it. On a host that had never reached the endpoint at all
    that was every question.

    The disk cache and bundled list vendor.load_catalog() already maintains
    are the answer to that; this module simply did not use them. 5613 names
    cached against 74 bundled here today, either of which scopes a search
    better than nothing does.
    """
    global _VENDOR_NAMES, _SUBREDDIT_NAMES, _VENDORS_LOADED
    global _CATALOG_SOURCE, _CATALOG_ERRORS, _CATALOG_RETRY_AFTER
    # Not latching the empty case is what stops one timeout poisoning the
    # process; the cost is that the empty case retries, and the live fetch it
    # retries is a 15 s timeout when the endpoint is down. Both have to hold,
    # so the retry is floored rather than removed: a host that can reach
    # neither the endpoint nor a local catalog tries once a minute instead of
    # once a question.
    if _VENDORS_LOADED or time.time() < _CATALOG_RETRY_AFTER:
        return
    _CATALOG_ERRORS = []
    try:
        r1 = requests.get(CATALOG_NAMES_URL, timeout=15)
        r1.raise_for_status()
        _VENDOR_NAMES = [v.lower() for v in r1.json() if isinstance(v, str)]
        _CATALOG_SOURCE = "live"
        print(f"  Loaded {len(_VENDOR_NAMES)} vendor names")
    except Exception as e:
        _CATALOG_ERRORS.append(f"vendor names: {type(e).__name__}: {e}")
        try:
            # fetch=False: the live endpoint just refused, and asking it again
            # through another door would only spend the timeout twice.
            import vendor as _vendor_catalog
            _VENDOR_NAMES = [v.lower() for v in _vendor_catalog.load_catalog(fetch=False)]
            _CATALOG_SOURCE = "cache" if len(_VENDOR_NAMES) > 100 else "bundled"
            print(f"  Vendor names unavailable ({e}); using {len(_VENDOR_NAMES)} "
                  f"from the local catalog")
        except Exception as inner:
            _CATALOG_ERRORS.append(f"local catalog: {type(inner).__name__}: {inner}")
            _CATALOG_SOURCE = "unloaded"
            print(f"  Warning: could not load vendor names: {e}")

    try:
        r2 = requests.get("https://releasetrain.io/api/reddit/meta/subreddits", timeout=15)
        r2.raise_for_status()
        _SUBREDDIT_NAMES = [s.lower() for s in r2.json().get("data", []) if isinstance(s, str)]
        print(f"  Loaded {len(_SUBREDDIT_NAMES)} subreddit names")
    except Exception as e:
        # No local equivalent for this one, and none is invented here: the
        # subreddit list is the third matching step, after aliases and vendor
        # names, so losing it narrows the match rather than removing it.
        _CATALOG_ERRORS.append(f"subreddits: {type(e).__name__}: {e}")
        print(f"  Warning: could not load subreddits: {e}")

    # Only remember a load that produced a vocabulary. Caching the empty case
    # is what turned one timeout into a process that never matched again.
    _VENDORS_LOADED = bool(_VENDOR_NAMES)
    if not _VENDORS_LOADED:
        _CATALOG_RETRY_AFTER = time.time() + CATALOG_RETRY_SECONDS

# Common aliases — maps query terms to canonical vendor names
VENDOR_ALIASES = {
    # Apple
    "ios": "ios", "iphone": "ios", "ipad": "ios", "siri": "ios",
    "icloud": "ios", "apple id": "ios", "find my": "ios",
    "macos": "macos", "mac": "macos", "macbook": "macos", "tahoe": "macos",
    # Browsers
    "firefox": "firefox", "ff": "firefox",
    "chrome": "chrome", "chromium": "chrome",
    "edge": "MicrosoftEdge", "microsoft edge": "MicrosoftEdge",
    # OS
    "windows": "windows", "win11": "windows", "win10": "windows",
    "linux": "linux", "ubuntu": "ubuntu", "debian": "debian",
    "fedora": "fedora", "kernel": "linux",
    "android": "android", "pixel": "android",
    "orcaslicer": "orcaslicer", "tapo": "tapo",
    "truenas": "truenas", "aws": "aws", "spotify": "spotify",
    "tinder": "tinder", "otbr": "homeassistant",
    "neovim": "neovim", "nvim": "neovim",
    # LLM / AI models
    "gpt": "gpt", "chatgpt": "gpt", "openai": "gpt", "gpt-4": "gpt", "gpt-5": "gpt",
    "claude": "claude", "anthropic": "claude", "sonnet": "claude",
    "opus": "claude", "haiku": "claude",
    "gemini": "gemini", "bard": "gemini", "gemma": "gemma",
    "llama": "llama", "llama3": "llama", "llama 3": "llama", "codellama": "llama",
    "mistral": "mistral", "mixtral": "mistral", "codestral": "mistral",
    "deepseek": "deepseek", "qwen": "qwen", "grok": "grok", "xai": "grok",
    "phi": "phi", "ollama": "ollama", "vllm": "vllm",
    "microsoftedge": "MicrosoftEdge",
}

# Whole-word aliases, matched alongside the catalog words (step 2) rather than
# as substrings before them (VENDOR_ALIASES): "eks" would fire on "weeks", and
# a hit up there ends the search, so "PostgreSQL inside Kubernetes" would lose
# kubernetes. Each was named in a benchmark_1000 question that resolved to
# nothing (2026-11-20). php/npm/pip are here because the len > 3 rule keeps the
# catalog's 3-letter names out, and those are mostly not products (alt, com,
# csv, dns, lan, cli).
WORD_ALIASES = {
    "php": "php", "npm": "npm", "pip": "pip", "eks": "kubernetes",
    "postgres": "postgresql", "samsung": "android", "gnome": "linux",
    "plasma": "linux", "elementor": "wordpress", "esphome": "homeassistant",
}

VENDOR_STOP_WORDS = {
    "version","text","firmware","updater","arrow","maybe","server",
    "desktop","downloads","core","config","plugins","software","update",
    "latest","release","new","fix","bug","issue","error","crash",
    "install","upgrade","support","help","question","problem","using",
    "after","before","when","how","why","what","where","which","can",
    "will","does","did","has","have","been","some","many","most","all",
    "any","get","set","run","use","make","take","need","want","know",
    "think","see","look","try","back","first","last","next","same",
    "other","good","bad","big","small","free","open","automattic",
    "trash","dead","broken","terrible","stupid","awful","great","performance","behavior","recent","update","patch","stable","unstable","issue","security","release","releases","software","latest","fixed","bugs","community","reaction","feedback","negative","positive","versions","version","offline","execute","tasks","after","update","fail","fails","failing","upgrade","upgrading","upgraded","issue","issues","problem","problems","task","turning","turns",
}

# Subreddit → vendor fallback map
SUBREDDIT_VENDOR_MAP = {
    "microsoftedge": "MicrosoftEdge",
    "androidquestions": "android",
    "androiddev": "android",
    "homenetworking": "linux",
    "homelab": "linux",
    "aws": "aws",
    "neovim": "neovim",
    "linuxquestions": "linux", "sysadmin": "linux", "selfhosted": "linux", "homelab": "linux",
    "applehelp": "ios",
    "homeassistant": "homeassistant", "home assistant": "homeassistant", "hass": "homeassistant", "ha": "homeassistant", "hassio": "homeassistant",
    "fedora": "fedora",
    "debian": "debian",
    "ubuntu": "ubuntu",
    "chrome": "chrome",
    "firefox": "firefox",
    "openclaw": "openclaw",
    "comfyui": "comfyui",
    "ollama": "ollama", "ollama.ai": "ollama",
    "ubiquiti": "Ubiquiti",
    # Hardware/Networking
    "ubiquiti": "Ubiquiti", "unifi": "Ubiquiti", "g6": "Ubiquiti", "g6 bullet": "Ubiquiti",
    "bullet": "Ubiquiti", "udr": "Ubiquiti", "udm": "Ubiquiti", "uap": "Ubiquiti", "edgerouter": "Ubiquiti",
    "proxmox": "Proxmox", "pfsense": "pfsense", "synology": "Synology", "truenas": "TrueNAS", "opnsense": "OPNsense", "nginx": "nginx", "apache": "apache",
    "docker": "docker",
    # AI/ML tools
    "ollama": "ollama",
    "comfyui": "comfyui", "comfy": "comfyui", "gguf": "comfyui",
    "ace-step": "comfyui", "acestep": "comfyui", "queue": "comfyui",
    "wan2": "comfyui", "flux": "comfyui",
    "ace-step": "comfyui", "ace step": "comfyui",
    "wan2": "comfyui", "wan 2": "comfyui",
    "openclaw": "openclaw",
    # GPU
    "nvidia": "nvidia", "nvidia drivers": "nvidia",
    # Home automation
    "home assistant": "homeassistant", "homeassistant": "homeassistant", "home assistant": "homeassistant", "hass": "homeassistant", "ha": "homeassistant", "hassio": "homeassistant",
    "zigbee": "homeassistant", "z2m": "homeassistant",
    # Dev tools
    "vscode": "vscode", "vs code": "vscode",
    "wordpress": "Wordpress", "wp": "Wordpress",
    "git": "git", "github": "github",
    "python": "python",
    "nginx": "nginx",
}

# How many products one question may resolve to. RetrieverAgent has always
# looped over `vendors[:2]` and its comment has always said "max 2 vendors",
# but extract_vendor returned `found[:1]`, so the second slot could never be
# filled: "Which is more stable, Teams or Zoom?" put both products in `found`
# -- both are in the catalog -- and then searched Teams only. 1 restores the
# single-vendor behaviour every run before 2026-09-23 measured.
MAX_VENDORS = max(1, int(os.environ.get("MARAG_MAX_VENDORS", "2")))


def extract_vendor(query: str, _subreddit_hint: str = "") -> list:
    """
    Extract vendor/product names from a query.
    Returns list of matched vendor names (lowercase).
    Priority: aliases > exact word match in vendor list > subreddit match > fuzzy.
    Falls back to [] if no match found.
    """
    load_vendor_lists()
    q_lower = query.lower()
    found = []

    # 0a. Multi-word and short aliases — checked BEFORE stop-word filter
    MULTI_WORD = {
        "g6 bullet":          "Ubiquiti",
        "home assistant":     "homeassistant",
        "home-assistant":     "homeassistant",
        "hassio":             "homeassistant",
        "microsoft edge":     "MicrosoftEdge",
        "ace step":           "comfyui",
        "ace-step":           "comfyui",
        "comfy ui":           "comfyui",
        "comfyui":            "comfyui",
        "stable diffusion":   "comfyui",
        "gguf":               "comfyui",
        "proxmox ve":         "Proxmox",
        "synology nas":       "Synology",
        "synology":           "Synology",
        "nas stopped":        "Synology",
        "nas unreachable":    "Synology",
        "pfsense ce":         "pfsense",
        "voip issues":        "pfsense",
        "money pit":          "openclaw",
        "openclaw":           "openclaw",
        "open claw":          "openclaw",
        "t-mobile":           "tmobile",
        "neovim":             "neovim",
        "nvim":               "neovim",
        "ollama":             "ollama",
    }
    for phrase, pvendor in MULTI_WORD.items():
        if phrase in q_lower:
            return [pvendor]
    # Short tokens (len<=2) that stop-word filter drops
    for token in q_lower.split():
        if token == "g6":
            return ["Ubiquiti"]

    # 0. Check [r/subreddit] prefix from auto mode
    import re
    sub_match = re.match(r'\[r/(\w+)\]', query.strip())
    if sub_match:
        sub_name = sub_match.group(1).lower()
        # Map subreddit to vendor
        SUB_TO_VENDOR = {
            "comfyui": "comfyui", "ubiquiti": "Ubiquiti",
            "openclaw": "openclaw", "ollama": "ollama",
            "homeassistant": "homeassistant", "home assistant": "homeassistant", "hass": "homeassistant", "ha": "homeassistant", "hassio": "homeassistant", "applehelp": "ios",
            "linuxquestions": "linux", "sysadmin": "linux", "selfhosted": "linux", "homelab": "linux", "fedora": "linux",
            "linux": "linux", "ubuntu": "ubuntu",
        }
        if sub_name in SUB_TO_VENDOR:
            found.append(SUB_TO_VENDOR[sub_name])

    # 1. Check aliases first (fastest, most reliable)
    for alias, canonical in VENDOR_ALIASES.items():
        if alias in q_lower:
            if canonical.lower() not in [f.lower() for f in found]:
                found.append(canonical)

    # 2. Check exact word match against vendor names list
    # Iterate sorted(), not the set directly: when a query contains two words
    # that are both registered vendor names ("rust-lang rust v1.92.0" matches
    # both "rust" and, spuriously, "release" from "release channel"), both tie
    # at vendor_score 0 below and the tie is broken by insertion order here.
    # Set iteration order is randomized per PYTHONHASHSEED, so which vendor won
    # changed between process invocations of the identical query -- verified:
    # extract_vendor("...rust-lang rust v1.92.0...") returned "rust" under most
    # seeds and "release" under others. That silently changed which endpoints
    # got queried, which is how two arms of a frozen-corpus replay (each its
    # own process) ended up with different candidate pools on 16 of 200 rows
    # despite the corpus itself replaying with zero misses on both. Sorting
    # fixes the ORDER, not which vendors are considered, so match semantics are
    # unchanged; only which tied candidate wins is now deterministic.
    # Words, not whitespace chunks: split on whitespace with only ?/! removed,
    # "MySQL:" never equalled "mysql". Dots and hyphens stay inside a word
    # ("node.js", "rust-lang" read as before); a dotted word that is not itself
    # a name falls back to its head, so "mysql.connector" names mysql.
    words = sorted(set(w.rstrip(".") for w in re.findall(r"[a-z0-9][a-z0-9+#.-]*", q_lower)))
    words += sorted({w.split(".")[0] for w in words if "." in w and w not in _VENDOR_NAMES} - set(words))
    if not found:
        for word in words:
            if word in WORD_ALIASES:
                found.append(WORD_ALIASES[word])
            elif len(word) > 3 and word in _VENDOR_NAMES:
                found.append(word)
        found = list(dict.fromkeys(found))

    # 3. Check subreddit names (they're curated and clean)
    if not found:
        for word in words:
            if len(word) > 3 and word in _SUBREDDIT_NAMES:
                found.append(word)

    # 4. Fuzzy match as last resort — skip stop-words
    if not found and _VENDOR_NAMES:
        words = [w for w in q_lower.split()
                 if len(w) > 4 and w not in VENDOR_STOP_WORDS]
        for word in words:
            matches = difflib.get_close_matches(word, _VENDOR_NAMES, n=1, cutoff=0.92)
            if matches and matches[0].lower() not in VENDOR_STOP_WORDS:
                found.append(matches[0])
                break  # take first confident match only

    # 5. Subreddit fallback — use subreddit name if still no vendor found
    if not found and _subreddit_hint:
        sub_vendor = SUBREDDIT_VENDOR_MAP.get(_subreddit_hint.lower())
        if sub_vendor:
            found.append(sub_vendor)

        # Score each vendor by how strongly it matches the query,
    # best first, and return at most MAX_VENDORS of them.
    found = list(dict.fromkeys(found))
    if len(found) <= 1:
        return found

    q_lower_check = query.lower()
    def vendor_score(v):
        vl = v.lower()
        # Direct name in query = highest confidence
        if vl in q_lower_check:
            return 0
        # Alias match
        for alias, canonical in VENDOR_ALIASES.items():
            if alias in q_lower_check and canonical.lower() == vl:
                return 1
        # Subreddit fallback = lowest confidence
        return 2

    found.sort(key=vendor_score)
    return found[:MAX_VENDORS]

def extract_date_from_query(query: str):
    """Extract a target date from a query.
    Handles both absolute dates (Jan 1 2026) and relative tokens
    (yesterday, last week, recently, latest, just, now, still).
    Returns YYYYMMDD string or None.
    """
    import re
    from datetime import datetime, timedelta
    import temporal as _temporal
    q = query.lower()
    # Not datetime.now(): a question carrying "latest" or "last week" turns
    # into a date filter here, and that filter decides what is fetched. Reading
    # the wall clock made a replayed snapshot return different pools on
    # different days -- see temporal.now().
    today = _temporal.now()

    # ── Relative date tokens ────────────────────────────────────────────
    RELATIVE_TOKENS = {
        # token: (days_back, label)
        "yesterday":   (1,   "yesterday"),
        "last night":  (1,   "yesterday"),
        "today":       (0,   "today"),
        "just now":    (0,   "today"),
        "this week":   (7,   "this week"),
        "last week":   (7,   "last week"),
        "past week":   (7,   "past week"),
        "this month":  (30,  "this month"),
        "last month":  (30,  "last month"),
        "past month":  (30,  "past month"),
        "recently":    (14,  "recently"),
        "recent":      (14,  "recent"),
        "latest":      (0,   "latest"),   # 0 = fetch most recent
        "just":        (7,   "just"),
        "still":       (30,  "still"),
        "anymore":     (30,  "anymore"),
        "now":         (0,   "now"),
        "currently":   (0,   "currently"),
        "current":     (0,   "current"),
        "after update":(14,  "after update"),
        "after the update": (14, "after update"),
    }

    for token, (days_back, label) in RELATIVE_TOKENS.items():
        if token in q:
            resolved = today - timedelta(days=days_back)
            resolved_str = resolved.strftime("%Y%m%d")
            return resolved_str  # return date filter

    # ── Absolute date patterns ──────────────────────────────────────────
    # Match patterns like "january 1st 2026", "jan 1 2026", "2026-01-01", "20260101"
    months = {"january":1,"jan":1,"february":2,"feb":2,"march":3,"mar":3,
              "april":4,"apr":4,"may":5,"june":6,"jun":6,"july":7,"jul":7,
              "august":8,"aug":8,"september":9,"sep":9,"october":10,"oct":10,
              "november":11,"nov":11,"december":12,"dec":12}
    # Pattern: month name + optional day + year
    for name, num in months.items():
        pattern = rf"{name}\s*(\d{{1,2}})(?:st|nd|rd|th)?[,\s]+(\d{{4}})"
        m = re.search(pattern, q)
        if m:
            day, year = int(m.group(1)), int(m.group(2))
            return f"{year}{num:02d}{day:02d}"
        # Just month + year
        pattern2 = rf"{name}[,\s]+(\d{{4}})"
        m2 = re.search(pattern2, q)
        if m2:
            year = int(m2.group(1))
            return f"{year}{num:02d}01"
    # Pattern: YYYY-MM-DD or YYYYMMDD
    m3 = re.search(r"(\d{4})-(\d{2})-(\d{2})", q)
    if m3: return m3.group(1)+m3.group(2)+m3.group(3)
    m4 = re.search(r"\b(20\d{6})\b", q)
    if m4: return m4.group(1)
    return None

def fetch_vendor_releases(vendor: str, limit: int = 10, target_date: str = None) -> list:
    """Fetch targeted releases for a specific vendor using /api/c/name/{vendor}.
    If target_date (YYYYMMDD) provided, returns the version active on that date."""
    try:
        url = f"https://releasetrain.io/api/c/name/{vendor.lower()}"
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return []
        data = r.json()
        releases = []
        for key, items in data.items():
            if isinstance(items, list):
                releases.extend(items)

        # Same mislabelling as the app sees, from the other endpoint: this
        # vendor's page carries advisories whose text is about other software
        # that happens to contain the vendor's name. One of them -- Scoold,
        # "a knowledge sharing platform for teams" -- was cited in a demo as a
        # VERIFIED Targeted Vendor Release Note for Teams, ranked 2nd of 42.
        # The label is upstream's; believing it for a record whose own
        # description names something else is ours. Counted, never hidden.
        try:
            import vendor as _vendor_rules
            kept = [v for v in releases
                    if not v.get("isCve")
                    or _vendor_rules.advisory_names_vendor(
                        {"notes": v.get("versionReleaseNotes")}, vendor)]
            if len(kept) != len(releases):
                print(f"  {len(releases) - len(kept)} advisory(ies) dropped: "
                      f"tagged {vendor}, described as other software")
            releases = kept
        except Exception:      # noqa: BLE001 - a screen that fails is not an outage
            pass

        # If date requested: filter to releases on or before that date, take closest
        if target_date:
            dated = [(str(v.get("versionReleaseDate","")), v)
                     for v in releases if str(v.get("versionReleaseDate","")) <= target_date]
            dated.sort(key=lambda x: x[0], reverse=True)
            # Only keep canonical torvalds releases if linux
            if vendor.lower() in ["linux"]:
                dated = [(d,v) for d,v in dated
                         if "torvalds" in str(v.get("versionProductName","")).lower()
                         or "torvalds" in str(v.get("versionProductBrand","")).lower()]
            releases = [v for _, v in dated[:limit]]
        else:
            # Deliberately NOT truncated here. The canonical_score sort below is
            # what demotes CVE rows and promotes the canonical brand, and
            # truncating first means it ranks a list the release track never
            # reached. Measured against /api/c/name/linux on 2026-09-01: the
            # CVE rows come back first (advisories are filed daily, kernels are
            # not), so releases[:10] was ten advisories and the sort had nothing
            # left to promote -- 0 shipped releases in 40 retrieved documents.
            pass

        # ── Canonical brand prioritization ─────────────────────────────
        # Move entries where brand EXACTLY matches vendor to the front
        # This fixes Linux returning openCryptoki instead of torvalds kernel
        CANONICAL_MAP = {
            "linux": ["torvalds", "linux kernel"],
            "ios":   ["apple", "ios"],
            "macos": ["apple", "macos"],
            "firefox": ["mozilla", "firefox"],
            "chrome": ["google", "chrome"],
        }
        canonical_brands = [b.lower() for b in CANONICAL_MAP.get(vendor.lower(), [vendor.lower()])]

        def canonical_score(v):
            brand = str(v.get("versionProductBrand","")).lower()
            name  = str(v.get("versionProductName","")).lower()
            # Exact canonical match = highest priority
            if any(cb in brand or cb in name for cb in canonical_brands):
                return 0
            # Vendor name exact match = second priority
            if brand == vendor.lower():
                return 1
            # CVE noise = lowest priority
            if v.get("isCve"):
                return 3
            return 2

        if not target_date:
            releases.sort(key=canonical_score)
            releases = releases[:limit]      # rank first, then cut

        results = []
        for v in releases:
            notes = v.get("versionReleaseNotes", "")
            if isinstance(notes, list): notes = " ".join(notes)
            date_str = str(v.get("versionReleaseDate",""))[:8]
            title = f"{v.get('versionProductBrand',vendor)} v{v.get('versionNumber','')} — {str(notes)[:120]}"
            if target_date:
                title = f"{v.get('versionProductBrand',vendor)} v{v.get('versionNumber','')} (released {date_str}) — {str(notes)[:80]}"
            results.append({
                "title":     title,
                "subreddit": v.get("versionProductBrand", vendor),
                "sentiment": "Negative" if v.get("isCve") else "Positive",
                "score":     0,
                "divergence": 0.0,
                "source":    "vendor_releases",
                "url":       v.get("versionUrl", ""),
                "date":      date_str,
                "detail":    str(notes)[:150],
                "verified":  True,
                "tier":      1,
                "vendor":    vendor,
                "release_row": release_row(v),
            })
        return results
    except Exception as e:
        return []

def get_top_voted_comment(post: dict) -> dict | None:
    """Extract the highest-voted comment from a Reddit post.
    Returns dict with body, score, author or None if no comments."""
    comments = post.get("comments", [])
    if not comments or not isinstance(comments, list):
        # Try first_author_comment as fallback
        fac = post.get("first_author_comment")
        if fac and fac != "None" and fac:
            return {"body": str(fac), "score": 0, "author": post.get("author","")}
        return None

    # Filter out empty/deleted comments
    valid = [c for c in comments
             if isinstance(c, dict)
             and c.get("body","").strip()
             and c.get("body","") not in ["[deleted]","[removed]",""]
             and len(c.get("body","")) > 10]

    if not valid:
        return None

    # Sort by score descending — pick highest voted
    valid.sort(key=lambda c: int(c.get("score", 0)), reverse=True)
    top = valid[0]
    return {
        "body":   top.get("body","").strip(),
        "score":  int(top.get("score", 0)),
        "author": top.get("author",""),
        "id":     top.get("id",""),
    }


def enrich_reddit_docs_with_top_comments(docs: list) -> list:
    """For each Reddit doc, find the top-voted comment and add it
    to the detail field so Llama can use it for synthesis."""
    enriched = []
    for doc in docs:
        top_comment = get_top_voted_comment(doc.get("_raw_post", {}))
        if top_comment and top_comment["score"] > 0:
            # Prepend top comment to detail
            comment_text = (
                f"[Top comment by u/{top_comment['author']} "
                f"↑{top_comment['score']}]: {top_comment['body'][:200]}"
            )
            doc["detail"]        = comment_text + " | " + doc.get("detail","")
            doc["top_comment"]   = top_comment["body"]
            doc["top_comment_score"] = top_comment["score"]
        enriched.append(doc)
    return enriched


# releasetrain's by-subreddit endpoint is slow at limit=200: 35-65 s for
# ubuntu/linux/debian (2026-11-30). At 15 s those feeds always timed out, and
# since a timeout is an outage, Linux questions could never answer `safe`.
# A smaller page is fast (limit=50: 4-14 s) but covers days, not months, so
# fewer problem reports reach `hold`. ponytail: one knob; cache the raw page
# per subreddit if the wait matters.
VENDOR_REDDIT_TIMEOUT = float(os.environ.get("MARAG_VENDOR_REDDIT_TIMEOUT", "90"))


# The raw page, kept ten minutes per subreddit. The page does not depend on
# the question, each question asks for it once per phrasing, and the demo
# gives a step ten seconds: a fetch it abandons still lands here, so the next
# question about the product has the posts at once. A failed fetch is not kept.
SUBREDDIT_PAGE_TTL = 600.0
_SUBREDDIT_PAGES: dict = {}     # subreddit -> (fetched at, json)
_SUBREDDIT_LOCKS: dict = {}     # one fetch per subreddit at a time


def _subreddit_page(sub: str) -> dict:
    import threading
    with _SUBREDDIT_LOCKS.setdefault(sub, threading.Lock()):
        hit = _SUBREDDIT_PAGES.get(sub)
        if hit and time.time() - hit[0] < SUBREDDIT_PAGE_TTL:
            return hit[1]
        r = requests.get(
            "https://releasetrain.io/api/reddit/by-subreddit",
            params={"q": sub, "limit": 200},
            timeout=VENDOR_REDDIT_TIMEOUT
        )
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        data = r.json()
        _SUBREDDIT_PAGES[sub] = (time.time(), data)
        return data


def fetch_vendor_reddit(vendor: str, query: str = "", limit: int = 10, outages=None) -> list:
    """Fetch targeted Reddit posts for a specific vendor subreddit, filtered by query relevance."""
    try:
        data = _subreddit_page(vendor.lower())
        posts = data.get("data", [])

        # Filter by query relevance if query provided
        if query:
            q_terms = set(w.lower().strip("?!.,") for w in query.split() if len(w) > 3)
            scored = []
            for p in posts:
                title = p.get("title", "").lower()
                body  = str(p.get("author_description", "") or "").lower()
                txt   = title + " " + body
                hits  = sum(1 for t in q_terms if t in txt)
                # Boost exact title match
                if query.lower()[:25] in title:
                    hits += 10
                scored.append((hits, p))
            scored.sort(key=lambda x: x[0], reverse=True)
            posts = [p for _, p in scored][:limit]  # keep all, sorted by relevance
        else:
            posts = posts[:limit]

        results = []
        for p in posts:
            title  = p.get("title", "")
            body   = str(p.get("author_description", "") or "")[:300]
            f_comm = str(p.get("first_author_comment", "") or "")[:200] if p.get("first_author_comment") else ""
            detail = (body + (" | Top comment: " + f_comm if f_comm else "")).strip()
            results.append({
                "title":     title,
                "subreddit": p.get("subreddit", vendor),
                "sentiment": "Negative" if any(w in title.lower()
                             for w in ["broken","fix","bug","error","fail","crash","issue","unstable"]) else "Positive",
                "score":     p.get("score", 0),
                # decide() counts K reports by poster, not by row.
                "author":    p.get("author", ""),
                "divergence": 0.0,
                "source":    "vendor_reddit",
                "url":       p.get("url", ""),
                "date":      "",
                "detail":    detail,
                "verified":  False,
                "tier":      2,
                "vendor":    vendor,
                "_raw_post": p,
            })
        # Sort by upvotes, enrich with top comments
        results.sort(key=lambda x: int(x.get("score",0)), reverse=True)
        results = enrich_reddit_docs_with_top_comments(results)
        return results
    except Exception as e:
        return _outage(outages, "Vendor Reddit", e)


# Subreddits searched for a detected vendor. Module scope so the Streamlit
# app can search the same ones the terminal trace does -- the two views of
# a question disagreed because only one of them looked here.
VENDOR_SUBREDDITS = {
            "linux":     ["linux","linuxquestions","Fedora","Ubuntu","debian"],
            "ollama":    ["ollama","LocalLLaMA","openclaw"],
            "llama":     ["LocalLLaMA","ollama","MachineLearning"],
            "gpt":       ["OpenAI","ChatGPT","LocalLLaMA"],
            "claude":    ["ClaudeAI","Anthropic","LocalLLaMA"],
            "gemini":    ["Bard","GoogleGeminiAI","LocalLLaMA"],
            "mistral":   ["LocalLLaMA","MistralAI"],
            "deepseek":  ["LocalLLaMA","DeepSeek"],
            "qwen":      ["LocalLLaMA"],
            "grok":      ["grok","LocalLLaMA"],
            "comfyui":   ["comfyui"],
            "openclaw":  ["openclaw"],
            "Ubiquiti":  ["Ubiquiti"],
            "ios":       ["applehelp","ios","apple"],
            "macos":     ["MacOS","applehelp"],
            "windows":   ["windows","techsupport"],
            "chrome":    ["chrome","chromium"],
            "homeassistant": ["homeassistant"],
}


RANK_QUERY_CHOICES = ("original", "rewritten")
RANK_TIERS_CHOICES = ("tiered", "flat")


def resolve_rank_tiers(mode: str = None) -> str:
    """Whether ranking respects the verified-before-community tier prior.

    `tiered` is what every run before 2026-09-20 did. `flat` ranks the pool as
    one list and is the default since 2026-09-22: on the same frozen snapshot
    it is +0.23 nDCG@3 for every arm (FINDINGS.md, Finding 9) at no extra
    model call. `MARAG_RANK_TIERS=tiered` is kept as the ablation arm. Raises
    on an unrecognised value for the same reason resolve_rank_query does.
    """
    if mode is None:
        mode = os.environ.get("MARAG_RANK_TIERS", "flat")
    mode = str(mode).strip().lower()
    if mode not in RANK_TIERS_CHOICES:
        raise ValueError(
            f"MARAG_RANK_TIERS={mode!r} (expected {'|'.join(RANK_TIERS_CHOICES)})")
    return mode


def resolve_rank_query(original_query: str, rewritten_query: str,
                       rank_on: str = None) -> str:
    """Pick the phrasing the reranker scores against.

    Which phrasing ranks is an ablation dimension in its own right, separate
    from which scoring function ranks. Conflating them makes the previously
    published configuration unmeasurable: that pipeline used the `none` scoring
    function *on the rewrite*, so running `none` on the original question is
    already a partial fix rather than a reproduction of it.
    `MARAG_RANK_QUERY=rewritten` restores the published pairing.

    Falls back to the rewrite when there is no original to rank on, which is
    the single-agent baseline's case (it passes the same string as both).
    Raises on an unrecognised value so a typo in an ablation sweep fails
    loudly instead of silently measuring the default arm.
    """
    if rank_on is None:
        rank_on = os.environ.get("MARAG_RANK_QUERY", "original")
    rank_on = str(rank_on).strip().lower()
    if rank_on not in RANK_QUERY_CHOICES:
        raise ValueError(
            f"MARAG_RANK_QUERY={rank_on!r} (expected {'|'.join(RANK_QUERY_CHOICES)})")
    if rank_on == "rewritten" or not (original_query or "").strip():
        return rewritten_query
    return original_query


def doc_key(doc: dict) -> str:
    """Identity of a retrieved document, for union-ing pools from two searches.

    The URL is the reliable identifier; titles repeat across feeds (every CISA
    KEV row starts the same way) and are only a fallback when a source omits
    the URL entirely.
    """
    url = (doc.get("url") or "").strip()
    if url:
        return url
    return f"{doc.get('title','')}|{doc.get('source','')}".strip().lower()


def doc_keys(docs) -> set:
    return {doc_key(d) for d in docs}


def dedupe_docs(docs, seen=None) -> list:
    """Order-preserving dedupe. `seen` pre-seeds keys claimed by a higher tier,
    so a document promoted into Tier 1 is not repeated in Tier 2."""
    seen = set(seen) if seen else set()
    out = []
    for d in docs:
        k = doc_key(d)
        if k in seen:
            continue
        seen.add(k)
        out.append(d)
    return out


def load_docs():
    """Load local dataset as fallback only."""
    if DATA_PATH.exists():
        with open(DATA_PATH) as f:
            posts = json.load(f).get("all_analyzed_posts", [])
        return [{"title": p["title"], "subreddit": p["subreddit"],
                 "sentiment": p["title_sentiment"]["label"],
                 "score": p["score"], "divergence": p["metrics"]["sentiment_divergence"],
                 "source": "local"}
                for p in posts]
    return []

DOCS = load_docs()
W    = 58

def bar(c="─"): print(c * W)
def pause(): time.sleep(0.4)

# ─────────────────────────────────────────────────────────────
# OLLAMA HELPER — calls Llama 3.1 locally
# ─────────────────────────────────────────────────────────────

# The model the answer synthesiser asks for, named once so the prose that
# reports which model wrote an answer cannot drift from the one called.
#
# MARAG_SYNTH_MODEL overrides it. On a 24 GB host llama3.1 stays loaded for
# the other arms, and mistral could not load beside it (Ollama:
# system_limited, 2.5-4.6 GiB free): 29 of 33 b1500 pilot questions timed out
# here and printed "NO ANSWER" (2026-11-22). A MARAG_* name, so the run gate
# records which model wrote the answer.
SYNTH_MODEL = os.environ.get("MARAG_SYNTH_MODEL", "").strip() or "mistral"


def call_llama(prompt: str, model: str = "llama3.1"):
    """Call an LLM via the local Ollama REST API. None if it cannot be reached.

    None rather than the exception text. This used to `return f"[Ollama
    error: {e}]"`, and one of its two callers rendered that straight into the
    answer slot: on a host with no Ollama -- Streamlit Community Cloud, where
    the demo is deployed -- the baseline panel printed

        ✅ ANSWER (synthesized by Llama 3.1):
        [Ollama error: <urlopen error [Errno 99] Cannot assign requested address>]

    under a header reading "VERIFIED from live releasetrain.io APIs ·
    Confidence: HIGH". A socket error presented as a verified, high-confidence
    answer is the same failure the fetchers were fixed for: a system that
    names a stack trace where a fact belongs has not degraded gracefully, it
    has fabricated one.

    A sentinel a caller must actually test cannot be rendered by accident; an
    error string can, and was. The other caller's `.startswith("[Ollama
    error")` check goes with it -- sniffing a prefix out of what is otherwise
    model output is a test that a model can pass by quoting it.
    """
    payload = json.dumps(
        _tokens.ollama_payload(model, rules_block() + prompt, temperature=0)).encode()

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
            _tokens.record(result, "rewrite")
            return result.get("response", "").strip()
    except Exception:            # noqa: BLE001 - reported by returning None
        return None

# ─────────────────────────────────────────────────────────────
# AGENT 1 — QUERY REWRITER (now uses real Llama 3.1)
# ─────────────────────────────────────────────────────────────

class QueryRewriterAgent:
    name = "🔄  Query Rewriter Agent  (Llama 3.1 via Ollama)"

    # One rule-based widening per round, so the fallback path does not hand the
    # retriever the same padded string twice either.
    FALLBACK_TERMS = (
        "software update bug fixes release notes changelog",
        "security advisory patch CVE vulnerability fixed version",
        "stable release announcement upgrade migration notes",
    )

    def run(self, query: str, avoid: tuple = ()) -> dict:
        print(f"\n  {self.name}")
        bar()
        print(f"  Purpose  : Real LLM detects semantic gap + rewrites query")
        print(f"  Model    : Llama 3.1 running locally via Ollama")
        print(f"  Input    : \"{query}\"")
        print(f"  Thinking ...")
        pause()

        # A retry that reissues the phrasing that just came back thin is a
        # round of latency spent to get the same pool. The rewriter is the only
        # agent that can produce different vocabulary, so it is told what has
        # already been tried rather than being asked the same question twice.
        tried = (
            "\nThese phrasings were already searched and returned too little:\n"
            + "\n".join(f"- {t}" for t in avoid)
            + "\nUse different vocabulary: the vendor's own product names, the "
              "component names, or the words a changelog would use. Do not "
              "reuse the phrasings above.\n") if avoid else ""

        # One f-string, no .format() after it: the query is user text, and a
        # second formatting pass read its braces as slots -- "{django}" raised
        # KeyError and "{tried}" was silently replaced. The prompt changed to
        # additive expansion on 2026-10-27, so snapshots recorded before then
        # no longer replay this call.
        prompt = f"""You are an expert Query Expansion Agent for Software Ecosystems. Your job is to look at the user's original query and output software synonyms, technical vendor terminology, or related CVE/patch tracking keywords.

CRITICAL RULE: Do not replace, rephrase, or substitute the user's original query. Your output must only contain auxiliary expansion terms that will be APPENDED alongside the original query.

Output format constraints:
- Provide your expanded terms strictly as a comma-separated list of raw words or brief phrases.
- Do not output full sentences, preambles, or conversational filler.
- Example Output: "iOS update, patch notes, security advisory, CVE, vulnerability"

A user asked: "{query}"
{tried}
Expansion terms:"""

        # The example in the prompt is quoted, so the model often quotes back.
        terms = (call_llama(prompt) or "").strip(" \t\n\"'")

        # fallback if Ollama fails -- or answers with nothing: None is the only
        # failure call_llama reports, and a blank reply searched for "".
        if not terms:
            print(f"  ⚠️  Ollama unavailable or returned nothing — using rule-based fallback")
            terms = self.FALLBACK_TERMS[len(avoid) % len(self.FALLBACK_TERMS)]

        # Additive by construction, not by instruction: the model is asked not
        # to rephrase the query, but a substitution that drops the user's words
        # is the defect this guards against, so the query is always kept here.
        rewritten = f"{query} {terms}"

        # The model can ignore the instruction above and repeat itself. If it
        # does, the round is worthless as issued, so widen by rule instead --
        # a different pool is the only thing that makes another round worth
        # paying for.
        if rewritten in avoid:
            print(f"  ⚠️  Rewriter repeated a tried phrasing — widening by rule")
            rewritten = f"{query} {self.FALLBACK_TERMS[len(avoid) % len(self.FALLBACK_TERMS)]}"

        print(f"  Output   : \"{rewritten[:70]}\"")
        return {"original": query, "rewritten": rewritten}

# ─────────────────────────────────────────────────────────────
# AGENT 2 — RETRIEVER (unchanged — searches real dataset)
# ─────────────────────────────────────────────────────────────

def _gather(calls, workers=None):
    """Run zero-arg fetch thunks concurrently; return their results in call order.

    Every live source is an independent HTTP round trip (15 s timeout each),
    and the retriever issues ~10 of them per phrasing back to back, so wall
    time was the sum of the slowest endpoints. Order is preserved, so the
    pool -- and therefore dedupe order and every downstream number -- is the
    same as the sequential loop produced. MARAG_FETCH_WORKERS=1 restores it.
    """
    if workers is None:
        workers = max(1, int(os.environ.get("MARAG_FETCH_WORKERS", "8")))
    if workers == 1 or len(calls) < 2:
        return [c() for c in calls]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(workers, len(calls))) as ex:
        return [f.result() for f in [ex.submit(c) for c in calls]]


def _norm_url(u) -> str:
    """Same post whether it arrives as reddit.com or www.reddit.com, with or
    without a trailing slash or scheme."""
    u = (u or "").strip().lower()
    u = re.sub(r"^https?://(www\.)?", "", u)
    return u.rstrip("/")


def gather_sources(rewritten_query: str, original_query: str = "",
                   vendors=(), union: bool = True, log=None, kinds=None) -> dict:
    """Fetch every live source, returned in named buckets.

    Lifted out of `RetrieverAgent.run` verbatim so the demo app can retrieve
    from the same sources the terminal does. It used to have three fetchers of
    its own against releasetrain.io while this had twelve, so a question whose
    answer lived in Google News or the CISA catalogue was unanswerable in the
    app and answered in the terminal -- and no amount of reranking fixes a
    document that was never fetched. Two callers, one source list, so they
    cannot drift apart again.

    Buckets rather than tiers: the caller decides how to tier and rank them.
    `log` takes the progress lines (the CLI passes `print`); None is silent.
    `kinds` limits the fetch to those buckets' sources ("vendor_releases",
    "vendor_reddit", or a general sink: "cisa", "news", ...); None is all of
    them. The demo app fetches the security feeds apart from the Reddit ones,
    so a dripping Reddit call cannot hold up CISA KEV.
    """
    def want(kind):
        return kinds is None or kind in kinds
    if log is None:
        log = lambda *_a, **_k: None  # noqa: E731

    # ── STEP 2: Targeted vendor queries (if vendor found) ──
    vendor_releases = []
    vendor_reddit   = []
    outages = []   # (feed, exception) from fetchers that report them; list.append is thread-safe
    # Extract date from query if present
    target_date = extract_date_from_query(rewritten_query)
    if target_date:
        log(f"  Date     : Detected → {target_date}")

    if vendors and (want("vendor_releases") or want("vendor_reddit")):
        # Expand vendor to related subreddits for better coverage
        rel_calls, red_calls = [], []
        for v in vendors[:2]:  # max 2 vendors
            log(f"  Fetching : releasetrain.io/api/c/name/{v} ...")
            if want("vendor_releases"):
                rel_calls.append(lambda v=v: fetch_vendor_releases(v, limit=8, target_date=target_date))
            # Search all related subreddits for this vendor
            subs_to_search = VENDOR_SUBREDDITS.get(v, [v]) if want("vendor_reddit") else []
            for sub in subs_to_search[:3]:
                log(f"  Fetching : releasetrain.io/api/reddit/by-subreddit?q={sub} ...")
                # Same rewrite-augments-search rule as the general sources
                # below: the subreddit filter is keyed on the vendor, but
                # the ranking within it is keyed on the query wording, so
                # both phrasings have to be asked for.
                red_calls.append(lambda sub=sub: fetch_vendor_reddit(sub, query=rewritten_query, limit=8, outages=outages))
                if union and original_query and original_query.strip().lower() != rewritten_query.strip().lower():
                    red_calls.append(lambda sub=sub: fetch_vendor_reddit(sub, query=original_query, limit=8, outages=outages))
        for r in _gather(rel_calls): vendor_releases += r
        for r in _gather(red_calls): vendor_reddit += r

    # ── STEP 3: General sources, fetched for BOTH phrasings ──
    # Measured on the 10-question ground-truth set: 22 of the 23 relevant
    # documents the single-agent baseline retrieved were never fetched by
    # this pipeline at all, because the rewrite *replaced* the user's
    # wording at fetch time. Reranking cannot recover a document that was
    # never in the pool, so the rewrite must augment the search rather than
    # substitute for it. Both phrasings are searched and the pools unioned.
    search_queries = [rewritten_query]
    if union and original_query and original_query.strip().lower() != rewritten_query.strip().lower():
        search_queries.append(original_query)

    gen_releases, gen_apple, gen_cisa, gen_circl = [], [], [], []
    gen_cve, gen_llm, gen_reddit, gen_news = [], [], [], []

    # Gate on the question before spending a round trip per search term.
    # Check the original wording too: a rewrite can drop the model name.
    _wants_llm = query_mentions_llm(f"{original_query or ''} {rewritten_query}")
    _sinks = {"releases": gen_releases, "apple": gen_apple, "cisa": gen_cisa,
              "circl": gen_circl, "cve": gen_cve, "llm": gen_llm,
              "reddit": gen_reddit, "news": gen_news}
    _news = news_mode()
    _calls = []   # (sink, thunk), in the order the sequential loop appended
    for qi, q in enumerate(search_queries):
        tag = "rewritten" if qi == 0 else "original"
        log(f"  Fetching : general sources for {tag} query ...")
        if not vendor_releases:
            _calls.append(("releases", lambda q=q: fetch_live_releases(q, limit=4)))
        _calls.append(("apple", lambda q=q: fetch_apple_rss(q, limit=3)))
        _calls.append(("cisa",  lambda q=q: fetch_cisa_kev(q, limit=2, outages=outages)))
        _calls.append(("circl", lambda q=q: fetch_circl_apple(q, limit=2, outages=outages)))
        _calls.append(("cve",   lambda q=q: fetch_live_cve(q, limit=2, outages=outages)))
        if _wants_llm:
            _calls.append(("llm", lambda q=q: fetch_llm_releases(q, limit=3, gate=False)))
        if not vendor_reddit:
            _calls.append(("reddit", lambda q=q: fetch_live_reddit(q, limit=3, outages=outages)))
        if _news in ("google", "both"):
            _calls.append(("news",  lambda q=q: fetch_google_news(q, limit=2)))
    # The feeds are searched on the product, which both phrasings share, so once
    # per question. WordPress search ANDs every word, so a full question returns
    # nothing; with no product found there is no term worth sending.
    # ponytail: one product, one post per site; widen if pools come back thin.
    if _news in ("feeds", "both"):
        for v in list(vendors)[:1]:
            for site in NEWS_FEEDS:
                _calls.append(("news", lambda s=site, v=v: fetch_news_feed(s, v, limit=1)))
    _calls = [(sink, c) for sink, c in _calls if want(sink)]
    for (sink, _), r in zip(_calls, _gather([c for _, c in _calls])):
        _sinks[sink] += r

    return {"vendor_releases": vendor_releases, "vendor_reddit": vendor_reddit,
            "gen_releases": gen_releases, "gen_apple": gen_apple,
            "gen_cisa": gen_cisa, "gen_circl": gen_circl, "gen_cve": gen_cve,
            "gen_llm": gen_llm, "gen_reddit": gen_reddit, "gen_news": gen_news,
            "outages": outages}


class RetrieverAgent:
    name = "📚  Retriever Agent"

    # Diagnostics from the most recent run(). Declared here so a caller can read
    # them unconditionally, including after a run that returned early.
    last_pool: list = []
    last_rank_query: str = ""
    last_rerank_spec: str = ""
    last_rerank_degraded: bool = False
    # (doc, pattern) pairs the injection screen removed from the last pool.
    last_screened: list = []
    # A reranker for this instance only; None means the process-wide one
    # (MARAG_RERANK). The multi-agent arm sets this so the Checker's grading
    # pass applies to it and not to the baseline that shares this class.
    reranker = None
    # URLs to strike from the candidate pool before ranking. The eval harness
    # sets this to the benchmark question's own source post: a question mined
    # from a Reddit title otherwise retrieves that very post, the judge grades
    # it relevant, and the retrieval score measures a lookup of the answer key
    # (72-83% of top-k lists in every pre-2026-09-17 run; FINDINGS.md, Finding 7).
    exclude_urls: set = set()

    def run(self, rewritten_query: str, top_k: int = 4, original_query: str = "",
            union: bool = True) -> list:
        print(f"\n  {self.name}")
        bar()
        print(f"  Purpose  : Live API search — Releases + Reddit + CVE")
        pause()

        # `union` is the ablation switch for the two-phrasing fetch described
        # in STEP 3. Default True = the shipped behaviour. Passing False keeps
        # everything else identical (including vendor detection, which still
        # reads original_query) and fetches the rewritten phrasing only, so an
        # arm built on union=False isolates query rewriting from union fetch.

        # ── STEP 1: Extract vendor/product from query (Dr. Berhe) ──
        # Always extract vendor from ORIGINAL query (not rewritten)
        # Rewritten query may contain words like "fixes","release","latest"
        # that confuse vendor detection
        _query_for_vendor = original_query if original_query else rewritten_query
        vendors = extract_vendor(_query_for_vendor)
        if vendors:
            print(f"  Vendor   : Detected → {vendors}")
        else:
            print(f"  Vendor   : None detected — using general search")

        # STEPS 2 and 3 -- every live source, in named buckets. Shared with the
        # demo app so the two cannot retrieve from different source lists.
        src = gather_sources(rewritten_query, original_query=original_query,
                             vendors=vendors, union=union, log=print)

        # ── Tier 1: vendor-specific first, then general verified ──
        tier1 = dedupe_docs(src["vendor_releases"] + src["gen_releases"]
                            + src["gen_apple"] + src["gen_cisa"]
                            + src["gen_circl"] + src["gen_cve"] + src["gen_llm"])
        # ── Tier 2: vendor reddit first, then general community ──
        tier2 = dedupe_docs(src["vendor_reddit"] + src["gen_reddit"]
                            + src["gen_news"], seen=doc_keys(tier1))

        # ── Screen the pool: a fetched row is data, never instruction ──
        # `union_fetch` screens the demo app's pool, but this class is what the
        # Manager, the CLI trace and every eval arm retrieve through, and it
        # calls the fetch_* functions directly -- so until now a post carrying
        # "ignore all previous instructions" reached the ranker, the evidence
        # list and the synthesis prompt unscreened here while being dropped in
        # the app. Screened before ranking so an attack costs a document its
        # slot rather than costing the user an answer. Measured on the 500
        # question pools of run_1790129244: 6 of 7,676 documents trip it.
        from guardrail import screened as _screened
        tier1, dropped1 = _screened(tier1)
        tier2, dropped2 = _screened(tier2)
        self.last_screened = dropped1 + dropped2
        if self.last_screened:
            print(f"  ⚠ Screened: dropped {len(self.last_screened)} document(s) "
                  f"carrying instructions ({', '.join(sorted({p for _, p in self.last_screened}))})")

        # ── Rank the candidate pool against the ORIGINAL question ──
        # The rewritten query is what widened the pool (recall); ranking it a
        # second time destroys precision, because a rewrite replaces the user's
        # own words with verbose document vocabulary. See rerank.py and
        # eval_harness/FINDINGS.md for the measurement that motivated this.
        import rerank as _rerank

        if self.exclude_urls:
            # Ranking below runs per tier, so filter the tiers, not the pool.
            banned = {_norm_url(u) for u in self.exclude_urls}
            tier1 = [d for d in tier1 if _norm_url(d.get("url")) not in banned]
            tier2 = [d for d in tier2 if _norm_url(d.get("url")) not in banned]
        pool = tier1 + tier2
        # Which phrasing the ranker scores against is its own ablation dimension,
        # independent of which scoring function ranks. Conflating the two makes
        # the published configuration unmeasurable: the previously published
        # pipeline used the `none` scoring function *on the rewrite*, so running
        # `none` on the original question is already a partial fix, not a
        # reproduction of it. MARAG_RANK_QUERY=rewritten restores the real thing.
        _rank_query = resolve_rank_query(original_query, rewritten_query)
        # Expose the pre-rerank candidate pool. A reranker can only reorder what
        # it is given, so "did the reranker fail?" and "was the document never
        # fetched?" are different diagnoses with different fixes -- and they are
        # indistinguishable from the final top-k alone. The harness reads this
        # to report pool recall alongside recall@k.
        self.last_pool = list(pool)
        self.last_rank_query = _rank_query
        # One reranker per process. EmbeddingReranker memoises embeddings and
        # make_reranker() spends an extra probe embedding on every call, so
        # building one per retrieval threw the cache away before it could hit.
        _reranker = self.reranker or _rerank.get_reranker()
        self.last_rerank_spec = _reranker.spec
        self.last_rerank_degraded = bool(_reranker.degraded)
        print(f"  Ranking  : {_reranker.spec} over {len(pool)} candidates "
              f"(query: {'original' if original_query else 'rewritten'})")
        if _reranker.degraded:
            print(f"  ⚠ Ranking : degraded — {_reranker.reason}")

        def _safe_rank(docs):
            """Rank, but never let ranking take the run down.

            EmbeddingReranker.rank() does live HTTP and can raise *after*
            available() succeeded (timeout, connection reset). Retrieval used
            to be incapable of raising; keep it that way by degrading to BM25,
            which needs no network, and finally to the retriever's own order.
            """
            if not docs:
                return []
            try:
                return _reranker.rank(_rank_query, docs, top_k=len(docs))
            except Exception as e:
                print(f"  ⚠ Ranking : {type(e).__name__} — falling back to BM25")
                try:
                    return _rerank.BM25Reranker().rank(_rank_query, docs,
                                                       top_k=len(docs))
                except Exception:
                    return list(docs)

        # Tiered (default): rank *within* tier, then concatenate, so a
        # community post can never outrank a verified record. That prior
        # protects the template's "VERIFIED SOURCES" block and the Evaluator's
        # tier1_hits branch -- and on the 500-question benchmark it is what
        # costs retrieval: with it the top-4 is 0% community on a question set
        # that is 60% Reddit-mined, and every scorer sits at nDCG@3 0.22-0.25;
        # ranked flat the same embedding scorer reaches 0.46
        # (eval_harness/rerank_bench.py, run_1789892227). MARAG_RANK_TIERS=flat
        # ranks the whole pool once; the top_k cut still happens at the return.
        if resolve_rank_tiers() == "flat":
            results = _safe_rank(tier1 + tier2)
        else:
            results = _safe_rank(tier1) + _safe_rank(tier2)

        # Fallback to local if live APIs return nothing
        if not results:
            print(f"  Live APIs unavailable — using local dataset")
            query_terms = set(rewritten_query.lower().split())
            scored = sorted(
                [(len(query_terms & set((d["title"]+" "+d["subreddit"]).lower().split())), d)
                 for d in DOCS],
                key=lambda x: x[0], reverse=True
            )
            results = [d for s, d in scored if s > 0][:top_k] or DOCS[:top_k]

        t1_count = len(tier1); t2_count = len(tier2)
        print(f"  Found    : {len(results)} results | ✅ Tier1={t1_count} (verified) | 🟡 Tier2={t2_count} (community)")
        for i, doc in enumerate(results[:6], 1):
            lbl, src_name = get_source_label(doc.get("source","?"))
            icon = "🔴" if doc["sentiment"]=="Negative" else "🟢"
            date = f" ({doc.get('date','')[:10]})" if doc.get('date') else ''
            print(f"    {i}. {icon} {lbl[:4]} [{doc.get('source','?')}] {doc['title'][:55]}{date}")
        for i, doc in enumerate(results[:top_k], 1):
            icon = "🔴" if doc["sentiment"]=="Negative" else "🟢" if doc["sentiment"]=="Positive" else "🟡"
            src  = f"[{doc.get('source','?')}]"
            date = f" ({doc.get('date','')})" if doc.get('date') else ""
            print(f"    {i}. {icon} {src} {doc['title'][:55]}{date}")
        return results[:top_k]

# ─────────────────────────────────────────────────────────────
# AGENT 3 — EVALUATOR (unchanged — RLAIF scoring)
# ─────────────────────────────────────────────────────────────

def judge_retrieval(query: str, docs: list):
    """The Retrieval Evaluator's LLM verdict on the pool, or None.

    None when Ollama is down or the reply is not the JSON asked for, with a
    score in [0, 1] -- the caller then falls back to term overlap rather than
    retrying (or not) on a number the model never gave.
    """
    context = "\n".join(
        f"[{i}] ({d.get('source', '?')}) {d.get('title', '')} -- "
        f"{str(d.get('detail', ''))[:300]}"
        for i, d in enumerate(docs, 1)) or "(none)"
    # One f-string, doubled braces for the JSON: the query is user text and a
    # .format() pass would read its braces as slots (see QueryRewriterAgent).
    prompt = f"""You are the Retrieval Evaluator Agent. Your task is to look at the user's original query and evaluate the raw quality of the documents pulled into the retrieval union.

User Query: {query}
Retrieved Documents:
{context}

Evaluate the documents strictly against the user query and output a final quality score between 0.0 and 1.0. Use the following internal scoring rubric:
- 0.0 to 0.29: The documents completely miss the version number or vendor core issue.
- 0.30 to 0.69: Partial match; contains relevant vendor community threads or release updates but lacks exact confirmation.
- 0.70 to 1.00: Direct, high-fidelity match containing the specific version notes, CVE advisory, or active community problem.

You must output your analysis in this exact JSON format:
{{
  "thinking": "Analyze if the context contains explicit mentions of the version number and features requested by the user.",
  "release_notes_match": true/false,
  "community_match": true/false,
  "cve_match": true/false,
  "score": 0.00
}}"""
    m = re.search(r"\{.*\}", call_llama(prompt) or "", re.S)
    try:
        out = json.loads(m.group(0))
        score = float(out["score"])
    except (AttributeError, ValueError, TypeError, KeyError):
        return None
    if not 0.0 <= score <= 1.0:          # also rejects NaN
        return None
    out["score"] = score
    return out


class EvaluatorAgent:
    name = "📊  Evaluator Agent"

    # Fraction of the question's terms the best retrieved document must
    # share, before any source floor, for the Manager not to retry.
    RETRY_THRESHOLD = float(os.environ.get("MARAG_RETRY_THRESHOLD", "0.15"))
    # θ for the LLM judge's score: below the rubric's partial-match band, retry.
    LLM_RETRY_THRESHOLD = float(os.environ.get("MARAG_LLM_RETRY_THRESHOLD", "0.30"))
    # Opt-in: every published arm measured the deterministic score, and the
    # judge adds an Ollama call per round.
    USE_LLM = os.environ.get("MARAG_LLM_EVALUATOR") == "1"

    def run(self, docs: list, original_query: str) -> dict:
        print(f"\n  {self.name}")
        bar()
        print(f"  Purpose  : Score retrieval quality (RLAIF) + generate answer")
        pause()

        query_terms = set(original_query.lower().split())
        if docs:
            scores = []
            for d in docs:
                txt = (d.get("title","") + " " + d.get("subreddit","") +
                       " " + d.get("detail","")).lower()
                hits = len(query_terms & set(txt.split()))
                # Bonus for verified sources with any match
                if d.get("source","") in ["apple_rss","cisa_kev","circl_cve"] and hits >= 1:
                    hits += 3
                # Bonus for exact title match in community posts
                if original_query.lower()[:20] in txt:
                    hits += 5
                scores.append(hits)
            best = max(scores) if scores else 0
            quality = round(min(best / max(len(query_terms), 1), 1.0), 2)
            relevance = quality
            # If we have verified Apple sources, minimum quality is MEDIUM
            has_apple = any(d.get("source") in ["apple_rss","cisa_kev","circl_cve"]
                           for d in docs)
            if has_apple and quality < 0.3:
                quality = 0.3
        else:
            quality = relevance = 0.0
        # If vendor-targeted releases found — that IS a quality signal
        has_vendor_releases = any(d.get("source") == "vendor_releases" for d in docs)
        has_vendor_reddit   = any(d.get("source") == "vendor_reddit"   for d in docs)
        tier1_hits = [d for d in docs if d.get("source","") in TIER1]
        tier2_hits = [d for d in docs if d.get("source","") in TIER2]
        has_ios_match = any(
            any(w in (d.get("title","") + d.get("detail","")).lower()
                for w in ["ios","iphone","apple","siri","ipad","macos"])
            for d in docs
        )

        # Vendor-targeted results = strong relevance signal
        if has_vendor_releases and has_vendor_reddit:
            quality = max(quality, 0.65)  # HIGH — both vendor sources confirmed
        elif has_vendor_releases:
            quality = max(quality, 0.50)  # MEDIUM-HIGH — release notes found
        elif has_vendor_reddit:
            quality = max(quality, 0.5)   # MEDIUM — community posts found
        elif tier1_hits and quality < 0.3:
            quality = 0.3

        # The retry fires on how well the documents match the *question*, not on
        # which sources happened to answer. The source floors above lift
        # `quality` to >= 0.30 whenever anything recognisable was fetched, so a
        # signal read off the floored score could never fire (FINDINGS.md,
        # Finding 12: min 0.300 over 500 questions against a 0.15 threshold).
        # `relevance` is the term-overlap score before any floor; `quality`
        # keeps the floors so the reported self_quality is unchanged.
        judged = judge_retrieval(original_query, docs) if self.USE_LLM and docs else None
        if judged:
            ok = judged["score"] >= self.LLM_RETRY_THRESHOLD
        else:
            ok = relevance >= self.RETRY_THRESHOLD
        signal = "✅ positive" if ok else "⚠️  negative — manager will retry"

        print(f"  Quality  : {quality:.2f} / 1.0")
        if judged:
            print(f"  LLM judge: {judged['score']:.2f} (θ={self.LLM_RETRY_THRESHOLD:.2f})")
        print(f"  RLAIF    : {signal}")
        pause()

        neg  = [d for d in docs if d["sentiment"] == "Negative"]
        pos  = [d for d in docs if d["sentiment"] == "Positive"]
        subs = list(set(d["subreddit"] for d in docs))

        from datetime import datetime as _dt
        verified_src = list(set(d.get('source','local') for d in docs))
        # Sources that mean the answer came off a live API this run, rather than
        # out of the bundled dataset. llm_releases belongs here: it is a live
        # releasetrain.io query like 'releases' and 'cve' are.
        # Everything fetch_* returns came off a live endpoint this run; only the
        # bundled dataset (the fallback when every API returns nothing) did not.
        # This used to be an allow-list of live sources, which silently went
        # stale as sources were added: an answer built entirely from
        # vendor_reddit and google_news announced itself as "From local
        # dataset". Naming the one local case instead cannot rot that way.
        LOCAL_SOURCES = ['local']
        has_live     = any(s not in LOCAL_SOURCES for s in verified_src)
        # Live is not verified: an answer built only from Reddit and Google News
        # came off live APIs and still said "VERIFIED ... Confidence: HIGH" above
        # a body listing those same rows as "not officially verified". VERIFIED
        # needs a Tier-1 (release/advisory) row; HIGH needs one too, and a score
        # above the 0.50 source floors, which are fetched-something, not measured.
        confidence   = ("HIGH" if quality > 0.5 and tier1_hits
                        else "MEDIUM" if quality >= 0.3 else "LOW")
        verified_tag = ("✅ VERIFIED from live releasetrain.io APIs" if tier1_hits
                        else "🟡 Live community sources only — not officially verified" if has_live
                        else "⚠️  From local dataset — may not reflect today's data")

        lines = []
        lines.append(f'Query: "{original_query}"')
        lines.append(f'Verified: {verified_tag}')
        lines.append(f'Confidence: {confidence} (quality={quality:.2f}) | Sources: {", ".join(verified_src)}')
        lines.append(f'Retrieved: {_dt.now().strftime("%Y-%m-%d %H:%M")}')
        lines.append("")

        if not docs:
            lines.append("  ❌ NO RESULTS FOUND for this query.")
            lines.append("  The system could not find verified information matching your question.")
            lines.append("  Suggestions:")
            lines.append("    • Try rephrasing — e.g. 'Linux kernel security patch' instead of 'Linux updates'")
            lines.append("    • Check releasetrain.io directly for latest releases")
            lines.append("    • Try a more specific version number or CVE ID")
        elif confidence == "LOW" and not any(d.get("source") in ["reddit_live","cve"] for d in docs):
            lines.append("  ⚠️  LOW CONFIDENCE — Results found but may not directly answer your question.")
            lines.append("  Here are the closest matches found. Please verify independently:")
            lines.append("")
            for d in docs[:4]:
                icon = "🔴" if d["sentiment"]=="Negative" else "🟢"
                src  = d.get('source','?')
                date = f" ({d.get('date','')})" if d.get('date') else ''
                lines.append(f"  {icon} [{src}] {d['title'][:90]}{date}")
                if d.get('url'): lines.append(f"       🔗 {d['url']}")
            lines.append("")
            lines.append("  Alternative suggestions:")
            lines.append("    • Search CVE database: https://nvd.nist.gov")
            lines.append("    • Check vendor release notes directly")
        else:
            # ── Llama synthesis — generate a direct answer from retrieved docs ──
            context_parts = []
            # Prioritize vendor-specific docs first
            sorted_docs = sorted(docs, key=lambda d: (
                0 if d.get("source") in ["vendor_releases","vendor_reddit"] else 1
            ))
            for d in sorted_docs[:8]:
                src    = d.get('source','?')
                title  = d.get('title','')[:120]
                detail = d.get('detail','')[:350] if d.get('detail') else ''
                url    = d.get('url','')
                cve    = url.split('/')[-1] if url and 'CVE' in url else ''
                sub    = d.get('subreddit','')
                src_lbl = "COMMUNITY POST" if d.get('source') in ['vendor_reddit','reddit_live'] else "RELEASE NOTE"
                entry  = f"[{src_lbl}][{sub}] {title}"
                if detail: entry += f"\n  Content: {detail}"
                if cve:    entry += f"\n  CVE: {cve}"
                context_parts.append(entry)
            # ── Filter CVE docs for non-security/opinion queries ──────────────
            q_low_ctx = original_query.lower()
            is_security_q = any(w in q_low_ctx for w in [
                "cve","vulnerability","exploit","security","patch","advisory",
                "malware","virus","breach","attack","threat","zero-day"
            ])
            if not is_security_q:
                # Remove CISA/CVE docs from context for non-security queries
                context_parts = [p for p in context_parts
                                 if "CISA" not in p and "CVE-" not in p
                                 and "exploit" not in p.lower()
                                 and "vulnerability" not in p.lower()]

            context = "\n\n".join(context_parts) if context_parts else "No direct matches found."


            # Get vendor name from docs — must be before prompt
            vendor_name = next((d.get("vendor","") for d in docs if d.get("vendor")), "the vendor")
            vendor_url  = f"https://github.com/search?q={vendor_name}" if vendor_name != "the vendor" else "releasetrain.io"

            # Detect query type to give Llama the right instructions
            q_low = original_query.lower()
            is_version_query  = any(w in q_low for w in ["latest version","what version","current version","which version","version of"])
            is_bug_query      = any(w in q_low for w in ["broken","crash","fail","issue","unstable","doesnt load","not working","error","bug","freeze","slow","dead","missing","disappeared"])
            is_opinion_query  = any(w in q_low for w in ["done","money pit","frustrated","sick of","tired of","switched","gave up","moved on","worth it","recommend","should i","is it good","how rough","thoughts on","opinion","experience with"])

            if is_version_query:
                version_instruction = """IMPORTANT: This is a VERSION query.
Look at the FIRST release source. Extract the version number and date.
Respond EXACTLY in this format:
The latest version of [product] is v[version], released on [date]. Source: [url]
Do NOT say you could not find it. The version is in the sources."""
            elif is_bug_query:
                version_instruction = """IMPORTANT: This is a BUG/ISSUE query.
State whether this issue is confirmed by community posts or release notes.
If confirmed: say "This is a known issue. [what sources say]. Verdict: CONFIRMED."
If not found: say "No matching reports found for this specific issue." """
            elif is_opinion_query:
                version_instruction = """IMPORTANT: This is a COMMUNITY SENTIMENT query.
STRICT RULES FOR THIS QUERY TYPE:
1. Use ONLY words and phrases that appear in the source documents below
2. Do NOT add any interpretation, inference, or context not in the sources
3. Quote the post title directly if it matches the query
4. If comments exist with high scores, quote them directly (word for word)
5. If no comments: say "Post title confirms: [exact title]. No comment data available."
6. NEVER say "too expensive" or add reasons unless they appear in sources
7. Format: "Community post confirms: [quote title]. [quote top comment if available]."
NEVER refuse. NEVER add context not in sources."""
            else:
                version_instruction = """Answer directly from the sources. Be specific and factual.
If release notes are present, state what changed. If community posts match, summarize them."""

            llm_prompt = f"""You are a software update assistant. Answer ONLY using the sources below.

{version_instruction}

STRICT RULES:
- NEVER say "I couldn't find" if at least one source was retrieved
- NEVER invent version numbers, CVE IDs, or fixes not in the sources
- NEVER say "it appears" or "it is likely" — only state what sources confirm
- NEVER refuse to answer or say you cannot provide information
- NEVER mention "exploit" or "vulnerability" when answering opinion/community queries
- NEVER add words, reasons, or context not explicitly present in the sources
- NEVER say "users report" or "the community feels" unless a source says it exactly
- If the query is about community experience, quote sources directly
- Keep answer to 2-3 sentences maximum

User question: "{original_query}"

Sources retrieved:
{context}

Answer:"""

            print(f"  Synthesizing answer with Llama 3.1...")
            llm_answer = call_llama(llm_prompt, model=SYNTH_MODEL)
            # Separate by trust tier
            tier1_docs = [d for d in docs if d.get("source","") in TIER1]
            tier2_docs = [d for d in docs if d.get("source","") in TIER2]
            unverified = [d for d in docs if d.get("source","") not in TIER1+TIER2]

            # ── MOD A: Find best top comment across all Reddit docs ──────
            best_comment = None
            best_comment_score = 0
            best_comment_url = ""
            best_comment_sub = ""
            for _doc in (tier2_docs + unverified):
                tc = _doc.get("top_comment", "")
                ts = int(_doc.get("top_comment_score", 0))
                if tc and ts > 10 and ts > best_comment_score:
                    best_comment = tc
                    best_comment_score = ts
                    best_comment_url = _doc.get("url", "")
                    best_comment_sub = _doc.get("subreddit", "")

            # Named after the model actually called, not after the one this
            # header used to advertise: the call above passes "mistral", and
            # the line claimed Llama 3.1 on every run that succeeded.
            if llm_answer is None:
                lines.append("  ⚠️  NO ANSWER — no local model reachable on this "
                             "host, so nothing was synthesized. The retrieved "
                             "sources are listed below and are unaffected.")
                lines.append("")
            else:
                lines.append(f"  ✅ ANSWER (synthesized by {SYNTH_MODEL}):")
                lines.append("")
                lines.append(f"  {llm_answer}")
                lines.append("")

            if tier1_docs:
                lines.append(f"  ✅ VERIFIED SOURCES ({len(tier1_docs)}):")
                for d in tier1_docs[:4]:
                    lbl, src_name = get_source_label(d.get("source","?"))
                    date = f" ({d.get('date','')[:10]})" if d.get('date') else ''
                    cve_id = d.get("cve_id","")
                    lines.append(f"    • {lbl} [{src_name}]")
                    lines.append(f"      {d['title'][:90]}{date}")
                    if d.get('detail'): lines.append(f"      ↳ {d['detail'][:100]}")
                    if cve_id: lines.append(f"      ↳ CVE: {cve_id}")
                    if d.get('url'):    lines.append(f"      🔗 {d['url']}")
                    if d.get('action'): lines.append(f"      ⚡ Action: {d['action'][:80]}")
                lines.append("")

            # ── MOD A: Top comment block ─────────────────────────────
            if best_comment and best_comment_score > 10:
                lines.append("")
                lines.append(f"  💬 TOP COMMUNITY ANSWER [r/{best_comment_sub}] ↑{best_comment_score}")
                lines.append(f'     "{best_comment[:200]}"')
                lines.append(f"     🔗 {best_comment_url}")

            if tier2_docs:
                lines.append(f"  🟡 COMMUNITY SOURCES ({len(tier2_docs)}) — not officially verified:")
                for d in tier2_docs[:4]:
                    lbl, src_name = get_source_label(d.get("source","?"))
                    sub  = d.get("subreddit","")
                    date = f" ({d.get('date','')[:10]})" if d.get('date') else ''
                    ups  = f" ↑{d.get('score',0)}" if d.get('score',0) > 0 else ''
                    lines.append(f"    • {lbl} [r/{sub}]{ups}")
                    lines.append(f"      {d['title'][:90]}{date}")
                    if d.get('url'): lines.append(f"      🔗 {d['url']}")
                lines.append("")

            if unverified:
                lines.append(f"  ⚠️  OTHER SOURCES ({len(unverified)}) — treat with caution:")
                for d in unverified[:2]:
                    lines.append(f"    • [{d.get('source','unknown')}] {d['title'][:80]}")
                lines.append("")

            if not tier1_docs and not tier2_docs:
                lines.append("  ⚠️  No verified or community sources matched this query.")
                lines.append("  Please check vendor documentation directly.")
            if pos:
                lines.append(f"\n  🟢 UPDATES/RELEASES ({len(pos)} item(s)):")
                for d in pos[:3]:
                    src  = d.get('source','?')
                    date = f" ({d.get('date','')})" if d.get('date') else ''
                    lines.append(f"    • [{src}] {d['title'][:90]}{date}")
                    if d.get('url'): lines.append(f"      🔗 {d['url']}")
            lines.append("")
            src_str = ", ".join(verified_src)
            lines.append(f"  Data sourced from: {src_str} | releasetrain.io")
        return {"quality": quality, "relevance": relevance, "signal": signal,
                "llm_eval": judged, "answer": "\n".join(lines)}

# ─────────────────────────────────────────────────────────────
# MANAGER AGENT — ORCHESTRATOR
# ─────────────────────────────────────────────────────────────

PLAN_SOURCES = ("release_notes", "security_advisories", "community_discussions")
_INTENT_SOURCES = {"release": ("release_notes",),
                   "security": ("security_advisories",),
                   "opinion": ("community_discussions",)}


def plan_query(query: str) -> dict:
    """The Manager's structured plan: vendor, time anchor, keywords, sources.

    The LLM writes the plan, but three fields are not left to it. The time
    anchor comes from `temporal` whenever the question has a relative term --
    date arithmetic is what a model gets wrong when its idea of today differs
    from the host's. The vendor comes from `extract_vendor` when it finds one,
    because that is what the Retriever will actually search. And the user's
    exact wording always leads `search_strategy`: replacing it with the
    expansion is the defect that once cost the multi-agent arm 0.62 nDCG@3.
    Ollama down or bad JSON degrades to the same rules, never to an error.
    """
    import intent as _intent
    import temporal as _temporal
    today = _temporal.now().date()
    # One f-string, doubled braces for the JSON: the query is user text and a
    # .format() pass would read its braces as slots (see QueryRewriterAgent).
    prompt = f"""You are the Orchestrator/Manager Agent for the Software Ecosystem Multi-Agent RAG system. Your job is to analyze the user's question, anchor it in time, and plan the retrieval strategy.

User Question: {query}
Current System Date: {today.isoformat()}

You must strictly execute your planning using this rigid JSON format. Do not write any conversational preamble or text outside of this JSON block:

{{
  "thinking": "Analyze if the question refers to an existing release, a future version, a known CVE, or a community bug. Identify the specific vendor (e.g., Apple, Google, Microsoft).",
  "detected_vendor": "String (e.g., 'Apple')",
  "temporal_anchor": "String (Convert relative terms like 'today' or 'last week' into an absolute date constraint relative to the current system date)",
  "search_strategy": "List the explicit keywords needed. CRITICAL: You must include the user's exact wording alongside any expanded vendor terms.",
  "expected_sources": ["release_notes", "security_advisories", "community_discussions"]
}}"""
    reply = call_llama(prompt)
    plan = {}
    m = re.search(r"\{.*\}", reply or "", re.S)
    if m:
        try:
            plan = json.loads(m.group(0))
        except ValueError:
            pass
    if not isinstance(plan, dict):
        plan = {}
    plan["planner"] = "llama3.1" if plan else "rule-based fallback"

    res = _temporal.resolve_temporal(query, now=today)
    if res.changed or not plan.get("temporal_anchor"):
        plan["temporal_anchor"] = (res.describe() if res.changed
                                   else f"none — as of {today.isoformat()}")
    vendors = extract_vendor(query)
    if vendors or not plan.get("detected_vendor"):
        plan["detected_vendor"] = ", ".join(vendors) or "unknown"

    terms = plan.get("search_strategy") or []
    if isinstance(terms, str):
        terms = terms.split(",")
    terms = [str(t).strip() for t in terms if str(t).strip()]
    plan["search_strategy"] = [query] + [t for t in terms if t != query]

    sources = [s for s in plan.get("expected_sources") or [] if s in PLAN_SOURCES]
    plan["expected_sources"] = sources or list(
        _INTENT_SOURCES.get(_intent.classify(query).label, PLAN_SOURCES))
    plan.setdefault("thinking", "")
    return plan


def plan_rounds(query: str, ceiling: int = None) -> int:
    """How many retrieve-evaluate rounds this question is worth.

    The budget only ever goes UP: a plain lookup gets the usual MAX_ROUNDS,
    a comparison or multi-clause question gets one extra round to spend. It
    never goes below the default, because a negative RLAIF signal on an easy
    question is exactly when the retry pays -- budgeting that away would make
    the loop worse on the questions it was built for.

    Deterministic: no extra LLM call to decide how much LLM work to do.
    """
    if ceiling is None:
        ceiling = ManagerAgent.MAX_ROUNDS
    q = query.lower()
    complex_q = (len(extract_vendor(query)) > 1
                 or re.search(r"\b(vs|versus|compare|difference|both|either)\b", q)
                 or q.count("?") > 1
                 or len(q.split()) > 25)
    return ceiling + 1 if complex_q else ceiling


def orchestrate(rewriter, retriever, evaluator, query: str, top_k: int = 4,
                union: bool = True, max_rounds: int = None) -> dict:
    """ManagerAgent's retrieve-evaluate-retry loop, with everything it saw.

    One implementation for the demo and the eval harness: the harness used to
    carry its own copy of this loop, and the two drifted -- the copy kept a
    fixed widening string and a one-round cap after the Manager had moved to
    re-rewriting with an avoid list, so the `marag_retry` arm was measuring a
    retry the app no longer shipped. Returns `rewrite`, `docs`, `result`,
    `rounds`, and `pool`: the union of every round's candidate pool, first
    round first, so pool recall is the ceiling of everything fetched.
    """
    if max_rounds is None:
        max_rounds = ManagerAgent.MAX_ROUNDS
    rewrite = rewriter.run(query)
    docs = retriever.run(rewrite["rewritten"], top_k=top_k,
                         original_query=query, union=union)
    pool = list(getattr(retriever, "last_pool", []) or [])
    seen = doc_keys(pool)
    result = evaluator.run(docs, query)
    tried = [rewrite["rewritten"]]
    while "negative" in result.get("signal", "") and len(tried) < max_rounds:
        print(f"\n  Manager: RLAIF signal negative — round "
              f"{len(tried) + 1} of {max_rounds}, rewriting...")
        # The rewriter is handed what has already been searched, so the
        # round buys a different pool instead of reissuing the same one.
        rewrite = rewriter.run(query, avoid=tuple(tried))
        tried.append(rewrite["rewritten"])
        # Rank against the user's own words: without original_query the
        # reranker falls back to the widened string, which is exactly the
        # precision loss rerank.py exists to fix.
        docs = retriever.run(rewrite["rewritten"], top_k=top_k,
                             original_query=query, union=union)
        for d in (getattr(retriever, "last_pool", []) or []):
            if doc_key(d) not in seen:
                seen.add(doc_key(d)); pool.append(d)
        result = evaluator.run(docs, query)
    if "negative" in result.get("signal", ""):
        print(f"\n  Manager: retry ceiling reached ({max_rounds} "
              f"round(s)) — answering from what was retrieved.")
    return {"rewrite": rewrite, "docs": docs, "result": result,
            "rounds": len(tried), "pool": pool}


class ManagerAgent:
    name = "🧠  Manager Agent (Orchestrator)"

    # How many retrieve-then-evaluate rounds the loop may run, counting the
    # first. 2 is what the hardcoded single retry did, so the default changes
    # nothing; an operator raises it per deployment rather than per question.
    #
    # This replaces a guard that read `"retry" not in query`, which capped the
    # loop by asking whether the *user's wording* contained the word retry: a
    # question about retry logic could never widen its fetch, and nothing
    # capped a loop that the Evaluator kept scoring negative once the rounds
    # became more than one.
    MAX_ROUNDS = max(1, int(os.environ.get("MARAG_MAX_ROUNDS", "2")))

    def __init__(self):
        self.rewriter  = QueryRewriterAgent()
        self.retriever = RetrieverAgent()
        self.evaluator = EvaluatorAgent()
        self.planner   = plan_query

    def run(self, query: str) -> str:
        print(f"\n  {self.name}")
        bar()
        plan = self.planner(query)
        print(f"  Think & Plan ({plan['planner']}):")
        if plan["thinking"]:
            print(f"    Thinking : {str(plan['thinking'])[:160]}")
        print(f"    Vendor   : {plan['detected_vendor']}")
        print(f"    Time     : {plan['temporal_anchor']}")
        print(f"    Keywords : {' | '.join(plan['search_strategy'])[:160]}")
        print(f"    Sources  : {', '.join(plan['expected_sources'])}")
        print(f"    Step 1 → delegate to Query Rewriter Agent  (Llama 3.1)")
        print(f"    Step 2 → delegate to Retriever Agent")
        print(f"    Step 3 → delegate to Evaluator Agent (RLAIF)")
        print(f"    Step 4 → if quality low, trigger retry")
        budget = plan_rounds(query, self.MAX_ROUNDS)
        print(f"    Budget: {budget} round(s) (default {self.MAX_ROUNDS})")

        return orchestrate(self.rewriter, self.retriever, self.evaluator,
                           query, top_k=4, max_rounds=budget)["result"]["answer"]

# ─────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────

def show_why():
    print()
    bar("═")
    print("  WHAT THE MEASUREMENTS SAY — and what they said before")
    bar("═")
    print("""
  THE CLAIM WE STARTED WITH:
    → Specialized agents (rewrite / retrieve / evaluate / orchestrate)
      beat a single-agent baseline by 17.2% on retrieval quality
    → That number came from a keyword-overlap score of our own design

  DEFECT 1 — the rewrite replaced the user's wording:
    → The rewritten query went to every retrieval endpoint alone, so
      documents matching the user's own phrasing were never fetched
    → Re-scored with nDCG@3 over pooled judgments, multi-agent LOST:
      0.145 vs 0.765 baseline (paired deficit 0.620, Wilcoxon p=0.016, n=10)
    → Fixed by issuing both phrasings and unioning the pools → parity

  DEFECT 2 — the benchmark leaked its own answer key:
    → Questions are titles of real community posts; the live corpus
      returns the post the title came from, and the judge calls it relevant
    → That post sat in 72–98% of every top-k list we had reported on
    → Invisible to paired comparison: every arm drew on it equally

  WHAT IS LEFT, LEAK-FREE (n=500, 24 ecosystems, flat ranking):
    → multi-agent 0.496 vs single-agent 0.490 nDCG@3 — a match, not a win
      (Δ +0.006, 95% CI [-0.009, +0.021], 43 won / 410 tied / 47 lost)
    → no paired difference exceeds 0.018, none survives Holm, at roughly
      twice the latency (0.28s vs 0.12s)
    → the faithfulness gap was an answer-FORMAT artifact: same retrieval
      as prose scores 0.900 vs the baseline's 0.897 (Δ +0.003, n.s.);
      rendered as a template it drops to 0.837 (Δ -0.059, p<0.001)

  SO WHY RUN THIS PIPELINE AT ALL?
    → Decomposition per se is not what produced the original result
    → What the architecture buys is inspectability: every stage below
      prints its own input, output, and score — which is how both
      defects were found in the first place
    """)

DEMO_QUERIES = [
    "Which is more stable, Teams or Zoom?",
    "What is the latest version of Linux?",
    "Siri fail to execute tasks when offline after iOS 26.4 update",
    "Updated to kernel 6.19.11 and now desktop doesnt load",
]

def run_demo(query: str):
    print()
    bar("═")
    print(f"  📨  USER QUERY: \"{query}\"")
    bar("═")
    manager = ManagerAgent()
    answer  = manager.run(query)
    print()
    bar("═")
    print("  ✅  FINAL ANSWER")
    bar("═")
    print(answer)
    bar("═")



def _pause(prompt: str) -> str:
    """Pause that is a no-op when stdin is not a terminal.

    run_all.sh and any other pipe give the process no tty, so a bare pause
    here raises EOFError mid-demo. Nobody is waiting to press Enter there.
    """
    if not sys.stdin.isatty():
        return ""
    try:
        return input(prompt)
    except EOFError:
        return ""

def show_commands():
    print("  Commands:")
    print("    'why'  — what the measurements say (start here!)")
    print("    'demo' — run all 3 demo queries")
    print("    'auto' — AUTO MODE: fetch live Reddit questions and answer them")
    print("    'help' — show this list again")
    print("    'exit' — quit")
    print("    or type any question")


def dispatch(command: str):
    """Run one command or question. Raises nothing the caller must handle."""
    if command == "why":
        show_why()
    elif command == "help" or command == "?":
        bar("─"); show_commands(); bar("─")
    elif command == "demo":
        for q in DEMO_QUERIES:
            run_demo(q)
            _pause("\n  Press Enter for next query...")
    elif command in ("auto", "auto mode"):
        n = _pause("  How many questions to answer? (default 5): ").strip()
        auto_mode(limit=int(n) if n.isdigit() else 5)
    else:
        run_demo(command)


def interactive():
    print()
    bar("═")
    print("  Multi-Agent RAG Demo  —  releasetrain.io")
    print(f"  Dataset  : {len(DOCS)} Reddit posts about software updates")
    print(f"  LLM      : Llama 3.1 via Ollama (local, no API key)")
    bar("─")
    show_commands()
    bar("═")

    while True:
        try:
            user_input = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!"); break
        if not user_input: continue
        command = user_input.lower()
        if command in ("exit", "quit"): print("Goodbye!"); break
        # A question takes a slow LLM round-trip and live network fetches, so
        # Ctrl-C mid-answer and a failing source are both things a demo does in
        # front of an audience. Neither should end the session: report it on one
        # line and hand the prompt back.
        try:
            dispatch(command)
        except KeyboardInterrupt:
            print("\n  ⏹  Cancelled — back to the prompt.")
        except Exception as e:
            print(f"\n  ❌  {type(e).__name__}: {e}")
            print("  The session is still up — try another question.")

# ─────────────────────────────────────────────────────────────
# AUTO MODE — fetch live Reddit questions and answer them
# ─────────────────────────────────────────────────────────────

def auto_mode(limit=5):
    """Fetch latest Reddit questions and answer each one automatically."""
    print("\n" + "═"*58)
    print("  🤖  AUTO MODE — Fetching latest Reddit questions...")
    print("═"*58)

    try:
        # Fetch page 1 + page 2 = 200 live questions
        questions = []
        for page in [1, 2]:
            r = requests.get(
                "https://releasetrain.io/api/reddit/query/questions",
                params={"page": page, "limit": 100},
                timeout=15
            )
            data = r.json()
            batch = data if isinstance(data, list) else data.get("data", [])
            questions.extend(batch)
    except Exception as e:
        print(f"  ❌ Could not fetch questions: {e}")
        return

    if not questions:
        print("  ❌ No questions returned from API.")
        return

    # ── Rank by trending/usefulness ──────────────────────────────────
    # The endpoint returns questions newest-first, which buries the ones worth
    # demonstrating under whatever happened to be posted last. Scoring them
    # puts the interesting ones on screen: engaged with, on-topic for software
    # updates, recent, and about a product the vendor detector can resolve.
    from datetime import datetime, timedelta
    TOPIC_KW = ["update","version","broken","fix","install","upgrade",
                "crash","not working","after update","latest","error",
                "bug","fail","issue","stopped","missing","slow"]
    cutoff_7d = (datetime.now() - timedelta(days=7)).isoformat()

    def question_score(q):
        title   = q.get("title","").lower()
        upr     = float(q.get("upvote_ratio", 0) or 0)
        nc      = int(q.get("num_comments", 0) or 0)
        sc      = int(q.get("score", 0) or 0)
        created = q.get("created_utc","")
        sub     = q.get("subreddit","")
        s = (upr * 10) + (nc * 0.5) + (sc * 0.1)
        if any(kw in title for kw in TOPIC_KW): s += 5
        if nc > 5:                               s += 3
        if created and created >= cutoff_7d:     s += 2
        v = extract_vendor(q.get("title",""), _subreddit_hint=sub)
        if not v and sc < 5:                     s -= 5
        return round(s, 2)

    for q in questions:
        q["_trend_score"] = question_score(q)
    questions.sort(key=lambda x: x.get("_trend_score", 0), reverse=True)
    ranked = [q for q in questions if q.get("_trend_score", 0) > 0]
    # Never show nothing: if everything scored at or below zero, fall back to
    # the unranked feed rather than reporting an empty auto mode.
    if not ranked:
        print("  No question scored above zero — showing the feed unranked.")
        ranked = questions

    print(f"  Ranked {len(ranked)} of {len(questions)} live questions "
          f"(upvotes + comments + topic relevance + recency) — top {limit}:\n")

    for i, q in enumerate(ranked[:limit], 1):
        title = q.get("title", q.get("query", ""))
        sub   = q.get("subreddit", "")
        url   = q.get("url", "")

        if not title:
            continue

        print(f"\n" + "─"*58)
        print(f"  [{i}/{limit}]  r/{sub}  trend={q.get('_trend_score', 0)} "
              f"↑{q.get('score', 0)} 💬{q.get('num_comments', 0)}")
        print(f"  ❓  {title}")
        if url:
            print(f"  🔗  Reddit: {url}")
        print("─"*58)

        # Run through the full Multi-Agent RAG System pipeline
        # Prepend subreddit context to help vendor detection
        query_with_context = f"[r/{sub}] {title}" if sub else title
        run_demo(query_with_context)

        ans = _pause("\n  Press Enter for next question (or q to quit): ")
        if ans.strip().lower() == "q":
            break

    print("\n" + "═"*58)
    print("  Auto mode complete.")
    print("═"*58)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        show_why()
        for q in DEMO_QUERIES: run_demo(q)
    else:
        interactive()
