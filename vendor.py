"""
Vendor grounding: catalog, detection, disambiguation, filtering.
================================================================
The demo answered "What is the latest Linux version?" with
`Linux v25.642087.0`, and the natural reading is that the model invented it.
It did not. That string is verbatim from `/api/v/?q=Linux`, and the reason it
is wrong is a *record-type* confusion, not a generation failure:

    measured against the live endpoint, 2026-09-01, q=Linux, 606 rows

      versionProductName  isCve   n     versionNumber means
      ------------------  -----   ---   ------------------------------------
      "Linux"             True    449   the NVD *affected-version* string of
                                        a CVE record ("25.642087.0")
      "linux"             False   157   an actual kernel release ("7.1.0",
                                        from github.com/torvalds/linux)

Both arrive under one `q`, differing only in the capitalisation of a product
name, so a pipeline that treats every row as a release will answer a
"latest version" question with a CVE's affected-version field. No amount of
prompt engineering fixes that: the wrong document was retrieved, and a
faithful answer over a wrong document is still a wrong answer.

This module supplies the three things needed to keep them apart:

  * `load_catalog` / `detect_vendors` — the canonical product vocabulary from
    `/api/c/names` (5,776 names, 2026-09-01), so "Linux" is recognised as a
    catalog product rather than guessed at from capitalisation;
  * `classify_record` — release vs. security advisory, from the record itself;
  * `filter_by_vendor` — drop rows whose product is not the product asked
    about, which is what stops a "Chrome" question answering with `chromium-bsu`.

Rule-based and clock-free on purpose, for the same reasons `temporal` is: it
has to run on the deployed Streamlit host, which reaches no model, and it has
to be testable without a network. The catalog is cached to disk so a demo
answering one question does not re-download 104 KB of names.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "advisory_names_vendor",
    "CATALOG_URL",
    "VendorMatch",
    "load_catalog",
    "detect_vendors",
    "catalog_is_full",
    "disambiguate",
    "classify_record",
    "is_release_record",
    "advisory_id",
    "attribution",
    "describe_record",
    "doc_kind",
    "filter_by_vendor",
    "filter_community",
    "subreddit_vendor",
    "vendor_terms",
]

CATALOG_URL = "https://releasetrain.io/api/c/names"

# Where the downloaded catalog is cached. Kept next to the other fetched data
# so a clone that never runs the demo does not carry it.
_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "vendor_names.json")

# The catalog is a flat list of every product string the upstream index knows,
# and a lot of them cannot be searched for: bare numbers ("3", "4.20"), two
# letter initialisms ("AA"), and generic words that appear in ordinary English
# questions. Matching those turns "What are the 3 latest updates?" into a query
# about the product named "3". A name has to clear all of these to be matchable.
_MIN_NAME_LEN = 3

# Catalog entries that are also ordinary question words. Matching them costs
# far more than it gains -- every one of these is a real row in /api/c/names.
_UNSEARCHABLE = frozenset({
    "all", "any", "are", "can", "core", "day", "die", "does", "end", "for",
    "free", "get", "has", "have", "help", "here", "how", "its", "latest",
    "less", "list", "look", "made", "make", "more", "most", "much", "need",
    "new", "news", "next", "not", "now", "one", "open", "our", "out", "own",
    "page", "part", "past", "put", "run", "see", "set", "show", "site", "some",
    "take", "team", "text", "than", "that", "the", "them", "then", "there",
    "they", "this", "time", "today", "top", "try", "two", "use", "used", "user",
    "using", "version", "versions", "very", "want", "was", "way", "web", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "work",
    "you", "your", "update", "updates", "release", "releases", "security",
    "patch", "patches", "bug", "bugs", "fix", "fixes", "issue", "issues",
    "software", "vulnerability", "vulnerabilities", "cve", "recent", "support",
    # Catalog entries that are everyday words: "weather in Paris" grounded to a
    # product called weather, "is it safe" to one called safe.
    # ponytail: a stopword list; a word-frequency check if more keep turning up.
    "weather", "safe", "community",
    # Measured on the 200-question decision sheet (2026-11-12): these matched
    # ordinary words, never the tagged product. Filtering them drops stray
    # vendor detections 161 -> 112 and loses none of the 61 real ones.
    "app", "automatic", "browser", "command", "custom", "data", "extensions",
    "group", "import", "input", "network", "neo", "new tab page",
    "notifications", "passwords", "performance", "popup", "pro", "repo",
    "return", "script", "search", "section", "server", "settings", "start",
    "system", "tabs",
})

# Catalog entries that are real products but also everyday question words:
# "Is it *safe* to update Firefox?", "any *known* issues?". Unlike
# `_UNSEARCHABLE` they stay matchable, but only where the question marks them
# as a product -- written in capitals ("SAFE") or followed by a version
# ("safe 3.2"). See `_marked_as_product`.
_CONTEXT_ONLY = frozenset({"safe", "known"})

# Query words that name a product without being the catalog's spelling of it.
# Small and hand-checked: an alias that maps to the wrong product is worse than
# no alias, because it silently narrows retrieval to another vendor's rows.
_ALIASES: Dict[str, str] = {
    "kernel": "linux",
    "linux kernel": "linux",
    "iphone": "ios",
    "ipad": "ios",
    "macbook": "macos",
    "mac": "macos",
    "osx": "macos",
    "os x": "macos",
    "win10": "windows",
    "win11": "windows",
    "chromium": "chrome",
    "gcloud": "google cloud",
    "postgres": "postgresql",
    "node": "node.js",
    # Not in releasetrain's catalog, so "How do I fix EACCES on npm install?"
    # named no product and its quoted thread went ungated (live check,
    # 2026-11-22).
    "npm": "npm",
    # Also missing from the catalog: "Any new CVEs for nginx?" and "Is Log4j
    # still vulnerable?" named no product and quoted unrelated Reddit threads
    # (2026-11-23 sweep). Bare "go" is an English word, so only "golang".
    "nginx": "nginx",
    "log4j": "log4j",
    "log4j2": "log4j",
    "log4shell": "log4j",
    "golang": "go",
    # Not in the catalog either: "Is it safe to update Zimbra?" named no
    # product, so Cisco ASA and Siemens KEV rows were listed (2026-11-25).
    "zimbra": "zimbra",
    "nodejs": "node.js",
    "k8s": "kubernetes",
    "vscode": "visual studio code",
    "nvim": "neovim",
    "chatgpt": "gpt",
    "openai": "gpt",
    "anthropic": "claude",
}

# A detected product whose catalog name is ambiguous in prose, and the phrase
# that resolves it. "Linux" alone reaches both the kernel release track and
# every CVE filed against a distribution kernel, which is exactly the collision
# this module exists to name; saying "Linux kernel" in the rewritten question
# tells a reader (and a judge) which one was meant.
_DISAMBIGUATION: Dict[str, str] = {
    "linux": "Linux kernel",
    "windows": "Microsoft Windows",
    "chrome": "Google Chrome",
    "edge": "Microsoft Edge",
    "java": "Java runtime",
    "go": "Go language",
    "rust": "Rust toolchain",
    "swift": "Swift language",
}

# Fallback vocabulary for a host that can neither reach the catalog endpoint
# nor find a cache. Deliberately the products the benchmark questions name, so
# an offline demo still detects a vendor instead of detecting none.
_FALLBACK_NAMES: Sequence[str] = (
    "linux", "chrome", "firefox", "safari", "edge", "windows", "macos", "ios",
    "android", "ubuntu", "debian", "fedora", "python", "django", "flask",
    "node.js", "deno", "bun", "react", "angular", "vue", "rust", "java",
    "kotlin", "swift", "php", "laravel", "ruby", "rails", "postgresql",
    "mysql", "mariadb", "mongodb", "redis", "sqlite", "docker", "kubernetes",
    "terraform", "ansible", "nginx", "apache", "openssl", "openssh", "curl",
    "git", "gitlab", "github", "jenkins", "elasticsearch", "kafka", "spark",
    "tensorflow", "pytorch", "numpy", "pandas", "visual studio code",
    "slack", "zoom", "outlook", "wordpress", "drupal", "jira", "homeassistant",
    "truenas", "neovim", "ollama", "claude", "gpt", "gemini", "llama",
    "mistral", "deepseek", "qwen", "spotify",
)


@dataclass(frozen=True)
class VendorMatch:
    """One product detected in a question."""

    name: str            # the catalog spelling, lowercased
    matched: str         # the substring of the query that matched
    via_alias: bool = False
    parts: Tuple[str, ...] = ()   # components named in it: "WebRTC ... in Chrome"

    @property
    def display(self) -> str:
        """The phrase to use when rewriting the question for a human."""
        return _DISAMBIGUATION.get(self.name, self.name)


def _searchable(name: str) -> bool:
    """Whether a catalog entry is safe to match against free text."""
    low = name.strip().lower()
    if len(low) < _MIN_NAME_LEN or low in _UNSEARCHABLE:
        return False
    # Bare version-ish strings ("3", "4.20", "2.5 Pro") name a model release in
    # the catalog but match arithmetic in a question.
    if re.fullmatch(r"[\d.\s]+", low):
        return False
    # A name has to contain a letter run long enough to be a word, which drops
    # "3mini" and "4G" while keeping "k9s" and "vlc".
    return bool(re.search(r"[a-z]{2,}", low))


def _marked_as_product(query: str, name: str) -> bool:
    """Whether `query` uses the common word `name` as a product name."""
    for m in re.finditer(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", query, re.I):
        if m.group().isupper() or re.match(r"\s*v?\d", query[m.end():]):
            return True
    return False


def load_catalog(path: Optional[str] = None, fetch: bool = True,
                 timeout: int = 15) -> List[str]:
    """The canonical product vocabulary, lowercased and de-duplicated.

    Disk cache first, network second, bundled fallback last. `fetch=False`
    keeps it offline, which is what the tests and any replayable evaluation
    run use -- a catalog that changes under a rerun would make retrieval
    non-reproducible.
    """
    cache = path or _CACHE_PATH
    names: List[str] = []

    if os.path.exists(cache):
        try:
            with open(cache, "r", encoding="utf-8") as fh:
                names = [str(n) for n in json.load(fh)]
        except (OSError, ValueError):
            names = []

    if not names and fetch:
        try:
            import requests  # imported lazily: offline hosts never need it
            resp = requests.get(CATALOG_URL, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            names = [str(n) for n in payload if isinstance(n, str)]
            try:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                with open(cache, "w", encoding="utf-8") as fh:
                    json.dump(names, fh)
            except OSError:
                pass          # a read-only host still gets the in-memory list
        except Exception:
            names = []

    if not names:
        names = list(_FALLBACK_NAMES)

    seen, out = set(), []
    for n in names:
        low = n.strip().lower()
        if low and low not in seen and _searchable(low):
            seen.add(low)
            out.append(low)
    return out


def catalog_is_full(catalog: Optional[Sequence[str]] = None) -> bool:
    """True when the catalog in use is the real one, not the bundled fallback.

    `load_catalog` never fails: with no cache and no network it returns
    `_FALLBACK_NAMES`, 74 names against the catalog's 14k. That is the right
    behaviour for detection -- resolving the common products beats resolving
    none -- but it is the wrong basis for *abstaining* on an unresolved one,
    which would decline almost every question on an offline host. Size is the
    only thing that separates the two, so size is what is asked.
    """
    names = catalog if catalog is not None else load_catalog(fetch=False)
    return len(names) > len(_FALLBACK_NAMES)


def detect_vendors(query: str, catalog: Optional[Sequence[str]] = None,
                   limit: int = 3) -> List[VendorMatch]:
    """Products named in `query`, most specific first.

    Longest match wins, so "visual studio code" is detected as itself and not
    as "code": a question about one product should not retrieve another's rows
    merely because the shorter name is a substring of the longer one.
    """
    if catalog is None:
        catalog = load_catalog()
    low = query.lower()
    found: List[VendorMatch] = []
    claimed: List[str] = []

    def overlaps(term: str) -> bool:
        return any(term in c or c in term for c in claimed)

    # Aliases first: they are hand-checked, and "kernel" should resolve to
    # linux even though the catalog has no entry spelled "kernel".
    # Same boundary guard as the catalog pass below, not `\b`: `\b` treats the
    # hyphen in "chromium-bsu" as a word boundary, so `\bchromium\b` matches a
    # different product's name and a question about a game retrieves Chrome.
    for alias, canon in sorted(_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"(?<![\w.-]){re.escape(alias)}(?![\w-])", low) and not overlaps(canon):
            found.append(VendorMatch(name=canon, matched=alias, via_alias=True))
            claimed.append(canon)

    # "Which version of Go is the newest?": a capitalised "Go" after the first
    # word is the language; "go" and a leading "Go ..." are the verb. The word
    # before is lower-case or the question's first, and no capitalised word
    # follows, so "OpenCode Go" and "Go Finder" stay other names.
    if re.search(r"(?:^\w+|\b[a-z]+,?) Go(?![\w-])(?! [A-Z])", query) and not overlaps("go"):
        found.append(VendorMatch(name="go", matched="Go", via_alias=True))
        claimed.append("go")

    # "Is it safe to update Outlook?" named no product: the catalogue has no
    # bare "outlook". Capitalised only, so "the outlook for Windows 12" is not it.
    if (re.search(r"(?<![\w.-])Outlook(?![\w-])", query) and "microsoft" not in low
            and not overlaps("microsoft outlook")):
        found.append(VendorMatch(name="microsoft outlook", matched="Outlook", via_alias=True))
        claimed.append("microsoft outlook")

    for name in sorted(catalog, key=len, reverse=True):
        if len(found) >= limit:
            break
        if overlaps(name):
            continue
        if name in _CONTEXT_ONLY and not _marked_as_product(query, name):
            continue
        if re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", low):
            found.append(VendorMatch(name=name, matched=name))
            claimed.append(name)

    found += _maker_prefix(query, catalog, claimed)[:max(0, limit - len(found))]
    found = _unlisted_products(query, {c.lower() for c in catalog}, found)
    return _drop_platform_qualifiers(
        query, _drop_makers(low, _drop_components(low, found)))[:limit]


# Catalogue sites whose name is an ordinary word ("medium.com", "demo.com").
_PLAIN_SITE_WORDS = frozenset({"demo", "internet", "medium", "comic", "daylight", "socket"})


def _maker_prefix(query: str, catalog: Sequence[str], claimed: List[str]) -> List[VendorMatch]:
    """"Is it safe to update Synology NAS?" named no product: the catalogue
    lists "synology active backup", "synology assistant" and a dozen more, but
    no bare "synology", so the vendor was lost and the question went to
    "Which product?". The catalogue does hold the maker's own site,
    "www.synology.com"; a capitalised word in the question that is such a
    site's name is that maker. A count of names starting with the word was
    tried first and also took "Tab", "Smart" and "Control" for makers
    (benchmark questions, 2026-12-06).

    ponytail: only makers whose site is in the catalogue (Synology, QNAP,
    GitLab); listing owners in vendor_kb.json covers the rest."""
    sites = {c.lower().split(".")[-2] for c in catalog
             if re.fullmatch(r"(?:www\.|about\.)?[a-z0-9-]+\.(?:com|org|net|io)", c.lower())}
    out = []
    for m in re.finditer(r"(?<![\w.-])([A-Z][A-Za-z0-9]{2,})(?![\w-])", query):
        word = m.group(1).lower()
        if (word in sites and word not in _PLAIN_SITE_WORDS
                and not any(word in c or c in word for c in claimed)):
            out.append(VendorMatch(name=word, matched=word))
            claimed.append(word)
    return out


def _kb_products() -> Dict:
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                               "vendor_kb.json"), encoding="utf-8") as fh:
            return json.load(fh)["products"]
    except (OSError, ValueError, KeyError):
        return {}


def _makers() -> Dict[str, List[str]]:
    """Makers that are not themselves products, each with products to offer:
    "microsoft" -> ["edge", "windows", "Outlook", ...]. An owner in
    vendor_kb.json is one, with the products on file for it; the file's
    `makers` section adds makers with no product on file (Adobe, Cisco) and
    more examples for the ones that have."""
    kb = _kb_products()
    out: Dict[str, List[str]] = {}
    for name, p in kb.items():
        owner = (p or {}).get("owner", "").lower()
        if owner and owner not in kb:
            out.setdefault(owner, []).append(name)
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                               "vendor_kb.json"), encoding="utf-8") as fh:
            extra = json.load(fh).get("makers") or {}
    except (OSError, ValueError):
        extra = {}
    for maker, examples in extra.items():
        have = {e.lower() for e in out.get(maker, [])}
        out.setdefault(maker, []).extend(e for e in examples if e.lower() not in have)
    return out


# A question about the maker's whole release, not one product of it.
_VENDOR_WIDE = re.compile(r"patch\s+tuesday", re.I)


def makers_only(found: Sequence[VendorMatch], query: str = "") -> Dict[str, List[str]]:
    """{maker: its products on file} when every name found is a maker and none
    is a product, else {}. "Is it safe to update Microsoft?" searched every
    Microsoft advisory and could say "Patch now" from SharePoint, Windows and
    Outlook together (Dr. Berhe, 2026-11-16). "Microsoft Teams" resolves to
    the product and is not one of these. Synology, QNAP and GitLab are matched
    by their site (`_maker_prefix`), not listed as owners, so they still answer.

    "Microsoft Patch Tuesday issues?" is about the whole monthly release, so it
    still answers.

    ponytail: a hand list (vendor_kb.json owners and `makers`); a maker not on
    it (Intel, Sony) still answers as one product until it is added."""
    makers = _makers()
    if not found or _VENDOR_WIDE.search(query) or any(v.name not in makers for v in found):
        return {}
    return {v.name: makers[v.name] for v in found}


# Capitalised words after a maker that name what is being said about it, not a
# product of it: "Google Security Bulletin", "Apple Releases ...".
_NOT_PRODUCT_WORDS = frozenset({
    "update", "updates", "security", "patch", "patches", "release", "releases",
    "bulletin", "advisory", "advisories", "vulnerability", "vulnerabilities",
    "cve", "support", "outage"})


def _unlisted_products(query: str, catalog: set, found: List[VendorMatch]) -> List[VendorMatch]:
    """"Did today's (iOS) Google Authenticator update nuke itself?" was answered
    "Yes, update now" from a miniOrange WordPress plugin, a PrestaShop module
    and gVisor (live check, 2026-11-30): the catalogue has no Google
    Authenticator, so its maker's catch-all `google` entry stood in for it, and
    every advisory with "Google" in its subject counted. A maker (an owner in
    vendor_kb.json that is not itself a product) followed by a capitalised word
    the catalogue does not know is that product: `google authenticator`. Its
    feed rows are then none, and NVD's have to name the whole phrase -- a thin
    pool, not a false one.

    ponytail: one word ("Google Cloud Storage" -> "google cloud"), and skipped
    for title-case headlines, where every word is capitalised. Upgrade path is
    listing the maker's products in vendor_kb.json."""
    words = re.findall(r"[A-Za-z][\w'-]*", query)[1:]
    if len(words) >= 3 and sum(w[0].isupper() for w in words) / len(words) >= 0.6:
        return found
    makers = _makers()
    out = []
    for v in found:
        m = (not v.via_alias and v.name in makers and re.search(
            rf"(?<![\w.-])(?i:{re.escape(v.matched)})\s+([A-Z][\w-]*|365)(?![\w-])", query))
        word = m.group(1).lower() if m else ""
        if word and word not in catalog and word not in _NOT_PRODUCT_WORDS:
            name = f"{v.name} {word}"
            v = replace(v, name=name, matched=name)
        out.append(v)
    return out


# ponytail: a hand list of platforms an app is "for"; extend as they turn up.
_PLATFORMS = frozenset({"ios", "ipados", "android", "macos", "windows"})


def _drop_platform_qualifiers(query: str, found: List[VendorMatch]) -> List[VendorMatch]:
    """"(iOS) Google Authenticator" asks about the app, on iOS: as a second
    product iOS let an Apple KEV entry decide the app's verdict (live check,
    2026-11-30). A platform written directly before another detected product,
    bracketed or not, is dropped; "iOS and Firefox" still asks about both.

    The other product has to be one this system knows or one written
    capitalised: "iPad model" and "macOS read" put a catalogue name that is an
    ordinary word after the platform, and dropping the platform for it left
    the iPad question about a product called model (benchmark questions)."""
    if len(found) < 2:
        return found
    known = set(known_products())
    def qualifies(p: VendorMatch) -> bool:
        return p.name in _PLATFORMS and any(
            o is not p and (m := re.search(
                rf"(?<![\w.-])\(?{re.escape(p.matched)}\)?\s+({re.escape(o.matched)})(?![\w-])",
                query, re.I))
            and (o.name in known or m.group(1)[0].isupper())
            for o in found)
    return [v for v in found if not qualifies(v)]


def _drop_makers(low: str, found: List[VendorMatch]) -> List[VendorMatch]:
    """"Microsoft Edge" is the product Edge, not Edge plus all of Microsoft: as
    a second product `microsoft` pulled in SharePoint, Internet Explorer and a
    WordPress plugin ahead of Edge's own advisories (live, 2026-11-20). A name
    is dropped when it directly precedes a product whose owner on file
    (vendor_kb.json) is that name."""
    kb = _kb_products()
    if not kb:
        return found
    def maker_of(a: VendorMatch) -> bool:
        return any(b is not a and (kb.get(b.name) or {}).get("owner", "").lower() == a.name
                   and re.search(rf"(?<![\w.-]){re.escape(a.matched)}\s+{re.escape(b.matched)}(?![\w-])", low)
                   for b in found)
    return [v for v in found if not maker_of(v)]


# Catalogue names that are a feature of whatever product they are asked about,
# however the question is worded: "What broke printing in the latest Windows
# update?" and "Windows 11 update broke printing?" asked about a product called
# printing too, so Chrome's and Oracle's printing CVEs counted toward Windows'
# "Patch now" (sweep 5, 2026-11-23). As a part, NVD is still searched for
# "windows printing" and the community filter still keeps "... printing issues".
# ponytail: a hand list; extend when another feature word turns up as a product.
_GENERIC_PARTS = frozenset({"printing"})


def _drop_components(low: str, found: List[VendorMatch]) -> List[VendorMatch]:
    """"Any WebRTC vulnerabilities in Chrome?": WebRTC is a catalogue name, but
    here it is a part of Chrome, and as a second asked product it let a Mozilla
    WebRTC advisory answer a Chrome question (live, 2026-11-19). A name is
    dropped when it reads "<name> [one word] in <other>", the other is a
    product this system knows (`known_products`) and it is not -- so "Node.js
    in Ubuntu" still asks about both.

    ponytail: word-gap heuristic. Three words let "NVIDIA drivers not
    available in Debian" drop NVIDIA; one word changes 1 of 1014 benchmark
    questions ("AI agent have in Kubernetes"). Upgrade path is a component
    list per product in vendor_kb.json."""
    if len(found) < 2:
        return found
    known = set(known_products())
    def owner(a: VendorMatch) -> Optional[VendorMatch]:
        if a.name in known:
            return None
        am = rf"(?<![\w.-]){re.escape(a.matched)}(?![\w-])"
        def part_of(b):
            bm = rf"(?<![\w.-]){re.escape(b.matched)}(?![\w-])"
            # "Microsoft Edge": the maker's name may sit between "in" and the product
            maker = "|".join(re.escape(o.matched) for o in found if o is not a and o is not b)
            lead = rf"(?:(?:{maker})\s+)?" if maker else ""
            return (re.search(rf"{am}(?:\s+\S+)?\s+in\s+(?:the\s+)?{lead}{bm}", low)
                    # "Edge WebRTC vulnerability": the component right after the
                    # product, and only with a security word after it. Bare
                    # adjacency also took "Debian installer", "Docker image"
                    # and "Linux Mint" (11 of 1206 benchmark questions).
                    or re.search(rf"{bm}\s+{am}\s+(?:vulnerabilit|advisor|cve|exploit|flaw|security)", low))
        return next((b for b in found if b is not a and b.name.split()[-1] in known
                     and (a.name in _GENERIC_PARTS or part_of(b))), None)
    # The dropped name is kept on its owner as a part: retrieval searches
    # "chrome webrtc", which finds Chrome's WebRTC advisories and not Mozilla's.
    parts = {}
    for a in found:
        if (b := owner(a)) is not None:
            parts.setdefault(b.name, []).append(a.name)
    return [replace(v, parts=tuple(parts.get(v.name, ()))) for v in found
            if owner(v) is None]


_SUGGEST_WORD = re.compile(r"[a-z][a-z0-9.+#-]*[a-z0-9+#]")
# Question words that sit a typo away from a catalogue name ("latest" ->
# "latex"); never offered as a misspelling. "safe" is here rather than in
# _UNSEARCHABLE because that list is also being edited on another branch.
_NOT_A_PRODUCT = frozenset({"latest", "newest", "current", "currently", "version",
                            "versions", "safe", "stable", "recently", "released",
                            "critical", "exploited", "upgrade", "upgrading"})


def known_products() -> List[str]:
    """Products this system has hand-curated knowledge of: alias targets,
    data/vendor_kb.json entries and websearch's vendor-page hosts."""
    from websearch import VENDOR_DOMAINS
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                               "vendor_kb.json"), encoding="utf-8") as fh:
            kb = list(json.load(fh)["products"])
    except (OSError, ValueError, KeyError):
        kb = []
    return sorted(set(_ALIASES.values()) | set(kb) | set(VENDOR_DOMAINS))


def suggest(query: str, catalog: Optional[Sequence[str]] = None) -> Optional[str]:
    """The product a misspelt word in `query` most likely meant, or None.

    For a question `detect_vendors` found no product in: "Latest Nodej.s
    version?" -> "node.js". Only a suggestion, for the reader to accept by
    asking again: substituting it silently would answer about a product the
    user may not have meant, which is the error this exists to stop
    ("Nodej.s" answered with linux v7.38.0, 2026-11-12).

    Stdlib difflib over the products this system knows by hand (`known_products`)
    and the hand-checked aliases, not the whole catalogue: over its 5,613
    names, 156 of the 247 benchmark questions with no product got a bogus
    suggestion ("videos" -> video, "settings", "installer"). With the rules in
    `_closest`, 0 of 242 do, and transposition typos (pyhton, kernal, ubunut)
    still resolve.

    ponytail: a long-tail product's typo gets no suggestion; widen
    `known_products` if that turns out to matter.
    """
    hit = _closest(query, catalog)
    return hit[1] if hit else None


# Display spellings for names whose lowercase catalogue form reads wrong.
_PRETTY = {"microsoft outlook": "Outlook", "node.js": "Node.js", "nodejs": "Node.js", "macos": "macOS", "ios": "iOS",
           "postgresql": "PostgreSQL", "openssl": "OpenSSL", "gpt": "GPT"}

# Typo targets that are not `known_products`: a known product is exempt from
# detect_vendors' word-gap drop, so adding "microsoft" there would undo
# d60eeef ("Microsoft Edge" is Edge). 0 bogus suggestions over the 168
# no-product benchmark_500 questions with these added (2026-11-21).
_SUGGEST_ONLY = ("microsoft", "zoom", "teams", "slack")
# They also need a closer match than the 0.8 cutoff. One substitution in a
# five-letter name scores exactly 0.8, and for these names that is usually an
# English word: stack/snack/smack -> Slack, tears/terms/texas -> Teams
# (/usr/share/dict/words: 13 and 9 such words; review, 2026-11-22). At 0.85 an
# insertion or deletion ("slaack", "zooom", 0.89) and "miscrosoft" (0.95)
# still resolve. ponytail: a substitution typo of Slack/Teams ("teems") gets no
# suggestion; a missed suggestion costs less than a wrong one.
_SUGGEST_ONLY_CUTOFF = 0.85


def pretty(name: str) -> str:
    return _PRETTY.get(name, name[:1].upper() + name[1:])


def respell(query: str, catalog: Optional[Sequence[str]] = None) -> Optional[str]:
    """`query` with its misspelt product replaced by the suggestion, or None.
    "Latest Nodej.s version?" -> "Latest Node.js version?"."""
    hit = _closest(query, catalog)
    if not hit:
        return None
    word, name = hit
    return re.sub(rf"(?<![\w.-]){re.escape(word)}(?![\w-])", lambda _: pretty(name),
                  query, count=1, flags=re.I)


def _closest(query: str, catalog: Optional[Sequence[str]] = None,
             cutoff: float = 0.8) -> Optional[tuple]:
    """(misspelt word as found, product) for `suggest` and `respell`."""
    from keywords import QUESTION_STOPWORDS
    if catalog is None:
        catalog = list(known_products()) + list(_SUGGEST_ONLY)
    canon = {n: n for n in catalog if len(n) >= 3}
    canon.update({a: c for a, c in _ALIASES.items() if " " not in a})
    names = list(canon)
    skip = _UNSEARCHABLE | QUESTION_STOPWORDS | _NOT_A_PRODUCT
    best, pick = 0.0, None
    for w in _SUGGEST_WORD.findall((query or "").lower()):
        # Under five letters, one edit is a fifth of the word ("home" -> chrome,
        # "clue" -> claude); a plural of a known name is that name, not a typo.
        if len(w) < 5 or w in skip or w in canon or w.rstrip("s") in canon:
            continue
        for n in difflib.get_close_matches(w, names, n=3, cutoff=cutoff):
            # A word inside a name, or a name inside a word, is a different
            # word, not a typo: "phone"/iphone, "imac"/mac. And a typo keeps
            # its first letter: "icloud" is not "gcloud".
            if w in n or n in w or w[0] != n[0]:
                continue
            r = difflib.SequenceMatcher(None, w, n).ratio()
            if canon[n] in _SUGGEST_ONLY and r < _SUGGEST_ONLY_CUTOFF:
                continue
            if r > best:
                best, pick = r, (w, canon[n])
    return pick


def disambiguate(query: str, vendors: Sequence[VendorMatch]) -> str:
    """`query` with an ambiguous product name replaced by its resolving phrase.

    "What is the latest Linux version?" -> "What is the latest Linux kernel
    version?". Only the names in `_DISAMBIGUATION` are touched, and only when
    the resolving phrase is not already present, so a question that already
    said "Linux kernel" is returned unchanged.
    """
    out = query
    for v in vendors:
        phrase = _DISAMBIGUATION.get(v.name)
        if not phrase or phrase.lower() in out.lower():
            continue
        pattern = re.compile(rf"(?<![\w-]){re.escape(v.matched)}(?![\w-])", re.I)
        if pattern.search(out):
            out = pattern.sub(phrase, out, count=1)
    return out


def vendor_terms(vendors: Sequence[VendorMatch]) -> List[str]:
    """The single-term phrasings to fetch on, given detected products.

    The release endpoint matches `q` against product names, so the term -- not
    the sentence -- is what retrieves. Same role as `fetch_union.product_terms`,
    but catalog-grounded rather than capitalisation-guessed.
    """
    return [v.name for v in vendors]


# ── Record type ───────────────────────────────────────────────────────────

# A version marker only counts when a version actually follows it. "before"
# as a bare preposition is not one, and the digit requirement is also what
# catches "From 1.6.0 until 1.7.2", the phrasing several PraisonAI advisories
# use -- without it they matched no marker, fell back to the first sentence
# ("PraisonAI is a multi-agent teams system"), and were kept as Teams records.
# The optional token before the digits is for "Prior to praisonaiagents
# 1.6.59", where the package is named between the marker and its version.
# "up to" is VulDB's: "A weakness has been identified in AIP-PUB
# ACPs-community up to 2.2.0" -- without it the whole text was read and the
# closing "The reported GitHub issue was closed" made it a GitHub advisory.
_VERSION_MARKER = re.compile(
    r"\b(?:prior to|before|versions?|through|from|until|up to and including|up to)\s+"
    r"(?:[\w.@/-]+\s+)?v?\d", re.I)


# Operating systems as they appear in a list of platforms an advisory's
# product runs on. ponytail: hand list; add an OS when one slips through.
_OS_NAME = (r"(?:windows|macos|mac os x|os x|linux|bsd|freebsd|openbsd|android|ios"
            r"|ipados|watchos|tvos|chromeos|chrome os|unix|solaris)")
_PLATFORM_LIST = re.compile(
    rf"(?:\bfor|\bon|\()\s*{_OS_NAME}(?:\s*(?:,|/|\band\b|\bor\b)\s*(?:and\s+|or\s+)?{_OS_NAME}\b)+")


# Wordfence's form, "The <plugin> plugin for WordPress is vulnerable to ...".
_WP_PLUGIN = re.compile(r"\W*(?:the\s+)?(.{1,300}?)\s+(?:plugin|theme)\s+for\s+wordpress\b", re.I)
# NVD's other shapes: "Astra WordPress theme before 4.14.0", "Prevent Direct
# Access – Protect WordPress Files plugin before 2.8.9.2", "... WordPress
# plugin through 1.12". The name ends where the version range starts.
_WP_PLUGIN_BEFORE = re.compile(
    r"\W*(?:the\s+)?(.{1,300}?)\s+(?:wordpress\s+)?(?:plugin|theme)\s+"
    r"(?:before|through|prior\s+to|up\s+to|versions?|<=?|\d)", re.I)


def other_wordpress_plugin(text: str, vendor_name: str) -> bool:
    """True when `text` is a WordPress plugin's or theme's advisory and the
    plugin is not `vendor_name`: its name does not start with the product.
    "The OpenStation: Desktop Windows, Dock & Virtual Desktops for WP Admin
    plugin for WordPress" said Patch now for "Latest Windows 11 version?"
    (sweep, 2026-11-23); "The Elementor Website Builder plugin for WordPress"
    stays Elementor's. For WordPress itself no plugin or theme is core, even
    one named "Protect WordPress Files" (sweep, 2026-11-25)."""
    text = text or ""
    m = _WP_PLUGIN.match(text)
    if not m and "wordpress" in text.lower():
        m = _WP_PLUGIN_BEFORE.match(text)
    want = (vendor_name or "").strip().lower()
    if not (m and want):
        return False
    return want == "wordpress" or not re.match(rf"{re.escape(want)}(?![\w-])", m.group(1).lower())


_KB_OWNERS: Optional[Dict[str, set]] = None
# Capitalised words that open a sentence rather than name a product.
_SENTENCE_OPENERS = frozenset("the a an in on this when if multiple".split())


_KB_PROJECT_NAMES: Optional[Dict[str, tuple]] = None


def _project_names(product: str) -> tuple:
    """Other names vendor_kb.json lists for `product` (`nvd_keywords`)."""
    global _KB_PROJECT_NAMES
    if _KB_PROJECT_NAMES is None:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "data", "vendor_kb.json"), encoding="utf-8") as f:
                _KB_PROJECT_NAMES = {k.lower(): tuple(x.lower() for x in v.get("nvd_keywords", ()))
                                     for k, v in json.load(f)["products"].items()}
        except (OSError, ValueError, KeyError):
            _KB_PROJECT_NAMES = {}
    return tuple(x for x in _KB_PROJECT_NAMES.get(product, ()) if x != product)


def _owner_words(product: str) -> set:
    """Words of the owners vendor_kb.json lists for `product` ("microsoft")."""
    global _KB_OWNERS
    if _KB_OWNERS is None:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "data", "vendor_kb.json"), encoding="utf-8") as f:
                _KB_OWNERS = {k.lower(): {w for o in v.get("kev_vendors", ()) for w in o.lower().split()}
                              for k, v in json.load(f)["products"].items()}
        except (OSError, ValueError, KeyError):
            _KB_OWNERS = {}
    return _KB_OWNERS.get(product, set())


_POSSESSIVE_LEAD = re.compile(r"\W*((?:[A-Z][\w.+-]*\s+){0,2}[A-Z][\w.+-]*)['’]s\s")
_BUNDLED_AFTER = re.compile(
    r"\s+(?:librar(?:y|ies)|components?|binar(?:y|ies)|dlls?)\s+"
    r"(?:within|bundled\s+(?:in|with)|shipped\s+(?:in|with)|included\s+in|used\s+by)\s+[A-Z]")
_ATTACK_AFTER = re.compile(r"\s+(?:code|command|argument)\s+injection\b", re.I)
_CVE_LEAD = re.compile(r"^(?:\W*CVE-\d{4}-\d+\W*)+", re.I)


def foreign_name_before(text: str, vendor_name: str) -> bool:
    """True when the first mention of a product whose owner is on file follows
    another product's capitalised name: "OpenClaw Windows Node", "Maono Link
    3.8.13 MaonoAiServices Windows service" (sweep, 2026-11-23). The owner's
    own advisories say "in Windows Win32K", "Windows Kernel ...", "Microsoft
    Windows": a lowercase word, the owner, or nothing before the name.

    ponytail: one word of look-behind. Only products with an owner on file
    are judged, so "Canonical Ubuntu" and "Apache Log4j" are never touched."""
    want = (vendor_name or "").strip().lower()
    owners = _owner_words(want)
    if not owners:
        return False
    # A record's title leads with its CVE id ("CVE-2026-2001 Linux kernel ..."):
    # an id is not a product name.
    text = _CVE_LEAD.sub("", text or "")
    # "Flowintel's community data launcher script passes ... a child Python
    # helper": the possessive opening names whose artifact it is.
    own = _POSSESSIVE_LEAD.match(text)
    if own and want not in own.group(1).lower() and not (
            {w.lower() for w in own.group(1).split()} & owners):
        return True
    m = re.search(rf"(?<![\w-]){re.escape(want)}(?![\w-])", text or "", re.I)
    if not m:
        return False
    # The product inside another one, or as the name of an attack: "statically
    # linked OpenSSL libraries within Netskope Client", "perform an OpenSSL
    # code injection in the backends ImportPKCS12 function" (sweep, 2026-11-25).
    if _BUNDLED_AFTER.match(text, m.end()) or _ATTACK_AFTER.match(text, m.end()):
        return True
    before = text[:m.start()].rstrip()
    prev = re.findall(r"[\w.+-]+$", before)
    if not prev or before != before.rstrip(",;:(."):
        return False
    p = prev[0]
    # Any capital or digit makes it a name: "iTerm2", "MaonoAiServices".
    return (p != p.lower() or any(c.isdigit() for c in p)) and p.lower() not in owners | _SENTENCE_OPENERS


def advisory_names_vendor(row: Dict, vendor_name: str) -> bool:
    """Whether a CVE record is really about `vendor_name`, by its own text.

    The feed labels an advisory with the product you searched for, not the
    product it is about. Checked against the live endpoint on 2026-09-24,
    /api/v/?q=teams returns 30 rows, every one tagged versionProductName
    "teams", and 24 of them are CVE records for other software that merely
    contains the word: Scoold ("a Q&A and a knowledge sharing platform for
    teams"), UVdesk, vikunja, PraisonAI ("a multi-agent teams system"). One of
    them reached a demo answer ranked 2nd of 42 and cited as a verified
    targeted vendor release note. The label is upstream's and cannot be fixed
    here; believing it can.

    The affected product sits in front of the version marker, in that marker's
    own sentence:

        "Information leak in Extensions in Google Chrome prior to 1.2"
                                          ^^^^^^^^^^^^^ chrome, genuine
        "UVdesk core-framework before 1.1.7 contains ..."
         ^^^^^^^^^^^^^^^^^^^^^ not teams, mislabelled

    The sentence boundary is what separates the two hard cases. "Scoold is a
    Q&A and a knowledge sharing platform for teams. Prior to 1.69.0 ..." puts
    "teams" before the marker but in the previous sentence, describing who the
    product is *for*; a genuine Chrome advisory names the product late but in
    the marker's own clause. Reading only the marker's sentence rejects the
    first and keeps the second, where both "first N characters" and "N
    characters before the marker" get one of them wrong.

    ponytail: a substring test inside one clause, not a parser. It reads the
    convention NVD descriptions happen to follow, so an advisory phrased
    differently -- no version marker, or the product named only in a later
    sentence -- is searched whole and may be kept. Prefer
    keeping a mislabelled row to dropping a real one: this decides what may be
    *cited as a vendor's own record*, and a false drop silently removes real
    evidence.
    """
    want = (vendor_name or "").strip().lower()
    if not want:
        return True
    # The project's own name (vendor_kb.json `nvd_keywords`) names it too:
    # "In CPython 3.13 and earlier, the tarfile module ..." is Python's.
    if any(advisory_names_vendor(row, alt) for alt in _project_names(want)):
        return True
    text = " ".join(str(row.get(f) or "") for f in
                    ("notes", "versionReleaseNotes")).strip()
    if not text:
        return True                      # nothing to read: not evidence of a mismatch
    # The kernel's own CVEs name their product in the preamble; what follows
    # is a subsystem ("rust: configfs: ...", "btrfs: ..."), not another
    # product. "Is it safe to update rust?" said Patch now on two of them
    # (live check, 2026-11-22).
    if text.lower().startswith("in the linux kernel, the following vulnerability"):
        return want in ("linux", "linux kernel", "kernel")
    # "In the nrfconnect/ncs-zigbee repository, ..." names whose code it is, the
    # same way the kernel preamble does; a later "GitHub Pages" or "GitHub
    # Actions" is where that repository runs, not the product (sweep, 2026-11-23).
    repo = re.match(r"\s*in the ([\w.-]+/[\w.-]+) repository\b", text, re.I)
    if repo:
        return re.search(rf"(?<![\w-]){re.escape(want)}(?![\w-])", repo.group(1).lower()) is not None
    # For Linux itself, a CVE has to say "Linux kernel". The feed files
    # "Linux Foundation Magma", "TeamViewer ... for Linux", hMailServer's Linux
    # builds and EilikO Linux robot firmware under it too (9 of 21 rows on a
    # live check, 2026-11-22) and each one added to the Patch-now count.
    # ponytail: a distro-level CVE that never says "Linux kernel" is dropped
    # here; loosen if one turns up.
    if want in ("linux", "linux kernel", "kernel"):
        return "linux kernel" in text.lower()

    if other_wordpress_plugin(text, want) or foreign_name_before(text, want):
        return False
    m = _VERSION_MARKER.search(text)
    # The marker's own sentence, or the first one when there is no marker.
    # With no marker the product may be named in any sentence: Mozilla's
    # advisories read "Use-after-free in the Audio/Video: Playback component.
    # This vulnerability was fixed in Firefox 160.0.1", and reading only the
    # first sentence dropped every real Firefox CVE (sweep, 2026-11-22). Keeping
    # a mislabelled row is the cheaper error, so the whole text is searched.
    span = re.split(r"[.!?]\s", text[:m.start()])[-1] if m else text
    # The whole name, not a fragment of another one: "falcon-rust",
    # "django-page-cms", "util-linux", "Rustrak" and "github.com/octo-sts" each
    # contain the vendor's name and are not the vendor (sweep, 2026-11-21).
    # "GitHub Action(s)" names someone's CI workflow or a third-party action
    # (JetBrains Junie GitHub Action), not GitHub; GitHub's own runner stays.
    # A path component (".github/workflows") is not the product either.
    # "The devalue package for npm", "the connect-xcors npm package", "the
    # fastjsonschema Python package": the registry or language a package is
    # published for, not the product (NVD "npm" search, 2026-11-22). Likewise
    # "the hyper-staticfile Rust crate" and "Apache Arrow Rust (`parquet`
    # crate)": a library written in Rust, not Rust (sweep, 2026-11-23).
    # The product as a platform: "OneCLI 5.5.0 for Linux", "Acronis Backup
    # plugin (Linux)", "a .desktop file on Linux", "Linux Foundation Magma",
    # "the Linux builds of hMailServer", "EilikO Linux robot firmware" --
    # eleven of releasetrain's linux advisories, quoted for Fedora 44
    # (live check, 2026-11-22). "Chrome on Android" is Chrome's, not Android's.
    # ponytail: a platform named only in a list ("Windows, macOS, Linux") still
    # passes; a list rule would also drop "affects Chrome, Firefox and Edge".
    # The same holds down a list ("Supremo for Windows and macOS", "(Windows,
    # macOS, Linux, BSD)") and for a build architecture ("Linux x86-64"), so
    # the list is removed before the search. Apple's "fixed in iOS 26.7.1 and
    # iPadOS 26.7.1, macOS Sequoia 15.8.1" follows neither "for", "on" nor
    # "(", and stays.
    span = _PLATFORM_LIST.sub(" ", span.lower())
    return re.search(rf"(?<![\w./(-])(?<!for )(?<!on ){re.escape(want)}(?![\w/-]|\.\w)"
                     r"(?!\s+actions?\b(?!\s+runner))(?!\s+(?:packages?|modules?|crates?)\b)"
                     r"(?!\s*\(\s*`?[\w.-]+`?\s+crates?\))"
                     r"(?!\s+(?:foundation|builds?|installers?)\b)(?!\s+(?:\w+\s+)?firmware\b)"
                     r"(?!\s+(?:x86|x64|amd64|arm64|aarch64|i386)\b)",
                     span) is not None


def classify_record(row: Dict) -> str:
    """`"advisory"` for a CVE record, `"release"` for a shipped version.

    Reads the record rather than the query, because the two arrive
    interleaved under one `q`. `isCve` is the upstream's own flag and is
    authoritative when present; the URL host is the fallback, since an NVD or
    MITRE link is never a release announcement.
    """
    # Both spellings: the raw releasetrain row says `isCve`, and app_1
    # normalises it to `is_cve`. Reading only the camelCase one classified
    # every advisory arriving through the app as a release, which is how a CVE
    # description reached the presenter labelled "Release Notes" (2026-10-14).
    if row.get("isCve") is True or row.get("is_cve") is True:
        return "advisory"
    url = str(row.get("url") or row.get("versionUrl") or "").lower()
    if "nvd.nist.gov" in url or "cve.org" in url or "cve.mitre.org" in url:
        return "advisory"
    notes = str(row.get("notes") or row.get("versionReleaseNotes") or "")
    if notes.lstrip().lower().startswith("in the linux kernel, the following vulnerability"):
        return "advisory"
    return "release"


def is_release_record(row: Dict) -> bool:
    """True when the row describes a version that actually shipped."""
    return classify_record(row) == "release"


def doc_kind(row: Dict) -> str:
    """`"cve"`, `"community"` or `"release"` — the kind `intent.citable_kinds` names.

    `classify_record` answers a narrower question (is this row a shipped
    version or an advisory) and defaults to `"release"`, which is right for a
    release-feed row and wrong for a Reddit post. This is the mapping a
    citability filter needs: filtering on `classify_record` alone keeps
    community posts as though they were releases.
    """
    if classify_record(row) == "advisory":
        return "cve"

    source = str(row.get("source") or "").lower()
    url = str(row.get("url") or "").lower()

    # `source` is checked before anything else because `RetrieverAgent` reuses
    # the `subreddit` field to carry a release's *brand* ("torvalds"), so a
    # subreddit test run first labels every kernel release a community post.
    if "release" in source or "github" in source:
        return "release"
    if "reddit" in source or "reddit.com" in url or "news" in source:
        return "community"
    if row.get("version") or row.get("versionNumber"):
        return "release"
    return "community"


def attribution(row: Dict) -> str:
    """How a document's origin should be named to a reader.

    The `subreddit` field is overloaded: the retriever reuses it to carry a
    news article's publisher, a release's brand and an advisory catalogue's
    name, because every source is normalised to one document shape. Rendering
    it as `r/<subreddit>` unconditionally is how a Wccftech article came to be
    cited as "Community - r/Wccftech", which tells the reader a press report is
    a Reddit thread -- a claim about provenance, made in the one place the
    reader looks to judge it.

    Only a Reddit row gets the `r/` prefix. A row with no `source` is one of
    this app's own Reddit feeds, which is why the default is Reddit.
    """
    name = str(row.get("subreddit") or "").strip()
    if not name:
        return ""
    source = str(row.get("source") or "").lower()
    return f"r/{name}" if (not source or "reddit" in source) else name


_CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.I)


def advisory_id(row: Dict) -> str:
    """The CVE identifier a row is about, or `""`.

    Read from the URL, which is where it actually is -- an advisory row's
    `versionNumber` holds an affected-version string, and its notes hold the
    kernel's own description of the flaw.
    """
    haystack = " ".join(str(row.get(k) or "") for k in
                        ("url", "versionUrl", "title", "notes", "versionReleaseNotes"))
    m = _CVE_RE.search(haystack)
    return m.group(0).upper() if m else ""


def describe_record(row: Dict) -> str:
    """How a row should be named when it is cited.

    An advisory is named by its CVE id, never by its `versionNumber`: printing
    "Linux v25.642087.0" invites the reader to believe a version by that name
    shipped, which is the misreading this whole module exists to prevent. The
    affected-version string is still reported, but as what it is.
    """
    product = str(row.get("product") or row.get("versionProductName") or "").strip()
    version = str(row.get("version") or row.get("versionNumber") or "").strip()
    if classify_record(row) == "release":
        return f"{product} v{version}".strip() if version else product

    cve = advisory_id(row)
    head = cve or f"{product} advisory"
    # The feed's version field on a CVE row is often junk ("linux 6.885580.0",
    # "309.784531.0"); the CVE is real, so keep it and drop only the version.
    # ponytail: a second dotted component >= 1000 is never a release (calver
    # has YYYY first, Chrome's big number is third); revisit if one turns up.
    if re.match(r"\d+\.\d{4,}(?:\.|$)", version):
        version = ""
    # A kernel CVE's description never states the affected range, so the feed
    # takes the first version-like string in its free text: "hw2.1" from a
    # Tested-on line, "DWC_usb31 v2.00a", the kernel a reporter booted ("Not
    # tainted 7.2.0-rc7"). "CVE-2026-97442 (affects linux 2.1.0)" reached a
    # demo answer (sweep, 2026-11-23); 12 of 12 kernel rows on the linux page
    # had such a version.
    notes = str(row.get("notes") or row.get("versionReleaseNotes") or "")
    if notes.lstrip().lower().startswith("in the linux kernel, the following vulnerability"):
        version = ""
    # With no product in the question nothing has checked the feed's product
    # field, and its mitre bot guesses it from the CVE text: "3" for phpBB,
    # "vulnerability", "booking" (sweep, 2026-11-23: "CVE-2026-134927 (affects 3
    # 3.3.19)"), or labels a WordPress plugin's version as WordPress's. Print
    # the product only when it is a real name the CVE's own text is about. On
    # /api/v/ (2026-11-23) this keeps 161 of 685 such labels.
    if notes and (not _searchable(product) or product.lower() in _FEED_GUESSES
                  or not advisory_names_vendor(row, product)):
        version = ""
    # The version itself is the same bot's first version-like string: "TLS
    # 1.2", the IP literal `0127.0.0.1`, "vm2 3.11.6" in a Node.js CVE, "iOS
    # 26.7.2" in a macOS one. "What is the latest Node.js version?" cited
    # "CVE-2026-123872 (affects node.js 1.2.0)" (sweep, 2026-11-30). Print it
    # only where the CVE's own text puts it after the product's name. The
    # product was checked above, so it stays: the answer's headline reads it
    # from here ("Recent Linux updates fixed ...").
    full = str(row.get("notes_full") or notes)
    if version and full and not _states_version(full, product, version):
        return f"{head} (affects {product})"
    return f"{head} (affects {product} {version})" if version else head


# Words allowed between a product's name and its version in a CVE's text:
# "Google Chrome prior to 158.0", "Node.js 26.x (since 26.9.0)", "Firefox ESR
# 115.46", "Mattermost versions 11.7.x <= 11.7.13". ponytail: a capitalised
# word is not one, so "macOS Sequoia 15.8.2" prints no version (and neither do
# "Git Sync 1.0.2" and "WordPress Persistent Login <= 3.1.3", which it must
# not); add codenames here if the bare CVE id reads too thin.
_VERSION_GAP = (r"(?:prior|to|before|through|since|up|and|including|from|"
                r"versions?|esr|kernel|<=?|\d+(?:\.\d+)*\.x)")


def _states_version(text: str, product: str, version: str) -> bool:
    """True when `text` names `version` right after `product` (trailing
    ".0"s ignored: the feed pads "26.9" to "26.9.0")."""
    base = re.sub(r"(?:\.0)+$", "", version) or version
    return bool(re.search(
        rf"(?<![\w.-]){re.escape(product)}(?:[\s(,*]+{_VERSION_GAP})*[\s(,*]+v?"
        rf"{re.escape(base)}(?![\d])", text, re.I))


# Ordinary words the feed's bot files CVEs under that `_searchable` lets through
# (counted on /api/v/, 2026-11-23). ponytail: a stopword list; the bot's guess
# is upstream's and cannot be fixed here.
_FEED_GUESSES = frozenset({
    "automation", "booking", "builder", "crm", "csv", "embedded", "force",
    "framework", "html", "kit", "lite", "otp", "sql", "submit", "ultimate",
    "unknown", "url",
})


# Subreddit -> catalog product. The community feed carries no product field at
# all, only the subreddit a post came from, so this is the only handle on which
# product a post is about. Hand-built from the subreddits actually present in
# `/api/reddit/query/positive` (200 rows sampled 2026-09-01): chrome 58,
# MicrosoftEdge 37, firefox 14, applehelp 14, and a long tail.
_SUBREDDIT_VENDOR: Dict[str, str] = {
    "chrome": "chrome", "chromeos": "chrome", "googlechrome": "chrome",
    "microsoftedge": "edge", "edge": "edge",
    "firefox": "firefox", "mozilla": "firefox",
    "applehelp": "macos", "macos": "macos", "mac": "macos", "osx": "macos",
    "ios": "ios", "iphone": "ios", "ipad": "ios",
    "windows": "windows", "windows10": "windows", "windows11": "windows",
    "sysadmin": "", "linux": "linux", "linuxquestions": "linux",
    "kernel": "linux", "archlinux": "arch", "ubuntu": "ubuntu",
    "debian": "debian", "fedora": "fedora", "pop_os": "pop!_os",
    "android": "android", "androidquestions": "android",
    "neovim": "neovim", "vim": "vim", "emacs": "emacs",
    "wordpress": "wordpress", "docker": "docker", "kubernetes": "kubernetes",
    "homeassistant": "homeassistant", "truenas": "truenas",
    "ollama": "ollama", "comfyui": "comfyui", "immich": "immich",
    "ubiquiti": "ubiquiti", "python": "python", "rust": "rust",
    "golang": "go", "node": "node.js", "reactjs": "react",
}


def subreddit_vendor(subreddit: str) -> str:
    """The product a subreddit is about, or `""` when it is a general forum.

    `r/sysadmin` maps to nothing on purpose: it discusses every product, so
    treating it as one product's evidence would attribute an unrelated
    complaint to whatever was asked about.
    """
    return _SUBREDDIT_VENDOR.get(str(subreddit or "").strip().lower(), "")


def filter_community(rows: Iterable[Dict], vendors: Sequence[VendorMatch],
                     terms: Sequence[str] = ()) -> List[Dict]:
    """Keep community posts that are about one of the detected products.

    Needed because `/api/reddit/query/positive` ignores its `q` parameter
    entirely -- verified 2026-09-01, where `q=linux`, `q=chrome` and a full
    sentence all return byte-identical 50-row pages. The Community Agent was
    therefore doing no query-dependent retrieval at all: it returned the same
    global feed whatever was asked. Since the endpoint cannot be filtered
    server-side, the filter has to run here.

    A post matches on its subreddit's product, or on a product name appearing
    in its title. With no vendor detected, `terms` (the question's content
    words) are used instead, and if those match nothing the pool is empty.

    A subreddit match says the post is about the right *product*. It says
    nothing about whether it is about the right *subject*, and the two were
    treated as one: asked whether a Fedora update deleted a kernel and grub,
    the detected vendors were linux and fedora, and the single row that
    survived the 50-row global feed was "How to limit battery charge?" from
    r/linuxquestions -- kept because the subreddit is a Linux one, and then
    cited in the answer as this question's community evidence. `terms` was
    already being computed and passed in for exactly this, but it was read only
    in the branch above, so the moment a vendor was detected the subject
    dropped out of the decision entirely.

    So the product match now narrows to the rows that also share a content
    word with the question, and unlike the no-vendor branch above this
    narrowing is allowed to empty the pool. The rule this file follows
    elsewhere is the CVE pool's, not the fallback's: a thin pool beats a false
    one. "No community posts matched" is a true statement about the feed and
    costs the answer a sentence; handing the presenter an off-subject post
    because something had to be returned costs it a citation that is wrong.
    The vendor branch is where that distinction bites, because a subreddit
    match guarantees a plausible-looking row is always available to fall back
    to.
    """
    wanted = {v.name for v in vendors}
    rows = list(rows)
    # A term has to start a word: "install" inside "reinstall" kept a Chrome
    # post for an npm question. Suffixes still match ("update" -> "updates").
    # ponytail: one generic word ("outage", "safe") is enough to keep a post;
    # require two terms if off-subject hits keep showing up.
    low_terms = [t.lower() for t in terms if len(t) > 2]
    pats = [re.compile(rf"(?<![\w-]){re.escape(t)}") for t in low_terms]

    def on_subject(r: Dict) -> bool:
        title = str(r.get("title", "")).lower()
        return any(p.search(title) for p in pats)

    if not wanted:
        # No fallback to `rows`: the feed ignores `q`, so "everything" is the
        # same 50 global posts for every question (2026-11-20).
        return [r for r in rows if on_subject(r)] if pats else rows

    out = []
    for r in rows:
        sub = subreddit_vendor(r.get("subreddit", ""))
        title = str(r.get("title", "")).lower()
        # A generic part in the title counts as the product: "Microsoft says
        # November security updates cause printing issues" never says Windows.
        if (sub and sub in wanted) or any(
                re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", title)
                for w in wanted | {p for v in vendors for p in v.parts
                                   if p in _GENERIC_PARTS}):
            out.append(r)

    return [r for r in out if on_subject(r)] if pats else out


def filter_by_vendor(rows: Iterable[Dict], vendors: Sequence[VendorMatch],
                     field: str = "product") -> List[Dict]:
    """Keep only rows whose product is one of the detected products.

    Exact match on the lowercased product name, not a substring test: the
    catalog contains `chromium-bsu` and `LinuxCNC`, and a substring test lets
    a question about Chrome answer with a game's release notes. Rows with no
    product field survive -- community posts carry no product, and dropping
    them would silently empty the community pool.

    With no vendor detected the rows pass through: filtering on nothing would
    be filtering everything.
    """
    wanted = {v.name for v in vendors}
    if not wanted:
        return list(rows)
    out = []
    for r in rows:
        product = str(r.get(field) or "").strip().lower()
        if not product or product in wanted:
            out.append(r)
    return out
