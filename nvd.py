"""Live NVD (NIST) CVE feed.

The releasetrain CVE feed is Reddit, and the store's newest advisory was last
seen 2026-10-13, so a security question in November was answered from
September. This reads NVD's CVE API 2.0 directly for the last `days`.

Two behaviours the console exposes as guardrails:

* retry loop -- NVD rate-limits keyless clients (5 requests / 30 s) with 403,
  429 or 503; a single attempt turns that into "no CVEs", which a verdict reads
  as safe. Retried with NVD's recommended 6 s spacing.
* api key -- with NVD_API_KEY set (env, or a root-level key in
  .streamlit/secrets.toml, which Streamlit exports as env) it is sent as the
  `apiKey` header: 50 requests / 30 s instead of 5, and 0.6 s retry spacing.
* fallback sort -- NVD returns matches oldest-first (measured 2026-11-15:
  1952 Chrome CVEs since 1 Aug, first page dated 5 Aug), so the first page is
  the stalest. With the sort on, the tail of the result set is fetched and
  ordered newest-first.
"""
from __future__ import annotations

import os
import time
from datetime import timedelta
from typing import Callable, List, Optional

import requests

import temporal

API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
_RETRY = {403, 429, 500, 502, 503, 504}


def _get(params: dict, get: Callable, attempts: int, pause: float,
         headers: Optional[dict] = None) -> dict:
    last: Exception = RuntimeError("no attempt")
    kw = {"headers": headers} if headers else {}
    for i in range(attempts):
        try:
            r = get(API, params=params, timeout=30, **kw)
            if r.status_code == 200:
                return r.json()
            last = RuntimeError(f"NVD HTTP {r.status_code}")
            if r.status_code not in _RETRY:
                break
        except requests.RequestException as e:
            last = e
        if i + 1 < attempts:
            time.sleep(pause * (i + 1))
    raise last


def _row(v: dict) -> dict:
    c = v.get("cve", {})
    desc = next((d["value"] for d in c.get("descriptions", []) if d.get("lang") == "en"), "")
    metrics = c.get("metrics", {})
    sev = ""
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30"):
        if metrics.get(key):
            sev = metrics[key][0].get("cvssData", {}).get("baseSeverity", "")
            break
    return {
        "title": f"{c.get('id', '')} — {desc[:120]}",
        "subreddit": "NVD/NIST",
        "source": "nvd",
        "url": f"https://nvd.nist.gov/vuln/detail/{c.get('id', '')}",
        "date": (c.get("published") or "")[:10],
        "detail": desc[:300],
        "notes": desc,
        "text": desc,
        "cve_id": c.get("id", ""),
        "severity": sev,
        "is_cve": True,
        "verified": True,
        "tier": 1,
        "cpe": _cpes(c),
    }


def _cpes(c: dict) -> List[dict]:
    """The record's vulnerable CPE entries: product, version and any range bounds.

    A KEV row names a product and no version; NVD's configurations say which
    versions are affected ("Is react 16.0.0 safe?" said Patch now on a CVE NVD
    files against React 19.0.0-19.2.0 only, 2026-12-03)."""
    out = []
    for cf in c.get("configurations") or ():
        for node in cf.get("nodes") or ():
            for m in node.get("cpeMatch") or ():
                parts = str(m.get("criteria", "")).split(":")
                if m.get("vulnerable") and len(parts) > 5:
                    out.append({"product": parts[4], "version": parts[5],
                                **{k: v for k, v in m.items() if k.startswith("version")}})
    return out


_CPE_CACHE: dict = {}


def lookup_cpes(cve_id: str, get: Optional[Callable] = None) -> Optional[List[dict]]:
    """One CVE's vulnerable CPE entries, or None when NVD could not be read.

    One attempt, no retry pause: this only narrows a verdict, so a failed
    lookup leaves the advisory counting as it did before."""
    if cve_id in _CPE_CACHE:
        return _CPE_CACHE[cve_id]
    key = os.environ.get("NVD_API_KEY", "").strip()
    try:
        vulns = _get({"cveId": cve_id}, get or requests.get, 1, 0,
                     {"apiKey": key} if key else None).get("vulnerabilities") or []
    except Exception:  # noqa: BLE001 -- unread is "unknown", not "unaffected"
        return None
    out = _cpes(vulns[0].get("cve", {})) if vulns else []
    _CPE_CACHE[cve_id] = out
    return out


def affects(cpes: List[dict], product: str, version: str) -> Optional[bool]:
    """Does NVD list `version` of `product` as vulnerable?

    None when NVD lists nothing for the product (its CPE name differs, or the
    record is not analysed yet) or a version does not parse: unknown, so the
    caller keeps the advisory. "*" with no bounds, and "-", count as every
    version."""
    from packaging.version import InvalidVersion, Version
    name = product.lower().replace(" ", "_")
    rows = [m for m in cpes if str(m.get("product", "")).lower() == name]
    if not rows:
        return None
    try:
        v = Version(version)
        for m in rows:
            exact = str(m.get("version", ""))
            if exact not in ("*", "-", ""):
                if Version(exact) == v:
                    return True
                continue
            lo = m.get("versionStartIncluding") or m.get("versionStartExcluding")
            hi = m.get("versionEndIncluding") or m.get("versionEndExcluding")
            if lo and (v < Version(lo) or (v == Version(lo) and "versionStartExcluding" in m)):
                continue
            if hi and (v > Version(hi) or (v == Version(hi) and "versionEndExcluding" in m)):
                continue
            return True
    except InvalidVersion:
        return None
    return False


def fetch(keyword: str, limit: int = 5, days: int = 90, retry: bool = True,
          newest_first: bool = True, get: Optional[Callable] = None,
          pause: Optional[float] = None, api_key: Optional[str] = None) -> List[dict]:
    """CVEs published in the last `days` whose text mentions `keyword`.

    Raises on an outage so the caller can record it: an unread feed is not an
    empty one.
    """
    get = get or requests.get
    attempts = 3 if retry else 1
    key = api_key if api_key is not None else os.environ.get("NVD_API_KEY", "").strip()
    headers = {"apiKey": key} if key else None
    if pause is None:
        pause = 0.6 if key else 6.0          # NVD's own spacing advice per tier
    end = temporal.now()
    start = end - timedelta(days=min(days, 120))      # NVD caps a range at 120 days
    params = {"keywordSearch": keyword,
              "pubStartDate": start.strftime("%Y-%m-%dT00:00:00.000"),
              "pubEndDate": end.strftime("%Y-%m-%dT23:59:59.999")}
    if newest_first:
        total = _get({**params, "resultsPerPage": 1}, get, attempts, pause, headers).get("totalResults", 0)
        if not total:
            return []
        page = min(total, max(limit * 10, 50))
        params |= {"resultsPerPage": page, "startIndex": total - page}
    else:
        params |= {"resultsPerPage": limit}
    rows = [_row(v) for v in _get(params, get, attempts, pause, headers).get("vulnerabilities", [])]
    if newest_first:
        rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:limit]


if __name__ == "__main__":
    class _R:
        def __init__(self, code, body=None):
            self.status_code, self._b = code, body or {}

        def json(self):
            return self._b

    def vuln(i, d):
        return {"cve": {"id": f"CVE-2026-{i}", "published": d,
                        "descriptions": [{"lang": "en", "value": f"Google Chrome flaw {i}"}]}}

    calls = []

    def fake(url, params, timeout):
        calls.append(params)
        if len(calls) == 1:
            return _R(429)                                      # rate-limited once
        if params["resultsPerPage"] == 1:
            return _R(200, {"totalResults": 3})
        return _R(200, {"vulnerabilities": [vuln(1, "2026-09-01T00:00"), vuln(2, "2026-11-10T00:00"),
                                            vuln(3, "2026-10-01T00:00")]})

    out = fetch("chrome", limit=2, get=fake, pause=0)
    assert [r["cve_id"] for r in out] == ["CVE-2026-2", "CVE-2026-3"], out
    assert calls[-1]["startIndex"] == 0
    calls.clear()
    try:
        fetch("chrome", get=fake, retry=False, pause=0)
        raise SystemExit("a single 429 must raise when the retry loop is off")
    except RuntimeError:
        pass
    print("nvd ok")
