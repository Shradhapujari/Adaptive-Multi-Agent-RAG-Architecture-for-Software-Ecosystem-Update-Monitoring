"""The orchestration loop as a typed state machine, in stdlib.

    rewrite -> retrieve -> classify -> { answer | verify | abstain | rewrite }

`orchestrate()` in multiagent_rag_v3.py retries on a term-overlap score, so a
question no source can answer is rewritten until the round cap and then
answered anyway. Here the edge out of `classify` is decided by what the
documents *contain* (a version, a date, a stance, a CVE id about the asked
product), the only way back into `rewrite` is a fetch that failed, and
ABSENT on a healthy fetch is terminal: it abstains, and nothing retries it.

Nothing in this module calls a model or the network. `run()` takes the
rewriter, the retriever and the verifier as callables, so the graph is
exercised by the self-check below without Ollama, and so the eval harness can
wrap it as an arm whose fetches still go through the recorded corpus.

LangGraph was evaluated for this and rejected: it would bring an unpinned
dependency tree under a harness whose claim is byte-identical replay, for a
graph with one cycle. If the graph grows past a handful of nodes, `State`
and `EDGES` here are already its shape.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import Callable, Dict, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tokens  # noqa: E402
from eval_harness.benchmarks import (content_tokens, extract_dates,  # noqa: E402
                                     extract_versions)
from eval_harness.judge import _extract_json  # noqa: E402
from keywords import QUESTION_STOPWORDS  # noqa: E402
from yesno import looks_yesno, stance  # noqa: E402

MAX_ROUNDS = max(1, int(os.environ.get("MARAG_MAX_ROUNDS", "2")))
VERIFY_MAX_TOKENS = 40


class Evidence(Enum):
    SUFFICIENT = "sufficient"   # an on-topic doc states the asked attribute
    AMBIGUOUS = "ambiguous"     # on-topic docs; attribute missing or conflicting
    ABSENT = "absent"           # no doc is about the asked product
    DEGRADED = "degraded"       # the fetch itself failed; not an evidence class


@dataclass(frozen=True)
class Step:
    node: str
    edge_taken: str
    reason: str
    dur_ms: int
    tokens: dict
    contract_ok: bool
    state_hash_in: str
    state_hash_out: str
    out: dict = field(default_factory=dict)


@dataclass(frozen=True)
class State:
    query: str
    asks: str = "other"
    tried: Tuple[str, ...] = ()
    docs: Tuple[dict, ...] = ()
    evidence: Optional[Evidence] = None
    values: Tuple[str, ...] = ()        # what the gate found: versions, dates, ...
    degraded: bool = False
    payload: dict = field(default_factory=dict)   # whatever the gate wants kept (a Decision)
    grounded: Optional[bool] = None     # verify's answer, AMBIGUOUS only
    trace: Tuple[Step, ...] = ()

    def digest(self) -> str:
        d = asdict(replace(self, trace=()))
        d["evidence"] = self.evidence.value if self.evidence else None
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ───────────────────────────────────────────────────────────── the gate

_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I)
# A bare "CVE" counts too: "What is the latest Linux CVE?" read as a version
# lookup ("latest") and headlined linux v7.3.0 (user report, 2026-11-23).
_CVE_WORDS = re.compile(r"\bCVE(?:-\d{4}-\d{4,7}|s)?\b|\b(?:vulnerab|exploit|zero[- ]?days?\b"
                        r"|0-?days?\b|advisor(?:y|ies)\b|patch tuesday"
                        r"|security (?:fix|patch|update|bulletin))", re.I)
_DATE_WORDS = re.compile(r"\b(when|release date|released|coming out|eta|how long)\b", re.I)
_VERSION_WORDS = re.compile(r"\b(latest|newest|most recent|version|which release|what release|v\d)\b", re.I)
# "Latest critical bugs in PostgreSQL?" asks for the bugs, not the newest
# release; routed as version it headlined a release number.
_LATEST_NOT_VERSION = re.compile(
    r"\b(?:latest|newest|most recent)\s+(?:\w+\s+){0,2}?(?:bugs?|issues?|problems?|crash(?:es)?"
    r"|regressions?|(?:breaking )?changes|features|news)\b", re.I)
_BREAK_WORDS = re.compile(r"\b(?:break(?:s|ing)?|broke(?:n)?|crash(?:es|ed|ing)?)\b", re.I)
_FIX_WORDS = re.compile(r"\b(fix(?:ed)?|broke(?:n)?|bug|crash|issue|problem|safe to|should i|okay to|worth)\b", re.I)


def asks(question: str) -> str:
    """The attribute a question wants decided: cve | date | version | stance | other.

    Order is specificity. "did 6.8 break grub?" names a version but asks about
    a fix, so the fix words outrank a bare version number; "latest" and "which
    version" outrank the fix words.
    """
    q = question or ""
    if _CVE_WORDS.search(q):
        return "cve"
    if _DATE_WORDS.search(q) or extract_dates(q):
        return "date"
    cues = {w.lower() for w in _VERSION_WORDS.findall(q)}
    # "Did the latest Chrome update break extensions?" asks about breakage;
    # "latest" only names the update. Routed as version it headlined a
    # release number (2026-11-23 sweep). "...which version fixed it?" keeps
    # its own "version" cue.
    latest = {"latest", "newest", "most recent"}
    if _LATEST_NOT_VERSION.search(q) or (cues <= latest and _BREAK_WORDS.search(q)):
        cues -= latest
    # "Did the latest Fedora 44 update delete grub?" names its version after
    # "latest", so "latest" only describes it: the question is yes/no about 44,
    # not "which version is newest". Routed as version, it headlined Fedora 45
    # (2026-11-21 demo sweep). A version named *before* it -- "Is Firefox
    # v148 the latest release?" -- is still asking which is newest.
    named = extract_versions(q, multipart_only=False)
    first = re.search(r"\b(?:latest|newest|most recent)\b", q, re.I)
    named_yesno = (cues <= {"latest", "newest", "most recent"} and named and first
                   and q.find(named[0], first.end()) != -1
                   and looks_yesno(q, is_title=True))
    if cues and not named_yesno:
        return "version"
    if _FIX_WORDS.search(q) or looks_yesno(q, is_title=True):
        return "stance"
    if extract_versions(q, multipart_only=True):
        return "version"
    return "other"


# A question that wants the act/hold verdict as its answer: it is about
# safety, or about whether to update. Everything else is answered directly and
# the verdict is a note underneath. "Which Postgres version added logical
# replication?" and "Why is Firefox crashing?" both opened "Patch now: N
# advisory document(s)" and never answered (sweep, 2026-12-01).
_SAFETY_WORDS = re.compile(
    r"\b(?:safe|unsafe|secure|insecure|security|vulnerab\w*|exploit\w*|critical|urgent\w*"
    r"|risk\w*|malicious|compromised|backdoor\w*|hold off)\b", re.I)
_SHOULD_UPDATE = re.compile(
    r"\b(?:should|must|need(?:s)? to|have to|ok(?:ay)? to|worth|recommend\w*"
    r"|wait(?:ing)? (?:to|before|for))\b[^?.]*?\b(?:updat|upgrad|install|patch)\w*", re.I)
# "Am I affected by Chrome 131?", "Is my Chrome 131 patched?", "Has Chrome 131
# been fixed?" ask whether the reader is exposed (review of #263, 2026-12-07).
# "patched"/"fixed" count only after a be/have verb, and a what/which question
# is left out: "What bugs were fixed in Chrome recently?" asks for the bugs.
_EXPOSURE = re.compile(r"\b(?:affected|exposed|unpatched)\b"
                       r"|\b(?:is|are|am|was|were|been|get|got)\b(?:\s+[\w.]+){0,3}?\s+(?:patched|fixed)\b",
                       re.I)
_WH = re.compile(r"\s*(?:what|which|how|when|why|where|who)\b", re.I)


def asks_verdict(question: str, verdict: Optional[str] = None) -> bool:
    """Is the verdict the answer to this question? Pass the `verdict` reached
    and a hold also answers a breakage question ("did the update break X?")."""
    q = question or ""
    if asks(q) == "cve" or _SAFETY_WORDS.search(q):
        return True
    if _SHOULD_UPDATE.search(q) and not re.match(r"\s*how\b", q, re.I):
        return True
    if _EXPOSURE.search(q) and not _WH.match(q):
        return True
    return verdict == "hold" and bool(_BREAK_WORDS.search(q))


# ─────────────────────────────────────────────────── adaptive routing

# A comparison or a safety/opinion question needs the full pipeline: it weighs
# several products, or it turns on what the community reported, not on a single
# feed value. A bare "latest version of X?" / "when does X ship?" does not.
_COMPARE_RE = re.compile(
    r"\b(vs\.?|versus|compare[ds]?|comparison|better than|more (?:stable|reliable|secure)"
    r"|difference between|which (?:is|one)|or\b.*\bor\b)", re.I)
# Two products in one lookup: "Python and Node.js", "Postgres or MySQL",
# "Kubernetes 1.35 and Docker 29". A lookup over two feeds is a cross-vendor
# question, not a single-product short-circuit.
# ponytail: the second name must be capitalised, so "python and node" stays
# fast; key this off grounding's vendor count if lower-case queries matter.
_MULTI_PRODUCT_RE = re.compile(r"\w\s*(?:,|&|\band\b|\bor\b)\s+[A-Z][\w.+#-]")


def route_query(question: str) -> Tuple[str, str]:
    """("fast"|"full", why): how much compute this question earns.

    Fast-path is the ReleaseTrain "short-circuit to a document lookup" shape:
    a single-product factual lookup (latest version, release date) skips the
    rewriter, the retry loop and the verifier and reads the release feed once.
    Everything else -- a comparison, a safety/regression/stance question, or an
    attribute the gate cannot read -- takes the full multi-agent pipeline.

    Routing only; it changes *how hard* the graph is walked, never the gate.
    The fast walk is still `run()` with an identity rewrite, `max_rounds=1` and
    no verifier, so a fast question that turns out AMBIGUOUS/ABSENT abstains
    rather than guessing -- the same invariant, just without the retries.
    """
    kind = asks(question)
    if _COMPARE_RE.search(question or ""):
        return "full", "comparison — weighs several products"
    if _MULTI_PRODUCT_RE.search(question or ""):
        return "full", f"{kind} lookup across several products"
    if kind in ("version", "date"):
        return "fast", f"single-product {kind} lookup"
    return "full", f"{kind} question — needs cross-source synthesis"


def fast_run(query: str, retrieve: Callable[[str], tuple],
             gate: Optional[Gate] = None) -> State:
    """The fast path: one retrieve, classify, answer-or-abstain. No model, no
    retry, no rewrite. SUFFICIENT returns the feed value; anything else
    abstains, so the caller can escalate to the full pipeline."""
    return run(query, rewrite=lambda q, tried: q, retrieve=retrieve,
               llm=None, max_rounds=1, gate=gate)


def _doc_text(d: dict) -> str:
    return " ".join(str(d.get(k) or "") for k in ("title", "text", "detail", "body", "top_comment"))


def on_topic(query: str, docs: Sequence[dict]) -> list:
    """Docs sharing a non-numeric content token with the question.

    Cheap and deterministic. It is the "about the product" test, not a
    relevance score: a doc about the right product that does not state the
    asked attribute is what makes the gate say AMBIGUOUS rather than ABSENT.

    The question's words also drop QUESTION_STOPWORDS: content_tokens keeps
    "what", "which", "how" (its stoplist is the scorer's, fixed by published
    numbers), and nearly every document contains one, so "What is the latest
    version of Zig?" was never ABSENT.
    """
    words = {t for t in content_tokens(query)
             if not t[0].isdigit() and t not in QUESTION_STOPWORDS}
    return [d for d in docs if words & set(content_tokens(_doc_text(d)))]


def _values(kind: str, docs: Sequence[dict]) -> list:
    out = []
    for d in docs:
        t = _doc_text(d)
        if kind == "version":
            out += extract_versions(t, multipart_only=True)
        elif kind == "date":
            out += extract_dates(t) + ([d["date"]] if d.get("date") else [])
        elif kind == "cve":
            out += [c.upper() for c in _CVE_RE.findall(t)]
        elif kind == "stance":
            s = stance(str(d.get("top_comment") or d.get("text") or d.get("detail") or ""))
            if s != "unclear":
                out.append(s)
    return sorted(set(out))


def classify(query: str, docs: Sequence[dict], degraded: bool = False,
             kind: Optional[str] = None) -> Tuple[Evidence, str, list]:
    """(evidence class, reason, values) for one question over its documents.

    Zero model calls. SUFFICIENT needs an on-topic document that states the
    asked attribute; a stance needs the stances to agree. AMBIGUOUS is for
    on-topic documents that do not settle it -- the only class that earns a
    model call. ABSENT is for no on-topic document at all.
    """
    if degraded:
        return Evidence.DEGRADED, "fetch degraded", []
    kind = kind or asks(query)
    topical = on_topic(query, docs)
    if not topical:
        return Evidence.ABSENT, "no document is about the asked product", []
    if kind == "other":
        return Evidence.AMBIGUOUS, "attribute not one the gate can read", []
    vals = _values(kind, topical)
    if not vals:
        return Evidence.AMBIGUOUS, f"on-topic documents state no {kind}", []
    if kind == "stance" and len(vals) > 1:
        return Evidence.AMBIGUOUS, "stances conflict", vals
    return Evidence.SUFFICIENT, f"{len(vals)} {kind} value(s) from {len(topical)} on-topic doc(s)", vals


# A gate is any callable (query, docs, degraded) -> (Evidence, reason, payload).
# The attribute gate above is the default; decide.gate() is the verdict rule
# over the same four classes, so the arm and the demo walk one graph.
Gate = Callable[[str, Sequence[dict], bool], Tuple[Evidence, str, dict]]


def attribute_gate(query: str, docs: Sequence[dict], degraded: bool = False) -> Tuple[Evidence, str, dict]:
    ev, reason, vals = classify(query, docs, degraded)
    return ev, reason, {"values": list(vals)}


# ───────────────────────────────────────────────────────── transitions

def _after_classify(s: State) -> str:
    return {
        Evidence.SUFFICIENT: "answer",
        Evidence.AMBIGUOUS: "verify",
        Evidence.ABSENT: "abstain",                       # terminal on a healthy fetch
        Evidence.DEGRADED: "rewrite" if len(s.tried) < MAX_ROUNDS else "abstain",
    }[s.evidence]


EDGES: Dict[str, Callable[[State], str]] = {
    "rewrite": lambda s: "retrieve",
    "retrieve": lambda s: "classify",
    "classify": _after_classify,
    "verify": lambda s: "answer" if s.grounded else "abstain",
}
TERMINAL = ("answer", "abstain")


def verify_prompt(s: State) -> str:
    lines = "\n".join(f"[{d.get('doc_id', i)}] {_doc_text(d)[:300]}" for i, d in enumerate(s.docs))
    return (f"Question: {s.query}\nDocuments:\n{lines}\n\n"
            "Does any document state the answer? Reply with JSON only, no prose: "
            '{"grounded": true|false, "value": "<the stated answer or null>", "doc": "<id or null>"}')


def _facts(text: str) -> set:
    return set(extract_versions(text)) | set(extract_dates(text)) | {c.upper() for c in _CVE_RE.findall(text)}


def check_verify(obj, docs: Sequence[dict]) -> Tuple[bool, str]:
    """(grounded, why-not) for one verify reply, checked against the pool.

    Grounded only on a JSON `true` that names a pool document stating the
    value. `bool(obj.get("grounded"))` read the string "false" as True, and a
    value or doc the model invented was answered with as if a source said it.
    An empty why-not is a well-formed reply; anything else breaks the contract.
    """
    if not isinstance(obj, dict) or not isinstance(obj.get("grounded"), bool):
        return False, "grounded is not a JSON boolean"
    if not obj["grounded"]:
        return False, ""
    by_id = {str(d.get("doc_id", i)): d for i, d in enumerate(docs)}
    d = by_id.get(str(obj.get("doc")))
    if d is None:
        return False, f"doc {obj.get('doc')!r} is not in the pool"
    value = str(obj.get("value") or "").strip()
    if not value:
        return False, "grounded with no value"
    text = _doc_text(d) + " " + str(d.get("date") or "")
    # Versions, dates and CVE ids are compared as extracted facts, so "6.17"
    # is not satisfied by "6.17.2"; anything else must appear as whole words.
    facts = _facts(value)
    stated = facts <= _facts(text) if facts else re.search(
        r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.I)
    return (True, "") if stated else (False, f"value {value!r} is not in doc {obj.get('doc')!r}")


def run(query: str, rewrite: Callable[[str, tuple], str], retrieve: Callable[[str], tuple],
        llm: Optional[Callable[[str, int], str]] = None, max_rounds: int = MAX_ROUNDS,
        gate: Optional[Gate] = None) -> State:
    """Walk the graph once. `retrieve` returns (docs, degraded); `llm(prompt,
    max_tokens)` returns raw text and is called only from `verify`; `gate`
    classifies the pool (default: the attribute gate)."""
    gate = gate or attribute_gate
    s = State(query=query, asks=asks(query))
    node = "rewrite"
    while node not in TERMINAL:
        t0, tok0, h_in = time.time(), tokens.snapshot(), s.digest()
        out: dict = {}
        contract_ok = True
        if node == "rewrite":
            q = rewrite(query, s.tried)
            s = replace(s, tried=s.tried + (q,))
            out = {"rewritten": q}
        elif node == "retrieve":
            docs, degraded = retrieve(s.tried[-1])
            s = replace(s, docs=tuple(docs), degraded=bool(degraded))
            out = {"n_docs": len(docs), "degraded": bool(degraded)}
        elif node == "classify":
            ev, reason, payload = gate(query, s.docs, s.degraded)
            s = replace(s, evidence=ev, values=tuple(payload.get("values", ())), payload=payload)
            out = {"evidence": ev.value, "reason": reason, **payload}
        elif node == "verify":
            raw = llm(verify_prompt(s), VERIFY_MAX_TOKENS) if llm else ""
            obj = _extract_json(raw) or {}
            grounded, why = check_verify(obj, s.docs)
            s = replace(s, grounded=grounded)
            contract_ok = not why
            out = {"grounded": grounded, "value": obj.get("value"), "doc": obj.get("doc"), "reason": why}
        if node == "classify" and s.evidence is Evidence.DEGRADED and len(s.tried) >= max_rounds:
            nxt = "abstain"
        else:
            nxt = EDGES[node](s)
        step = Step(node=node, edge_taken=nxt, reason=out.get("reason", ""),
                    dur_ms=int((time.time() - t0) * 1000),
                    tokens=tokens.delta(tok0, tokens.snapshot()), contract_ok=contract_ok,
                    state_hash_in=h_in, state_hash_out=s.digest(), out=out)
        s = replace(s, trace=s.trace + (step,))
        tokens.emit({"query": query, **asdict(step)})
        node = nxt
    final = Step(node=node, edge_taken="", reason="terminal", dur_ms=0,
                 tokens=tokens.delta(tokens.snapshot(), tokens.snapshot()), contract_ok=True,
                 state_hash_in=s.digest(), state_hash_out=s.digest())
    return replace(s, trace=s.trace + (final,))


# ─────────────────────────────────────────────────────────── self-check

def _demo() -> None:
    rel = {"doc_id": "r1", "title": "Fedora 44 released", "text": "kernel 6.17.2 ships", "date": "2026-09-01"}
    chat = {"doc_id": "c1", "title": "Fedora grub gone after update", "top_comment": "Yes, same here, the update broke grub."}
    off = {"doc_id": "x1", "title": "Chrome 155 released", "text": "v155.0.8047"}

    assert asks("What is the latest Fedora version?") == "version"
    assert asks("Did the 6.17 kernel break grub on Fedora?") == "stance"
    assert asks("Is CVE-2026-1234 fixed in Fedora?") == "cve"
    assert asks("When is Fedora 45 coming out?") == "date"

    # Routing: factual single-product lookups go fast; comparisons and
    # safety/stance questions take the full pipeline.
    assert route_query("What is the latest version of Node.js?")[0] == "fast"
    assert route_query("When does Fedora 45 ship?")[0] == "fast"
    assert route_query("Is it safe to update Firefox?")[0] == "full"
    assert route_query("Which is more stable, Teams or Zoom?")[0] == "full"
    assert route_query("Did the 6.17 kernel break grub?")[0] == "full"
    # Fast path abstains rather than guessing when the one fetch is not enough.
    assert fast_run("latest Fedora version?", lambda q: ([off], False)).trace[-1].node == "abstain"
    fr = fast_run("latest Fedora version?", lambda q: ([rel], False))
    assert fr.trace[-1].node == "answer" and fr.values == ("6.17.2",)
    assert [st.node for st in fr.trace] == ["rewrite", "retrieve", "classify", "answer"]

    assert classify("latest Fedora version?", [rel])[0] is Evidence.SUFFICIENT
    assert classify("latest Fedora version?", [chat])[0] is Evidence.AMBIGUOUS   # on-topic, no version
    assert classify("latest Fedora version?", [off])[0] is Evidence.ABSENT
    assert classify("latest Fedora version?", [])[0] is Evidence.ABSENT
    assert classify("latest Fedora version?", [rel], degraded=True)[0] is Evidence.DEGRADED
    assert classify("Did 6.17 break grub on Fedora?", [chat])[0] is Evidence.SUFFICIENT
    both = [chat, {"doc_id": "c2", "title": "Fedora grub fine", "top_comment": "No, grub works for me."}]
    assert classify("Did 6.17 break grub on Fedora?", both)[0] is Evidence.AMBIGUOUS
    assert classify("Is CVE-2026-1234 fixed in Fedora?", [dict(rel, text="fixes CVE-2026-1234")])[0] is Evidence.SUFFICIENT

    calls = []
    def rw(q, tried): calls.append("rw"); return f"{q} #{len(tried)}"
    # The invariant: ABSENT on a healthy fetch abstains at once -- one rewrite, no retry.
    s = run("latest Fedora version?", rw, lambda q: ([off], False))
    assert [st.node for st in s.trace] == ["rewrite", "retrieve", "classify", "abstain"], [st.node for st in s.trace]
    assert calls == ["rw"]
    # DEGRADED retries up to the cap, then abstains.
    calls.clear()
    s = run("latest Fedora version?", rw, lambda q: ([], True), max_rounds=2)
    assert calls == ["rw", "rw"] and s.trace[-1].node == "abstain"
    assert [st.edge_taken for st in s.trace if st.node == "classify"] == ["rewrite", "abstain"]
    # SUFFICIENT answers without any model call.
    s = run("latest Fedora version?", rw, lambda q: ([rel], False), llm=lambda p, n: (_ for _ in ()).throw(AssertionError("llm called")))
    assert s.trace[-1].node == "answer" and s.values == ("6.17.2",)
    # AMBIGUOUS is the only path to the model, and its contract is checked.
    # A bare major is not a multipart version, so this doc is AMBIGUOUS.
    cur = {"doc_id": "c3", "title": "Fedora 44 is the current release"}
    seen = {}
    def llm(prompt, max_tokens): seen["n"] = max_tokens; return '{"grounded": true, "value": "44", "doc": "c3"}'
    s = run("latest Fedora version?", rw, lambda q: ([cur], False), llm=llm)
    assert seen["n"] == VERIFY_MAX_TOKENS and s.trace[-1].node == "answer"
    assert all(st.contract_ok for st in s.trace)
    # The same reply citing a doc that never says 44 is the model inventing it.
    s = run("latest Fedora version?", rw, lambda q: ([chat], False),
            llm=lambda p, n: '{"grounded": true, "value": "44", "doc": "c1"}')
    assert s.trace[-1].node == "abstain"
    # The string "false" is not a JSON false, and must not read as true.
    s = run("latest Fedora version?", rw, lambda q: ([cur], False),
            llm=lambda p, n: '{"grounded": "false", "value": "44", "doc": "c3"}')
    assert s.trace[-1].node == "abstain"
    s = run("latest Fedora version?", rw, lambda q: ([chat], False), llm=lambda p, n: "I think so, yes.")
    v = [st for st in s.trace if st.node == "verify"][0]
    assert not v.contract_ok and v.edge_taken == "abstain"
    # A gate of a different kind rides the same edges.
    always = lambda q, d, deg: (Evidence.SUFFICIENT, "custom", {"verdict": "act"})
    s = run("anything?", rw, lambda q: ([], False), gate=always)
    assert s.trace[-1].node == "answer" and s.payload == {"verdict": "act"}
    # Same inputs, same hash chain: the replay proof the trace exists for.
    a = run("latest Fedora version?", rw, lambda q: ([rel], False))
    b = run("latest Fedora version?", rw, lambda q: ([rel], False))
    assert [x.state_hash_out for x in a.trace] == [x.state_hash_out for x in b.trace]
    print("ok — graph")


if __name__ == "__main__":
    _demo()
