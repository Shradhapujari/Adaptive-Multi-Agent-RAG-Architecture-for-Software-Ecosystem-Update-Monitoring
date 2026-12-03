"""
Demo sweep: run every demo question through the console's own entry point.

The questions are the ones quoted in commit messages on origin/main (each was a
real demo or sweep finding), minus a skip list of quotes that are not
questions, plus a fixed set of direct software questions that are not about
updating. Each goes through `app_1.ask` with web search on and llama3.1 as the
presenter, and one JSON line per question is appended to the output file. A
rerun skips the questions already in that file, so a sweep can be resumed.

One sweep is one live observation, not a before/after measurement: the feeds,
the search results and the model all move between runs.

Needs Ollama with llama3.1 pulled and the `ddgs` package for web search. Run
one Ollama job at a time on this host.

Usage:
    python scripts/demo_sweep.py <worktree> <out.jsonl>   # run the sweep
    python scripts/demo_sweep.py <worktree> --list        # print the questions
"""
import dataclasses
import json
import os
import re
import subprocess
import sys
import time
import traceback

# Quoted with a "?" in a commit message, but not a question anyone asked.
SKIP = {
    "Can you point me ...?", "Coding as a hobby?", "Which product?",
    "Which product? Did you mean Node.js?",
    # a Reddit comment quoted in a commit message (sweep 7, 2026-12-01)
    "You asked Google and it told you to use Chrome?",
}

# Direct software questions that are not about updating: the app's first job
# is to answer what was asked (guideline, 2026-12-01).
EXTRA = [
    "How do I roll back a Docker image to the previous tag?",
    "What changed in Python 3.13?",
    "Does Node.js 22 support require() of ES modules?",
    "What is the difference between npm ci and npm install?",
    "When does Ubuntu 22.04 reach end of life?",
    "Which Postgres version added logical replication?",
    "Why is my Kubernetes pod stuck in CrashLoopBackOff?",
    "Is Django 5 compatible with Python 3.9?",
    "What does the Rust 2024 edition change?",
    "How do I enable HTTP/3 in nginx?",
]

_QUOTED = re.compile(r'["“][A-Z][^"”\n]{12,90}\?["”]')


def questions(worktree: str):
    log = subprocess.run(["git", "log", "--format=%B", "origin/main"], cwd=worktree,
                         capture_output=True, text=True, check=True).stdout
    quoted = sorted({m.strip('"“”') for m in _QUOTED.findall(log)})
    return [q for q in quoted if q not in SKIP] + [q for q in EXTRA if q not in quoted]


def short(v, n=1500):
    if isinstance(v, str):
        return v[:n]
    if isinstance(v, dict):
        return {k: short(x, n) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [short(x, n) for x in v[:12]]
    return v if isinstance(v, (int, float, bool, type(None))) else str(v)[:n]


def main(worktree: str, out: str) -> None:
    qs = questions(worktree)
    if out == "--list":
        print("\n".join(qs))
        print(f"{len(qs)} questions", file=sys.stderr)
        return
    os.chdir(worktree)
    sys.path.insert(0, worktree)
    import app_1
    app_1.presenter_spec = lambda: "ollama:llama3.1"

    done = set()
    if os.path.exists(out):
        done = {json.loads(line)["q"] for line in open(out) if line.strip()}
    print(f"{len(qs)} questions, {len(done)} done", flush=True)
    for i, q in enumerate(qs, 1):
        if q in done:
            continue
        t0 = time.time()
        row = {"q": q}
        try:
            res, pres = app_1.ask(q, checks={"web_search": True})
            d = res.get("decision")
            row.update(
                route=res.get("route"), headline=short(res.get("headline")),
                verdict=(d or {}).get("verdict") if isinstance(d, dict) else getattr(d, "verdict", None),
                decision=short(dataclasses.asdict(d) if dataclasses.is_dataclass(d) else d),
                n={k: len(res.get(k) or []) for k in ("releases", "cve", "community", "web")},
                errors=short(res.get("errors")), live=short(res.get("live")),
                presented=short(dataclasses.asdict(pres) if dataclasses.is_dataclass(pres) else pres, 3000))
        except Exception:  # noqa: BLE001 -- a crash is a finding, recorded and moved past
            row["crash"] = traceback.format_exc()[-2000:]
        row["secs"] = round(time.time() - t0, 1)
        with open(out, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(i, row.get("verdict"), row["secs"], q, "CRASH" if "crash" in row else "", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(os.path.abspath(sys.argv[1]), sys.argv[2])
