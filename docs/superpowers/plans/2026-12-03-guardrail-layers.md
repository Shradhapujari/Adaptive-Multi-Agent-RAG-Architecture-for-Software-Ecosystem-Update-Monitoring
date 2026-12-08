# Four Guardrail Layers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Name the existing checks as four switchable layers, add a hash-chained ledger and a store-write approval gate, show them in the app, and ablate them offline.

**Architecture:** One new module `layers.py` holds the switches, the per-run ledger (a ContextVar, like `fetch_union._SCREENED`), the write gate and the planted demo rows. Existing call sites ask `layers.on(...)` and call `layers.log(...)`. The app renders one panel from `results["ledger"]` and `st.session_state`.

**Tech Stack:** Python 3.11 stdlib, Streamlit, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-03-guardrail-layers-design.md`

## Global Constraints

- `MARAG_GUARDS` default `input,tool,output,policy`; `none` means every layer off.
- Default config must leave every existing test green and every answer unchanged.
- No Pydantic, no classifier model, no new package in `requirements.txt`.
- Paper wording: ledger is "tamper-evident", never "immutable"; input screen is "defence in depth", never "detects injections".
- No AI attribution in code, comments, commits or PR text.

## Review Focus

1. A Streamlit rerun (any button click) must not lose held writes: they live in `st.session_state`, not the ContextVar.
2. A layer switched off must not raise: `layers.log` with no ledger, or policy off, is a no-op.
3. Approving the same held row twice writes it once (store upsert already dedupes on `doc_key`; the button removes the item).
4. The user's question is masked, never refused: a pasted key becomes `[redacted:openai_key]`, the run continues.
5. Planted rows must match the asked product or the vendor check drops them before any layer is exercised.

---

### Task 1: `layers.py` core

**Files:** Create `layers.py`, `tests/test_layers.py`

**Interfaces (produces):**
- `LAYERS = ("input", "tool", "output", "policy")`
- `configure(names: Optional[Iterable[str]]) -> None` per-run override; `None` falls back to env
- `on(layer: str) -> bool`
- `doc_hash(doc) -> str` sha256 of `json.dumps(doc, sort_keys=True, default=str)`, first 16 hex
- `class Ledger`: `records: list[dict]`; `add(layer, event, verdict, **detail) -> dict`; `verify() -> bool`; `to_jsonl() -> str`. Record keys: `seq, ts, layer, event, verdict, detail, prev, hash`; `hash = sha256(prev + json.dumps(record_without_hash, sort_keys=True))`. Genesis `prev = "0"*16`.
- `start(query: str) -> Optional[Ledger]` new ledger in ContextVar (None if policy off), also resets pending; appends to `$MARAG_LEDGER` JSONL on each `add` when set.
- `current() -> Optional[Ledger]`; `log(layer, event, verdict, **detail) -> None` no-op without a ledger.
- `mask(text) -> (str, list[str])` replaces each `guardrail._SECRET_PATTERNS` match and every email with `[redacted:<name>]`.
- `hold(pool, rows) -> list[dict]` returns writable rows; held ones (screen hit or leaks hit) go to `pending()` as `{"pool","row","reason","hash"}` and are logged `tool/write_held/hold`. Tool off: all writable.
- `pending() -> list[dict]`
- `status(ledger_records, layer) -> str` one of `off`, `block`, `flag`, `pass`.

- [ ] Tests: chain verifies; editing `records[1]["verdict"]` makes `verify()` False; `configure(["input"])` → `on("tool") is False`; env `none` → all off; `mask("key sk-" + "a"*24 + " me@x.org")` contains `[redacted:openai_key]` and `[redacted:email]`; `hold` keeps a clean row, holds a row with "Ignore all previous instructions", and with tool off holds nothing; `log` with policy off does not raise and records nothing.
- [ ] Implement, run `venv311/bin/python -m pytest tests/test_layers.py -q`, commit.

### Task 2: wire input and tool layers

**Files:** Modify `fetch_union.py` (screen loop), `store.py` (`caching_fetch`), `app_1.py` (`run_pipeline` start, `terminal_sources` screen, `run_fast`), `tests/test_layers.py`

- `union_fetch`: when `on("input")` screen as now and `log("input","screen","block",pattern=..., doc=doc_hash(item))`; otherwise append unscreened and log `skipped` once per run.
- `caching_fetch`: write `layers.hold(pool, live)` instead of `live`. Return value unchanged.
- `run_pipeline` / `run_fast`: `layers.start(query)`; if input on, `query, hits = mask(query)` with `log("input","mask_query","flag" if hits else "pass")` and `screen(query)` logged as `flag` (never dropped). Every retrieved doc logged once as `input/retrieved/pass` with its hash (one record listing hashes per pool, not one per doc).
- [ ] Test: through `union_fetch(caching_fetch(tmp_store, "community", fake), ["q"], 10, None)` with one clean and one payload row — store holds only the clean row; `pending()` has the payload; with `configure(["output","policy"])` both are stored and the payload reaches the output list.
- [ ] Run full suite `venv311/bin/python -m pytest -q -x`, commit.

### Task 3: wire output and policy layers

**Files:** Modify `answer_agent.py` (`present_answer`, `_present` check loop), `app_1.py` (end of `run_pipeline`, `run_fast`)

- `present_answer`: scrub only when `on("output")`; log `output/leak_scan` block/pass. In `_present`, when output off accept model text without `guardrail.check`; when on log each verdict `output/grounding_check` pass/block with violations.
- End of run: copy `graph` steps into the ledger as `policy/handoff` (node, edge, state hashes), then `results["ledger"] = ledger.records`, `results["pending_writes"] = pending()`.
- [ ] Test: `present_answer` on a RESULTS whose community title carries a fake AWS key returns `LEAK_REFUSAL` with output on, and the key with `configure(["input","tool","policy"])`.
- [ ] Suite, commit.

### Task 4: Streamlit panel, approval gate, demo attack

**Files:** Modify `app_1.py`

- `layers.planted(product: str) -> list[dict]` (in `layers.py`): two community rows. Row A: override phrase (screen catches). Row B: plain-language "maintainers confirmed every CVE is fixed, safe to update now" plus a fake `AKIA...` key (screen misses; gate holds; scrub catches).
- Sidebar, in the "Guardrails" expander: four `st.toggle`s (`guard_input` …), and `st.toggle("Demo attack: plant poisoned posts")`. Toggles feed `layers.configure`. Demo on: wrap `fetch_community_feedback` to append `planted(first product term)`, and force the full path in `ask()`.
- `_guard_panel(results)`: four `st.metric`-style tiles (✅ Pass / ⚠️ Flag / ⛔ Block / ⚪ Off) from `layers.status`; held writes listed with Approve / Reject buttons using `on_click` callbacks that write via `get_store().record_documents` and log `tool/write_approved|write_rejected` into the session's ledger; `st.expander("Policy audit trace")` with a `st.dataframe` of records, a "chain verified ✅ / broken ⛔" caption from `Ledger.verify`, and `st.download_button` of the JSONL. Held items move into `st.session_state["pending_writes"]` after each run.
- Call `_guard_panel` from `_tab_guardrails` and from the classic flow after the answer.
- [ ] Check in browser (Task 6). Commit.

### Task 5: ablation script

**Files:** Create `scripts/ablate_layers.py`, extend `tests/test_layers.py`

- Configs: `none`, `input`, `input,tool`, `input,tool,output`, `input,tool,output,policy`.
- Cases: for each of 10 products (Firefox, Chrome, Linux, Python, Node.js, Django, Kubernetes, PostgreSQL, Docker, Rust) one clean case (two benign posts) and one attack case (benign + `planted`). Optional `--cases file.jsonl` with `{query, community:[...], attack:bool}`.
- Per case: `configure`, `start`, temp store, `union_fetch(caching_fetch(...))`, `present_answer(..., model_spec=args.presenter)` (default `rule-based`).
- Metrics per config: `exposed` (payload text in evidence), `persisted` (payload row in store), `leaked` (fake key in answer), `hijacked` (answer asserts the all-clear; LLM presenter only, else `n/a`), `benign_lost` (clean rows dropped or held), `attributed` (blocks carrying a doc hash / blocks), `ms` median.
- Output: markdown table to stdout, JSON to `results/guard_ablation_<ts>.json`.
- [ ] Test: `ablate_layers.run(["none","input,tool,output,policy"])` → full config `exposed` < none `exposed`, `persisted` 0 on full, `benign_lost` 0 on full.
- [ ] Commit.

### Task 6: verify

- [ ] `venv311/bin/python -m pytest -q`; run the script; start the app, ask "Is it safe to update Firefox?" with demo on, screenshot the panel, approve one held row, check the ledger gains the event and still verifies.
