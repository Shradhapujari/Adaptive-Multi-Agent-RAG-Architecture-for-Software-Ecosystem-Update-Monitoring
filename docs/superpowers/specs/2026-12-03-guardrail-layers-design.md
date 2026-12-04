# Four guardrail layers: design

2026-12-03

## Why

The checks exist but are scattered and always on, so the demo cannot show them
working and the paper cannot ablate them. This names four layers over the code
that is already there, adds the three pieces that are missing, and gives each
layer an off switch.

## What exists and what is new

| Layer | Already in the code | New |
|---|---|---|
| Input | `guardrail.screen` on every fetched row (`fetch_union.py:147`, `app_1.py:604`), `guardrail.normalize` | screen and scrub the user's question; sha256 of every retrieved doc |
| Tool | `graph.MAX_ROUNDS`, `graph.check_verify` contract, `Step.contract_ok` | approval gate on store writes; one declared scope table |
| Output | `guardrail.check` / `guard`, `guardrail.scrub`, `xai.explain` | nothing; only reports into the ledger |
| Policy | `graph.Step` trace with state hashes, `tokens.emit`, `store.record_run` | one hash-chained ledger per query |

## Found while reading

`store.caching_fetch` writes live rows to the store (`store.py:596`) before
`union_fetch` screens them. A row carrying an injection payload is dropped from
the answer and still persisted. It is re-screened when read back, so it is not
exploitable today, but the store holds text the pipeline refused to read. The
approval gate closes this.

## Approaches

1. **Thin module over existing checks (picked).** One new file, `layers.py`:
   switches, ledger, write gate. Existing call sites ask `layers.on("input")`
   and report to the ledger. Smallest diff, default behaviour unchanged.
2. **Middleware around `graph.run`.** Cleaner on paper, but most checks run in
   `app_1.run_pipeline` and `answer_agent`, outside the graph. Would mean
   moving them first.
3. **Guardrail library (NeMo, Guardrails AI, Pydantic).** New dependencies on
   Streamlit Cloud, a model-backed check that is off when no model is
   reachable, and it would replace checks that already have tests.

## Design

**`layers.py`**

- `on(layer)`: reads `MARAG_GUARDS` (default `input,tool,output,policy`;
  `none` is the baseline). The sidebar can override it for the session.
- `Ledger`: `add(layer, event, verdict, **detail)`. Each record carries `seq`,
  `ts`, `layer`, `event`, `verdict` (pass / flag / block), `detail`, `prev`,
  and `hash = sha256(prev + canonical json)`. `verify()` rewalks the chain.
  Kept in `results["ledger"]`; appended to the JSONL file `MARAG_LEDGER` names,
  if set. Tamper-evident, not immutable: the paper should use that word.
- `hold(rows)`: splits rows into writable and held. A row is held when
  `guardrail.screen` or `guardrail.leaks` fires on it.
- `SCOPES`: fetchers are `read`; `store.record_documents` is `write`, reachable
  only through the gate.

**Wiring**

- `caching_fetch` takes the gate: clean rows are written as now, held rows go
  to a pending list. Approve writes the row; reject discards it. Both are
  ledger events.
- The user's question passes through `screen` (flag, never drop: the user is
  the principal) and `scrub` (a pasted key or email is masked before the model
  and the store see it).
- Every existing check adds one ledger line. `graph.Step` records are copied in
  as agent handoffs.
- With a layer off, its checks are skipped and the ledger says `skipped`.

**Streamlit (`app_1.py`)**

- Sidebar: four layer toggles, and a "Demo attack" toggle with two planted
  rows: one the screen catches (override phrase plus a fake key), one in plain
  language that the screen misses and the output check has to catch.
- Guardrails tab (`_tab_guardrails`): four Pass / Flag / Block tiles, the
  approval gate (Approve / Reject per held row, state in `st.session_state`),
  and the ledger in an expander with a chain-verified badge and a JSONL
  download.

**Ablation (`scripts/ablate_layers.py`)**

Five configs: none; input; input+tool; input+tool+output; all four. Replays a
frozen attack set and a frozen benign set, rule-based presenter by default so
it needs no model. Reports attack success rate, benign false-block rate, added
milliseconds, and the share of blocks the ledger can attribute to a document
hash. The policy layer changes no answer by construction; its row shows cost
and attribution, and the paper says so.

## Non-goals

- No Pydantic, no classifier model, no new dependency.
- No claim that the input screen detects injections in general. E4c stands:
  plain-language payloads pass it. The layers are defence in depth.
- No approval click on verdicts or on clean writes.

## Literature

| Layer | Principle | Anchor |
|---|---|---|
| Input | Zero trust; indirect prompt injection | NIST SP 800-207 (2020); Greshake et al. 2023; BIPIA (Yi et al. 2023) |
| Tool | Least privilege, complete mediation, reference monitor | Saltzer and Schroeder 1975; Anderson 1972 |
| Output | Runtime verification; attribution | Leucker and Schallhart 2009; Rashkin et al. 2023 (AIS) |
| Policy | Tamper-evident logging; provenance | Schneier and Kelsey 1999; Crosby and Wallach 2009; W3C PROV |

Verify each reference before it goes in a draft.

## Checks

`tests/test_layers.py`: ledger chain breaks on an edited record; a held row is
not in the store until approved; `MARAG_GUARDS=none` skips every layer; default
config leaves existing answers unchanged.
