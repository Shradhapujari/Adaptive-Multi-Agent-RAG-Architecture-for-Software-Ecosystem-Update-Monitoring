# An Adaptive Multi-Agent RAG Architecture for Software Ecosystem Update Monitoring

> Multi-agent RAG system that answers software update questions — *"are there known Siri issues after iOS 26.4?"* — by integrating release notes, security advisories, and community discussions, with a self-improving retrieval memory that learns from its own outcomes. Runs locally on Llama 3.1 8B.

- **Live demo** — <https://software-update-questions.streamlit.app/> (public, no key required)
- **Paper** — *An Adaptive Multi-Agent RAG Architecture…*, AgenticSE '26 (ACM CAIS 2026). [PDF](https://drive.google.com/file/d/1WssnrTSiUxtYd2wWdV5QUKbIcB2-iPLH/view?usp=sharing) · source in [`paper/`](paper/)
- **Authors** — Shradha Devendra Pujari, Dr. Solomon Berhe, University of the Pacific

---

## Read this first: the headline did not survive re-scoring

The paper reports **+17.2%** retrieval quality over a single-agent baseline. Re-scored with standard IR metrics instead of the paper's bespoke keyword-overlap score, **that result inverts** — and the cause was a real defect, not a metric artifact:

- The Query Rewriter's output **replaced** the user's wording at every live endpoint, so 22 of 23 relevant documents the baseline found were never fetched. Reranking cannot recover a document that was never retrieved.
- Making the rewrite **additive** (both phrasings searched, pools unioned) and ranking against the original question takes nDCG@3 from **0.188 → 0.765** in one step.
- That reaches **parity, not superiority**. At n = 300 every retrieval metric is null (nDCG@3 +0.009, *p* = 0.302), at roughly **2.3× latency**. A separate 0.23 "faithfulness deficit" turned out to be an answer-**format** confound and vanishes when the same retrieval is rendered as prose.
- A second defect — benchmark questions retrieving **their own source post** — inflated every absolute score before 2026-09-17. Fixed at fetch time (`exclude_own_post`); the clean n = 500 rerun scores nDCG@3 **0.30 on every arm**.

So the project's contribution is **a negative result and its remedy**, not an improvement claim. Full chain of measurements, confounds and superseded readings: [`eval_harness/FINDINGS.md`](eval_harness/FINDINGS.md); every number maps to a run id in [`results/PROVENANCE.md`](results/PROVENANCE.md).

What does hold: **zero hallucinated version numbers** across version-specific evaluation, and the whole system runs **fully locally** on Apple Silicon via Ollama, with 2,100+ offline tests.

---

## Documentation

Everything long-form lives in [`docs/`](docs/) and renders on GitHub in place.

| Page | What it covers |
|---|---|
| [Overview](docs/Overview.md) | What the system is, and the negative result to read first |
| [Architecture](docs/Architecture.md) | The agents, the pipeline, the feedback loop, and the two agents added after the evaluation |
| [Evaluation and Findings](docs/Evaluation-and-Findings.md) | How the negative result was found, localized and repaired |
| [Results and Data Sources](docs/Results.md) | The result tables, the paper's own scores, and what the corpus is made of |
| [Running the System](docs/Running-the-System.md) | Setup, the demo, the CLI, and every environment variable that changes behaviour |
| [Benchmarks and Data](docs/Benchmarks-and-Data.md) | Question sets, live sources, rebuilding, and freezing the corpus |
| [Deployment](docs/Deployment.md) | The Streamlit deployment and what degrades without a model |
| [Roadmap and Open Questions](docs/Roadmap-and-Open-Questions.md) | Known limitations, what is unproven, and what would settle it |

---

## Architecture in one picture

Four specialized agents coordinated by an Orchestrator, with a retrieval-level feedback loop (plus the Temporal Grounder, the state machine, the decision gate, the Answer Presenter and the guardrails, all added *after* the evaluation — see [Architecture](docs/Architecture.md)):

![System architecture](docs/architecture.svg)

| Agent | Responsibility |
|---|---|
| **Orchestrator** | Coordinates the pipeline; manages retrieval retries when the Evaluator flags low quality |
| **Query Rewriter** | Normalizes user terminology to vendor wording; biased by the Self-Improvement Memory. Its output is *added* to the search, never substituted |
| **Retriever** | Vendor-aware search across a vendor registry and software subreddits; unions the rewritten and original phrasings, then reranks against the original question (`rerank.py`) |
| **Evaluator** | Deterministic 0.0–1.0 score over retrieval volume, release-note, community and CVE matches; retries below 0.30 |

**Self-Improvement Memory** — expansion terms that lead to successful retrieval accumulate score, failures decrement it. No human feedback, no labeled data, no retraining. Top learned terms after 50 queries: `vulnerability` (+2.20), `patch` (+1.58), `advisory` (+1.23). *(Measured against a drifting corpus — mechanism sound, magnitude unestablished; see [Results](docs/Results.md).)*

**The demo now answers with a decision.** Since retrieval cannot separate architectures that fetch the same documents, the console (default layout of `app_1.py`) leads with a *verdict* — `patch_urgently`, `hold`, `update_with_caveat`, `safe` or `insufficient_evidence` — computed by rule in `decide.py` and each gated on checkable evidence (e.g. a CISA KEV/CVE advisory *for that product*). `graph.py` walks it as a stdlib state machine: it abstains when the sources are healthy but empty, and retries only on a failed fetch. The answer leads the Short tab; advanced detail sits in Settings, and the pipeline and step trace under "How this was answered". A checks/guardrails panel switches real steps on and off, and a live NVD CVE feed (`nvd.py`, retried on rate limits; set `NVD_API_KEY`, e.g. in `.streamlit/secrets.toml`, for the 50-requests/30 s tier) backs security questions when the store's advisories are stale.

Recent safety work: advisories count only for the product that owns them (KEV/NVD vendor attribution, matched on what the advisory text names), the verdict line's source count must match what the answer cites, CVE ids in an answer must appear in a release note, advisory or vendor page, off-topic questions are declined before searching, and a bounded web fallback (GR-2, one search, off unless `MARAG_WEB_FALLBACK=1`) is the only path off the local corpus.

**Since 19 Nov (PRs #145–#169):**

- **Live question types** (`live_sources.py`, console only). Questions the release feeds cannot answer get one fixed live source each, named under the question box: *is it down* → the service's Statuspage; *incident* → dated news; *end of life* → endoflife.date; *comparison / compatibility / how-to* → web search; *package safety* ("is requests 2.31.0 safe? (pip)") → PyPI/npm + OSV. Web text never makes a green light: only OSV advisories with a fixed release and a CVE id reach the verdict. The paper's code never imports this module (enforced by `tests/test_live_sources.py`), so frozen replays stay reproducible.
- **Vendor stable channels.** The "Latest release" headline for Chrome, Firefox and Edge is read from the vendor's own version API (Google version history, Mozilla product-details, Microsoft Edge updates), cached hourly, falling back to the feed when unreachable. Chrome rows in the release table carry a **Channel** column, and Canary/dev builds never reach the answer.
- **Advisory attribution.** An advisory for "*product* for *platform*" is not about the bare product; the vendor nearest before the product owns it ("WebRTC in Google Chrome" is Chrome); a component inside a product ("WebRTC in Chrome") is searched on NVD as `chrome webrtc` instead of as a second product; Edge advisories must name Microsoft (`name_requires` in `data/vendor_kb.json`).
- **Run and quote gates** for the evaluation: `run_eval` refuses to start a run that cannot carry a claim (live corpus, dirty tree, no `--prediction`, resume across a commit), takes a host-wide lock so only one eval runs per machine, and records the gate in `<run>/gate.json`. `--diagnostic` runs it anyway, marked unquotable. `scripts/check_runs.py` says whether a run is admissible; `scripts/check_claims.py` fails if any number in `paper/claims.tsv` does not re-derive from one.

---

## Quickstart

Requires Python 3.11, [Ollama](https://ollama.com/download) with `llama3.1:8b`, and ~16 GB RAM (24 GB recommended).

```bash
git clone https://github.com/Shradhapujari/Adaptive-Multi-Agent-RAG-Architecture-for-Software-Ecosystem-Update-Monitoring.git
cd Adaptive-Multi-Agent-RAG-Architecture-for-Software-Ecosystem-Update-Monitoring
python3.11 -m venv venv311 && source venv311/bin/activate
pip install -r requirements.txt
ollama pull llama3.1:8b
streamlit run app_1.py        # the demo, on http://localhost:8501
```

Ollama is optional for a first look: without a reachable model the app still runs, the rewrite falls back to rule-based expansion, and the answer paragraph is composed by rule (the UI says so). Verdicts are rule-based either way.

```bash
python multiagent_rag_v3.py                # CLI, for execution traces
python -m eval_harness.run_eval --help     # reproduce the evaluation (refuses unquotable runs; see --diagnostic)
python scripts/check_runs.py               # is each recent run admissible?
pytest -q                                  # 2,100+ offline tests, no network
```

Everything else — environment variables, the presenter model, the evaluation harness, the Claude Code launcher — is in [Running the System](docs/Running-the-System.md).

> ⚠️ The system reads **live** ecosystem APIs, so results shift as upstream data changes. For controlled comparison, snapshot the corpus (`corpus_snapshot.py`; see [Benchmarks and Data](docs/Benchmarks-and-Data.md)).

---

## Repository layout

**Start here**

| Path | What it is |
|---|---|
| `app_1.py` | Streamlit demo — the deployed app and the main way to interact with the system |
| `multiagent_rag_v3.py` | The four-agent system (pure Python; cleanest execution trace) |
| `eval_harness/generators.py` | Every evaluation arm, including the single-agent baseline (`SingleAgentGenerator`) |
| `eval_harness/` | IR + judge evaluation harness — generators, metrics, benchmarks, providers, [FINDINGS](eval_harness/FINDINGS.md) |
| `docs/` | All working documentation (table above) |

**Pipeline modules**

| Path | What it is |
|---|---|
| `temporal.py` | Temporal Grounder — resolves "today"/"last week" to absolute dates before retrieval |
| `fetch_union.py` | Multi-phrasing union fetch with window-aware ranking |
| `rerank.py` | Candidate reranking — `none` / `bm25` / `embed`, selected by `MARAG_RERANK` |
| `answer_agent.py` | Answer Presenter — prose answer with bracketed evidence |
| `guardrail.py`, `grounding.py`, `yesno.py` | Answer-side checks: invented versions, groundedness, yes/no verdicts |
| `decide.py`, `graph.py`, `websearch.py` | Five-verdict decision gate, the state machine that walks it (network-free, replayable), and the opt-in web fallback |
| `nvd.py` | Live NVD CVE 2.0 feed with retry, API-key header and newest-first fallback |
| `live_sources.py` | Console-only live sources by question type: Statuspage, endoflife.date, news, web search, PyPI/npm + OSV |
| `vendor.py`, `intent.py`, `keywords.py`, `store.py` | Vendor detection, intent classification, query terms, retrieval store |
| `self_improving_agent.py` | Persistent term-weight memory |
| `corpus_snapshot.py` | Record/replay of the live corpus, for frozen comparisons |
| `marag_app.py` | One-line shim importing `app_1.py`; Streamlit Cloud is configured to serve this filename |

**Data, results, and the paper**

| Path | What's in it |
|---|---|
| `data/` | Evaluation question sets (`benchmark_300.json`, `benchmark_1000.json`, …) and supporting data |
| `results/` | Run outputs; [`results/PROVENANCE.md`](results/PROVENANCE.md) maps every reported number to a run id |
| `results/legacy/` | Pre-re-scoring result files from the conference paper (`eval_50_results_v2.json`, `ablation_results.json`, the accuracy runs) |
| `scripts/` | Reporting and phase scripts (`paper_figures.py`, `leak_report.py`, ablation phases), `annotate.py` (a terminal helper for labelling the decision sheet), and the gates `check_runs.py` (is a run admissible?) and `check_claims.py` (does every quoted number re-derive?) |
| `tests/` | Offline test suite |
| `paper/` | Manuscript source and figures — read [`paper/README.md`](paper/README.md) before editing the bibliography |
| `specs/`, `slides/`, `Poster/` | Specifications, talk slides, and the poster |

`app.py` is an earlier demo kept for reference; `app_1.py` is the one that ships. `DemoMain3.py` (run by `run_all.sh`) is a legacy ReAct demo; its extra dependencies are in `requirements-demo.txt`.

---

## Tech stack

Llama 3.1 8B (primary) and Mistral 7B, local via [Ollama](https://ollama.com) at temperature 0 · HuggingFace BGE-Large, FAISS, ChromaDB · Streamlit · RLAIF-style retrieval-level feedback with a persistent term-weight memory · tested on Apple Silicon, 24 GB unified memory, Metal acceleration.

---

## Citation

```bibtex
@inproceedings{pujari2026adaptive,
  title     = {An Adaptive Multi-Agent RAG Architecture for Software Ecosystem Update Monitoring},
  author    = {Pujari, Shradha Devendra and Berhe, Solomon},
  booktitle = {Proceedings of the Workshop on Agentic Software Engineering (AgenticSE '26)},
  year      = {2026},
  address   = {San Jose, CA, USA},
  publisher = {ACM}
}
```

---

## Collaborate

Open to collaboration on larger-scale multi-ecosystem evaluation, learned reward models and adaptive thresholds, community-source credibility estimation, multilingual extensions, and head-to-head benchmarks against other multi-agent RAG systems. Open an issue or reach out.

**Contact:** Shradha Devendra Pujari — `s_pujari@u.pacific.edu` · [GitHub](https://github.com/Shradhapujari) · [LinkedIn](https://linkedin.com/in/shradha-pujari-98900)

**Advisor:** Dr. Solomon Berhe — `sberhe@pacific.edu`

Thanks to the maintainers of public software ecosystem data sources, communities, and open APIs that made this study possible.

## License

MIT — see [`LICENSE`](LICENSE).
