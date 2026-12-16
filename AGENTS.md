# AGENTS.md — handoff guide for agents working on this project

Read this file first, then `tasks and plans.md` (what is done, what is next). Current work (2026-12-16): the
user's improvement plan L1–L6 — Phases 1 (tooling) and 2 (offline learning experiments) are done on branch
`phase1-measurement`, plus Phase 4's quota-free parts (multi-user stores, offline profiling + prefilter, learning
plots, report drafts in `docs/report/`). Phase 3 (quota runs) is blocked: the 15 Groq keys are one account (100 requests/day per
model) — user decision pending. See the
"Improvement plan" section at the top of `tasks and plans.md`.

## 1. What this project is

**Bio-Inspired Cognitive AI for Long-Term Memory and Continual Learning** — a research prototype *and* a polished
chatbot demo. It borrows computational principles from human memory and learning (not a brain simulation) and wraps
them around a frozen foundation LLM.

Two halves, both required — never confuse them:

| Half | Question it answers | Components |
|---|---|---|
| **Memory** | *What happened / what to reply with?* | session, working, episodic, semantic, procedural memory |
| **Learning** | *What changed in me / how to reply?* | fast-weight learning, representation / retention / retrieval learning, consolidation & replay |

> "Storing a fact and retrieving it through a prompt is not, by itself, fast-weight learning." — the learning half
> must be a real, separately measurable parametric component.

Research question: can a multi-timescale cognitive architecture improve long-term recall, adaptation, knowledge
consistency and memory efficiency compared with (A) a plain LLM and (B) conventional RAG? Every claimed improvement
must be shown by a controlled experiment against a non-learned baseline.

**Source documents (read for design detail):**
- `C:\Users\LENOVO\Desktop\MINIPROJECT _CONTEXT.txt` — the full concept: Module 01 Working Memory, Module 02
  Long-Term Memory TDD, TAS v0.1 (baselines, ablations, metrics, roadmap), plain-language overview.
- `C:\Users\LENOVO\Downloads\Cognitive Memory RAG with a Typed Attention Block — PRD, TRD, Workflow and Plan (1).pdf`
  — the typed-RAG design the current `memory/` package implements (write path W1–W11, read path R1–R11).

## 2. The 8 modules (user's map) and where they live

| # | Module | Code today |
|---|---|---|
| 1 | Working Memory — session context, active branch, inactive containers, checkpoints | `memory/working/` (branches, containers, checkpoints, recall); `memory/read/retrievers/working.py` is the old last-N fallback (`working.enabled: false`) |
| 2 | Long-Term Memory — episodic, semantic, procedural, relationships, retention | `memory/store_sqlite.py`, `memory/migrations/*.sql`, `memory/write/*` (gate, policy), `memory/classify/`, `memory/graph/`, `memory/lifecycle/retention.py` |
| 3 | Learning & Adaptation — fast/slow learning, experience & pattern learning, feedback | `memory/learning/fast_weights.py` (fast, online; feedback drives it), `memory/classify/` (learns from extractions), `memory/learning/ranker.py` (retrieval learning), `memory/learning/representation.py` (query adapter, distils fast weights in sleep), `memory/learning/retention_model.py` (learned retention utility) |
| 4 | Consolidation & Replay — "sleep": replay, cluster, dedupe, conflicts, episodes → facts, decay | `memory/lifecycle/consolidation.py` (+ `retention.py`); `MemoryService.sleep()`, idle scheduler, `scripts/sleep.py` |
| 5 | Cognitive Runtime & Decision Engine | `memory/runtime.py`, `memory/service.py`, `memory/read/router.py`; API in `webapp/server.py` |
| 6 | Retrieval & Context Integration | `memory/read/*`, `memory/attention/heuristic.py`, `memory/read/composer.py` |
| 7 | Foundation Model Integration | `memory/llm.py` (Groq, OpenAI-compatible, key router over N keys, token usage tracking → `llm_usage`) |
| 8 | Research Evaluation & Monitoring | `eval/` (scenarios, baselines A/B, ablations, compare), `webapp/` Research mode (events, traces, learners, metrics) |

## 3. Decisions already made (do not re-litigate)

- **LLM:** Groq API (`openai/gpt-oss-120b`), called through a **key router** over a pool of keys in `.env`
  (`GROQ_API_KEY_1` … `GROQ_API_KEY_15`; `memory/llm.py` `KeyPool`, decision K2 in `docs/decisions.md`). No Ollama, ever. Groq is swapped for
  another provider only at deployment time; keep the LLM behind the `memory/llm.py` interface.
- **Slow weights = the hosted LLM, frozen.** Fast learning is a lightweight external PyTorch module (e.g. Hebbian /
  associative fast-weight matrix over embeddings, online update + decay + reset) that steers retrieval, gating and
  routing. No local LLM / adapter training — it must stay cheap enough to deploy on the cloud.
- **Procedural memory has two kinds, keep both:**
  1. assistant instructions ("answer code questions with examples");
  2. the user's problem-solving style (brute force vs DP, prefers examples, step-by-step…) — used to help the user
     the same way they think.
- **Episodic → semantic consolidation is in scope** (Stage 3): repeated episodes become a generalized fact, originals
  stay as evidence, uncertain generalizations never become confirmed facts.
- **Users:** one isolated store per user under `data/users/<id>/` (decision U1); `?user_id=` on every API call.
- **Storage:** SQLite is the source of truth; the vector index is rebuildable from it (`scripts/reindex.py`).
  Embeddings: local sentence-transformers `all-MiniLM-L6-v2`. Vector index: Qdrant embedded behind the
  `VectorIndex` protocol (`FakeIndex` for tests); FAISS may replace it — only the protocol implementation changes.
- **Goal:** a demo/prototype whose working is as polished as a final product. Zero paid infra apart from the LLM
  API during development.
- Deviations from the PDF are logged in `docs/decisions.md`.

## 4. Layout

```
miniproject/
  memory/                 new cognitive memory package (all new work goes here or in new sibling packages)
    config.py schemas.py  settings + Pydantic contracts (single source of truth for JSON schemas)
    store_sqlite.py       SQLite store (WAL, FTS5, outbox, receipts, retrieval_log)
    embedder.py vector_index.py llm.py
    write/                extractor → rules_check → normalizer → conflict_policy → writer → outbox_worker
    read/                 query_understanding → router → retrievers/ → fusion → composer
    attention/heuristic.py  Stage A scoring/selection/abstention
    service.py runtime.py web_adapter.py
  config/settings.yaml    every tunable (thresholds, weights, budgets)
  eval/                   scenario harness: scenarios/*.yaml, run_eval.py, checks.py, report.py, reports/
  tests/                  pytest (conftest ScriptedLLM + FakeIndex)
  scripts/                reindex.py, check_llm.py
  chat_app.py             web UI (port 8501); MEMORY_BACKEND=rag (default) | legacy
  rag_chat.py             CLI chat
  backups/                read-only DB backups — never modify
  *.py at top level       LEGACY bio-inspired code (memory_replay.py, memory_retention.py, …) — edit only when a
                          task requires it; otherwise read for ideas
```

## 5. How to run

```
pip install -r requirements.txt
python webapp/server.py                             # NEW web app (User + Research mode) → http://127.0.0.1:8000
MEMORY_DATA_DIR=data/demo python webapp/server.py   # same, on a separate store (real store untouched)
python chat_app.py                                  # legacy interim UI → http://127.0.0.1:8501
python rag_chat.py                                  # CLI
python -m pytest -q                                 # ~100 s, mostly the transformers import
python eval/run_eval.py --only t9_two_events        # one scenario, ~1 min; report in eval/reports/
python scripts/check_llm.py                         # check every pooled Groq key + model
python scripts/try_key_router.py                    # live: a few tiny calls, shows which key served each
python scripts/sleep.py                             # one consolidation ("sleep") cycle on the real store
python eval/run_eval.py --system A|B --no-judge     # baselines: plain LLM / conventional RAG
python eval/run_eval.py --ablate fast_weights,working  # ablations (see ABLATIONS in run_eval.py; also gate, decay, consolidation)
python eval/run_eval.py --strict-model --runs 3     # result runs: stop on quota, repeat for mean / range
python eval/run_eval.py --file eval/scenarios/lifecycle.yaml   # gate / decay / consolidation scenarios (virtual clock)
python eval/compare.py                              # complete runs grouped by system, model, scenarios, commit → comparison.md
python eval/learning_eval.py all                    # offline learning experiments (adaptation, interference, benchmark), ~1 min, no LLM
python eval/plots.py --learning                     # charts of the learning experiments
python eval/profile_offline.py                      # non-LLM time per stage, extraction-prefilter check (offline)
python scripts/train_representation.py --dry-run    # learned modules can be trained/measured by hand
```

## 6. Working rules for agents (from the user)

- **Short steps.** Keep each run under ~2 minutes. The sentence-transformers import alone costs ~90 s on this
  machine, and a full eval is 8–10 min of sequential Groq calls — run it in the background or use `--only`.
- **Report, don't loop.** After a run, summarise and stop; do not fix-and-rerun repeatedly without the user.
- **Don't code while the user is still explaining or answering questions.** Analyse first, then build.
- The user tests the web app themselves and pastes results back.
- Never print or commit `.env` / the API key. Legacy files, legacy DBs and `.env` may be changed **when the task
  genuinely requires it** — never change them opportunistically or "while you're there". `backups/` stays read-only.
- Every new component: tests first-class, a non-learned baseline for any learned part, events logged for the
  research dashboard, configurable via `config/settings.yaml`.
