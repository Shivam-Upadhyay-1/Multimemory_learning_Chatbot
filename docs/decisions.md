# Decisions and deviations from the PRD/TRD

| # | Decision | Why |
|---|---|---|
| D0 | **LLM = Grok API (xAI)**, not Ollama/qwen. OpenAI-compatible client; `LLM_PROVIDER=groq` also works. | Project direction change (2026-12-06). |
| D0b | **Embeddings = local sentence-transformers `all-MiniLM-L6-v2` (384-d)**, not nomic-embed-text via Ollama. | Ollama removed; the model was already cached locally, so it runs offline. Swappable via `embedding.model` + `scripts/reindex.py`. |
| D1 | Qdrant embedded (`data/qdrant`) behind `VectorIndex`; `FakeIndex` for tests. Contract tests run on both. | As PRD. |
| D2 | Facts and procedures supersede non-destructively; events never. | As PRD. |
| D3 | One record per type, linked (`derived_from`). | As PRD. |
| D6 | New store is a **separate DB file** (`data/rag_memory.db`), so legacy tables are never touched and names cannot clash. | Stronger form of D6. |
| V1 | Several points per memory (kind = content / cue / trigger / instruction) instead of named vectors. | A memory has up to 3 cues; a named vector holds one. Retrievers group by `memory_id`. |
| V2 | Procedural matching uses example-message cues + trigger keyword overlap, not only trigger-description similarity. | Measured: MiniLM gives 0.07 for "How do I reverse a list in Python code?" vs "the user asks a programming or code question". |
| V3 | Fact-key match feature: when the query names a subject, facts with a different key get relevance × 0.6. | Measured: cue "what is my favourite colour?" scores 0.50 against "What is my favourite movie?", leaking the wrong fact. |
| V4 | Added intent `general` (no personal reference) → retrieve but never emit NOT FOUND. | Otherwise every general-knowledge question got a NOT FOUND line. |
| V5 | Time resolution uses local timezone. | User is UTC+5:30; UTC turned "today" into yesterday's date. |

Thresholds in `config/settings.yaml` are first guesses for MiniLM, checked only against the scenario tests.
They still need calibration on a larger scenario set (T2.4 / T3.6).

Note on D0: the provider in use is **Groq** (`openai/gpt-oss-120b`), not xAI Grok.

---

# Deviations from the original concept (`MINIPROJECT _CONTEXT.txt`) — audit 2026-12-06

The table above compares against the PDF. This section compares against the user's original bio-inspired concept
(Module 01 Working Memory, Module 02 LTM TDD, TAS v0.1). Coverage percentages are estimates, not measurements.

**Bottom line:** only 2–3 deviations are forced by the machine (hosted LLM, external fast learning, small
embedder), and none blocks the idea. The real deviation is *build order*: the typed-RAG baseline (≈ Baseline B) was
polished before Stage 2 (working memory, gate, retention) and Stage 3 (fast weights, sleep, consolidation). Existing
code is reusable; the remaining work is additive.

## A. Forced by machine / cost limits

| # | Original idea | What we do | Reason | Impact on the idea |
|---|---|---|---|---|
| A1 | Local LLM (module table) | Groq API, hosted | Local LLM too heavy for this machine and for cloud deploy | Low — TAS asks for a replaceable LLM interface anyway; paid APIs remain a caveat at deployment |
| A2 | Fast learning may include a small trainable adapter | External PyTorch fast-weight matrix; LLM never trained | Hosted model can't be trained; local adapter too heavy | Medium — learning changes what the LLM sees and what the system decides, not the LLM itself. Hebbian/associative memory is an option the doc lists |
| A3 | Strong embeddings + fine-tuning (representation learning) | MiniLM 384-d; plan a small learned projection head on top instead of fine-tuning | CPU only; ~90 s import | Medium — weaker similarity forced workarounds (V2, V3) |
| A4 | PostgreSQL + pgvector (TAS) | SQLite + embedded Qdrant (FAISS-swappable) | Lightweight | Low — Module 02 itself chose SQLite + FAISS |
| A5 | Large-scale experiments (LongMemEval, many runs) | 13 small scenarios | Slow startup, Groq free-tier rate limits | Medium for research claims; fix by background / cloud runs |
| A6 | Neural classifiers / scorers | Must stay tiny, CPU-sized | CPU only | Low — doc asks for lightweight models |

## B. Not caused by the machine

### Memory half
| # | Original idea | Built | Gap |
|---|---|---|---|
| B1 | Working memory: active branch, token-capped inactive containers, checkpoints/summaries, branch reactivation, current task & goals | last 6 turns | **Large** — Module 01 essentially missing |
| B2 | Memory gate with 5 decisions + explanation (incl. keep only in working memory) | store / skip / ask | Medium |
| B3 | Hybrid multi-label classification (rules + small neural model) | LLM extracts one type per record, rules cross-check | Medium — relies on the LLM where a learned classifier was intended |
| B4 | Semantic as subject–predicate–object, validity window, evidence count | fact_key/value, valid_from, history, reinforcement | Small (mapping) |
| B5 | Procedural = assistant instructions **and** user's problem-solving style | instructions only | Medium |
| B6 | Typed relationships with strength + NetworkX graph, graph & entity signals in retrieval | basic untyped links, graph unused | Medium |
| B7 | Retention, decay, reinforcement | none | **Large** |
| B8 | `memory_events` log for every operation | retrieval traces only | Medium — dashboard depends on it |

### Learning half — ≈ 0% built
| # | Original idea | Built |
|---|---|---|
| B9 | Fast-weight / Hebbian learning | nothing |
| B10 | Sleep cycle: replay, cluster, dedupe, conflicts, decay, episodes → facts | nothing |
| B11 | Learning engine: representation / retention / retrieval learning, each vs baseline | nothing (PDF Stage B attention not built either) |
| B12 | Feedback changes future behaviour | feedback only recorded |

### Runtime, research, product
| # | Original idea | Built |
|---|---|---|
| B13 | Cognitive runtime decides when to store / learn / consolidate / decay / sleep | fixed per-message pipeline; regex intent classifier (not in the design) caused most patching |
| B14 | Baselines A/B/C, ablations, MLflow, standard metrics | eval harness with pass/fail checks only |
| B15 | FastAPI + React/Next.js; User Mode (inspect/correct/delete) + Research Mode dashboard | legacy `http.server` UI with feedback buttons; no dashboard |
| B16 | Users, consent, deletion controls | single user; forget by command only |

### Added beyond the concept (from the PDF)
Save receipts, `[S:12]` citation tags, NOT FOUND abstention, typed attention block / set-transformer plan. Compatible
with the concept (abstention matches "never invent an old conversation") but they took time from core features.

## Estimated coverage of the original idea
| Area | Covered |
|---|---|
| Long-term memory storage & retrieval (modules 2, 6) | ~60–65% |
| Working memory (1) | ~10% |
| Learning & adaptation (3) | 0% |
| Consolidation & replay (4) | 0% |
| Cognitive runtime (5) | ~25% |
| LLM integration (7) | ~90% |
| Research evaluation & dashboard (8) | ~15% |
| **Overall** | **~30%**, almost all in the memory half |

## Build decisions after the audit
| # | Decision | Why |
|---|---|---|
| R1 | Retention uses status `archived` (restorable, evidence kept) for the doc's "expired"; true deletion only via explicit forget (`tombstoned`). | Concept: "never silently erase"; avoids rebuilding the status CHECK constraint. |
| R2 | Retrieval counts as use: it resets the decay clock and grows stability ×1.15 (testing effect). | Concept §5.6: time since last access + frequency. |
| R3 | Durable semantic facts start with 30-day stability, procedures 60, episodes 7, temporary info 1. | Concept: old memories are not forgotten just for being old. Tunable in `settings.yaml`. |
| W1 | Working-memory topic routing is rules first (embedding similarity, keywords, entities, recency, container), with an LLM tie-break only when the rules would leave the current thread without strong evidence. | MiniLM scores same-task follow-ups with no shared words near 0 (calibration: 14/16 rule-only). Matches the concept's "rules for clear cases, learned/LLM for ambiguous ones". Costs one small call on topic switches only. |
| W2 | Branch-similarity also compares with the assistant's last reply in the thread. | A follow-up usually answers the reply; raised "how do classes work?" from 0.38 to 0.54. |
| G1 | Memory gate sits after the conflict policy: the policy decides the *relation* (new / reinforce / supersede / conflict), the gate decides *whether and where* to keep it (store / update / consolidate / working / discard). | Keeps the tested PRD invariants (events never merged, etc.) and adds the concept's gate on top. |
| G2 | Temporary information goes to working memory (a note on the active thread) instead of long-term memory, unless importance ≥ 0.7. | Concept: "a temporary question about today's weather may not need long-term storage"; "keep temporarily in working memory". |
| G3 | "Consider for semantic consolidation" = stored + `consolidation_candidate` flag (tentative facts, repeated events). | The sleep cycle (Stage 3) needs a queue; storing keeps the evidence. |
| C1 | The LLM extractor still writes the memory records; the hybrid classifier gives hints, cross-checks the types and logs its prediction. The extraction prefilter is off until measured. | Keeps quality while the classifier is young; its accuracy is measured from real use (`classified` events) before it is allowed to skip extraction. |
| C2 | The classifier learns from LLM extractions (silver labels) and retrains every 50 examples. | Concept: learned components improve from experience; the LLM acts as teacher. Gold labels from user feedback can be added with source `feedback`. |
| K1 | Procedural memory has `kind` = instruction (assistant behaviour) or skill (user's problem-solving style); they never supersede each other. | User decision: keep both. A skill seen once in action is kept but flagged for more evidence (concept: "only when there is sufficient evidence of an actual skill"). |
| C3 | A strongly firing classifier rule (≥ 0.6) sets its label even when the neural model disagrees; the model may still add labels. | Concept: rules handle clear cases, the model the ambiguous ones. Held-out exact match 17/24 → 20/24. |
| R4 | Typed relationships live in a new `memory_relationships` table; the older `memory_links` table stays as the write-path audit trail and every link is mirrored into it, typed. | Avoids rebuilding a CHECK-constrained table; the concept's relationship fields (type, strength, evidence) need their own columns. |
| R5 | Graph signals in retrieval are additive and conservative: only strong hits (threshold + 0.10) are expanded, by evidence edges only, max 3; an entity match adds +0.10. | Concept §8.1 signals 3–4; avoids flooding the context with loosely related memories. |
| S1 | Consolidation: the LLM *proposes* a generalisation from a cluster of experiences; rules *decide* (≥ 3 experiences from ≥ 2 sessions/days, confidence ≥ 0.6, fact value fully present in the evidence). An inference never overwrites something the user stated: equal → reinforce, different → new memory flagged + CONTRADICTS. | Concept: "uncertain conclusions must not become confirmed facts", "explicit user instructions take priority", "preserve the original experiences". |
| S2 | Sleep runs on the single background writer, triggered when idle (≥ 10 min), at most every 6 h, only with ≥ 3 new memories; also on demand (`/sleep`, `scripts/sleep.py`). | TAS §7.3: background, independent of response generation; "sleep" is an engineering analogy. |
| F1 | Fast weights = external PyTorch Hebbian association matrix over sentence embeddings (+ a 3×d type router); the hosted LLM and the embedder stay frozen (slow weights). | Machine/deploy constraint (A2); TAS §6.2 lists fast associative memory / fast-weight matrices. It is learning, not storage: no fact is written; behaviour (retrieval, routing, gating) changes with experience. |
| F2 | Learning signal = memories the answer actually cited (+) and explicit feedback (+ / − reversal, ×1.5). Full confidence after about two co-uses (conf_ref 1.0); boost α 0.5. | Fast adaptation from few examples, while one accidental citation cannot dominate. |

## Accuracy pass (2026-12-06)
Measured with MiniLM: question↔stored statement for true matches 0.13–0.70 (false matches up to 0.41) — no threshold separates them; question↔paraphrased question 0.47–0.83 vs unrelated ≤ 0.25. Fixes follow from that.
| # | Decision | Why / effect |
|---|---|---|
| X1 | Every memory carries up to 5 question-shaped cues (extractor v2.4 asks for varied wording; template cues for memories without any; LLM cues for consolidated facts; start-up backfill). | Match questions against questions. "where do I live?" → "lives in Pune" now found (was missed). |
| X2 | Fast weights use the delta rule (Widrow–Hoff / fast weight programmers) instead of plain Hebbian, with confidence calibrated to the embedder's noise floor (0.25 → 0, 0.55 → full). `rule: hebbian` kept for ablation. | Exact recall of learned keys, saturating updates, less interference; learning now transfers to paraphrases ("how's my thesis work coming along?" after learning "how is my project going?"); unrelated queries unaffected, recall@1 = 1.0. |
| X3 | Multi-part questions are decomposed ("my name, my job and where I live" → 3 sub-queries, each retrieved); the subject-mismatch penalty is lifted when a part names no subject. | Scenario t7 (name + job + city) missed the city: bundled-sentence embedding + penalty. |
| X4 | Classifier: LLM-written teacher data (216 examples, `scripts/generate_classifier_data.py`), question/request damping only for real questions or requests to the assistant. | Held-out exact 31/40 → 31/40 combined (old set 22→20, new set 10→11), per-label ~92%. Remaining errors are mostly label ambiguity (does an event also state a lasting fact?). Classifier is advisory; the extractor decides. |
| X5 | Eval checker accepts "I don't have a record of …" as abstention. | f1_forget answered correctly but the regex missed "a record". |
| L1 | Learned ranker = residual on relevance (before the threshold gate), not a replacement scorer; activated only on a held-out win over α = 0 with ≥ 30 answered traces. | PDF Stage B ("residual, α = 0 until it wins") + concept "each learned module evaluated against a non-learned baseline". It cannot be worse than the rules on the data it was judged on. |
| X6 | Subject clash: when the question names a subject and a stored fact's key shares its modifier but has a different head noun (`favorite_movie` asked, `favorite_color` stored), relevance ×0.3 (effectively excluded); other key mismatches keep ×0.6. | t4 regression: with 5 varied cues, a colour cue scored high enough against "favourite movie" to survive ×0.6. |
| X7 | Answer prompt: after an explicit "remember…" with a confirming receipt, the reply starts by confirming ("Saved: …"). | t2: the confirmation depended on model phrasing. |
| P1 | Forgetting purges every copy: the stating message and the reply after it are redacted in the transcript; their working-memory vectors, thread links, checkpoints and branch summaries are removed (rebuilt from the redacted text); notes, retrieval traces, event metadata, receipts and classifier examples containing the content are scrubbed; the forget receipt shown to the LLM withholds the content. | Found by eval f1: the memory row was gone but the old thread was resumed in a new session and the raw transcript still said "318". Concept §16: user control over deletion. |
| P2 | LLM client: a per-day quota 429 fails fast (no multi-minute retry loop); a stray-tool-call 400 (`tool_use_failed`, gpt-oss quirk) is retried. | A chat request hung ~18 min on the exhausted daily quota; t8 failed on a spurious tool call. |
| L2 | Representation learning = a low-rank residual *query* adapter over the frozen embedder (memory vectors and the index untouched), not a fine-tuned embedder or a symmetric projection head. Pairs: cues + cited answers + fast-weight probe (distillation, run before fast-weight sleep decay). Gated on held-out *memories* (MRR +0.02, recall@1 not lower). | MiniLM's weakness is asymmetric (question vs statement); a query-side map fixes exactly that, needs no re-indexing, stays cloud-light (~25k params) and is identity until it wins (non-learned baseline). |
| P3 | On a daily-quota 429 the client re-reads `.env`; a changed key is swapped in and the call retried once; otherwise a clear message asks for a fresh key. | User preference: keep gpt-oss-120b and supply a new key rather than fall back to a smaller model. |
| L3 | Retention learning = logistic regression on replayed history, residual on the rule score, not a replacement; label = used (cited / up / reinforced) within 7 days. Gate: temporal hold-out AUC +0.02, bootstrap-significant, false forgetting not higher; safeguards untouched. | Concept §7 "hybrid adaptive retention": rules are the safety net, learning adapts. Interpretable, ~20 weights, needs no GPU. Forgetting a needed memory is the costly error, so it is an explicit veto. |
| L4 | All learned modules must show a *significant* held-out gain (bootstrap over memories, 95 % lower bound > 0), not just a gain above a threshold. | A synthetic test with weak structure produced a 0.03 AUC "gain"; a fixed threshold alone could switch a model on by chance. |

| K2 | **LLM key router** (2026-12-08): every key in `.env` (`GROQ_API_KEY`, `GROQ_API_KEY_1…N`, `GROQ_API_KEYS=a,b`) forms a pool. Calls rotate strict round-robin — every LLM call (not just every message: one message makes several calls) goes to the next key, ordered by a call counter since a clock can tie (~15 ms ticks on Windows) — skipping keys that are busy or resting for that model, so the per-minute load (Groq free tier: RPM/TPM) is spread over all keys; a 429 rests that key *for that model* until the reset Groq names ("try again in 7m12s" / `retry-after`), and the call moves on to the next key at once. Keys of one Groq organisation (learned from the 429 body) rest together; 401 disables a key, 403 rests it for that model; `x-ratelimit-*` headers steer away from keys low on this minute's tokens. All resting: wait if the first frees within `pool_max_wait_s` (20 s), else `QuotaExhausted` with when the next key frees. `.env` hot-reloads (new keys join, known keys keep their state). Events `llm_key_rested` / `llm_key_disabled`; `/api/research/llm` shows per-key health by env-var name, never the key. Replaces P3's single-key swap and the global one-call-at-a-time lock (calls now run in parallel across keys). | Single key ran out of daily quota quickly. Groq limits are per organisation, so the pool only helps with keys from separate accounts. |
| K2a | **Measured 2026-12-16:** all 15 pooled keys are one Groq organisation → the pool gives no extra capacity; per org and model: 100 requests/day, 8,000 tokens/minute. `run_eval.py` waits out per-minute limits (≥ 70 s) so only a daily limit stops a run. | Phase 3 runs need ~210 gpt-oss-120b requests per full run. |
| K3 | **Token usage tracking** (2026-12-08): the router counts the provider's own `usage` (prompt / completion / hidden reasoning tokens) of every successful call — failed attempts cost nothing and are not counted — by model, purpose (answer, extraction, query_rewrite, topic_tiebreak, wm_summary, sleep, eval_judge, …; from the `chat_json` schema, plain chat = answer) and key. Persisted one row per call in `llm_usage` (migration 008, key by .env name only); `MemoryService.llm_usage(hours)` summarises it with the daily budget left = `llm.token_limits[model].per_day` × number of keys (assumes one account per key). Research tab: "LLM usage & key router" panel (`/api/research/llm`). Eval reports carry `tokens` per scenario (judge listed, excluded from the system's cost); `eval/compare.py` adds tokens / turn. | Real cost numbers for the paper (TAS cost metric) and to see whether the 15-key budget is enough, instead of estimates. |

## Phase 1 of the improvement plan (2026-12-16)
| # | Decision | Why |
|---|---|---|
| T1 | **Reply latency** (message in → answer ready) is the latency metric; whole-step time and the memory write are reported separately. Stages are timed in `RagRuntime`/`retrieve_context` and stored per message in `message_timings` (migration 009); the eval keeps `async_extraction: false` for determinism. | The reported 22.7 s was reply + write; the app writes after replying. Gate run: 1.5 s reply. |
| T2 | Every LLM call carries the message's trace id (`llm_usage.trace_id` = `retrieval_log.id`, thread-local in the pooled client, passed into the background writer) and its latency is summed per purpose. | Per-message cost and LLM time per stage without new instrumentation in each caller. |
| T3 | `compare.py` groups complete runs by (system, model, scenario set, git commit); `-dirty` marks uncommitted code; reports without a commit are "untracked". Mean and min–max over runs. Partial (`--only/--category/--file`) and incomplete (quota) runs are excluded. | Never average different code versions or models; criterion 8 (reproducible). |
| T4 | `--strict-model`: a quota-exhausted run stops and is marked `complete: false` instead of finishing with errors. There is no silent model fallback in the code; `meta.models_used` records every model that was called (answer + aux). | Earlier runs mixed 120b and 20b after the quota ran out. |
| T5 | Lifecycle ablations: `gate` = all gate thresholds and the write confidence floor 0 and no temporary → working-memory rule (secret refusal kept: safety, not gating); `decay` = archive threshold 0 + learned retention off; `consolidation` = new `consolidation.generalise: false` (no clustering / proposals / skill proficiency; dedupe, conflicts, replay, retention and learners still run). `consolidation.enabled` keeps its old meaning (automatic sleep). | TAS 10.3; `enabled` only gated the idle scheduler, so it could not serve as the ablation. |
| T6 | Virtual clock: scenario step `advance_days: N` calls `MemoryService.sleep(now = utcnow() + offset)`; memories keep their real timestamps and retention / consolidation compare against the virtual now. Experiments: `run_eval.py` writes one `eval_runs` row per run into the configured store; `/api/research/experiments` lists those plus older report files; runs are never started from the UI. | Decay and consolidation act over days and never happened inside an eval; L4. |

## Phase 2 of the improvement plan (2026-12-16) — offline learning experiments
| # | Decision | Why |
|---|---|---|
| E1 | Learning experiments run on the real write and read paths with a scripted extractor and no answer LLM (`eval/learning_eval.py`); the rank of a target is its position among the scored candidates of a real retrieval; "using" a memory = trace labelled used + `learn_from_use`, as the runtime does after a cited answer. | Free to repeat (no quota); measures the retrieval stage the learners act on. |
| E2 | The data is not edited until the baseline fails; instead every metric is reported on all queries and on the "hard" subset the rule baseline does not rank first. | Hand-picking wordings by the result would bias the comparison. |
| E3 | Benchmark usage traffic (target wordings 1–3 + one cue per distractor) is shuffled with a fixed seed. | The ranker validates on the newest traces; a sorted order made the held-out set all-trivial (found in the first run). |
| E4 | Interference is tested at two loads: the plan's 12 associations (too easy: both rules 1.0 → 1.0 on trained keys) and 48 associations, on trained and held-out wordings. Result: delta forgets MORE than Hebbian here (see tasks and plans → Phase 2, finding 1); X2's "less interference" is not supported on this data and is left for the user to decide. | A test where both conditions score 1.0 says nothing. |

## Phase 4 of the improvement plan (2026-12-16) — parts that need no quota
| # | Decision | Why |
|---|---|---|
| U1 | **Multi-user = one isolated store per user** (plan L5 option B): all paths under `<main store>/users/<id>/`, id `^[a-z0-9_-]{1,32}$`, default user = the main store; `?user_id=` on every endpoint; one engine, LLM client and chat lock per user; embedding model shared with a per-store cache (no user's text or vectors cached in another user's database). No authentication: it separates data for a demo, not for production. | Isolates the database, vector index and all four learners with little code; option C (user_id column) touches every query and one missed filter leaks data. |
| W1 | Rate-limit waiting is recorded per LLM call (`llm_usage.wait_ms`, migration 010; `rate_limit_wait_s` in eval metrics). | Live write times of 9–39 s were waiting for the 8k tokens/min limit, hidden in "non-LLM" time; non-LLM compute is 1–62 ms. |
| O1 | **Extraction prefilter on, scope "questions"**: the extraction call is skipped only when the message is a question (not a statement), not an explicit command, and the classifier finds nothing memorable. Measured on all 106 scenario turns: 17 % of extraction calls saved, 0 memorable statements lost with the fresh and the trained classifier. Scope "all" (also statements) was rejected: the trained classifier skipped "My sister's name is Meera.". Supersedes C1's "prefilter off until measured". Live before/after (6 scenarios): same answer checks (8/11), tokens −29 %. | Extraction is ~60 % of tokens and the binding limit is tokens/min and requests/day; losing a stated fact is the costly error, and facts are told as statements. |

## M1 — Manual-testing fixes (2026-12-06)
- **Key-name synonyms:** a fact-key "clash" (same modifier, different head: `favorite_movie` vs `favorite_color`)
  no longer fires when the heads name the same thing (`project_type` / `project_topic`, `city` / `hometown`, …) or
  when the stored wording almost restates the question (dense ≥ `read.key_clash_exempt_dense`, 0.85).
- **Focus:** for a single-subject question with a strong hit (≥ `focus_top` 0.80), facts/events more than
  `focus_margin` (0.35) weaker are dropped as off-topic. Enumeration and multi-part questions are exempt.
- **Short/long-term switches + clear:** `RagRuntime.process_message(short_term=, long_term=)`;
  `WorkingMemory.clear()` (event `wm_cleared`). The raw conversation log is kept as evidence for long-term memories.
- **Procedure updates:** a procedural record from a message that states a change ("update my workflow", "from now
  on", "instead", …) supersedes the closest existing procedure/skill (history kept) instead of reinforcing it.
- **Answer rules:** answer only what was asked; challenge false premises; ask on ambiguity; keep other people's
  facts apart; only recorded event details; newest instruction wins.
- **Quota:** `llm.reasoning_effort: low` (gpt-oss hidden reasoning tokens count against the daily quota) and
  `llm.aux_model: openai/gpt-oss-20b` for helper calls (query rewrite, topic tie-break, summaries, sleep) — Groq
  quotas are per model, so these no longer spend the answer model's budget. Extraction stays on the main model.
