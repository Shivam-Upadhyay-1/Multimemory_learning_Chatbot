# Tasks and plans

Status as of 2026-12-16. Read `AGENTS.md` first. Follows the user's 6-stage roadmap:
1 Architecture & experimental design → 2 Core cognitive engine → 3 Learning & consolidation →
4 Scientific evaluation → 5 Chatbot & research dashboard → 6 Final validation & paper.

Legend: ✅ done · ⚠️ partial · ⬜ not started

---

## Improvement plan (2026-12-16) — "Miniproject limitations and improvement plan" (user's PDF, L1–L6)
Six gaps against TAS v0.1: L1 no Baseline B / not reproducible (critical), L2 ablations missing and never run, L3 no
measured proof the learning half helps (critical), L4 `/research/experiments` missing, L5 single-user, L6 latency
measured wrongly. Order: Phase 1 code (no quota) → Phase 2 offline learning experiments → Phase 3 quota runs →
Phase 4 optimise + write-up. Branch `phase1-measurement` (not merged yet).

### Phase 1 — measurement and tooling ✅ (2026-12-16, decisions T1–T6 in docs/decisions.md)
- ✅ **L6 latency split:** `RagRuntime.process_message` times stages (working_memory, sync_write, retrieval + its parts,
  answer, post); `reply_s` stops before the memory write. Stored per message in `message_timings` (migration 009:
  reply_ms, write_ms, stages); background write time filled in when it finishes. Every LLM call tagged with the
  message's trace id (`llm_usage.trace_id` = `retrieval_log.id`) and its latency summed per purpose. Eval steps carry
  `reply_latency_s` / `write_latency_s` next to the whole-step `latency_s`; metrics report reply latency as the
  latency metric, plus step latency, write latency and LLM ms per purpose. Server: no in-memory `_latency` list any
  more; `/api/research/metrics` and `/api/research/llm` (`timings_24h`) read the table; Research → "Where the time goes".
- ✅ **L1 tooling:** `run_eval.py --strict-model` stops and marks the run incomplete when the model's quota is exhausted;
  reports carry `meta.id / complete / strict / partial / models_used / ablations / git_sha` (`-dirty` for uncommitted
  code). `compare.py` groups complete runs by system, model, scenario set and code version, mean and min–max over runs
  (`build_comparison()` shared with the server). Old reports have no git sha → group "untracked".
- ✅ **L2 switches + virtual clock:** ablations `gate` (store everything; secrets still refused), `decay` (never archive,
  learned retention off), `consolidation` (`consolidation.generalise: false` skips episodes → facts / skills; replay,
  dedupe, retention, learners still run). Scenario step `advance_days: N` runs a sleep cycle at a virtual time N days on.
  New `eval/scenarios/lifecycle.yaml` (4 scenarios: gate noise, decay footprint, habit consolidation, too-few repeats);
  store checks gained `count_min / count_max / inferred / evidence_min`. Note: the default scenario set is now 29
  (13 core + 12 synthetic + 4 lifecycle).
- ✅ **L4 experiments:** `run_eval.py` writes one `eval_runs` row per run into the store (config + metrics JSON);
  `GET /api/research/experiments` (eval_runs + older report files), `/experiments/compare`, `/experiments/{run_id}`
  (404 for unknown / malformed ids); Research → Experiments card (comparison table + sortable runs table).
- ✅ Tests: 213 pass (`tests/test_phase1_eval.py` 10, `tests/test_webapp.py` +2).
- ✅ Gate run `--only t9_two_events --strict-model` (report 20261216_151056, gpt-oss-120b): reply latency 1.50 s mean /
  1.99 s p90 (the old 22.7 s figure was reply + write), 2,384 tokens per turn. The scenario itself FAILED (only 1 of 2
  events stored, so "recall both" abstained) — an accuracy finding for Phase 3, not a tooling problem.
- Seen for L6 step 7: after the question turn the eval's write took 12.2 s while LLM extraction was 2.8 s in total —
  most of that write time is non-LLM; profile before optimising.

### Phase 2 — offline learning experiments ✅ (2026-12-16, decisions E1–E4; Phase 1 committed as c1d367d)
- ✅ `eval/learning_eval.py` (`baseline | adaptation | interference | benchmark | all`): drives `MemoryService`
  directly, no answer LLM, no Groq calls. Data `eval/scenarios/learning/adaptation.yaml`: 24 distractors + 16 target
  memories, each with 5 INDIRECT wordings ("the doctor wants to prescribe amoxicillin, is that okay for me?" →
  penicillin allergy), written through the real write path by a scripted extractor. Rank = position among the
  scored candidates of a real retrieval. Metrics on all queries and on the "hard" subset the rules miss (rank ≠ 1).
  Report `eval/reports/learning_20261216_152526.json`. 5 tests in `tests/test_learning_eval.py`; 218 tests pass.
- Results (MiniLM, 16 targets, deterministic, one run):
  | experiment | result |
  |---|---|
  | baseline (rules) | recall@1 0.48, recall@5 0.84, MRR 0.62 over 80 wordings; 52 % not ranked first |
  | adaptation, fast weights on vs off | hard subset recall@1: rep 1 0 / 0, rep 2 0 / 0, rep 3 0.70 / 0, rep 4 0.38 / 0, rep 5 0.70 / 0; first wording asked again at the end 1.00 / 0. In context at rep 2: 0.94 vs 0.56. Learning transfers to NEW wordings after about two uses |
  | benchmark, 32 held-out wordings | rules recall@1 0.44, MRR 0.57, in context 0.38 → + fast weights 0.63, 0.70, 0.72; hard subset (18) recall@1 0 → 0.39. Ranker and representation adapter stayed OFF (gate: no held-out gain — ranker val F1 0.963 = 0.963; adapter held-out MRR 0.876 → 0.878, gain 0.0016 < 0.02), so +ranker / +representation = rules and +all = +fast weights |
  | interference, light (12 assoc.) | trained set 1 kept 1.0 → 1.0 for both rules; held-out wordings 0.63 → 0.46 (delta), 0.67 → 0.54 (Hebbian) |
  | interference, heavy (48 assoc.) | set 1 trained 1.0 → 0.75 (delta) vs 1.0 → 0.92 (Hebbian); held-out 0.75 → 0.38 vs 0.88 → 0.50; probe recall@1 0.875 vs 0.94 |
- ⚠️ Findings to decide on (not changed in code):
  1. **Delta rule forgets more than Hebbian here** — contradicts decision X2 ("less interference"). Likely cause:
     MiniLM question embeddings are highly correlated, so each delta update (η 0.7) overwrites neighbouring keys,
     while Hebbian + norm clipping only rescales. Options: lower `fast_weights.lr` for delta, orthogonalise keys,
     or switch the default to Hebbian — measure with `learning_eval.py interference` / `adaptation --rule hebbian`.
  2. Slight cross-target interference: before a target was ever used, its first wording ranked first 0.44 with
     fast weights vs 0.50 without (1 of 16 targets displaced by other targets' associations).
  3. The ranker's labels are largely its own selections ("shown, not cited" = 0.3), so the rule baseline already
     scores F1 ≈ 0.96 on them — it can hardly ever win. Real gains need outcome labels (feedback, L3 usage store).
  4. Limits: 16 targets, wordings written by the developer, one embedder, one deterministic run.
- ⬜ Not in Phase 2 (plan): L3 steps 5–6 (usage store on gpt-oss-20b, learner gate table from real traffic) → Phase 3;
  step 8 plots of the adaptation curve / benchmark.

### Phase 3 — quota runs ⛔ BLOCKED on LLM quota (2026-12-16; Phase 2 committed as 4e9e4cb)
- **All 15 Groq keys belong to ONE organisation** (`org_01kaw9x…`, measured: `x-ratelimit-remaining-*` falls key by
  key; every 429 names the same org). Limits per org and model: **100 requests / day** and **8,000 tokens / minute**
  (`x-ratelimit-limit-requests: 100`, reset ≈ 8 h). The key pool therefore adds no capacity — this answers the
  plan's open question.
- A full run of the 29 scenarios is 106 turns ≈ 210+ gpt-oss-120b requests (extraction + answer per turn), so not
  even ONE full system-C run fits in a day; the planned 16 runs would take about a month.
- Live check run of `lifecycle.yaml` (report 20261216_153209, INCOMPLETE): all keys hit the per-minute limit after
  ~42k tokens in 195 s; 3,026 tokens per turn; reply latency 7.8 s mean / 20.7 s p90 — inflated by rate-limit waits.
- Fixed: `run_eval.py` now waits out per-minute limits (pool wait ≥ 70 s) instead of failing; only a daily limit ends
  a run. Note: when limits bind, reply latency includes the waiting.
- Built, not run: `scripts/build_usage_store.py` (L3 steps 5–6: replay scenarios + LLM-generated conversations on
  gpt-oss-20b with simulated feedback, sleep at +1/+3/+7 virtual days, train the three gated learners →
  `eval/reports/learners_<ts>.json`); 2 tests in `tests/test_usage_store.py`. Also needs quota (20b: 100 req/day).
- Run chain ready (sequential, stops on the first incomplete run): B ×3, C ×3, A ×3, then ablations gate, decay,
  consolidation, fast_weights, working, episodic, semantic — all `--no-judge --strict-model`.
- **Decision needed from the user:** more capacity (keys from separate Groq accounts — check Groq's terms first —
  or a paid Groq tier), or a reduced Phase 3 that fits 100 requests/day (e.g. core.yaml only, 1 run per system,
  spread over days).

### Phase 4 — the parts that do not need Phase 3 ✅ (2026-12-16; Phase 3 tooling committed as abbe70c)
- ✅ **L5 multi-user, option B** (decision U1): `memory/config.py` `settings_for_user()` puts every path (db, vectors,
  logs, all learned models) under `<main store>/users/<user_id>/` (id must match `^[a-z0-9_-]{1,32}$`); the default
  user is the main store. Server: `?user_id=` on every endpoint (middleware, 400 for invalid ids), one engine per user
  created on first use (own LLM accounting; embedding model shared, per-store embedding cache), a chat lock per user
  (users no longer queue behind each other), `GET /api/users`; each engine runs its own idle sleep scheduler.
  Experiments always read the main store. UI: user picker in the header (remembered in localStorage).
  Tests: isolation (not visible / not forgettable / not correctable across users), invalid ids refused, paths.
- ✅ **L6 step 7, offline** (decisions W1, O1): `eval/profile_offline.py` → `eval/reports/profile_20261216_154827.json`.
  Without LLM time a reply takes 31–62 ms and a memory write 1–22 ms — the memory system is not the bottleneck; live
  slowness is LLM time plus rate-limit waiting (live runs: the extraction call is 57–60 % of all tokens). Now
  recorded: `llm_usage.wait_ms` (migration 010) and `rate_limit_wait_s` in eval metrics. Optimisation applied: the
  extraction prefilter is ON with `classifier.prefilter_scope: questions` — skips the extraction call for questions
  the classifier finds nothing memorable in: 18/106 scenario turns (17 %), 0 memorable statements lost with both the
  fresh and the trained classifier. Scope "all" was rejected: the trained classifier skipped "My sister's name is
  Meera.". **Live before/after** (6 scenarios, 13 turns, gpt-oss-120b, reports 20261216_165024 = off,
  20261216_164543 = on): answer checks 8/11 in both (the same checks), tokens 52,142 → 36,800 (3,067 → 2,165 per
  turn, −29 %), reply latency 9.80 → 8.25 s mean (16.78 → 13.84 s p90; rate-limit waits included).
- ✅ **L3 step 8:** `python eval/plots.py --learning` → `eval/reports/learning.html` (adaptation curve, benchmark,
  interference).
- ✅ **Write-up drafts** in `docs/report/`: learning results (complete for Phase 2), limitations, related work
  (references to verify). The A/B/C results chapter waits for Phase 3.
- Tests: 223 pass.
- ⚠️ Seen in both runs (not caused by the prefilter, to investigate): general-knowledge questions answered with "no
  record" (s11 boiling point, w1 capital of Australia), and instructions shown in the context for off-topic
  questions (p1, s12: "INSTRUCTIONS TO FOLLOW" for "suggest a name for my puppy").
- ⬜ Left for Phase 3 (quota): the full A/B/C and ablation runs, the usage store and learner gate table from real
  traffic, the comparison chapter.

## Done so far (work log)

### Typed memory RAG (PDF Phases 0–3) — becomes Baseline B / the base of System C
- ✅ Legacy DBs backed up read-only to `backups/`; legacy schema dumped to `docs/legacy_schema.sql`.
- ✅ SQLite schema `memory/migrations/001_init.sql`: memories, episodic/semantic/procedural details, cues,
  memory_links, memory_evidence, fact_key_registry, FTS5, outbox, write_receipts, retrieval_log, feedback,
  embed_cache, attention_models, eval_runs.
- ✅ Write path W1–W11 (`memory/write/`): LLM structured extraction (Pydantic JSON schema) → rule cross-check
  (commands: remember / instruction / forget / correction; secrets) → normalisation (relative time → ISO, fact_key
  canonicalisation) → neighbours → conflict policy (episodic never merged; semantic reinforce / supersede with
  history; "considering" never supersedes a decision; procedural supersede only when explicit) → commit → outbox
  indexing with read-back → save receipt.
- ✅ Read path R1–R11 (`memory/read/`, `memory/attention/heuristic.py`): tier-1 regex intent + tier-2 LLM plan,
  intent router with per-type budgets, typed retrievers (dense content + cue vectors, FTS5, RRF), heuristic attention
  (relevance, type prior, recency, salience, confidence, MMR, set coverage for "both/all"), abstention with NOT FOUND,
  composer with typed sections and `[S:12]` citation tags, retrieval trace, mark-used.
- ✅ Groq LLM client with json_schema mode, retries, validation feedback (`memory/llm.py`).
- ✅ Web UI wired to the new backend (`chat_app.py`, `memory/web_adapter.py`): attention scores, cited flags, save
  receipt, feedback buttons (confirm / irrelevant / forget / correct). CLI `rag_chat.py`.
- ✅ 41 pytest tests pass.
- ✅ Eval harness (`eval/`): YAML scenarios, deterministic checks + LLM judge, HTML/JSON reports.
  Last run: **9/13 pass** (`eval/reports/20261206_022005.html`).

### Open bugs in the base (small, fix opportunistically)
- ✅ (fixed, accuracy pass) t1_followup — follow-up answer misses "kyoto/sister" (working memory is just last 6 turns).
- ✅ (fixed) t2_reference_code — save-claim check not detected (probably checker regex).
- ✅ (fixed: query decomposition) t7_multiple_facts — "Pune" missing when recalling three facts.
- ✅ (fixed: question cues) r1_paraphrase — "How did my talk go?" → tier-1 tags it fact_lookup with key hint "talk" → spurious NOT FOUND
  despite a stored event. Root cause: brittle regex intent classifier.

---

## Accuracy pass (2026-12-06) — see docs/decisions.md X1–X5
- ✅ Question-shaped cues for every memory (up to 5; extractor v2.4, templates, consolidation cues, backfill).
- ✅ Fast weights: delta rule + noise-floor-calibrated confidence (paraphrase transfer, recall@1 1.0).
- ✅ Query decomposition for multi-part questions; subject-mismatch penalty lifted for subject-less parts.
- ✅ Classifier teacher data (216 LLM-labelled examples) + stricter question damping.
- ✅ Eval checker abstention fix. Answer-level eval before this pass: 11/13 (t7, f1 failing).
- ✅ Subject-clash exclusion (favourite movie ≠ favourite colour), explicit save/forget confirmations, forget purges
  transcript + working memory + logs (privacy bug found by f1), fail-fast on daily LLM quota, retry stray tool calls.
- Result: all 13 scenarios pass — t1, t3, t5, t6 on gpt-oss-120b; t2, t4, t7, t8, t9, p1, f1, r1, w1 on gpt-oss-20b
  after the 120b daily quota (200k tokens) ran out. A single clean full run on 120b is still to do after the reset.
  148 unit/integration tests pass. Reports: eval/reports/20261206_144223.html, 20261206_144743.html.

## LLM key router (2026-12-08) — decision K2
- ✅ `memory/llm.py`: `KeyPool` + `PooledLLMClient` (alias `GrokClient`) route every call over all keys in `.env`
  (`GROQ_API_KEY_1` … `GROQ_API_KEY_15`); rate-limited keys rest per model until their reset, same-account keys rest
  together, invalid keys are dropped, `.env` hot-reloads. `scripts/check_llm.py` checks each key. Events
  `llm_key_rested` / `llm_key_disabled`; `GET /api/research/llm` (per-key health). Strict per-call round-robin
  (counter, not clock). 16 tests in
  `tests/test_llm_key_swap.py`. Not yet: a Research-tab panel for `/api/research/llm`.

## LLM token usage tracking (2026-12-08) — decision K3
- ✅ Every call's provider-reported tokens counted by model / purpose / key (`memory/llm.py` UsageMeter), persisted in
  `llm_usage` (migration 008), Research panel "LLM usage & key router" (24 h use vs daily budget, per purpose, per
  key with status), eval reports + `compare.py` tokens / turn, `try_key_router.py` prints tokens per call.
  `llm.token_limits` in settings (120b: 200k/day, 8k/min per account; fill 20b from the Groq console).
  7 tests in `tests/test_llm_usage.py`.

## Stage 1 — Architecture & experimental design
- ✅ Concept docs collected (`MINIPROJECT _CONTEXT.txt`, PDF); decisions recorded in `AGENTS.md` §3.
- ✅ Module → hypothesis → metric → baseline → how to run: `docs/experiments.md`.
- ✅ Synthetic dataset (`eval/scenarios/synthetic.yaml`, 12 scenarios): preferences, facts, corrections, changing info, repeated info, irrelevant info,
  long conversations, contradictions, temporal events, topic switches/returns, problem-solving style examples.

| Component | Hypothesis | Metric | Baseline |
|---|---|---|---|
| Working memory branches/containers | better recall when returning to old topics in long chats | branch association & reactivation accuracy, info loss, tokens | sliding window; summary-only |
| Memory gate | fewer useless memories without losing important ones | false-memory rate, precision/recall of stored items | store-everything; rules-only |
| Retention / decay | smaller store, same recall | memory footprint, recall after N sessions, forgetting rate | no decay |
| Consolidation & replay | episodes → correct facts, fewer contradictions | consolidation accuracy, contradiction rate, unsupported-generalisation rate | no consolidation |
| Fast weights | faster adaptation without interference | adaptation speed, interference on old tasks | fast weights off |
| Retrieval learning | better ranking | nDCG / precision@k | fixed-weight heuristic (Stage A) |
| Full system C | better than A and B | LongMemEval-style recall, consistency, latency, cost | A: plain LLM, B: conventional RAG |

## Stage 2 — Core cognitive engine (fill the gaps)
- ✅ **Working memory (Module 01)** — `memory/working/` (engine.py, text.py), migration `003_working_memory.sql`,
  `working:` block in settings, wired into `RagRuntime.process_message`. Session memory stays the raw `turns` table.
  Per user message: continue the active branch (similarity or short follow-up) → else hybrid-search older branches
  (semantic incl. checkpoint vectors, keyword, entity, temporal, container relevance) and reactivate the best (an
  explicit "let's continue…" lowers the bar) → else new branch placed in related / least-filled / new container.
  Many-to-many turn↔branch association. Containers freeze at token capacity and get a summary. Checkpoints:
  segment (older part of a long active branch), branch (on park), container (on freeze); each keeps original turn
  ids; LLM summary with extractive fallback; LLM also fills title / current task / goals / decisions. Context sent to
  the LLM = active-branch recent turns + session tail + WORKING MEMORY block (thread, task, goals, earlier-thread
  checkpoints, recall from top-3 containers: summary first, original messages when the summary match is weak,
  explicit "not found" note). Maintenance runs on the background writer after each reply. Events: wm_branch_created /
  parked / reactivated, wm_container_created / frozen, wm_checkpoint_created. 17 tests in `tests/test_working_memory.py`.
  **LLM tie-break** (`TopicRoute`): when the rules would leave the current thread without strong evidence (a new
  branch, or a resume less than `tiebreak_margin` above the bar), one small LLM call decides continue / resume <id> /
  new; unknown ids are rejected; failures keep the rule decision; logged as `wm_route_tiebreak`. Rule-only routing
  scored 14/16 on the calibration conversation with MiniLM; with the Groq tie-break 16/16 (rule-only missed follow-ups with no shared words, e.g.
  "validation accuracy stuck at 60%" after "training on CIFAR-10"). Switch off with `working.llm_tiebreak: false`.
  Not done yet: session-level checkpoints, UI view of branches (Stage 5), threshold calibration on more data.
- ✅ **Memory gate** — `memory/write/memory_gate.py`, migration `004_memory_gate.sql`, `gate:` block in settings,
  runs in `Writer.write_turn` after the conflict policy. Decisions: store (event → "stored as an episode") / update
  (reinforce, supersede, conflict) / consolidate (stored + `consolidation_candidate=1`: tentative facts, events
  repeated ≥ 2 times) / working (kept as a note on the active thread, shown in the WORKING MEMORY block, not saved
  long-term) / discard. Each has a confidence and an explanation. Factors: importance, relevance (to the active
  thread), novelty (vs same-type memories), repetition (similar earlier user messages), confidence, temporal
  (durable/temporary), usefulness. Rule order: replay/secret → explicit → updates → temporary → score (store ≥ 0.45,
  discard < 0.25) → consolidation candidates. Temporary info goes to working memory unless importance ≥ 0.7 (then
  stored with 1-day stability). Every verdict logged as `gate_decision` with its factor vector (training data for
  the learned gate; `learned_model` hook in place). Receipt items carry the verdict (`working-only` state added).
  10 tests in `tests/test_memory_gate.py`. Not yet: thresholds calibrated on real conversations.
- ✅ **Multi-label classification** — `memory/classify/` (classifier.py, seed.py), `classifier:` settings. Rules
  (interpretable cues) + a small PyTorch MLP over sentence embeddings (sigmoid per label), blended (rule weight 0.4
  when a rule fires). Output: labels + confidence per label. Used as: hints in the extraction prompt, a cross-check
  (record type the classifier gives < 0.15 → confidence ×0.8 + review note), optional prefilter that skips the
  extraction call for messages with nothing memorable (`prefilter: false` until evaluated). Learns continuously:
  every extraction adds a silver example (`classifier_examples`), retrain every 50; `classified` events log
  predicted vs extracted labels (classification-accuracy metric). Model saved per embedder under `data/models/`.
  Held-out check (24 unseen sentences, MiniLM): rules-only 15/24, model-only 16/24, hybrid 17/24 → 20/24 after the
  strong-rule fix (a rule ≥ `strong_rule` 0.6 sets its label; the model can add labels but not veto it); per-label
  68/72; all 8 non-memorable questions correct. Remaining misses are extra/missing *semantic* labels.
- ✅ **Procedural kind 2 — user problem-solving style** — migration `005_skills_classifier.sql`
  (`procedural_details.kind` instruction|skill, skill_name, evidence_type stated|demonstrated, evidence_count,
  proficiency_estimate, last_practiced). Extractor prompt v2.2 knows both kinds and multi-label records. Policy:
  same approach again → reinforce (+evidence, demonstrated upgrades last_practiced); a different approach for the
  same kind of task → kept alongside (related), never a conflict; skills and instructions never supersede each
  other. Gate: demonstrated once → consolidate ("needs more evidence"). Context: own section "USER'S
  PROBLEM-SOLVING STYLE" + answer-prompt rule 7 (shape the answer the way the user works). 11 tests in
  `tests/test_classifier_skills.py`. Not yet: proficiency_estimate is never computed (needs consolidation).
- ✅ **Semantic as subject–predicate–object** — `semantic_details.subject` (default 'user'; extractor v2.3 fills it
  for facts about other things) + SQL view `semantic_triples` (subject, predicate=fact_key, object=value,
  validity_start/end, evidence_count = 1 + reinforcements).
- ✅ **Typed relationships + graph** — `memory/graph/` (types.py, engine.py), migration `006_relationships.sql`,
  `graph:` settings. `memory_relationships` stores each edge once with type, strength and an evidence list; seeing it
  again adds evidence and strengthens it. Types: EXPERIENCE_SUPPORTS_FACT, EXPERIENCE_DEMONSTRATES_SKILL,
  SKILL_USED_IN_EXPERIENCE, FACT_RELATES_TO_FACT, MEMORY_UPDATES_MEMORY, RELATED_EXPERIENCE, CONTRADICTS,
  SHARES_ENTITY (+ generic DERIVED_FROM / RELATED), each validated against source/target memory types. Every
  write-path link (`memory_links`, kept as audit trail) is mirrored typed; old links backfilled by the migration.
  `memory_entities` indexes named things per memory (backfilled at start-up); SHARES_ENTITY edges skip entities
  used by > 25 memories. Retrieval: entity boost (+0.10) and entity-only hits; evidence edges followed from strong
  hits (a fact pulls in its supporting experience, a skill its demonstrations), also lifting weakly found
  candidates; trace in `retrieval_log.router.graph`. Engine: create / update / validate_relationship,
  find_related_memories (BFS), to_networkx(include_entities), summary. 13 tests in `tests/test_relationships.py`.
  Not yet: graph shown in a UI (Stage 5); relationship strengths are not learned.
- ✅ **Retention, decay, reinforcement (B7)** — `memory/lifecycle/retention.py`, migration `002_events_retention.sql`,
  `retention:` block in settings. strength = exp(-Δt / S); S grows ×1.5 per reinforcement and ×1.15 per retrieval;
  rule score = weighted strength / importance / usefulness / repetition / confidence; archive below 0.25 (restorable,
  evidence kept). Safeguards: pinned (explicit) never decays away, importance ≥ 0.7 protected, nothing < 1 day old
  archived, old-but-useful kept. Extractor now outputs importance + durability; rule `looks_temporary` backs it up
  (temporary info: stability 1 day). `predict_memory_utility` hook is the slot for learned retention (Stage 3).
  Run: `MemoryService.run_retention(dry_run=False)`; `retention.restore(id)`. 12 tests in `tests/test_retention.py`.
  Not yet scheduled automatically — the sleep worker (Stage 3) will call it; no UI yet.
- ✅ **memory_events log (B8)** — created / superseded / reinforced / retrieved (with trace id) / decayed / archived /
  restored / feedback / forgotten / retention_pass. `store.events()` / `MemoryService.events()`.
  Still to log as they get built: gate decisions, consolidation, fast-weight updates, branch switches.
- ✅ (resolved by question cues + decomposition; regex kept with tier-2 LLM fallback) Replace brittle regex intent where it hurts (r1) — e.g. embedding-based intent classifier with rules as fallback.

## Stage 3 — Learning & consolidation
- ✅ **Fast-weight module** — `memory/learning/fast_weights.py`, migration `007_fast_weights.sql`
  (`fast_learning_states`), `fast_weights:` settings. W ∈ R^{d×d} (query embedding → embedding of the memory that
  helped) + type router R ∈ R^{3×d}; Hebbian update W ← λW + η·s·(v kᵀ) on every memory cited in an answer
  (`RagRuntime` → `MemoryService.learn_from_use`) and on feedback (up = +, wrong/irrelevant = − reversal, ×1.5);
  norm clipped, per-update decay, sleep decay ×0.7 (learner hook), reset, persisted to `data/models/fast_weights.pt`,
  snapshots in `fast_learning_states`, `fast_weight_update` events. Read: association = cos(Wq, m)·confidence.
  Steers: retrieval relevance (+0.5·(assoc − 0.1)), routing budgets (×(1 + 0.3·affinity), renormalised), gate
  novelty (×(1 − 0.5·familiarity), logged as factor). Interference = recall@1 on recent associations.
  Ablation: `fast_weights.enabled: false`. 12 tests in `tests/test_fast_weights.py` (incl. on vs off).
  MiniLM check: "how is my project going?" finds nothing before; after 2 cited uses it retrieves the research fact
  (ablation: still nothing); unrelated queries unchanged; recall@1 = 1.0 over 6 associations. Limit: no transfer to a
  paraphrase ("how's my thesis work coming along?") — fast weights are query-specific until a slow learner
  generalises them. Also seen: "where do I live?" misses "lives in Pune" with or without fast weights (MiniLM).
- ✅ **Sleep / consolidation cycle** — `memory/lifecycle/consolidation.py`, `consolidation:` settings,
  `MemoryService.sleep()` / `sleep_due()`, idle scheduler thread (idle ≥ 10 min, ≥ 6 h since last sleep, ≥ 3 new
  memories), `/sleep` in `rag_chat.py`, `scripts/sleep.py [--check]`. Steps: replay selection (importance, novelty vs
  semantic knowledge, recency, unresolved contradictions, under-represented, consolidation candidates; budget 60) →
  duplicate facts under different keys archived (restorable; experiences never merged) → conflicts reported →
  important / used replayed memories strengthened (stability ×1.2, `replayed` events) → similar experiences
  clustered → LLM proposes a fact or skill per cluster → rules validate (≥ 3 experiences, ≥ 2 independent contexts,
  confidence ≥ 0.6, value grounded in the evidence, never overwrites a stated fact: reinforces it if equal, flags a
  CONTRADICTS + review if different) → apply (new inferred memory with `validated_inference` evidence and
  EXPERIENCE_SUPPORTS_FACT / _DEMONSTRATES_SKILL edges; episodes kept, marked consolidated) → skill evidence →
  proficiency_estimate → retention / decay pass → learners. Events: sleep_started, replayed, consolidated,
  consolidation_rejected, sleep_cycle. 12 tests in `tests/test_sleep.py`.
- ⚠️ **Replay trains the learning models:** `consolidation.learners` — the classifier retrains on new examples and the
  fast trace fades after consolidation. Distilling fast weights into a slow learned scorer comes with retrieval
  learning (next).
- ✅ **Retrieval learning** — `memory/learning/ranker.py`, `ranker:` settings, `scripts/train_ranker.py`, sleep
  learner. Every retrieval logs a feature vector per candidate (relevance, dense, lexical, salience, confidence,
  recency, type, key match, which signals found it). Labels from outcomes: cited / thumbs-up 1, wrong / irrelevant 0
  (strong), shown-not-cited 0.3, not shown 0 (weak). Small MLP → Δ ∈ [−1, 1]; relevance += α·Δ before selection.
  α chosen on the newest 20 % of traces by selection F1; switched on only if it beats α = 0 (the rules) by ≥ 0.02
  with ≥ 30 answered traces; versions in `attention_models`. 5 tests in `tests/test_ranker.py`. Needs real usage data
  to switch on — until then retrieval is exactly the rule baseline.
- ✅ **Representation learning** (`memory/learning/representation.py`): low-rank query adapter
  q' = normalize(q + U Vᵀ q) over the frozen MiniLM (≈25k parameters, U = 0 → exactly the base). Trained with
  InfoNCE over the whole memory bank on (question → memory) pairs from stored cues, cited answers (thumbs-up
  weighted, wrong/irrelevant excluded) and the fast-weight probe — the sleep learner runs *before* fast-weight decay,
  so fast associations are distilled into slow weights. Memories are split by id; switched on only if held-out MRR
  improves ≥ 0.02 without losing recall@1 (β chosen there). Re-scores candidates (±0.15 cap). Script:
  `scripts/train_representation.py [--dry-run]`. 8 tests. The real store is empty today, so it is off until real
  chats build up memories.
- ✅ Groq daily limit: clear error in the chat; a fresh key put in `.env` is picked up on the next message (no restart).
- ✅ **Retention learning** (`memory/learning/retention_model.py`): P(memory is cited / thumbs-up / repeated within
  7 days), learned from history replayed out of `memory_events` + `retrieval_log` on a daily grid (features as of
  each moment: rule score + parts, age, time since use, retrieved / cited / reinforced counts, feedback, type…).
  L2 logistic regression (numpy, 18 weights). Enters as a residual: score' = rule + γ·(p − base rate). Temporal
  hold-out (latest 30 % of snapshots): switched on only if AUC beats the rule score by ≥ 0.02, the gain is
  significant (bootstrap over memories, 95 % lower bound > 0) and false forgetting (needed later but archived)
  is not higher. Pinned / explicit / important / too-recent safeguards still override it. Trained in sleep.
  7 tests. The same significance check was added to the representation learner.
- ✅ Feedback loop: 👍 reinforces (retention) + fast weights; 👎/✎ suppress + correct via the write path; all learners read feedback. confirm / irrelevant / wrong feedback in the UI → all learners (fast weights, ranker,
  representation, retention already read it from the store).

## Stage 4 — Scientific evaluation
- ✅ Baselines A (plain LLM) and B (conventional RAG): `eval/baselines.py`, `run_eval.py --system A|B`.
- ✅ Ablations: `run_eval.py --ablate fast_weights,working,graph,classifier,tier2,learned_ranker,representation,episodic,semantic,procedural`.
- ✅ Metrics (`eval/metrics.py`), comparison (`eval/compare.py`), plots + run log (`eval/plots.py` → comparison.html, runs.jsonl; MLflow replaced by a JSONL log — no extra dependency). ⬜ LongMemEval subset (needs a dataset download — ask first).

## Stage 5 — Chatbot & research dashboard
- ✅ Backend API (FastAPI, `webapp/server.py`, 5 tests): /chat, /memory, /memory/search, /memory/correct, /memory/delete, /research/events,
  /research/metrics, /research/llm. `/research/experiments` was listed here as done before it existed (found by the
  improvement plan, L4); built 2026-12-16 (see Phase 1 above).
- ✅ Polished frontend (`webapp/static/index.html`; manual test guide `TESTING.md`): User Mode (chat, inspect / correct / delete memories) and Research Mode (real recorded
  events: gate decisions, retrievals, fast-weight updates, decay, consolidation, contradictions, latency, cost).
  Both modes on the same engine. Current `chat_app.py` UI is the interim.

## Stage 6 — Final validation & paper
- ⚠️ Plots ✅ (`eval/plots.py`). ⬜ Final eval numbers (B, clean C on 120b, ablations — need LLM quota), limitations, write-up.

---

## Suggested next step
Follow the improvement plan (section at the top): Phases 1 and 2 are done on branch `phase1-measurement`. Open
decision from Phase 2: the delta-vs-Hebbian interference finding (finding 1). Phase 3 is BLOCKED: the 15 keys are
one Groq organisation (100 requests/day per model) — see Phase 3 above for the options. Phase 4's quota-free parts are
done (multi-user, offline profiling + prefilter, learning plots, report drafts). Planned runs: A, B, C with
`--runs 3 --strict-model --no-judge`, then one run per ablation (gate, decay, consolidation, fast_weights, working,
episodic, semantic), then `eval/compare.py` + `eval/plots.py`.
Tests: `python -m pytest -q` (pytest.ini limits it to `tests/`).
