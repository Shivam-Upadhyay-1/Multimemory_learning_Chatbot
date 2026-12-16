# Experimental design — module → hypothesis → metric → baseline → how to run

Research question (TAS): can a multi-timescale cognitive memory architecture improve long-term recall, adaptation,
knowledge consistency and memory efficiency compared with **A** (plain LLM) and **B** (conventional RAG)?
Every learned module is also compared with its own **non-learned baseline**, and is only switched on in the product
after it wins on held-out data (significance-gated, see `docs/decisions.md` L1–L4).

## 1. System-level comparison

| System | What it is | Run |
|---|---|---|
| A — plain LLM | same LLM, only the current session's last turns | `python eval/run_eval.py --system A --no-judge` |
| B — conventional RAG | every user message stored raw; top-5 by cosine pasted into the prompt | `python eval/run_eval.py --system B --no-judge` |
| C — full cognitive system | everything in `memory/` | `python eval/run_eval.py` |
| C − component | ablation (§3) | `python eval/run_eval.py --ablate <name>[,<name>…]` |

`python eval/compare.py` builds the table from the latest complete report per system (`eval/reports/comparison.md`)
and `python eval/plots.py` draws it (`eval/reports/comparison.html`). Runs cut short by the LLM's daily quota are
excluded automatically.

**Metrics (from `eval/metrics.py`, same for every system — only what the user sees):**

| Metric | Definition | Scenario checks that feed it |
|---|---|---|
| Recall accuracy | answers that contain the expected remembered value | `answer_contains`, `answer_contains_any` on `ask` steps |
| Abstention correctness | says "no record" exactly when nothing was told / it was forgotten | `abstains` |
| Update correctness | current value given after a change; old value not presented as current | `fact_update` category |
| Forgetting compliance | forgotten content never comes back | `forget` category, `answer_not_contains` |
| Save-claim honesty | claims to have saved only when it did | `claims_saved` |
| Answer-check pass rate | all answer-level checks / passed | all of the above |
| Internal correctness (C only) | context, receipts and memory store are right | `context_*`, `receipt_state`, `store` |
| Latency (reply) | seconds from message to answer, mean / p90 (memory write after the reply excluded) | `reply_latency_s` per step |
| Write latency | memory extraction + storage after the reply (C only) | `write_latency_s` per step |
| Cost (tokens / turn) | LLM tokens the system spent per turn, as reported by the provider (`usage`); eval-judge calls excluded | `tokens` per scenario in the report (`memory/llm.py` UsageMeter) |

## 2. Hypotheses per module

| Module | Hypothesis | Metric | Non-learned / off baseline | Evidence today |
|---|---|---|---|---|
| Working memory (branches, containers, checkpoints) | returning to an older topic recovers its context; unrelated topics don't leak | routing accuracy on topic switch/return, follow-up recall, context tokens | sliding window (`--ablate working`) | 16/16 routing cases (`tests/test_working_memory.py`, real model run) |
| Memory gate | fewer useless memories without losing important ones | false-memory rate, stored-item precision/recall | store everything the extractor returns | `tests/test_memory_gate.py`; scenario `w1` |
| Typed long-term memory (episodic / semantic / procedural) | typed retrieval answers facts, events and instructions better than one undifferentiated store | recall accuracy per category | B (raw chunks); `--ablate episodic` / `semantic` / `procedural` | scenarios t2–t9, p1 |
| Supersession + history | changed facts answered with the current value; history still answerable | update correctness | B (no supersession) | t3, t5 |
| Abstention (NOT FOUND) | fewer invented personal facts | abstention correctness | A / B (no abstention) | t4, f1 |
| Relationship graph + entities | multi-hop / related memories retrieved together | recall on multi-fact questions | `--ablate graph` | `tests/test_relationships.py`, t7 |
| Retention / decay | smaller active store, same recall of what matters | active-store size, recall after N sessions, false forgetting | no decay | `tests/test_retention.py` |
| Consolidation & replay (sleep) | repeated episodes become correct facts; duplicates/conflicts cleaned | consolidation accuracy, unsupported-generalisation rate | no sleep | `tests/test_sleep.py`; real-model oat-milk case |
| Fast weights (delta rule) | faster adaptation to what the user actually uses, without interference | rank of cited memory on paraphrases, interference recall@1 | `--ablate fast_weights` | paraphrase transfer, recall@1 = 1.0 (`tests/test_fast_weights.py`) |
| Retrieval learning (ranker) | better selection than fixed weights | held-out selection F1 | rule scorer (α = 0) | gate: ≥ 30 answered traces, +0.02 F1 |
| Representation learning (query adapter) | questions map closer to the statements they are about | held-out MRR / recall@1 over unseen memories | base embedding (U = 0) | gate: +0.02 MRR, bootstrap-significant |
| Retention learning (utility model) | predicts which memories will be needed better than the rule score | held-out AUC, false-forgetting rate | rule retention score | gate: +0.02 AUC, significant, no extra false forgetting |
| Classifier (multi-label) | advisory labels match the extractor | per-label accuracy on held-out | rules only | ~92 % per label (decisions X4) |

### Learning-half evidence (Phase 2, `python eval/learning_eval.py all`, offline)
| Experiment | Measured (MiniLM, 16 indirectly-asked targets) |
|---|---|
| Adaptation (hard queries, fast weights on / off) | recall@1 0 → 0.70 after two uses of other wordings; the same wording again 1.00 vs 0 |
| Retrieval benchmark, held-out wordings | rules recall@1 0.44 / MRR 0.57 / in context 0.38 → + fast weights 0.63 / 0.70 / 0.72 |
| Ranker, representation adapter | stayed off: no held-out gain over the rules (honest negative; needs outcome labels) |
| Interference, 48 associations | set 1 recall@1 after set 2: delta 0.75, Hebbian 0.92 (delta forgets more) |

## 3. Ablation switches

`--ablate` names (see `ABLATIONS` in `eval/run_eval.py`): `fast_weights`, `working`, `graph`, `classifier`, `tier2`,
`learned_ranker`, `representation`, `episodic`, `semantic`, `procedural`, and the lifecycle ablations `gate` (store
everything), `decay` (never archive), `consolidation` (no episodes → facts) and `prefilter` (extract every message:
the before row for decision O1). Decay and consolidation act over days:
the `advance_days: N` scenario step runs a sleep cycle at a virtual time N days later, so they happen inside the
lifecycle scenarios (decisions T5–T6). Use `--strict-model` for every result run (T4).

## 4. Datasets

- `eval/scenarios/core.yaml` — the PRD's Tests 1–9 + procedural, forget, paraphrase, save-claim (13 scenarios).
- `eval/scenarios/synthetic.yaml` — the synthetic dataset spec below (preferences, corrections, changing info,
  repeated info, irrelevant info, contradictions, temporal events, topic switch/return, problem-solving style,
  multi-session recall).
- `eval/scenarios/lifecycle.yaml` — 4 scenarios only the lifecycle components can pass: gate noise, decay footprint
  (60 virtual days), habit consolidation (3 sessions → 1 inferred fact with 3 evidence links), too few repeats (no fact).
- LongMemEval subset — not included: it needs a dataset download (ask the user before fetching it); the runner
  takes any scenario file via `--file`.

## 5. Results so far (gpt-oss-120b, answer-level checks)

| System | Answer checks |
|---|---|
| A — plain LLM | 8/20 (40 %) |
| C — full system (morning run, before the accuracy pass) | 18/20 (90 %) |
| C — after the accuracy pass | all 13 core scenarios passed, split over 120b / 20b runs (quota) |
| B — conventional RAG | not measured yet (quota ran out) |

Pending (needs LLM quota): B, a clean C run on 120b, ablations, the synthetic set.
