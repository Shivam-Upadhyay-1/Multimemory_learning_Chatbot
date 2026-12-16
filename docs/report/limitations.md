# Limitations (draft — update after the Phase 3 runs)

**Evaluation scale and baselines.** The system has been compared with a plain LLM (A) on 13 scenarios, one run;
the comparison with conventional RAG (B), repeated runs and the ablations are built (`run_eval.py --system B
--runs 3 --strict-model`, `--ablate gate|decay|consolidation|…`) but not yet run. The scenarios are small and
hand-written; no standard benchmark (e.g. LongMemEval) has been run.

**LLM quota.** All 15 API keys in the key pool turned out to belong to one Groq organisation, whose free tier
allows 100 requests per day and 8,000 tokens per minute per model. A full run needs about 210 answer-model requests,
so the evaluation cannot be completed within a day on this account; latency measured under these limits includes
rate-limit waiting (recorded separately since migration 010). Skipping the memory-extraction call for questions
with nothing memorable cut tokens per turn by 29 % with the same answer-check results (6 scenarios).

**Latency.** Earlier figures (22.7 s per turn) mixed the reply with the memory write that follows it. Reply latency
is now measured on its own (1.5 s mean in the one clean run). Without LLM time a reply takes 31–62 ms and a memory
write 1–22 ms, so response time is set by the LLM provider, not by the memory system.

**Known answer errors.** In the latest runs, two general-knowledge questions (boiling point of water, capital of
Australia) were answered with "no record", and stored instructions were shown for unrelated questions.

**Learning half.** Of the four learned components only fast weights change behaviour in the experiments; the
learned ranker, representation adapter and retention model stayed at their rule baselines because they did not beat
them on held-out data. The retention model needs usage spread over days, which a same-day replay cannot give. The
delta rule chosen for the fast weights forgot more than plain Hebbian learning at 48 associations.

**Hosted, frozen LLM.** The LLM is never trained; learning changes what the model is shown and how memory is
handled, not the model itself. Answer quality depends on the provider's model and its rules-following (a smaller
local model invented answers and misused citation tags in a brief trial).

**Users.** Each user now has an isolated store — own database, vector index and learned models under
`data/users/<user_id>/` — selected in the web app. There is no authentication: anyone who can open the app can pick
any user, so this separates people's data for a demo, not for production, which would need login, per-user rate
limits and encryption at rest.

**Embedder.** A small CPU embedder (MiniLM) matches questions to statements poorly; question-shaped cues, query
decomposition and key-matching rules work around it, and the thresholds were tuned on the scenarios themselves.
