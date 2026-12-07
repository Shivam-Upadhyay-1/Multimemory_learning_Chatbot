# System comparison (latest complete run per system)

| system | model | scenarios | answer checks | recall_accuracy | abstention_correctness | update_correctness | forgetting_compliance | save_claim_honesty | internal checks | latency mean / p90 | report |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_plain_llm | openai/gpt-oss-120b | 13 | 8/20 (40%) | 2/10 (20%) | 4/7 (57%) | 0/2 (0%) | 1/2 (50%) | 1/2 (50%) | n/a | 0.81 / 1.7 s | 20261206_174706.json |
| full | openai/gpt-oss-120b | 13 | 18/20 (90%) | 9/10 (90%) | 6/7 (86%) | 2/2 (100%) | 1/2 (50%) | 2/2 (100%) | 13/13 (100%) | 22.66 / 30.86 s | 20261206_131752.json |

Scenarios whose answer-level checks all passed, per category:

| category | A_plain_llm | full |
|---|---|---|
| abstention | 0/1 | 1/1 |
| exact_string_recall | 0/1 | 1/1 |
| fact_update | 0/2 | 2/2 |
| forget | 0/1 | 0/1 |
| multi_fact | 0/1 | 0/1 |
| multiple_events | 0/1 | 1/1 |
| paraphrase | 0/1 | 1/1 |
| short_term_continuity | 1/1 | 1/1 |
| single_event | 0/1 | 1/1 |
| truthfulness | 1/1 | 1/1 |
