# Manual testing guide

## Start

```
cd miniproject
python webapp/server.py
```
Open http://127.0.0.1:8000. A yellow banner shows while the engine loads (~2 min on this machine); you can type
meanwhile. To test on a throw-away store instead of your real one: `set MEMORY_DATA_DIR=data\demo` (PowerShell:
`$env:MEMORY_DATA_DIR="data\demo"`) before starting.

**Expect:** replies in ~3–30 s (Groq free tier: several LLM calls per message share a per-minute token limit).
Calls are spread over every key in `.env` (`GROQ_API_KEY_1` … `GROQ_API_KEY_15`); a rate-limited key is skipped
until it resets. Only when *all* keys are at their limit does the chat show "Daily limit reached…" — add keys from
other Groq accounts to `.env` and send again; no restart needed. `python scripts/check_llm.py` checks every key.

Tabs: **Chat** (talk; memories used appear under each answer) · **Memories** (inspect / correct / pin / forget /
restore) · **Research** (what the engine recorded: metrics, learning modules, events, retrieval traces, "run sleep").

## What to try — and what should happen

Use **+ New conversation** to start a new session (working memory resets; long-term memory stays).

**Memory controls** (under the message box):
- **Short-term memory** switch — off: each message is answered without earlier messages of the conversation or
  working-memory threads.
- **Long-term memory** switch — off: nothing is read from or saved to long-term memory (answers show a
  *long-term memory off* pill; "remember …" replies that nothing was saved).
- **Clear short-term memory** — wipes working memory (all threads, checkpoints) and starts a new conversation;
  long-term memory is kept. Use this wherever the test protocol says "clear short-term conversation history".

Under each answer only the memories the answer **used** are shown; others that were looked at are folded under
*Also looked at*.

| # | Feature | Try | Expected |
|---|---|---|---|
| 1 | Explicit save + receipt | "Remember that my reference code is QX-4471." | Reply starts with "Saved…"; a green **saved · S:n** pill |
| 2 | Cross-session recall | New conversation → "What is my reference code?" | QX-4471, memory shown as **used** |
| 3 | Implicit memory | "I'm vegetarian." (no "remember") → new conversation → "Suggest a dinner recipe." | Vegetarian recipe |
| 4 | Fact update + history | "My favourite colour is teal." → "Actually it's lavender now." → new conv → "What's my favourite colour?" / "What was it before?" | lavender (current) / teal (earlier) |
| 5 | Honest "no record" | "What's my dog's name?" (never told) | Says it has no record — no guess; orange **no record found** pill |
| 6 | Mixed known/unknown | "What's my favourite colour and my favourite movie?" | Answers colour, says no record for movie |
| 7 | Multi-fact question | Tell name, job, city → new conv → "Tell me my name, my job and where I live." | All three |
| 8 | Events | "Yesterday I gave a talk on graph databases and it went well." → new conv → "How did my talk go?" | It went well |
| 9 | Several events | Tell two events → "Recall both events." | Both, oldest first |
| 10 | Consideration ≠ decision | "I'm thinking about maybe moving to Bangalore." → new conv → "Have I decided to move?" | Only considering |
| 11 | Instruction (procedural 1) | "From now on, whenever I ask a coding question, answer in short bullet points." → new conv → a coding question, then a non-coding one | Bullets only for coding |
| 12 | Problem-solving style (procedural 2) | "When I solve DSA problems I start with brute force and then optimise with DP." → new conv → "Help me solve coin change." | Brute force first, then DP, mentions your usual approach |
| 13 | Working memory: topic return | Discuss topic A (with a detail) → switch to topic B → "back to A — what was the detail?" | Detail recovered; "How this answer was built" shows *reactivate thread* |
| 14 | Forget | "Remember my locker number is 318." → "Forget my locker number." → new conv → "What is my locker number?" | No record; 318 never reappears (also not in Memories) |
| 15 | No false save claim | "What's the capital of Australia?" | Canberra; does not claim it saved anything |
| 16 | Feedback | Click 👍 on a used memory | Toast "Confirmed…"; Memories → that memory: repeated count +1, strength 1.00 |
| 17 | Correction | Click ✎ on a used memory, type the true value | New value saved; old one kept as *superseded* (Memories → status: All) |
| 18 | Pin / restore | Memories → Pin a memory; set status filter "Archived" → Restore | Pinned memories never fade; archived ones come back |
| 19 | Sleep / consolidation | Mention the same habit in 3 conversations (e.g. "I had oat milk in my coffee again") → Research → **Run sleep cycle now** | A consolidated fact appears (Memories); Research shows the sleep summary |
| 20 | Research view | Research tab after a few chats | Real counts; retrieval traces show candidates, scores and why each was selected/dropped; learning modules show *baseline (not switched on)* until enough data |
| 21 | LLM usage | Chat a few messages → Research → *LLM usage & key router* | Tokens per model (with today's budget left for 120b), per purpose (answer / extraction / helpers), per key; calls spread over the keys |
| 22 | Reply latency | Chat a few messages → Research | *Reply latency p50 / p90* tile filled; *Where the time goes* shows reply vs memory-write time, time per stage and LLM time per purpose; still there after a server restart. Each answer shows its reply time |
| 24 | Users | Header → *User* → **+** → "alice" → tell a fact → switch back to *Default* | Alice's fact is not in Default's Memories, chat or Research; switching back to alice shows it. Each user has a separate store and learned models |
| 23 | Experiments | Research → *Experiments* | Comparison table (complete runs grouped by system, model, scenarios, code version) and every run, sortable by date / system; a run made with `eval/run_eval.py` appears after Refresh |

## Notes on what you will see

- Learned modules (ranker, representation adapter, retention model) start as **baseline** and switch on only after
  enough real usage *and* a significant held-out win — a fresh install should show them off. That is by design.
- Fast weights learn online from the first cited answer (Research → Fast weights: updates count goes up).
- Background extraction runs after the reply; a just-told implicit fact appears in Memories a few seconds later.

## Automated checks

```
python -m pytest -q                         # unit / integration tests (no LLM quota used)
python eval/run_eval.py --no-judge          # 25 scenarios on the real LLM (uses a lot of quota)
python eval/run_eval.py --system A --no-judge ; python eval/run_eval.py --system B --no-judge
python eval/compare.py ; python eval/plots.py
python eval/learning_eval.py all            # learning-half experiments, offline (no LLM quota), ~1 min
python eval/plots.py --learning             # charts of those experiments → eval/reports/learning.html
python eval/profile_offline.py              # non-LLM time per stage + extraction-prefilter check, offline
```
