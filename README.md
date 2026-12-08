# Multimemory Learning Chatbot

A chatbot with long-term memory and continual learning, built as a research prototype. It wraps a hosted LLM
(Groq, `openai/gpt-oss-120b`) in a memory system modelled loosely on human memory: it remembers facts, events
and instructions across conversations, keeps track of topics within a conversation, and changes how it
retrieves memories based on what turned out to be useful. The LLM itself is never trained.

The research question is whether this design recalls and adapts better than a plain LLM or a standard RAG
setup. The `eval/` folder compares all three.

## What it does

- **Short-term memory**: the current conversation, split into topic threads. You can switch topics and come
  back to an earlier one.
- **Long-term memory**, three kinds:
  - facts (semantic): "my favourite colour is teal";
  - events (episodic), with dates: "yesterday I gave a talk";
  - instructions and problem-solving style (procedural): "answer coding questions in bullet points".
- **Memory gate**: decides whether a message is stored long-term, kept only for the current conversation, or
  dropped. Small talk, secrets and "right now" information are not stored.
- **Updates and forgetting**: corrections replace old values and keep them as history. "Forget …" removes a
  memory everywhere. Unused memories fade over time and are archived; archived memories can be restored.
- **Sleep cycle**: a background pass that replays memories, removes duplicates, and turns repeated events
  into general facts (only with at least 3 events from 2 or more conversations).
- **Learning**: a fast-weight module learns online from the memories each answer uses and from your feedback.
  Three more learned modules (retrieval ranker, query adapter, retention model) switch on only after they beat
  their rule-based baseline on held-out data.
- **Key router**: spreads LLM calls over up to 15 Groq API keys and skips a key while it is rate-limited.
  Token usage is tracked per model, per purpose and per key.

## Requirements

- Python 3.10 or newer (developed and tested on 3.13)
- One or more Groq API keys (https://console.groq.com). Groq counts rate limits per account, so extra keys
  only help if they come from different accounts.

The embedding model (`all-MiniLM-L6-v2`) runs locally on CPU and is downloaded on first start.

## Setup

```bash
git clone https://github.com/Shivam-Upadhyay-1/Multimemory_learning_Chatbot.git
cd Multimemory_learning_Chatbot
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your keys:

```
GROQ_API_KEY_1=gsk_...
GROQ_API_KEY_2=gsk_...
```

Check that the keys work:

```bash
python scripts/check_llm.py
```

## Run

```bash
python webapp/server.py
```

Open http://127.0.0.1:8000. The first start takes 1–2 minutes while the embedding model loads.

The app has three tabs:

- **Chat**: talk to the assistant. Under each answer you can see which memories it used, and confirm them, mark
  them as not relevant, or correct them.
- **Memories**: browse, search, correct, pin, forget or restore stored memories.
- **Research**: memory events, learning modules, LLM token usage and retrieval traces, plus a button to run a
  sleep cycle.

To try it without touching your real memory store, point it at a separate folder (PowerShell):

```bash
$env:MEMORY_DATA_DIR="data\demo"; python webapp/server.py
```

## Tests and evaluation

```bash
python -m pytest -q
```

The tests use a scripted fake LLM, so they need no API key.

```bash
python eval/run_eval.py --only t9_two_events    # one scenario
python eval/run_eval.py --system A --no-judge   # baseline A: plain LLM
python eval/run_eval.py --system B --no-judge   # baseline B: standard RAG
python eval/compare.py                          # comparison table in eval/reports/
```

A full evaluation makes many LLM calls and takes several minutes. `TESTING.md` is a checklist for testing
the web app by hand.

## Project layout

```
memory/           the memory system: storage, write and read paths, working memory, learning, sleep, LLM client
webapp/           FastAPI server and the single-page web UI
eval/             test scenarios, baselines, ablations, reports
tests/            pytest suite
scripts/          key check, sleep cycle, reindexing, training scripts
config/settings.yaml   every threshold and setting in one file
docs/             design decisions and the experiment plan
```

Data (SQLite database, vector index, trained models) goes into `data/`, which is not committed.

## More detail

- `AGENTS.md`: project overview and the decisions behind it
- `docs/decisions.md`: every deviation from the original design, with reasons
- `docs/experiments.md`: hypotheses, metrics and baselines for each module
- `tasks and plans.md`: what is done and what is next
