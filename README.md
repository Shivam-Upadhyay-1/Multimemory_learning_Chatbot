# Multimemory Learning Chatbot

A chatbot with long-term memory and continual learning, built as a research prototype. It wraps a hosted LLM in
a memory system modelled loosely on human memory: it remembers facts, events and instructions across
conversations, keeps track of topics within a conversation, and gets better at finding the right memories as it
is used. The LLM itself is never trained.

The research question is whether this design recalls and adapts better than a plain LLM or a standard RAG setup.

## What it does

- **Short-term memory**: the current conversation, split into topic threads. You can switch topics and return to
  an earlier one.
- **Long-term memory**, three kinds:
  - facts: "my favourite colour is teal";
  - events, with dates: "yesterday I gave a talk";
  - instructions and problem-solving style: "answer coding questions in bullet points".
- **Memory gate**: decides whether something is stored long-term, kept only for the current conversation, or
  dropped. Small talk, secrets and "right now" information are not stored.
- **Updating and forgetting**: corrections replace old values and keep them as history; "forget …" removes a
  memory everywhere; memories that are never used fade and are archived, and can be restored.
- **Sleep cycle**: a background pass that strengthens important memories, removes duplicates, and turns repeated
  events into general facts.
- **Learning**: a fast-weight module learns from the memories each answer uses and from user feedback. Three more
  learned modules switch on only after they beat their rule-based baseline on held-out data.
- **Honest answers**: when nothing about you is stored, it says it has no record instead of guessing.
- **Web app**: a chat view, a view to inspect and edit memories, and a research view with memory events, learning
  progress and token usage.

## Built with

- **LLM**: Groq API, `openai/gpt-oss-120b` for answers and memory extraction, `openai/gpt-oss-20b` for helper
  tasks, called through a router that spreads requests over several API keys
- **Embeddings**: sentence-transformers `all-MiniLM-L6-v2`, run locally on CPU
- **Vector search**: Qdrant (embedded)
- **Storage**: SQLite with full-text search
- **Learning modules**: PyTorch and NumPy
- **Backend**: Python, FastAPI, Uvicorn, Pydantic
- **Frontend**: HTML, CSS and JavaScript, no framework
- **Testing**: pytest, plus an evaluation harness that compares the full system with a plain LLM and a standard RAG
  baseline
