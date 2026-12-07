# Cognitive Memory RAG — typed attention block

Implementation of *Cognitive Memory RAG with a Typed Attention Block — PRD/TRD* (Phases 0–3, the MVP),
with the **Grok API** as the LLM instead of Ollama. Legacy files (`chat_app.py`, `cognitive_runtime.py`,
`long_term_memory.py`, …) are untouched; legacy DBs are backed up read-only in `backups/`.

## Run

```powershell
pip install -r requirements.txt
copy .env.example .env        # then put your XAI_API_KEY in .env
python scripts/check_llm.py   # verifies the key and that the configured model exists
python rag_chat.py --debug    # terminal chat; /trace /context /health /up /down /quit
python -m pytest tests -q     # 41 tests, offline (scripted fake LLM, real local embeddings)
```

First start takes ~1.5 min on this machine: importing `transformers` is slow here (measured 80 s),
encoding itself is fast. Subsequent calls in the same process are instant.

## Layout (PRD Part VII.2)

| Path | Role |
|---|---|
| `config/settings.yaml` | every threshold, k, budget, model name |
| `memory/schemas.py` | Pydantic contracts; extraction JSON schema is generated from them |
| `memory/store_sqlite.py` + `migrations/` | system of record: WAL, FTS5, outbox, receipts, traces |
| `memory/llm.py` | Grok (xAI) client, OpenAI-compatible; schema-constrained JSON + validation retries |
| `memory/embedder.py` | local sentence-transformers (all-MiniLM-L6-v2), cached by content hash |
| `memory/vector_index.py` | `VectorIndex` protocol → embedded Qdrant, in-memory fake |
| `memory/write/` | extractor → rule cross-check → normaliser → policy matrix → writer → outbox worker |
| `memory/read/` | query understanding → router → typed retrievers → composer |
| `memory/attention/heuristic.py` | Stage A attention: scoring, MMR / set coverage, abstention |
| `memory/service.py` | `MemoryService` facade; `memory/runtime.py` chat loop |
| `scripts/reindex.py` | rebuild all vectors from SQLite |

Data lives in `data/` (`rag_memory.db`, `qdrant/`). Every answer has a row in `retrieval_log`.
