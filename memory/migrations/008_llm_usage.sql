-- 008: LLM token usage, one row per successful API call (memory/llm.py UsageMeter → MemoryService).
-- Feeds the Research view (tokens per model / purpose / key, daily budget left) and cost numbers for the paper.
-- The key is stored by its .env name (GROQ_API_KEY_3), never the key itself.
CREATE TABLE IF NOT EXISTS llm_usage (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                 TEXT NOT NULL,           -- UTC ISO time of the call
    key_label          TEXT NOT NULL,
    model              TEXT NOT NULL,
    purpose            TEXT NOT NULL,           -- answer | extraction | query_rewrite | topic_tiebreak | wm_summary | sleep | …
    prompt_tokens      INTEGER NOT NULL DEFAULT 0,
    completion_tokens  INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens   INTEGER NOT NULL DEFAULT 0,
    total_tokens       INTEGER NOT NULL DEFAULT 0,
    latency_ms         INTEGER
);
CREATE INDEX IF NOT EXISTS idx_llm_usage_ts ON llm_usage(ts);
