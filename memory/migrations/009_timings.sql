-- 009: per-message timing (L6) — reply latency vs background write latency, split by stage.
-- llm_usage.trace_id ties every LLM call to the chat message (retrieval_log.id) that caused it, so a message's
-- calls can be summed into its own cost and LLM time.
ALTER TABLE llm_usage ADD COLUMN trace_id TEXT;
CREATE INDEX IF NOT EXISTS idx_llm_usage_trace ON llm_usage(trace_id);

CREATE TABLE IF NOT EXISTS message_timings (
    trace_id    TEXT PRIMARY KEY,        -- = retrieval_log.id (or a fresh id when long-term memory is off)
    ts          TEXT NOT NULL,           -- UTC ISO time the message arrived
    session_id  TEXT,
    reply_ms    INTEGER NOT NULL,        -- message in → answer ready (what the user waits for)
    write_ms    INTEGER,                 -- memory extraction + storage after the reply (NULL until it finishes)
    stages      TEXT                     -- JSON {stage: ms}: working_memory, sync_write, retrieval (+ parts), answer, post
);
CREATE INDEX IF NOT EXISTS idx_message_timings_ts ON message_timings(ts);
