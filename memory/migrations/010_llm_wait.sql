-- 010: time each successful LLM call spent waiting for a key that was not rate-limited (L6). When the provider's
-- per-minute limit binds, this waiting — not computation — is what makes replies and memory writes slow.
ALTER TABLE llm_usage ADD COLUMN wait_ms INTEGER NOT NULL DEFAULT 0;
