-- 002: research event log (B8) + retention / decay / reinforcement fields (B7).
-- Concept doc: Module 02 TDD §3 TABLE 7 memory_events, §7 Retention Engine; TAS §5.6.

CREATE TABLE IF NOT EXISTS memory_events (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id      TEXT,                      -- NULL for system-level events (e.g. a sleep cycle)
    event_type     TEXT NOT NULL,             -- created | updated | superseded | reinforced | retrieved |
                                              -- decayed | archived | restored | forgotten | feedback | ...
    reason         TEXT,
    ts             TEXT NOT NULL,
    metadata_json  TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_events_mem ON memory_events(memory_id, ts);
CREATE INDEX IF NOT EXISTS ix_events_type ON memory_events(event_type, ts);

-- importance: estimated long-term value (0..1); strength: current retention (0..1, decays);
-- stability_days: how slowly strength decays (grows with reinforcement);
-- durability: durable | temporary (temporary info decays fast); pinned: explicit user instruction to keep.
ALTER TABLE memories ADD COLUMN importance REAL NOT NULL DEFAULT 0.5;
ALTER TABLE memories ADD COLUMN strength REAL NOT NULL DEFAULT 1.0;
ALTER TABLE memories ADD COLUMN stability_days REAL NOT NULL DEFAULT 7.0;
ALTER TABLE memories ADD COLUMN reinforcement_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE memories ADD COLUMN last_accessed_at TEXT;
ALTER TABLE memories ADD COLUMN last_reinforced_at TEXT;
ALTER TABLE memories ADD COLUMN durability TEXT NOT NULL DEFAULT 'durable';
ALTER TABLE memories ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0;
ALTER TABLE memories ADD COLUMN archived_reason TEXT;

UPDATE memories SET importance = salience, pinned = explicit;
