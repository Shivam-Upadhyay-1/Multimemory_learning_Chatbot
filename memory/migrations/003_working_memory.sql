-- 003: Working Memory (concept doc Module 01): branches, inactive containers, message↔branch association,
-- checkpoints. Session memory stays the raw `turns` table — nothing here deletes or rewrites original messages.

-- Inactive memory containers: bounded (token capacity) groups of branches. Full → frozen + summary + index.
CREATE TABLE IF NOT EXISTS wm_containers (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','frozen')),
    token_count  INTEGER NOT NULL DEFAULT 0,
    capacity     INTEGER NOT NULL,
    summary      TEXT,
    centroid     BLOB,                   -- mean embedding of its branches (container-level retrieval index)
    created_at   TEXT NOT NULL,
    frozen_at    TEXT
);

-- Branches: conversational threads (Python → variables → OOP → classes …). One is active per session.
CREATE TABLE IF NOT EXISTS wm_branches (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    container_id  INTEGER NOT NULL REFERENCES wm_containers(id),
    session_id    TEXT NOT NULL,          -- session where it was last active
    status        TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','parked')),
    title         TEXT,
    keywords      TEXT NOT NULL DEFAULT '[]',
    entities      TEXT NOT NULL DEFAULT '[]',
    centroid      BLOB,
    n_turns       INTEGER NOT NULL DEFAULT 0,
    token_count   INTEGER NOT NULL DEFAULT 0,
    current_task  TEXT,
    goals         TEXT NOT NULL DEFAULT '[]',
    decisions     TEXT NOT NULL DEFAULT '[]',
    summary       TEXT,                   -- branch-level checkpoint text (latest)
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    last_turn_id  INTEGER
);
CREATE INDEX IF NOT EXISTS ix_wm_branch_status ON wm_branches(session_id, status);

-- Many-to-many: a message is stored once and associated with every branch it is relevant to.
CREATE TABLE IF NOT EXISTS wm_turn_branches (
    turn_id    INTEGER NOT NULL,
    branch_id  INTEGER NOT NULL,
    score      REAL NOT NULL,
    primary_   INTEGER NOT NULL DEFAULT 0,
    container_id INTEGER,                -- container the branch was in at the time (originals of frozen containers)
    PRIMARY KEY (turn_id, branch_id)
);
CREATE INDEX IF NOT EXISTS ix_wm_tb_branch ON wm_turn_branches(branch_id, turn_id);

-- Per-turn embeddings (so branch matching and original-message lookup never re-embed history).
CREATE TABLE IF NOT EXISTS wm_turn_vectors (
    turn_id  INTEGER PRIMARY KEY,
    vector   BLOB NOT NULL
);

-- Checkpoints: compact summaries that keep references to the original messages.
CREATE TABLE IF NOT EXISTS wm_checkpoints (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    level         TEXT NOT NULL CHECK (level IN ('segment','branch','session','container')),
    branch_id     INTEGER,
    container_id  INTEGER,
    session_id    TEXT,
    summary       TEXT NOT NULL,
    turn_ids      TEXT NOT NULL DEFAULT '[]',
    vector        BLOB,
    method        TEXT NOT NULL DEFAULT 'llm',   -- llm | extractive (fallback when the LLM is unavailable)
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_wm_ckpt_branch ON wm_checkpoints(branch_id, level);
