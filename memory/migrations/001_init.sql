-- 001_init: system of record for the cognitive-memory RAG (TRD §IV.2).
-- Lives in its own DB file; legacy databases are never altered (D6).

CREATE TABLE IF NOT EXISTS schema_migrations (
    version     TEXT PRIMARY KEY,
    applied_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS counters (
    name   TEXT PRIMARY KEY,
    value  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    turn_no     INTEGER NOT NULL,
    seq_no      INTEGER NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('user','assistant')),
    text        TEXT NOT NULL,
    ts          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_turns_session ON turns(session_id, turn_no);

CREATE TABLE IF NOT EXISTS memories (
    id               TEXT PRIMARY KEY,
    type             TEXT NOT NULL CHECK (type IN ('episodic','semantic','procedural')),
    status           TEXT NOT NULL DEFAULT 'active'
                     CHECK (status IN ('active','superseded','archived','tombstoned')),
    content          TEXT NOT NULL,
    summary          TEXT,
    confidence       REAL NOT NULL DEFAULT 0.5,
    salience         REAL NOT NULL DEFAULT 0.5,
    modality         TEXT,
    observed_at      TEXT NOT NULL,
    seq_no           INTEGER NOT NULL UNIQUE,
    session_id       TEXT,
    source_turn_ids  TEXT NOT NULL DEFAULT '[]',
    content_hash     TEXT NOT NULL,
    idempotency_key  TEXT NOT NULL UNIQUE,
    embed_model      TEXT,
    index_state      TEXT NOT NULL DEFAULT 'pending'
                     CHECK (index_state IN ('pending','indexed','failed')),
    needs_review     INTEGER NOT NULL DEFAULT 0,
    sensitive        INTEGER NOT NULL DEFAULT 0,
    explicit         INTEGER NOT NULL DEFAULT 0,
    access_count     INTEGER NOT NULL DEFAULT 0,
    feedback_score   REAL NOT NULL DEFAULT 0,
    legacy_id        TEXT,
    prompt_version   TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_mem_type_status ON memories(type, status);

CREATE TABLE IF NOT EXISTS episodic_details (
    memory_id     TEXT PRIMARY KEY REFERENCES memories(id),
    title         TEXT,
    context       TEXT,
    actions       TEXT,
    outcome       TEXT,
    participants  TEXT NOT NULL DEFAULT '[]',
    occurred_at   TEXT,
    ended_at      TEXT,
    event_seq     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS semantic_details (
    memory_id          TEXT PRIMARY KEY REFERENCES memories(id),
    fact_key           TEXT NOT NULL,
    value              TEXT NOT NULL,
    valid_from         TEXT NOT NULL,
    valid_to           TEXT,
    last_confirmed_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sem_key ON semantic_details(fact_key, valid_to);

CREATE TABLE IF NOT EXISTS procedural_details (
    memory_id         TEXT PRIMARY KEY REFERENCES memories(id),
    trigger_text      TEXT NOT NULL,
    instruction_text  TEXT NOT NULL,
    scope             TEXT NOT NULL DEFAULT 'global',
    priority          INTEGER NOT NULL DEFAULT 0,
    version           INTEGER NOT NULL DEFAULT 1,
    last_applied_at   TEXT
);

CREATE TABLE IF NOT EXISTS cues (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id  TEXT NOT NULL REFERENCES memories(id),
    text       TEXT NOT NULL,
    source     TEXT NOT NULL DEFAULT 'extractor'
);
CREATE INDEX IF NOT EXISTS ix_cues_mem ON cues(memory_id);

CREATE TABLE IF NOT EXISTS memory_links (
    src_id      TEXT NOT NULL,
    dst_id      TEXT NOT NULL,
    relation    TEXT NOT NULL CHECK (relation IN
                ('derived_from','supersedes','reinforces','part_of','follows','related','contradicts')),
    created_at  TEXT NOT NULL,
    PRIMARY KEY (src_id, dst_id, relation)
);

CREATE TABLE IF NOT EXISTS memory_evidence (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id        TEXT NOT NULL REFERENCES memories(id),
    source_type      TEXT NOT NULL,
    evidence_content TEXT,
    turn_id          INTEGER,
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fact_key_registry (
    key          TEXT PRIMARY KEY,
    aliases      TEXT NOT NULL DEFAULT '[]',
    description  TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    memory_id UNINDEXED, body, tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS outbox (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id   TEXT NOT NULL,
    op          TEXT NOT NULL CHECK (op IN ('upsert','delete')),
    state       TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending','done','failed')),
    attempts    INTEGER NOT NULL DEFAULT 0,
    last_error  TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_outbox_state ON outbox(state);

CREATE TABLE IF NOT EXISTS write_receipts (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id  INTEGER,
    items    TEXT NOT NULL,
    ts       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS retrieval_log (
    id              TEXT PRIMARY KEY,
    ts              TEXT NOT NULL,
    session_id      TEXT,
    query           TEXT NOT NULL,
    plan            TEXT,
    router          TEXT,
    candidates      TEXT,
    selected        TEXT,
    not_found       TEXT,
    context_text    TEXT,
    context_tokens  INTEGER,
    answer          TEXT,
    used_ids        TEXT
);

CREATE TABLE IF NOT EXISTS feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    retrieval_id  TEXT,
    memory_id     TEXT,
    kind          TEXT NOT NULL,
    text          TEXT,
    ts            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS embed_cache (
    content_hash  TEXT NOT NULL,
    model         TEXT NOT NULL,
    vector        BLOB NOT NULL,
    PRIMARY KEY (content_hash, model)
);

CREATE TABLE IF NOT EXISTS attention_models (
    version          TEXT PRIMARY KEY,
    path             TEXT,
    train_data_hash  TEXT,
    metrics          TEXT,
    active           INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       TEXT NOT NULL,
    git_sha  TEXT,
    config   TEXT,
    metrics  TEXT
);
