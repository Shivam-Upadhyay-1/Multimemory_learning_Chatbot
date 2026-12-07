-- 006: Memory Relationship System (Module 02 TABLE 5, §10) + entity index (retrieval signal 3) +
-- semantic subject-predicate-object view (TABLE 3). Relationships are stored once, with type, strength, evidence.
-- The older `memory_links` table stays as the write-path audit trail; every link is mirrored here, typed.

CREATE TABLE IF NOT EXISTS memory_relationships (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    source_memory_id       TEXT NOT NULL,
    target_memory_id       TEXT NOT NULL,
    relationship_type      TEXT NOT NULL,
    relationship_strength  REAL NOT NULL,
    evidence               TEXT NOT NULL DEFAULT '[]',     -- JSON list of short reasons
    evidence_count         INTEGER NOT NULL DEFAULT 1,
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL,
    UNIQUE (source_memory_id, target_memory_id, relationship_type)
);
CREATE INDEX IF NOT EXISTS ix_rel_src ON memory_relationships(source_memory_id);
CREATE INDEX IF NOT EXISTS ix_rel_tgt ON memory_relationships(target_memory_id);

CREATE TABLE IF NOT EXISTS memory_entities (
    memory_id  TEXT NOT NULL,
    entity     TEXT NOT NULL,
    PRIMARY KEY (memory_id, entity)
);
CREATE INDEX IF NOT EXISTS ix_entity ON memory_entities(entity);

-- who/what a fact is about ('user' for the user; e.g. 'jsPsych' for "jsPsych is used for browser experiments")
ALTER TABLE semantic_details ADD COLUMN subject TEXT NOT NULL DEFAULT 'user';

CREATE VIEW IF NOT EXISTS semantic_triples AS
SELECT m.id AS memory_id, s.subject AS subject, s.fact_key AS predicate, s.value AS object,
       s.valid_from AS validity_start, s.valid_to AS validity_end,
       1 + m.reinforcement_count AS evidence_count, m.modality AS modality, m.status AS status
FROM memories m JOIN semantic_details s ON s.memory_id = m.id;

-- backfill: type the links written before this migration
INSERT OR IGNORE INTO memory_relationships(source_memory_id, target_memory_id, relationship_type,
                                           relationship_strength, evidence, created_at, updated_at)
SELECT CASE WHEN l.relation = 'derived_from' THEN l.dst_id ELSE l.src_id END,
       CASE WHEN l.relation = 'derived_from' THEN l.src_id ELSE l.dst_id END,
       CASE
         WHEN l.relation = 'derived_from' AND a.type = 'semantic'   AND b.type = 'episodic' THEN 'EXPERIENCE_SUPPORTS_FACT'
         WHEN l.relation = 'derived_from' AND a.type = 'procedural' AND b.type = 'episodic' THEN 'EXPERIENCE_DEMONSTRATES_SKILL'
         WHEN l.relation = 'derived_from' THEN 'DERIVED_FROM'
         WHEN l.relation = 'supersedes'   THEN 'MEMORY_UPDATES_MEMORY'
         WHEN l.relation = 'contradicts'  THEN 'CONTRADICTS'
         WHEN l.relation = 'related' AND a.type = 'episodic' AND b.type = 'episodic' THEN 'RELATED_EXPERIENCE'
         WHEN l.relation = 'related' AND a.type = 'semantic' AND b.type = 'semantic' THEN 'FACT_RELATES_TO_FACT'
         ELSE 'RELATED'
       END,
       CASE WHEN l.relation = 'supersedes' THEN 1.0 WHEN l.relation = 'derived_from' THEN 0.8 ELSE 0.6 END,
       json_array('backfilled from memory_links: ' || l.relation), l.created_at, l.created_at
FROM memory_links l JOIN memories a ON a.id = l.src_id JOIN memories b ON b.id = l.dst_id;
