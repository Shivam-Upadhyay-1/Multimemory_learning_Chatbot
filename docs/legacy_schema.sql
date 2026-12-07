CREATE TABLE memories (
                memory_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                importance REAL CHECK (
                    importance IS NULL OR
                    (importance >= 0 AND importance <= 1)
                ),
                confidence REAL CHECK (
                    confidence IS NULL OR
                    (confidence >= 0 AND confidence <= 1)
                ),
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN (
                        'active', 'archived', 'superseded', 'expired'
                    )),
                source_session_id TEXT,
                source_message_id TEXT,
                metadata TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

CREATE TABLE memory_types (
                memory_id TEXT NOT NULL,
                memory_type TEXT NOT NULL
                    CHECK (memory_type IN (
                        'episodic', 'semantic', 'procedural'
                    )),
                PRIMARY KEY (memory_id, memory_type),
                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE CASCADE
            );

CREATE TABLE memory_relationships (
                relationship_id TEXT PRIMARY KEY,
                source_memory_id TEXT NOT NULL,
                target_memory_id TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                strength REAL CHECK (
                    strength IS NULL OR
                    (strength >= 0 AND strength <= 1)
                ),
                created_at TEXT NOT NULL,

                CHECK (source_memory_id != target_memory_id),

                FOREIGN KEY (source_memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE CASCADE,

                FOREIGN KEY (target_memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE CASCADE,

                UNIQUE (
                    source_memory_id,
                    target_memory_id,
                    relationship_type
                )
            );

CREATE TABLE memory_evidence (
                evidence_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_reference TEXT,
                evidence_content TEXT,
                created_at TEXT NOT NULL,

                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE CASCADE
            );

CREATE TABLE memory_events (
                event_id TEXT PRIMARY KEY,
                memory_id TEXT,
                event_type TEXT NOT NULL,
                event_details TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,

                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE SET NULL
            );

CREATE TABLE memory_feedback (
                feedback_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                feedback_type TEXT NOT NULL,
                feedback_content TEXT,
                created_at TEXT NOT NULL,

                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE CASCADE
            );

CREATE INDEX idx_memory_status
            ON memories(status)
        ;

CREATE INDEX idx_memory_types_type
            ON memory_types(memory_type)
        ;

CREATE INDEX idx_memory_evidence_memory
            ON memory_evidence(memory_id)
        ;

CREATE INDEX idx_relationship_source
            ON memory_relationships(source_memory_id)
        ;

CREATE INDEX idx_relationship_target
            ON memory_relationships(target_memory_id)
        ;