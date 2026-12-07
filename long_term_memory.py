
import sqlite3
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


class LongTermMemory:

    MEMORY_TYPES = {"episodic", "semantic", "procedural"}

    def __init__(self, database_path="long_term_memory.db"):
        self.database_path = str(Path(database_path))
        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")

        self._create_tables()
    def get_feedback_counts(self, memory_id):
        rows = self.connection.execute(
            """
            SELECT feedback_type, COUNT(*) AS count
            FROM memory_feedback
            WHERE memory_id = ?
            GROUP BY feedback_type
            """,
            (memory_id,)
        ).fetchall()

        return {
            row["feedback_type"]: row["count"]
            for row in rows
        }
    
    def get_active_memories(self):
        cursor = self.connection.cursor()

        cursor.execute("""
            SELECT
                m.memory_id,
                m.content,
                GROUP_CONCAT(mt.memory_type) AS memory_types
            FROM memories m
            LEFT JOIN memory_types mt
                ON m.memory_id = mt.memory_id
            WHERE m.status = 'active'
            GROUP BY m.memory_id
            ORDER BY m.created_at DESC
        """)

        rows = cursor.fetchall()

        return [
            {
                "memory_id": row[0],
                "content": row[1],
                "memory_types": (
                    row[2].split(",") if row[2] else []
                )
            }
            for row in rows
        ]


    @staticmethod
    def _timestamp():
        return datetime.now(timezone.utc).isoformat()

    def _create_tables(self):

        cursor = self.connection.cursor()

        # Main memory table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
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
            )
        """)

        # One memory can have multiple memory types
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_types (
                memory_id TEXT NOT NULL,
                memory_type TEXT NOT NULL
                    CHECK (memory_type IN (
                        'episodic', 'semantic', 'procedural'
                    )),
                PRIMARY KEY (memory_id, memory_type),
                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE CASCADE
            )
        """)

        # Relationships between memories
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_relationships (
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
            )
        """)

        # Evidence and provenance
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_evidence (
                evidence_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_reference TEXT,
                evidence_content TEXT,
                created_at TEXT NOT NULL,

                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE CASCADE
            )
        """)

        # Memory operation history
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_events (
                event_id TEXT PRIMARY KEY,
                memory_id TEXT,
                event_type TEXT NOT NULL,
                event_details TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,

                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE SET NULL
            )
        """)

        # User feedback about stored memories
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_feedback (
                feedback_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                feedback_type TEXT NOT NULL,
                feedback_content TEXT,
                created_at TEXT NOT NULL,

                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id)
                    ON DELETE CASCADE
            )
        """)

        # Indexes for faster queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_status
            ON memories(status)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_types_type
            ON memory_types(memory_type)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_evidence_memory
            ON memory_evidence(memory_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_relationship_source
            ON memory_relationships(source_memory_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_relationship_target
            ON memory_relationships(target_memory_id)
        """)

        self.connection.commit()

    def _log_event(self, memory_id, event_type, details=None):

        self.connection.execute("""
            INSERT INTO memory_events (
                event_id,
                memory_id,
                event_type,
                event_details,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            str(uuid.uuid4()),
            memory_id,
            event_type,
            json.dumps(details or {}),
            self._timestamp()
        ))
    

    # --------------------------------------------------
    # 1. CREATE MEMORY
    # --------------------------------------------------

    def add_memory(
        self,
        content,
        memory_types,
        importance=None,
        confidence=None,
        source_session_id=None,
        source_message_id=None,
        metadata=None
    ):

        if not content or not content.strip():
            raise ValueError("Memory content cannot be empty.")

        if isinstance(memory_types, str):
            memory_types = [memory_types]

        memory_types = set(memory_types)

        if not memory_types:
            raise ValueError("At least one memory type is required.")

        invalid_types = memory_types - self.MEMORY_TYPES

        if invalid_types:
            raise ValueError(f"Invalid memory types: {invalid_types}")

        if importance is not None and not 0 <= importance <= 1:
            raise ValueError("Importance must be between 0 and 1.")

        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

        memory_id = str(uuid.uuid4())
        timestamp = self._timestamp()

        try:
            self.connection.execute("""
                INSERT INTO memories (
                    memory_id,
                    content,
                    importance,
                    confidence,
                    source_session_id,
                    source_message_id,
                    metadata,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                memory_id,
                content.strip(),
                importance,
                confidence,
                source_session_id,
                source_message_id,
                json.dumps(metadata or {}),
                timestamp,
                timestamp
            ))

            for memory_type in memory_types:
                self.connection.execute("""
                    INSERT INTO memory_types (
                        memory_id, memory_type
                    )
                    VALUES (?, ?)
                """, (memory_id, memory_type))

            self._log_event(
                memory_id,
                "memory_created",
                {"memory_types": sorted(memory_types)}
            )

            self.connection.commit()

        except Exception:
            self.connection.rollback()
            raise

        return memory_id

    # --------------------------------------------------
    # 2. RETRIEVE MEMORY BY ID
    # --------------------------------------------------

    def get_memory(self, memory_id):

        row = self.connection.execute("""
            SELECT * FROM memories
            WHERE memory_id = ?
        """, (memory_id,)).fetchone()

        if row is None:
            return None

        memory = dict(row)

        types = self.connection.execute("""
            SELECT memory_type
            FROM memory_types
            WHERE memory_id = ?
        """, (memory_id,)).fetchall()

        memory["memory_types"] = [
            item["memory_type"] for item in types
        ]

        memory["metadata"] = json.loads(memory["metadata"])

        return memory

    # --------------------------------------------------
    # 3. SEARCH MEMORIES
    # --------------------------------------------------

    def search_memories(
        self,
        keyword,
        memory_type=None,
        limit=20
    ):

        if memory_type and memory_type not in self.MEMORY_TYPES:
            raise ValueError("Invalid memory type.")

        if limit < 1:
            raise ValueError("Limit must be positive.")

        query = """
            SELECT DISTINCT m.*
            FROM memories m
            LEFT JOIN memory_types mt
                ON m.memory_id = mt.memory_id
            WHERE m.status = 'active'
            AND m.content LIKE ?
        """

        parameters = [f"%{keyword}%"]

        if memory_type:
            query += " AND mt.memory_type = ?"
            parameters.append(memory_type)

        query += """
            ORDER BY m.updated_at DESC
            LIMIT ?
        """

        parameters.append(limit)

        rows = self.connection.execute(
            query, parameters
        ).fetchall()

        results = []

        for row in rows:
            memory = self.get_memory(row["memory_id"])
            results.append(memory)

        return results

    # --------------------------------------------------
    # 4. ADD RELATIONSHIP BETWEEN MEMORIES
    # --------------------------------------------------

    def add_relationship(
        self,
        source_memory_id,
        target_memory_id,
        relationship_type,
        strength=None
    ):

        if source_memory_id == target_memory_id:
            raise ValueError("A memory cannot relate to itself.")

        if strength is not None and not 0 <= strength <= 1:
            raise ValueError("Strength must be between 0 and 1.")

        relationship_id = str(uuid.uuid4())

        try:
            self.connection.execute("""
                INSERT INTO memory_relationships (
                    relationship_id,
                    source_memory_id,
                    target_memory_id,
                    relationship_type,
                    strength,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                relationship_id,
                source_memory_id,
                target_memory_id,
                relationship_type,
                strength,
                self._timestamp()
            ))

            self._log_event(
                source_memory_id,
                "relationship_created",
                {
                    "target_memory_id": target_memory_id,
                    "relationship_type": relationship_type
                }
            )

            self.connection.commit()

        except Exception:
            self.connection.rollback()
            raise

        return relationship_id

    # --------------------------------------------------
    # 5. GET RELATED MEMORIES
    # --------------------------------------------------
    

    def get_related_memories(self, memory_id):

        rows = self.connection.execute("""
            SELECT
                r.relationship_type,
                r.strength,
                m.*
            FROM memory_relationships r
            JOIN memories m
                ON (
                    m.memory_id = r.target_memory_id
                    AND r.source_memory_id = ?
                )
                OR (
                    m.memory_id = r.source_memory_id
                    AND r.target_memory_id = ?
                )
            WHERE m.status = 'active'
        """, (memory_id, memory_id)).fetchall()

        results = []

        for row in rows:
            memory = self.get_memory(row["memory_id"])
            memory["relationship_type"] = row["relationship_type"]
            memory["relationship_strength"] = row["strength"]
            results.append(memory)

        return results

    # --------------------------------------------------
    # 6. ADD EVIDENCE
    # --------------------------------------------------

    def add_evidence(
        self,
        memory_id,
        source_type,
        source_reference=None,
        evidence_content=None
    ):

        evidence_id = str(uuid.uuid4())

        self.connection.execute("""
            INSERT INTO memory_evidence (
                evidence_id,
                memory_id,
                source_type,
                source_reference,
                evidence_content,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            evidence_id,
            memory_id,
            source_type,
            source_reference,
            evidence_content,
            self._timestamp()
        ))

        self._log_event(
            memory_id,
            "evidence_added",
            {"source_type": source_type}
        )

        self.connection.commit()

        return evidence_id

    # --------------------------------------------------
    # 7. UPDATE MEMORY
    # --------------------------------------------------

    def update_memory(
        self,
        memory_id,
        content=None,
        importance=None,
        confidence=None,
        status=None
    ):

        if self.get_memory(memory_id) is None:
            raise ValueError("Memory not found.")

        if importance is not None and not 0 <= importance <= 1:
            raise ValueError("Importance must be between 0 and 1.")

        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

        if status is not None and status not in {
            "active", "archived", "superseded", "expired"
        }:
            raise ValueError("Invalid memory status.")

        updates = []
        values = []

        if content is not None:
            if not content.strip():
                raise ValueError("Memory content cannot be empty.")
            updates.append("content = ?")
            values.append(content.strip())

        if importance is not None:
            updates.append("importance = ?")
            values.append(importance)

        if confidence is not None:
            updates.append("confidence = ?")
            values.append(confidence)

        if status is not None:
            updates.append("status = ?")
            values.append(status)

        if not updates:
            return

        updates.append("updated_at = ?")
        values.append(self._timestamp())
        values.append(memory_id)

        try:
            self.connection.execute(
                f"""
                UPDATE memories
                SET {', '.join(updates)}
                WHERE memory_id = ?
                """,
                values
            )

            self._log_event(memory_id, "memory_updated")
            self.connection.commit()

        except Exception:
            self.connection.rollback()
            raise

    # --------------------------------------------------
    # 8. MEMORY HISTORY
    # --------------------------------------------------

    def get_memory_events(self, memory_id):

        rows = self.connection.execute("""
            SELECT *
            FROM memory_events
            WHERE memory_id = ?
            ORDER BY created_at ASC
        """, (memory_id,)).fetchall()

        events = []

        for row in rows:
            event = dict(row)
            event["event_details"] = json.loads(
                event["event_details"]
            )
            events.append(event)

        return events

    # --------------------------------------------------
    # 9. MEMORY COUNT
    # --------------------------------------------------

    def get_memory_count(self):

        row = self.connection.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END)
                    AS active,
                SUM(CASE WHEN status = 'archived' THEN 1 ELSE 0 END)
                    AS archived
            FROM memories
        """).fetchone()

        return {
            "total": row["total"] or 0,
            "active": row["active"] or 0,
            "archived": row["archived"] or 0
        }

    # --------------------------------------------------
    # 10. CLOSE DATABASE
    # --------------------------------------------------

    def close(self):
        self.connection.close()
