import sqlite3
import json
from datetime import datetime, timezone


class ConversationHistory:

    def __init__(self, database="conversation_history.db"):
        self.connection = sqlite3.connect(
            database,
            check_same_thread=False
        )

        self.connection.row_factory = sqlite3.Row

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT,
                created_at TEXT NOT NULL
            )
        """)

        self.connection.commit()

    def save_message(self, role, content, metadata=None):
        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role")

        timestamp = datetime.now(timezone.utc).isoformat()

        metadata_json = (
            json.dumps(metadata, ensure_ascii=False)
            if metadata is not None else None
        )

        cursor = self.connection.execute("""
            INSERT INTO chat_messages
            (role, content, metadata, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            role,
            content,
            metadata_json,
            timestamp
        ))

        self.connection.commit()
        return cursor.lastrowid

    def get_messages(self, limit=1000):
        rows = self.connection.execute("""
            SELECT message_id, role, content, metadata, created_at
            FROM chat_messages
            ORDER BY message_id ASC
            LIMIT ?
        """, (limit,)).fetchall()

        messages = []

        for row in rows:
            metadata = None

            if row["metadata"]:
                try:
                    metadata = json.loads(row["metadata"])
                except json.JSONDecodeError:
                    metadata = None

            messages.append({
                "message_id": row["message_id"],
                "role": row["role"],
                "content": row["content"],
                "metadata": metadata,
                "created_at": row["created_at"]
            })

        return messages

    def get_message_count(self):
        row = self.connection.execute("""
            SELECT COUNT(*) AS total
            FROM chat_messages
        """).fetchone()

        return row["total"]

    def clear_history(self):
        self.connection.execute("DELETE FROM chat_messages")
        self.connection.commit()

    def close(self):
        self.connection.close()
