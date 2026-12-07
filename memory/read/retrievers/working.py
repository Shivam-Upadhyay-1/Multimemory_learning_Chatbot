"""Working memory: the live conversation window (never indexed). Fed to the LLM as chat history so
follow-ups ("continue", "and the other one?") resolve (Test 1)."""
from __future__ import annotations

from ...schemas import Turn
from ...store_sqlite import SQLiteStore


class WorkingRetriever:
    def __init__(self, store: SQLiteStore, n: int = 6):
        self.store, self.n = store, n

    def retrieve(self, session_id: str, exclude_turn_id: int | None = None) -> list[Turn]:
        turns = self.store.recent_turns(session_id, self.n + 1)
        return [t for t in turns if t.id != exclude_turn_id][-self.n:]
