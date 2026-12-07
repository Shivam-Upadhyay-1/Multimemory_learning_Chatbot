"""Rebuild every vector from SQLite (P1: the vector DB is a rebuildable index).

    python scripts/reindex.py            # drop collections, re-embed all non-tombstoned memories
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.config import load_settings  # noqa: E402
from memory.embedder import build_embedder  # noqa: E402
from memory.store_sqlite import SQLiteStore  # noqa: E402
from memory.vector_index import COLLECTIONS, build_index  # noqa: E402
from memory.write.outbox_worker import OutboxWorker  # noqa: E402


def main() -> None:
    s = load_settings()
    store = SQLiteStore(s.resolve(s.paths.db))
    emb = build_embedder(s, store)
    idx = build_index(s)
    for col in COLLECTIONS.values():
        idx.drop(col)
    worker = OutboxWorker(store, idx, emb)
    ids = [r[0] for r in store.q("SELECT id FROM memories WHERE status != 'tombstoned'")]
    ok = bad = 0
    for mid in ids:
        try:
            worker.index_memory(store.get_memory(mid))
            with store.tx() as c:
                c.execute("UPDATE memories SET index_state='indexed', embed_model=? WHERE id=?", (emb.model_name, mid))
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"failed {mid}: {e}")
            bad += 1
    with store.tx() as c:
        c.execute("UPDATE outbox SET state='done' WHERE state IN ('pending','failed') AND op='upsert'")
    print(f"reindexed {ok} memories, {bad} failed; vectors: "
          + ", ".join(f"{t}={idx.count(c)}" for t, c in COLLECTIONS.items()))


if __name__ == "__main__":
    main()
