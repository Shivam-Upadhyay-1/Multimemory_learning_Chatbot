"""Store atomicity / idempotency and VectorIndex contract tests (run on both FakeIndex and Qdrant)."""
from __future__ import annotations

import pytest

from memory.schemas import MemType
from memory.store_sqlite import SQLiteStore, idempotency_key
from memory.vector_index import FakeIndex, Filters, Point, QdrantIndex


def _insert(store, c, text="x", key="k1"):
    return store.insert_memory(
        c, mtype=MemType.SEMANTIC, content=text, confidence=0.9, salience=0.5, modality="asserted",
        observed_at="2026-12-01T00:00:00+00:00", session_id="s", source_turn_ids=[1], idem_key=key,
        details={"fact_key": "favorite_color", "value": text}, cues=["what colour?"], needs_review=False,
        sensitive=False, explicit=False, prompt_version="t")


def test_migration_and_insert(tmp_path):
    s = SQLiteStore(tmp_path / "a.db")
    with s.tx() as c:
        mid, seq = _insert(s, c, "teal")
    m = s.get_memory(mid)
    assert m["details"]["fact_key"] == "favorite_color" and m["cues"] == ["what colour?"]
    assert s.outbox_pending()[0]["memory_id"] == mid
    assert s.fts_search("teal", [MemType.SEMANTIC])[0][0] == mid
    s.migrate()  # idempotent


def test_crash_mid_transaction_leaves_nothing(tmp_path):
    s = SQLiteStore(tmp_path / "a.db")
    with pytest.raises(RuntimeError):
        with s.tx() as c:
            _insert(s, c, "teal")
            raise RuntimeError("killed")
    assert s.q("SELECT COUNT(*) FROM memories")[0][0] == 0
    assert s.q("SELECT COUNT(*) FROM outbox")[0][0] == 0
    assert s.q("SELECT COUNT(*) FROM memories_fts")[0][0] == 0


def test_idempotency_key_unique(tmp_path):
    s = SQLiteStore(tmp_path / "a.db")
    k = idempotency_key("s", [1], "semantic", "teal")
    with s.tx() as c:
        _insert(s, c, "teal", k)
    with pytest.raises(Exception):
        with s.tx() as c:
            _insert(s, c, "teal", k)
    assert s.idem_exists(k)


@pytest.fixture(params=["fake", "qdrant"])
def index(request, tmp_path):
    if request.param == "fake":
        yield FakeIndex()
    else:
        idx = QdrantIndex(str(tmp_path / "q"))
        yield idx
        idx.close()


def test_vector_index_contract(index):
    index.ensure("c", 3)
    index.upsert("c", [
        Point("00000000-0000-0000-0000-000000000001", [1, 0, 0], {"memory_id": "a", "status": "active", "kind": "content"}),
        Point("00000000-0000-0000-0000-000000000002", [0, 1, 0], {"memory_id": "b", "status": "superseded", "kind": "content"}),
        Point("00000000-0000-0000-0000-000000000003", [0.9, 0.1, 0], {"memory_id": "a", "status": "active", "kind": "cue"}),
    ])
    assert index.count("c") == 3
    hits = index.search("c", [1, 0, 0], 10, Filters(must={"status": "active"}))
    assert {h.payload["memory_id"] for h in hits} == {"a"}
    hits = index.search("c", [0, 1, 0], 10, Filters(must={"status": ["active", "superseded"], "kind": ["content"]}))
    assert hits[0].payload["memory_id"] == "b"
    assert index.get("c", ["00000000-0000-0000-0000-000000000002"])[0].payload["memory_id"] == "b"
    index.delete_memory("c", "a")
    assert index.count("c") == 1
    index.delete("c", ["00000000-0000-0000-0000-000000000002"])
    assert index.count("c") == 0
