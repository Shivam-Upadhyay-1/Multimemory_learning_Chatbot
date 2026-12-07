"""Retention / decay / reinforcement (B7) and the research event log (B8).
Uses HashEmbedder + FakeIndex only, so it runs without loading sentence-transformers."""
from __future__ import annotations

from datetime import timedelta

import pytest

from conftest import ScriptedLLM, make_settings
from memory.schemas import MemType, Status, Turn, iso, utcnow
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex
from memory.embedder import HashEmbedder


@pytest.fixture
def svc(tmp_path):
    s = make_settings(tmp_path)
    service = MemoryService(s, llm=ScriptedLLM(), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
    yield service
    service.close()


def add(svc, content, *, mtype=MemType.EPISODIC, importance=0.4, explicit=False, durability="durable", age_days=0):
    st = svc.store
    with st.tx() as c:
        details = {"semantic": {"fact_key": f"k_{content[:8]}", "value": content},
                   "procedural": {"trigger": "always", "instruction": content}}.get(mtype.value, {"title": content})
        mid, _ = st.insert_memory(
            c, mtype=mtype, content=content, confidence=0.7, salience=0.5, modality=None,
            observed_at=iso(utcnow()), session_id="s", source_turn_ids=[], idem_key=content,
            details=details, cues=[], needs_review=False, sensitive=False, explicit=explicit,
            prompt_version="t", importance=importance, durability=durability,
            stability_days=svc.settings.retention.stability_for(mtype.value, durability))
        if age_days:
            old = iso(utcnow() - timedelta(days=age_days))
            c.execute("UPDATE memories SET created_at=?, last_reinforced_at=? WHERE id=?", (old, old, mid))
    return mid


def status(svc, mid):
    return svc.store.get_memory(mid)["status"]


def test_migration_adds_fields_and_created_event(svc):
    mid = add(svc, "user visited Kyoto", importance=0.6)
    m = svc.store.get_memory(mid)
    assert m["importance"] == 0.6 and m["strength"] == 1.0 and m["durability"] == "durable"
    ev = svc.events(mid)
    assert [e["event_type"] for e in ev] == ["created"]
    assert ev[0]["metadata"]["type"] == "episodic"


def test_old_unused_unimportant_memory_is_archived_not_deleted(svc):
    mid = add(svc, "user had a sandwich for lunch", importance=0.2, age_days=60)
    rep = svc.run_retention()
    assert mid in rep.archived
    m = svc.store.get_memory(mid)
    assert m["status"] == "archived" and m["content"] == "user had a sandwich for lunch"
    assert m["archived_reason"].startswith("low retention score")
    types = [e["event_type"] for e in svc.events(mid)]
    assert "archived" in types and "decayed" in types
    assert svc.events(event_type="retention_pass")


def test_important_and_pinned_memories_survive_decay(svc):
    important = add(svc, "user is building a cognitive AI research project", importance=0.9, age_days=365)
    pinned = add(svc, "always answer with examples", mtype=MemType.PROCEDURAL, importance=0.3,
                 explicit=True, age_days=365)
    svc.run_retention()
    assert status(svc, important) == "active"
    assert status(svc, pinned) == "active"


def test_recent_memory_is_never_archived(svc):
    mid = add(svc, "user mentioned a passing remark", importance=0.1)
    svc.run_retention()
    assert status(svc, mid) == "active"


def test_old_but_moderately_important_fact_is_not_forgotten_just_for_age(svc):
    mid = add(svc, "user lives in Pune", mtype=MemType.SEMANTIC, importance=0.6, age_days=20)
    svc.run_retention()
    assert status(svc, mid) == "active"


def test_temporary_information_fades_fast(svc):
    temp = add(svc, "user is hungry right now", durability="temporary", importance=0.3, age_days=3)
    durable = add(svc, "user started learning Rust", importance=0.3, age_days=3)
    rep = svc.run_retention()
    assert temp in rep.archived
    assert status(svc, durable) == "active"


def test_reinforcement_restores_strength_and_slows_decay(svc):
    mid = add(svc, "user prefers tea", mtype=MemType.SEMANTIC, importance=0.4, age_days=10)
    before = svc.store.get_memory(mid)
    with svc.store.tx() as c:
        svc.store.reinforce(c, mid, "said tea again", None, svc.settings.retention.stability_growth)
    after = svc.store.get_memory(mid)
    assert after["reinforcement_count"] == 1
    assert after["stability_days"] == pytest.approx(before["stability_days"] * 1.5)
    eng = svc.retention
    assert eng.current_strength(after, utcnow()) > eng.current_strength(before, utcnow())
    assert "reinforced" in [e["event_type"] for e in svc.events(mid)]


def test_retrieval_touch_logs_event_and_resets_clock(svc):
    mid = add(svc, "user tested memory recall", importance=0.3, age_days=30)
    weak = svc.retention.current_strength(svc.store.get_memory(mid), utcnow())
    svc.store.touch([mid], "trace-1")
    m = svc.store.get_memory(mid)
    assert m["access_count"] == 1 and m["last_accessed_at"]
    assert svc.retention.current_strength(m, utcnow()) > weak
    ev = svc.events(mid, "retrieved")
    assert ev and ev[0]["metadata"]["trace_id"] == "trace-1"


def test_restore_brings_archived_memory_back(svc):
    mid = add(svc, "user had coffee once", importance=0.1, age_days=90)
    svc.run_retention()
    assert status(svc, mid) == "archived"
    svc.retention.restore(mid)
    assert status(svc, mid) == "active"
    assert svc.store.get_memory(mid)["strength"] == 1.0
    assert "restored" in [e["event_type"] for e in svc.events(mid)]


def test_dry_run_changes_nothing(svc):
    mid = add(svc, "user ate pasta", importance=0.1, age_days=90)
    rep = svc.run_retention(dry_run=True)
    assert mid in rep.archived and status(svc, mid) == "active"
    assert not svc.events(event_type="retention_pass")


def _write(tmp_path, text, record):
    s = make_settings(tmp_path)
    svc = MemoryService(s, llm=ScriptedLLM({text: [record]}), embedder=HashEmbedder(), index=FakeIndex(),
                        store=SQLiteStore(s.paths.db), start_worker=False)
    t = svc.add_turn(Turn(role="user", text=text, session_id="s"))
    return svc, svc.write_turn(t, mode="sync", context=[])


def test_temporary_info_stays_in_working_memory_not_long_term(tmp_path):
    svc, rec = _write(tmp_path, "I'm hungry right now", {"type": "episodic", "content": "The user is hungry.",
                                                         "confidence": 0.9, "title": "hungry", "importance": 0.2})
    try:
        assert rec.items[0].state == "working-only" and rec.items[0].memory_id is None
        assert rec.items[0].gate["action"] == "working"
        assert svc.store.q("SELECT COUNT(*) FROM memories")[0][0] == 0
    finally:
        svc.close()


def test_important_temporary_info_is_stored_but_fades_fast(tmp_path):
    svc, rec = _write(tmp_path, "I'm at the hospital right now for surgery",
                      {"type": "episodic", "content": "The user is at the hospital for surgery.", "confidence": 0.9,
                       "title": "hospital", "importance": 0.9})
    try:
        m = svc.store.get_memory(rec.items[0].memory_id)
        assert m["durability"] == "temporary"
        assert m["stability_days"] == svc.settings.retention.temporary_stability_days
        assert m["importance"] == pytest.approx(0.9)
    finally:
        svc.close()


def test_feedback_and_forget_are_logged(svc):
    mid = add(svc, "user likes jazz", mtype=MemType.SEMANTIC)
    svc.apply_feedback("r1", "up", mid)
    svc.store.forget(mid)
    types = [e["event_type"] for e in svc.events(mid)]
    assert "feedback" in types and "forgotten" in types
    assert Status(svc.store.get_memory(mid)["status"]) == Status.TOMBSTONED
