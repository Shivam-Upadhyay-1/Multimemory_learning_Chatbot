"""Memory Gate (TAS §5.4): store / update / consolidate / working-only / discard, each with confidence + explanation.
HashEmbedder + FakeIndex: fast and deterministic."""
from __future__ import annotations

import pytest

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.read.composer import render_receipt
from memory.schemas import Turn
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex


def fact(content, key, value, **kw):
    return {"type": "semantic", "content": content, "fact_key": key, "value": value, "confidence": 0.9, **kw}


def event(content, title, **kw):
    return {"type": "episodic", "content": content, "title": title, "confidence": 0.9, **kw}


@pytest.fixture
def make(tmp_path):
    made = []

    def _make(script, **gate):
        s = make_settings(tmp_path / str(len(made)))
        for k, v in gate.items():
            setattr(s.gate, k, v)
        svc = MemoryService(s, llm=ScriptedLLM(script), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
        made.append(svc)
        return svc
    yield _make
    for s in made:
        s.close()


def write(svc, text, sid="s", observe=True):
    t = svc.add_turn(Turn(role="user", text=text, session_id=sid))
    if observe:
        svc.wm.observe_user(t)
    return svc.write_turn(t, mode="sync", context=[])


def gate_events(svc):
    return svc.store.events(event_type="gate_decision")


def test_durable_fact_is_stored_with_explanation_and_factors(make):
    svc = make({"I live in Pune": [fact("The user lives in Pune.", "home_city", "Pune", importance=0.8)]})
    item = write(svc, "I live in Pune").items[0]
    assert item.state.startswith("stored") and item.gate["action"] == "store"
    assert "stored in long-term memory" in item.gate["explanation"]
    assert set(item.gate["factors"]) == {"importance", "relevance", "novelty", "repetition", "confidence",
                                         "temporal", "usefulness"}
    assert 0.5 <= item.gate["confidence"] <= 0.95
    ev = gate_events(svc)[0]
    assert ev["memory_id"] == item.memory_id and ev["metadata"]["action"] == "store"


def test_event_is_stored_as_an_episode(make):
    svc = make({"We tested recall today": [event("The user tested memory recall.", "recall test", importance=0.6)]})
    assert "stored as an episode" in write(svc, "We tested recall today").items[0].gate["explanation"]


def test_explicit_instruction_overrides_the_score(make):
    svc = make({"Remember that my locker is 42": [fact("The user's locker is 42.", "locker_number", "42",
                                                        importance=0.05)]})
    item = write(svc, "Remember that my locker is 42").items[0]
    assert item.gate["action"] == "store" and item.gate["rule"] == "explicit" and item.gate["confidence"] == 0.95


def test_repetition_and_change_are_updates(make):
    svc = make({"My favourite colour is teal": [fact("Favourite colour is teal.", "favorite_color", "teal")],
                "Teal is my favourite colour": [fact("Favourite colour is teal.", "favorite_color", "teal")],
                "My favourite colour is green these days": [fact("Favourite colour is green.", "favorite_color", "green")]})
    write(svc, "My favourite colour is teal")
    again = write(svc, "Teal is my favourite colour").items[0]
    assert again.state == "reinforced" and again.gate["action"] == "update" and again.gate["rule"] == "reinforce"
    changed = write(svc, "My favourite colour is green these days").items[0]
    assert changed.gate["action"] == "update" and changed.gate["rule"] == "supersede"


def test_tentative_fact_becomes_a_consolidation_candidate(make):
    svc = make({"I'm thinking about learning Japanese": [
        fact("The user is considering learning Japanese.", "learning_language", "Japanese", modality="considering")]})
    item = write(svc, "I'm thinking about learning Japanese").items[0]
    assert item.gate["action"] == "consolidate" and "tentative" in item.gate["explanation"]
    assert svc.store.q("SELECT consolidation_candidate FROM memories WHERE id=?", (item.memory_id,))[0][0] == 1


def test_repeated_experience_becomes_a_consolidation_candidate(make):
    msg = "I went running in the park this morning again"
    svc = make({msg: [event("The user went running in the park.", "run", importance=0.5)]})
    for earlier in ("I went running in the park this morning", "Went running in the park this morning, felt great"):
        t = svc.add_turn(Turn(role="user", text=earlier, session_id="s"))
        svc.wm.observe_user(t)
    item = write(svc, msg).items[0]
    assert item.gate["action"] == "consolidate" and item.gate["rule"] == "repeated-event"
    assert item.gate["factors"]["repetition"] > 0


def test_temporary_info_kept_in_working_memory_and_shown_in_context(make):
    svc = make({"I'm tired right now": [event("The user is tired.", "tired", importance=0.2)]})
    rec = write(svc, "I'm tired right now")
    item = rec.items[0]
    assert item.state == "working-only" and item.gate["action"] == "working" and item.memory_id is None
    ctx = svc.wm.build_context("s", "anything else?")
    assert "Noted for this conversation only" in ctx.text and "The user is tired." in ctx.text
    assert "NOT saved long-term" in "\n".join(render_receipt(rec))
    assert svc.store.events(event_type="wm_note_added")


def test_mid_score_goes_to_working_memory_low_score_is_discarded(make):
    svc = make({"meh": [event("The user said meh.", "meh", importance=0.3)]}, store_threshold=0.95,
               discard_threshold=0.30)
    assert write(svc, "meh").items[0].gate["action"] == "working"
    svc2 = make({"meh": [event("The user said meh.", "meh", importance=0.3)]}, store_threshold=0.99,
                discard_threshold=0.98)
    item = write(svc2, "meh").items[0]
    assert item.gate["action"] == "discard" and item.state == "skipped" and "low value" in item.gate["explanation"]


def test_secrets_and_low_confidence_are_discarded(make):
    svc = make({"my api key is sk-abc123xyz": [fact("The user's API key is sk-abc123xyz.", "api_key", "sk-abc123xyz",
                                                    sensitive=True)],
                "maybe I like jazz": [fact("The user may like jazz.", "music", "jazz", confidence=0.2)]})
    sec = write(svc, "my api key is sk-abc123xyz").items[0]
    assert sec.gate["action"] == "discard" and sec.gate["rule"] == "secret"
    low = write(svc, "maybe I like jazz").items[0]
    assert low.gate["action"] == "discard" and low.gate["rule"] == "low-confidence"
    assert svc.store.q("SELECT COUNT(*) FROM memories")[0][0] == 0


def test_every_decision_is_logged_for_research_mode(make):
    svc = make({"I live in Pune and I'm tired right now": [
        fact("The user lives in Pune.", "home_city", "Pune", importance=0.8),
        event("The user is tired.", "tired", importance=0.2)]})
    write(svc, "I live in Pune and I'm tired right now")
    actions = sorted(e["metadata"]["action"] for e in gate_events(svc))
    assert actions == ["store", "working"]
    assert all("factors" in e["metadata"] and e["reason"] for e in gate_events(svc))
