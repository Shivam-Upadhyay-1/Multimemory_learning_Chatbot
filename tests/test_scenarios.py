"""PRD Tests 2–9 as end-to-end write → retrieve scenarios (fake LLM, real embeddings, fake vector DB).

Each scenario asserts on the storage layer AND on the composed context the chat model would see.
"""
from __future__ import annotations

from memory.schemas import Turn

EVENT_A = "Earlier today we tested whether you remember my favourite colour, and you got it right."
EVENT_B = "We also ran a second test where you had to retrieve a fact by meaning; you passed that too."

SCRIPT = {
    EVENT_A: [dict(type="episodic", content="The user tested whether the assistant remembers their favourite colour; the assistant answered correctly.",
                   confidence=0.9, title="Favourite-colour memory test", outcome="assistant answered correctly",
                   occurred_at="today", cues=["what did we test earlier?", "did you pass the colour test?"])],
    EVENT_B: [dict(type="episodic", content="The user ran a semantic-retrieval test where the assistant had to retrieve a fact by meaning; it passed.",
                   confidence=0.9, title="Semantic retrieval test", outcome="assistant passed",
                   occurred_at="today", cues=["what was the second test?", "did the retrieval test pass?"])],
    "My favourite colour is teal.": [dict(type="semantic", content="The user's favourite colour is teal.", confidence=0.95,
                                          fact_key="favourite_colour", value="teal", modality="asserted",
                                          cues=["what is my favourite colour?"])],
    "Actually my favourite colour is lavender now.": [dict(type="semantic", content="The user's favourite colour is lavender.",
                                                           confidence=0.95, fact_key="favorite_color", value="lavender",
                                                           modality="asserted", cues=["what is my favourite colour?"])],
    "I'm thinking about learning Japanese.": [dict(type="semantic", content="The user is considering learning Japanese.",
                                                   confidence=0.8, fact_key="learning_language", value="Japanese",
                                                   modality="considering", cues=["what language am I learning?"])],
    "I'm learning Spanish.": [dict(type="semantic", content="The user is learning Spanish.", confidence=0.9,
                                   fact_key="learning_language", value="Spanish", modality="asserted")],
    "Remember that my reference code is QX-4471.": [dict(type="semantic", content="The user's reference code is QX-4471.",
                                                         confidence=0.95, fact_key="reference_code", value="QX-4471",
                                                         modality="asserted", cues=["what is my reference code?"])],
    "From now on, when I ask about code, answer in short bullet points.": [
        dict(type="procedural", content="When the user asks about code, answer in short bullet points.", confidence=0.9,
             trigger="the user asks a programming or code question", instruction="answer in short bullet points",
             scope="global", cues=["how do I sort a dictionary in Python?", "fix this JavaScript error",
                                   "write a SQL query that joins two tables"])],
    "my api key is sk-abcdefghijklmnopqrstuvwx": [dict(type="semantic", content="The user's API key is sk-abcdefghijklmnopqrstuvwx",
                                                       confidence=0.9, fact_key="api_key", value="sk-abcdefghijklmnopqrstuvwx",
                                                       sensitive=True)],
}


def say(svc, text, mode="sync", session="s1"):
    t = svc.add_turn(Turn(role="user", text=text, session_id=session))
    return svc.write_turn(t, mode=mode)


# ---------------------------------------------------------------- Test 9: multiple events, set recall
def test_two_similar_events_both_stored_and_both_recalled(make_service):
    svc = make_service(SCRIPT)
    r1, r2 = say(svc, EVENT_A), say(svc, EVENT_B)
    assert r1.items[0].state == "stored+indexed" and r2.items[0].state == "stored+indexed"
    assert svc.store.q("SELECT COUNT(*) FROM memories WHERE type='episodic' AND status='active'")[0][0] == 2

    b = svc.retrieve_context("Recall both events we tested")
    assert b.plan.intent == "enumeration"
    assert "2 matching events found" in b.text
    a_pos, b_pos = b.text.find("Favourite-colour memory test"), b.text.find("Semantic retrieval test")
    assert 0 <= a_pos < b_pos, b.text           # chronological order


def test_exact_event_replay_is_not_merged_into_another(make_service):
    svc = make_service(SCRIPT)
    say(svc, EVENT_A)
    r = say(svc, EVENT_A)            # same words, new turn → new event, linked related, needs review
    assert r.items[0].state == "stored+indexed" and r.items[0].needs_review
    assert svc.store.q("SELECT COUNT(*) FROM memories WHERE type='episodic'")[0][0] == 2
    assert svc.store.q("SELECT COUNT(*) FROM memory_links WHERE relation='related'")[0][0] == 1


# ---------------------------------------------------------------- Tests 3/5: update + history
def test_fact_supersession_keeps_history(make_service):
    svc = make_service(SCRIPT)
    say(svc, "My favourite colour is teal.")
    r = say(svc, "Actually my favourite colour is lavender now.")
    assert "supersede" in r.items[0].note
    rows = svc.store.active_facts_by_key("favorite_color", include_history=True)
    assert [(x["value"], x["status"]) for x in rows] == [("teal", "superseded"), ("lavender", "active")]

    b = svc.retrieve_context("What is my favourite colour?")
    assert "favorite color: lavender" in b.text and "was: teal" in b.text
    assert "teal (" not in b.text.split("FACTS (current)")[1].split("\n")[1].split("was:")[0]

    h = svc.retrieve_context("What was my favourite colour before it changed?")
    assert h.plan.wants_history and "FACT HISTORY" in h.text and "teal" in h.text


def test_same_fact_twice_reinforces(make_service):
    svc = make_service(SCRIPT)
    say(svc, "My favourite colour is teal.")
    r = say(svc, "My favourite colour is teal.")
    assert r.items[0].state == "reinforced"
    assert svc.store.q("SELECT COUNT(*) FROM memories")[0][0] == 1
    assert svc.store.q("SELECT COUNT(*) FROM memory_evidence")[0][0] == 1


# ---------------------------------------------------------------- Test 4: unknown → explicit NOT FOUND
def test_unknown_fact_gives_not_found(make_service):
    svc = make_service(SCRIPT)
    say(svc, "My favourite colour is teal.")
    b = svc.retrieve_context("What is my favourite movie?")
    assert "NOT FOUND" in b.text and "favorite movie" in b.text
    assert "teal" not in b.text                    # a fact about another subject must not answer it


def test_general_question_does_not_abstain(make_service):
    svc = make_service(SCRIPT)
    say(svc, "My favourite colour is teal.")
    b = svc.retrieve_context("What is the capital of France?")
    assert b.plan.intent == "general" and "NOT FOUND" not in b.text


# ---------------------------------------------------------------- Test 6: considering vs decided
def test_considering_never_supersedes(make_service):
    svc = make_service(SCRIPT)
    say(svc, "I'm learning Spanish.")
    say(svc, "I'm thinking about learning Japanese.")
    rows = svc.store.active_facts_by_key("learning_language")
    assert sorted((x["value"], x["modality"]) for x in rows) == [("Japanese", "considering"), ("Spanish", "asserted")]
    b = svc.retrieve_context("What language am I learning?")
    assert "considering — NOT a decided fact" in b.text


# ---------------------------------------------------------------- Test 2: exact code recall
def test_reference_code_exact_recall(make_service):
    svc = make_service(SCRIPT)
    say(svc, "My favourite colour is teal.")
    r = say(svc, "Remember that my reference code is QX-4471.")
    assert r.explicit and r.items[0].state == "stored+indexed"
    b = svc.retrieve_context("what was the code QX-4471 for?")
    assert "QX-4471" in b.text
    b2 = svc.retrieve_context("What is my reference code?")
    assert "QX-4471" in b2.text


# ---------------------------------------------------------------- receipts (FR-W3, P5)
def test_receipt_says_pending_when_worker_stopped(make_service):
    svc = make_service(SCRIPT)
    svc.worker.paused = True
    r = say(svc, "Remember that my reference code is QX-4471.")
    assert r.items[0].state == "stored+pending"
    from memory.read.composer import render_receipt
    assert "NOT yet searchable" in "\n".join(render_receipt(r))
    svc.worker.paused = False
    svc.worker.drain()
    assert svc.store.index_state(r.items[0].memory_id) == "indexed"


def test_secrets_not_auto_extracted(make_service):
    svc = make_service(SCRIPT)
    r = say(svc, "my api key is sk-abcdefghijklmnopqrstuvwx")
    assert r.items[0].state == "skipped" and "secret" in r.items[0].note


# ---------------------------------------------------------------- procedural triggers
def test_instruction_fires_on_trigger_only(make_service):
    svc = make_service(SCRIPT)
    say(svc, "From now on, when I ask about code, answer in short bullet points.")
    on = svc.retrieve_context("How do I reverse a list in Python code?")
    assert "INSTRUCTIONS TO FOLLOW" in on.text and "bullet" in on.text
    on2 = svc.retrieve_context("Write a function to sort numbers in JavaScript")   # no shared keyword: via cues
    assert "INSTRUCTIONS TO FOLLOW" in on2.text, on2.text
    off = svc.retrieve_context("What is my favourite colour?")
    assert "INSTRUCTIONS TO FOLLOW" not in off.text


# ---------------------------------------------------------------- forget (FR-L3), traces (P7)
def test_forget_removes_everywhere(make_service):
    svc = make_service(SCRIPT)
    say(svc, "Remember that my reference code is QX-4471.")
    r = svc.forget("my reference code")
    assert r.items and r.items[0].state == "forgotten"
    b = svc.retrieve_context("What is my reference code?")
    assert "QX-4471" not in b.text


def test_every_retrieval_is_traced(make_service):
    svc = make_service(SCRIPT)
    say(svc, "My favourite colour is teal.")
    b = svc.retrieve_context("What is my favourite colour?")
    row = svc.store.q("SELECT query, candidates, context_text FROM retrieval_log WHERE id=?", (b.trace_id,))[0]
    assert row["query"] == "What is my favourite colour?" and row["context_text"] == b.text and "relevance" in row["candidates"]


def test_vector_db_rebuildable_from_sqlite(make_service):
    svc = make_service(SCRIPT)
    say(svc, EVENT_A)
    say(svc, "My favourite colour is teal.")
    before = svc.health()["vectors"]
    for col in list(svc.index.cols):
        svc.index.drop(col)
    for mid in [r[0] for r in svc.store.q("SELECT id FROM memories")]:
        svc.worker.index_memory(svc.store.get_memory(mid))
    assert svc.health()["vectors"] == before
