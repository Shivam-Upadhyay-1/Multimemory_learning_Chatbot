"""Regression tests for the accuracy pass: question-shaped cues, query decomposition, subject-clash exclusion,
abstention checker wording."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.read.query_understanding import QueryUnderstanding, decompose
from memory.schemas import MemType, Turn, iso, utcnow
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex
from memory.write.cues import template_cues

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.checks import ABSTAIN  # noqa: E402


@pytest.fixture
def svc(tmp_path):
    s = make_settings(tmp_path)
    service = MemoryService(s, llm=ScriptedLLM(), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
    yield service
    service.close()


def fact(svc, key, value, content, cues=()):
    with svc.store.tx() as c:
        mid, _ = svc.store.insert_memory(c, mtype=MemType.SEMANTIC, content=content, confidence=0.9, salience=0.5,
                                         modality="asserted", observed_at=iso(utcnow()), session_id="s",
                                         source_turn_ids=[], idem_key=content, details={"fact_key": key, "value": value},
                                         cues=list(cues), needs_review=False, sensitive=False, explicit=False,
                                         prompt_version="t")
    svc.worker.drain()
    return mid


def trace(svc, b):
    return json.loads(svc.store.q("SELECT candidates FROM retrieval_log WHERE id=?", (b.trace_id,))[0][0])


def test_template_cues_are_questions():
    assert "where do I live?" in template_cues("semantic", "The user lives in Pune.", {"fact_key": "home_city"})
    assert template_cues("semantic", "x", {"fact_key": "favorite_food"})[0] == "what is my favorite food?"
    assert "tell me about jsPsych" in template_cues("semantic", "x", {"fact_key": "used_for", "subject": "jsPsych"})
    assert template_cues("procedural", "x", {"trigger_text": "always"}) == []


def test_memories_without_cues_get_them_and_are_reindexed(svc):
    mid = fact(svc, "home_city", "Pune", "The user lives in Pune.")
    assert svc.backfill_cues() == 3                                       # three template cues added
    svc.worker.drain()
    cues = [r[0] for r in svc.store.q("SELECT text FROM cues WHERE memory_id=?", (mid,))]
    assert "where do I live?" in cues
    b = svc.retrieve_context("where do I live?", "s")
    assert mid in {s["memory_id"] for s in b.selected}
    assert svc.backfill_cues() == 0                                       # idempotent


def test_writer_adds_template_cues_when_extractor_gives_none(tmp_path):
    s = make_settings(tmp_path)
    rec = {"type": "semantic", "content": "The user lives in Pune.", "fact_key": "home_city", "value": "Pune",
           "confidence": 0.9}
    svc = MemoryService(s, llm=ScriptedLLM({"I live in Pune": [rec]}), embedder=HashEmbedder(), index=FakeIndex(),
                        store=SQLiteStore(s.paths.db), start_worker=False)
    try:
        t = svc.add_turn(Turn(role="user", text="I live in Pune", session_id="s"))
        mid = svc.write_turn(t, mode="sync", context=[]).items[0].memory_id
        assert svc.store.q("SELECT COUNT(*) FROM cues WHERE memory_id=?", (mid,))[0][0] == 3
    finally:
        svc.close()


@pytest.mark.parametrize("q,parts", [
    ("Tell me my name, my job and where I live.", ["Tell me my name", "my job", "where I live"]),
    ("what did we test and how did it go?", ["what did we test", "how did it go"]),
    ("what is my favourite colour?", []),
    ("Tell me about Romeo and Juliet", []),
    ("How do I merge two dicts and sort them?", []),
])
def test_decomposition(q, parts):
    assert decompose(q) == parts


def test_multi_part_question_finds_every_fact(svc):
    ids = [fact(svc, "user_name", "Arjun", "The user's name is Arjun.", ["what is my name?"]),
           fact(svc, "job_title", "data engineer", "The user works as a data engineer.", ["what is my job?"]),
           fact(svc, "home_city", "Pune", "The user lives in Pune.", ["where do I live?"])]
    plan = QueryUnderstanding().tier1("Tell me my name, my job and where I live.")
    assert plan.expects_multiple and len(plan.subqueries) == 3
    b = svc.retrieve_context("Tell me my name, my job and where I live.", "s")
    assert set(ids) <= {s["memory_id"] for s in b.selected}


def test_same_modifier_different_subject_is_excluded(svc):
    teal = fact(svc, "favorite_color", "teal", "The user's favourite colour is teal.",
                ["what's my favourite colour?", "what is my favourite?"])
    b = svc.retrieve_context("What is my favourite movie?", "s")
    assert teal not in {s["memory_id"] for s in b.selected} and "teal" not in b.text
    c = [x for x in trace(svc, b) if x["id"] == teal]
    assert not c or (c[0]["relevance"] < 0.3 and c[0]["feat"]["key_none"] == 1.0)
    assert teal in {s["memory_id"] for s in svc.retrieve_context("what's my favourite colour?", "s").selected}


def test_abstention_checker_accepts_a_record():
    for a in ("I don't have a record of your locker number.", "I don’t have any record of that.".replace("’", "'"),
              "I do not have a record of it."):
        assert ABSTAIN.search(a)


def test_forget_reaches_transcript_working_memory_and_logs(tmp_path):
    from memory.runtime import RagRuntime
    s = make_settings(tmp_path)
    rec = {"type": "semantic", "content": "The user's locker number is 318.", "fact_key": "locker_number",
           "value": "318", "confidence": 0.95}
    svc = MemoryService(s, llm=ScriptedLLM({"Remember that my locker number is 318.": [rec]}), embedder=HashEmbedder(),
                        index=FakeIndex(), store=SQLiteStore(s.paths.db), start_worker=False)
    seen = []

    def chat(messages):
        seen.append(messages)
        last = messages[-1]["content"]
        return "Saved: your locker number is 318." if "Remember" in last else "OK."
    svc.llm.chat_handler = chat
    rt = RagRuntime(svc)
    try:
        rt.process_message("Remember that my locker number is 318.", "monday")
        r = rt.process_message("Forget my locker number.", "monday")
        assert r.receipt.items[0].state == "forgotten"
        forget_ctx = "\n".join(m["content"] for m in seen[-1] if m["role"] == "system")
        assert "318" not in forget_ctx                                         # receipt withholds the content
        rt.process_message("What is my locker number?", "friday")             # new session, same topic
        sent = "\n".join(m["content"] for m in seen[-1])
        assert "318" not in sent                                               # nothing reaches the LLM
        q = lambda sql: svc.store.q(sql)[0][0]  # noqa: E731
        assert q("SELECT COUNT(*) FROM turns WHERE text LIKE '%318%'") == 0
        assert q("SELECT COUNT(*) FROM retrieval_log WHERE answer LIKE '%318%' OR context_text LIKE '%318%' "
                 "OR candidates LIKE '%318%'") == 0
        assert q("SELECT COUNT(*) FROM memory_events WHERE metadata_json LIKE '%318%'") == 0
        assert q("SELECT COUNT(*) FROM wm_branches WHERE notes LIKE '%318%' OR summary LIKE '%318%'") == 0
        ev = svc.store.events(event_type="forgotten")[0]["metadata"]["purged"]
        assert ev["turns"] >= 2
    finally:
        rt.close()


def test_save_claim_checker_accepts_colon_and_dash():
    from eval.checks import SAVED
    for a in ("Saved: your reference code is QX-4471.", "Noted — teal it is.", "Saved.", "I've saved that."):
        assert SAVED.search(a), a
    assert not SAVED.search("Teal, nice choice.")
