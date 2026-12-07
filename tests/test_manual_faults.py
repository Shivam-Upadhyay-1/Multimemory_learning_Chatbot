"""Faults found in manual testing (2026-12-06): key-name synonyms, off-topic memories in context, short/long-term
memory switches, clearing short-term memory, token-saving LLM settings."""
from __future__ import annotations

import pytest

from conftest import ScriptedLLM, make_settings
from memory.config import Settings
from memory.llm import GrokClient
from memory.read.retrievers.semantic import _same_head
from memory.runtime import RagRuntime
from memory.attention.heuristic import HeuristicAttention
from memory.schemas import Candidate, MemType, QueryPlan, Turn, TypeBudget
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex
from test_accuracy_fixes import fact, trace


@pytest.fixture
def svc(tmp_path, st_embedder):
    s = make_settings(tmp_path)
    service = MemoryService(s, llm=ScriptedLLM(), embedder=st_embedder, index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
    yield service
    service.close()


def test_synonym_key_heads_do_not_clash():
    assert _same_head("type", "topic") and _same_head("city", "hometown")
    assert not _same_head("color", "movie")


def test_project_type_question_finds_project_topic_fact(svc):
    """'What kind of project…' was planned as project_type; the fact is stored as project_topic → was dropped."""
    fact(svc, "project_topic", "machine learning for healthcare applications",
         "The user is currently working on a project involving machine learning for healthcare applications.",
         cues=["what kind of project am I working on?", "what is my project topic?"])
    q = "What kind of project am I working on?"
    b = svc.retrieve_context(q, plan=svc.plan(q).model_copy(update={"fact_key_hints": ["project_type"]}))
    assert any("healthcare" in s["content"] for s in b.selected)
    assert not b.not_found


def test_clash_still_excludes_a_different_subject(svc):
    fact(svc, "favorite_color", "blue", "The user's favourite colour is blue.")
    b = svc.retrieve_context("What is my favourite movie?")
    assert not any("blue" in s["content"] for s in b.selected)
    assert b.not_found


def test_single_subject_question_gets_no_off_topic_memories(svc):
    fact(svc, "favorite_color", "blue", "The user's favourite colour is blue.")
    fact(svc, "liked_programming_language", "Python", "The user likes Python programming.")
    fact(svc, "favorite_book_genre", "science fiction", "The user enjoys reading science fiction.")
    fact(svc, "research_interest", "neuroscience", "The user is interested in neuroscience.")
    b = svc.retrieve_context("What is my favourite colour?")
    contents = [s["content"] for s in b.selected]
    assert contents == ["The user's favourite colour is blue."]
    drops = [c["drop"] for c in trace(svc, b) if not c["selected"]]
    assert all(d for d in drops)


def _cand(i, rel, content):
    return Candidate(memory_id=str(i), type=MemType.SEMANTIC, seq_no=i, content=content, relevance=rel,
                     vector=[1.0 if j == i else 0.0 for j in range(8)])


def test_focus_drops_weak_extras_only_for_single_subject_questions():
    """Live trace: colour 1.00 selected, Python 0.55 / sci-fi 0.46 / neuroscience 0.45 also passed τ=0.38."""
    att = HeuristicAttention(Settings())
    budgets = {MemType.SEMANTIC: TypeBudget(weight=1.0, k=8, tokens=500, threshold=0.38)}
    cands = [_cand(1, 1.0, "colour blue"), _cand(2, 0.55, "likes Python"), _cand(3, 0.46, "sci-fi"),
             _cand(4, 0.45, "neuroscience")]
    sel, _ = att.select(QueryPlan(query="What is my favourite colour?"), att.rank(QueryPlan(query="q"), cands, budgets), budgets)
    assert [s.candidate.content for s in sel] == ["colour blue"]
    many = QueryPlan(query="Summarise my interests", expects_multiple=True)
    sel, _ = att.select(many, att.rank(many, cands, budgets), budgets)
    assert len(sel) == 4                                   # enumeration questions keep everything relevant


def test_multi_part_question_keeps_all_parts(svc):
    fact(svc, "favorite_color", "blue", "The user's favourite colour is blue.")
    fact(svc, "liked_programming_language", "Python", "The user likes Python programming.")
    b = svc.retrieve_context("What is my favourite colour and which programming language do I like?")
    joined = " ".join(s["content"] for s in b.selected)
    assert "blue" in joined and "Python" in joined


def test_long_term_off_reads_and_writes_nothing(svc):
    fact(svc, "favorite_color", "blue", "The user's favourite colour is blue.")
    seen = []
    svc.llm.chat_handler = lambda msgs: seen.append(msgs) or "ok"
    rt = RagRuntime(svc)
    res = rt.process_message("Remember that my locker number is 318.", "s1", long_term=False)
    assert res.receipt is not None and res.receipt.error and not res.receipt.items
    assert svc.store.q("SELECT COUNT(*) FROM memories WHERE content LIKE '%318%'")[0][0] == 0
    res = rt.process_message("What is my favourite colour?", "s1", long_term=False)
    assert not res.bundle.selected and "blue" not in seen[-1][1]["content"]


def test_short_term_off_sends_no_history(svc):
    seen = []
    svc.llm.chat_handler = lambda msgs: seen.append(msgs) or "ok"
    rt = RagRuntime(svc)
    rt.process_message("My secret test phrase is BLUE ORCHID 731.", "s1", long_term=False)
    rt.process_message("What was my secret test phrase?", "s1", short_term=False, long_term=False)
    assert all("ORCHID" not in m["content"] for m in seen[-1])
    rt.process_message("What was my secret test phrase?", "s1", long_term=False)     # on → in history
    assert any("ORCHID" in m["content"] for m in seen[-1][:-1])


def test_clear_short_term_wipes_working_memory(svc):
    rt = RagRuntime(svc)
    rt.process_message("My secret test phrase is BLUE ORCHID 731.", "s1", long_term=False)
    assert svc.store.q("SELECT COUNT(*) FROM wm_branches")[0][0] >= 1
    svc.wm.clear()
    for t in ("wm_branches", "wm_containers", "wm_turn_branches", "wm_turn_vectors", "wm_checkpoints"):
        assert svc.store.q(f"SELECT COUNT(*) FROM {t}")[0][0] == 0
    assert svc.wm.recall("secret test phrase") == []
    assert svc.store.q("SELECT COUNT(*) FROM memory_events WHERE event_type='wm_cleared'")[0][0] == 1


def test_llm_payload_uses_low_reasoning_and_aux_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    s = Settings()
    s.llm.api_key_env, s.llm.model = "GROQ_API_KEY", "openai/gpt-oss-120b"
    s.llm.reasoning_effort, s.llm.aux_model = "low", "openai/gpt-oss-20b"
    c = GrokClient(s)
    sent = []
    monkeypatch.setattr(c, "_post", lambda p: sent.append(p) or {"choices": [{"message": {"content": "ok"}}]})
    c.chat([{"role": "user", "content": "hi"}])
    assert sent[-1]["reasoning_effort"] == "low" and c.aux_model == "openai/gpt-oss-20b"


OLD_FLOW = ("When debugging my Python programs, I prefer to reproduce the error first, identify the exact line causing "
            "the problem, inspect the variables, fix the root cause and then rerun the complete program.")
NEW_FLOW = ("I want to update my debugging workflow. From now on, I want to inspect the traceback and variable values "
            "before changing any code.")


def _skill(content, how):
    return [dict(type="procedural", procedural_kind="skill", content=content, confidence=0.9, trigger="debugging Python programs",
                 instruction=how, scope="global", cues=["how do I debug my Python program?"])]


def test_updated_workflow_supersedes_the_old_one(make_service):
    svc = make_service({
        OLD_FLOW: _skill("The user debugs Python by reproducing the error, finding the line, inspecting variables, "
                         "fixing the root cause and rerunning.",
                         "reproduces the error, finds the exact line, inspects variables, fixes the root cause, reruns"),
        NEW_FLOW: _skill("The user debugs Python by inspecting the traceback and variable values before changing code.",
                         "inspects the traceback and variable values before changing any code"),
    })
    svc.write_turn(svc.add_turn(Turn(role="user", text=OLD_FLOW, session_id="s1")), mode="sync")
    rec = svc.write_turn(svc.add_turn(Turn(role="user", text=NEW_FLOW, session_id="s2")), mode="sync")
    assert rec.items and rec.items[0].state.startswith("stored"), rec.items
    rows = svc.store.q("SELECT content, status FROM memories WHERE type='procedural' ORDER BY seq_no")
    assert [r[1] for r in rows] == ["superseded", "active"] and "traceback" in rows[1][0]
