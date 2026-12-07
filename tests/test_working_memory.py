"""Working Memory (Module 01): active branch, topic switch, reactivation, many-to-many association,
containers (capacity → frozen + summary), checkpoints, recall (summary first, originals as fallback),
session memory preserved. HashEmbedder (bag-of-words) keeps it fast and deterministic."""
from __future__ import annotations

import pytest

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.llm import FakeLLM
from memory.runtime import RagRuntime
from memory.schemas import Turn
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex
from memory.working import CheckpointSummary

PY = ["Teach me Python classes and objects",
      "How does Python class inheritance work with objects",
      "Show Python classes inheritance with super method"]
DATA = "My research dataset has 5000 labelled images for the paper"


def build(tmp_path, llm=None, **wm):
    s = make_settings(tmp_path)
    for k, v in wm.items():
        setattr(s.working, k, v)
    svc = MemoryService(s, llm=llm or ScriptedLLM(), embedder=HashEmbedder(), index=FakeIndex(),
                        store=SQLiteStore(s.paths.db), start_worker=False)
    return svc


@pytest.fixture
def svc(tmp_path):
    s = build(tmp_path)
    yield s
    s.close()


def say(svc, text, sid="s1", reply="ok noted"):
    t = svc.add_turn(Turn(role="user", text=text, session_id=sid))
    d = svc.wm.observe_user(t)
    a = svc.add_turn(Turn(role="assistant", text=reply, session_id=sid))
    svc.wm.observe_assistant(a)
    return d, t


def events(svc, kind):
    return svc.store.events(event_type=kind)


def test_related_messages_continue_the_active_branch(svc):
    d0, _ = say(svc, PY[0])
    d1, _ = say(svc, PY[1])
    d2, _ = say(svc, "why?")                       # short follow-up stays in the thread
    assert d0.action == "new"
    assert d1.action == "continue" and d1.branch_id == d0.branch_id
    assert d2.action == "continue" and d2.branch_id == d0.branch_id
    assert len(events(svc, "wm_branch_created")) == 1


def test_topic_switch_parks_branch_and_old_topic_reactivates(svc):
    py, _ = say(svc, PY[0])
    say(svc, PY[1])
    data, _ = say(svc, DATA)
    assert data.action == "new" and data.branch_id != py.branch_id
    assert svc.wm._branch(py.branch_id)["status"] == "parked"
    assert events(svc, "wm_branch_parked")
    back, _ = say(svc, "Let's continue our Python classes inheritance discussion")
    assert back.action == "reactivate" and back.branch_id == py.branch_id
    assert back.past_reference
    assert svc.wm._branch(py.branch_id)["status"] == "active"
    assert svc.wm._branch(data.branch_id)["status"] == "parked"
    assert events(svc, "wm_branch_reactivated")


def test_context_uses_active_branch_turns_not_the_other_topic(svc):
    say(svc, PY[0], reply="Classes bundle data and behaviour.")
    say(svc, DATA, reply="Nice dataset.")
    d, t = say(svc, "Let's continue our Python classes discussion")
    ctx = svc.wm.build_context("s1", t.text, d)
    texts = [x.text for x in ctx.turns]
    assert PY[0] in texts and "Classes bundle data and behaviour." in texts
    assert "resumed from an earlier conversation" in ctx.text


def test_session_tail_kept_across_a_switch(svc):
    say(svc, PY[0])
    d, t = say(svc, DATA)
    ctx = svc.wm.build_context("s1", t.text, d)
    assert any(x.text == DATA for x in ctx.turns)       # this branch
    assert any(x.text == "ok noted" for x in ctx.turns)  # session tail (previous reply)


def test_message_associated_with_several_branches(tmp_path):
    svc = build(tmp_path, multi_assoc_threshold=0.2)
    try:
        say(svc, PY[0])
        say(svc, DATA)
        d, t = say(svc, "Use Python classes to load the research dataset images")
        rows = svc.store.q("SELECT branch_id, primary_ FROM wm_turn_branches WHERE turn_id=?", (t.id,))
        assert len(rows) >= 2 and sum(r["primary_"] for r in rows) == 1
        assert d.also
    finally:
        svc.close()


def test_new_session_can_resume_a_thread_from_an_old_session(svc):
    py, _ = say(svc, PY[0], sid="monday")
    say(svc, PY[1], sid="monday")
    d, _ = say(svc, "Can we continue the Python classes inheritance topic", sid="friday")
    assert d.action == "reactivate" and d.branch_id == py.branch_id
    assert svc.wm.active_branch("friday")["id"] == py.branch_id


def test_container_freezes_at_capacity_and_gets_a_summary(tmp_path):
    svc = build(tmp_path, container_capacity_tokens=40)
    try:
        for m in PY:
            say(svc, m)
        frozen = svc.store.q("SELECT * FROM wm_containers WHERE status='frozen'")
        assert frozen and events(svc, "wm_container_frozen")
        n_turns = svc.store.q("SELECT COUNT(*) FROM turns")[0][0]
        made = svc.wm.maintain()                         # ScriptedLLM has no summary → extractive fallback
        assert made["container"] >= 1
        c = svc.store.q("SELECT summary FROM wm_containers WHERE id=?", (frozen[0]["id"],))[0]
        assert c["summary"] and "Python" in c["summary"]
        ck = svc.store.q("SELECT method FROM wm_checkpoints WHERE level='container'")[0]
        assert ck["method"] == "extractive"
        assert svc.store.q("SELECT COUNT(*) FROM turns")[0][0] == n_turns   # session memory untouched
        # the active branch moved on to an open container
        b = svc.wm.active_branch("s1")
        assert svc.store.q("SELECT status FROM wm_containers WHERE id=?", (b["container_id"],))[0][0] == "open"
    finally:
        svc.close()


def test_segment_checkpoint_summarises_older_turns_with_llm(tmp_path):
    def js(messages, schema):
        assert schema is CheckpointSummary
        return CheckpointSummary(title="Python OOP basics", summary="The user learned Python classes and inheritance.",
                                 current_task="learn Python OOP", goals=["understand inheritance"])
    svc = build(tmp_path, llm=FakeLLM(json_handler=js), segment_tokens=10, recent_turns=2)
    try:
        for m in PY:
            say(svc, m)
        made = svc.wm.maintain("s1")
        assert made["segment"] == 1
        ck = svc.store.q("SELECT * FROM wm_checkpoints WHERE level='segment'")[0]
        assert ck["method"] == "llm" and len(eval(ck["turn_ids"])) == 4     # 6 turns − 2 kept raw
        b = svc.wm.active_branch("s1")
        assert b["title"] == "Python OOP basics" and b["current_task"] == "learn Python OOP"
        d, t = say(svc, "and what about multiple inheritance in Python classes")
        ctx = svc.wm.build_context("s1", t.text, d)
        assert "Current task: learn Python OOP" in ctx.text
        assert "The user learned Python classes and inheritance." in ctx.text
        assert len(ctx.turns) <= 2 + svc.settings.working.session_tail_turns
    finally:
        svc.close()


def test_recall_falls_back_to_original_messages_when_no_summary(svc):
    say(svc, "The dataset we picked is CIFAR10 with 60000 images", reply="Good choice.")
    say(svc, PY[0])
    hits = svc.wm.recall("which dataset did we pick, CIFAR10 images?", exclude_branch=svc.wm.active_branch("s1")["id"])
    assert hits and hits[0]["kind"] == "original" and "CIFAR10" in hits[0]["text"]
    assert "Good choice." in hits[0]["text"]


def test_past_reference_with_nothing_found_says_so(svc):
    say(svc, PY[0])
    d, t = say(svc, "What was the zebra genome thing we discussed earlier?")
    ctx = svc.wm.build_context("s1", t.text, d)
    assert "no matching earlier discussion was found" in ctx.text


def test_runtime_sends_working_memory_and_branch_history(tmp_path):
    seen = {}

    def chat(messages):
        seen["messages"] = messages
        return "Sure."
    s = make_settings(tmp_path)
    svc = MemoryService(s, llm=ScriptedLLM(), embedder=HashEmbedder(), index=FakeIndex(),
                        store=SQLiteStore(s.paths.db), start_worker=False)
    svc.llm.chat_handler = chat
    rt = RagRuntime(svc)
    try:
        rt.process_message(PY[0], "s")
        rt.process_message(DATA, "s")
        res = rt.process_message("Let's continue our Python classes discussion", "s")
        system = "\n".join(m["content"] for m in seen["messages"] if m["role"] == "system")
        assert "WORKING MEMORY" in system and "resumed from an earlier conversation" in system
        history = [m["content"] for m in seen["messages"][:-1] if m["role"] in ("user", "assistant")]
        assert PY[0] in history
        assert res.working.trace()["action"] == "reactivate"
    finally:
        rt.close()


# ------------------------------------------------------------------ LLM tie-break for unclear topic switches
from memory.working import TopicRoute  # noqa: E402

TRAIN = "I'm training a deep learning model on CIFAR10 for my research project"
STUCK = "The validation accuracy is stuck at 60 percent"


def router_llm(answer):
    calls = []

    def js(messages, schema):
        if schema is TopicRoute:
            calls.append(messages[-1]["content"])
            return answer(messages[-1]["content"]) if callable(answer) else answer
        raise RuntimeError("no summary in this test")
    return FakeLLM(json_handler=js), calls


def test_tiebreak_keeps_an_unclear_follow_up_in_the_thread(tmp_path):
    llm, calls = router_llm(TopicRoute(choice="continue", reason="a problem with the same training run"))
    svc = build(tmp_path, llm=llm)
    try:
        first, _ = say(svc, TRAIN)
        d, _ = say(svc, STUCK)
        assert calls and "NEW USER MESSAGE: " + STUCK in calls[0] and "CURRENT THREAD" in calls[0]
        assert d.action == "continue" and d.branch_id == first.branch_id
        assert d.reason.startswith("LLM tie-break")
        ev = svc.store.events(event_type="wm_route_tiebreak")
        assert ev and ev[0]["metadata"]["rule_action"] == "new" and ev[0]["metadata"]["final_action"] == "continue"
    finally:
        svc.close()


def test_tiebreak_can_confirm_a_new_topic(tmp_path):
    llm, calls = router_llm(TopicRoute(choice="new", reason="geography, unrelated"))
    svc = build(tmp_path, llm=llm)
    try:
        first, _ = say(svc, TRAIN)
        d, _ = say(svc, "What's the capital of Australia?")
        assert calls and d.action == "new" and d.branch_id != first.branch_id
    finally:
        svc.close()


def test_tiebreak_can_resume_a_listed_thread_and_rejects_unknown_ids(tmp_path):
    state = {}

    def answer(prompt):
        return TopicRoute(choice="resume", thread_id=state.get("tid", 999), reason="back to python")
    llm, calls = router_llm(answer)
    svc = build(tmp_path, llm=llm)
    try:
        py, _ = say(svc, PY[0])
        say(svc, DATA)
        state["tid"] = py.branch_id
        d, _ = say(svc, "the super thing still confuses me")
        assert d.action == "reactivate" and d.branch_id == py.branch_id
        state["tid"] = 999                                      # an id the LLM made up → treated as new
        d2, _ = say(svc, "the quantum zebra question")
        assert d2.action == "new"
    finally:
        svc.close()


def test_no_llm_call_when_the_message_clearly_continues(tmp_path):
    llm, calls = router_llm(TopicRoute(choice="new", reason="x"))
    svc = build(tmp_path, llm=llm)
    try:
        say(svc, PY[0])
        d, _ = say(svc, PY[1])
        assert d.action == "continue" and not calls
    finally:
        svc.close()


def test_tiebreak_failure_falls_back_to_the_rule(tmp_path):
    svc = build(tmp_path)                      # ScriptedLLM raises on TopicRoute
    try:
        say(svc, TRAIN)
        d, _ = say(svc, STUCK)
        assert d.action == "new" and not d.reason.startswith("LLM")
    finally:
        svc.close()


def test_tiebreak_can_be_switched_off(tmp_path):
    llm, calls = router_llm(TopicRoute(choice="continue", reason="x"))
    svc = build(tmp_path, llm=llm, llm_tiebreak=False)
    try:
        say(svc, TRAIN)
        say(svc, STUCK)
        assert not calls
    finally:
        svc.close()
