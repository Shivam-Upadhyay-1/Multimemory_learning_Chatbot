"""Fast-weight learning (TAS §6): Hebbian W_fast learns online which memories help which queries; adaptation
controls (magnitude, decay, reversal, reset), interference monitoring, persistence, and the on/off ablation."""
from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.learning import FastWeightMemory
from memory.runtime import RagRuntime
from memory.schemas import MemType, Turn, iso, utcnow
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex

EMB = HashEmbedder()
Q = "how is my project going?"
RESEARCH = "The user's research is on long-term memory for chatbots."


@pytest.fixture
def fw(tmp_path):
    s = make_settings(tmp_path)
    s.fast_weights.enabled = True
    return FastWeightMemory(256, s, None, path=tmp_path / "fw.pt")


def v(text):
    return EMB.embed_query(text)


# ------------------------------------------------------------------ the module on its own
def test_hebbian_update_creates_an_association(fw):
    assert fw.associate(v(Q), {"m": v(RESEARCH)}) == {}                       # nothing learned yet
    fw.update(v(Q), v(RESEARCH), memory_id="m")
    one = fw.associate(v(Q), {"m": v(RESEARCH), "x": v("The user likes jazz.")})
    n1 = float(np.linalg.norm(fw.recall(v(Q))[0]))
    fw.update(v(Q), v(RESEARCH), memory_id="m")
    n2 = float(np.linalg.norm(fw.recall(v(Q))[0]))
    assert one["m"] > 0.3 and one["m"] > one["x"]
    assert n1 < n2 <= 1.0 + 1e-5                                               # grows with evidence, saturates (delta)
    assert fw.associate(v("what is the capital of France"), {"m": v(RESEARCH)}).get("m", 0) < 0.1   # query-specific


def test_negative_update_reverses_an_association(fw):
    for _ in range(2):
        fw.update(v(Q), v(RESEARCH), memory_id="m")
    before = fw.associate(v(Q), {"m": v(RESEARCH)})["m"]
    fw.update(v(Q), v(RESEARCH), sign=-1.0, memory_id="m")
    after = fw.associate(v(Q), {"m": v(RESEARCH)}).get("m", 0.0)
    assert after < before * 0.5


def test_decay_clip_and_reset(fw):
    for _ in range(50):
        fw.update(v(Q), v(RESEARCH), memory_id="m")
    assert fw.stats()["w_norm"] <= fw.cfg.max_norm + 1e-4                     # magnitude control
    n = fw.stats()["w_norm"]
    fw.decay(0.5)
    assert fw.stats()["w_norm"] == pytest.approx(n * 0.5, rel=1e-3)
    fw.reset()
    assert fw.stats()["w_norm"] == 0 and fw.stats()["n_updates"] == 0 and fw.interference() is None


def test_interference_monitoring(fw):
    pairs = [("what is my favourite colour", "Favourite colour is teal."),
             ("where do I live", "The user lives in Pune."),
             ("what do I study", "The user studies computer science."),
             ("which framework do I use", "The user uses PyTorch."),
             ("what is my sister called", "The user's sister is Ananya.")]
    for i, (q, m) in enumerate(pairs):
        fw.update(v(q), v(m), memory_id=f"m{i}")
    assert fw.interference() == 1.0                                            # every key still finds its memory


def test_type_router_learns(fw):
    for _ in range(3):
        fw.update(v(Q), v(RESEARCH), memory_id="m", mtype="semantic")
    a = fw.type_affinity(v(Q))
    assert a["semantic"] > 0.5 and a["episodic"] == pytest.approx(0.0, abs=1e-6)


def test_persistence_and_dimension_guard(fw, tmp_path):
    fw.update(v(Q), v(RESEARCH), memory_id="m")
    fw.save()
    s = make_settings(tmp_path)
    again = FastWeightMemory(256, s, None, path=tmp_path / "fw.pt")
    assert again.stats()["n_updates"] == 1 and again.associate(v(Q), {"m": v(RESEARCH)})["m"] > 0.3
    other = FastWeightMemory(128, s, None, path=tmp_path / "fw.pt")           # different embedder → fresh
    assert other.stats()["n_updates"] == 0


# ------------------------------------------------------------------ in the system
def build(tmp_path, enabled=True, script=None, name="s"):
    s = make_settings(tmp_path / name)
    s.fast_weights.enabled = enabled
    return MemoryService(s, llm=ScriptedLLM(script or {}), embedder=HashEmbedder(), index=FakeIndex(),
                         store=SQLiteStore(s.paths.db), start_worker=False)


def add(svc, content, mtype=MemType.SEMANTIC, key="research_topic"):
    details = {"fact_key": key, "value": content} if mtype == MemType.SEMANTIC else {"title": content[:20]}
    with svc.store.tx() as c:
        mid, _ = svc.store.insert_memory(c, mtype=mtype, content=content, confidence=0.9, salience=0.5,
                                         modality="asserted" if mtype == MemType.SEMANTIC else None,
                                         observed_at=iso(utcnow()), session_id="s", source_turn_ids=[],
                                         idem_key=content, details=details, cues=[], needs_review=False,
                                         sensitive=False, explicit=False, prompt_version="t")
    svc.worker.drain()
    return mid


def selected(svc, q=Q):
    b = svc.retrieve_context(q, "s")
    return b, {s["memory_id"] for s in b.selected}


def test_learning_makes_a_useful_memory_retrievable_and_the_ablation_does_not(tmp_path):
    on, off = build(tmp_path, True, name="on"), build(tmp_path, False, name="off")
    try:
        for svc in (on, off):
            svc.mid = add(svc, RESEARCH)
            add(svc, "The user's favourite colour is teal.", key="favorite_color")
            assert svc.mid not in selected(svc)[1]                            # no word overlap → not found
            svc.learn_from_use(Q, [svc.mid])
            svc.learn_from_use(Q, [svc.mid])                                  # two useful co-occurrences
        b, sel = selected(on)
        assert on.mid in sel
        trace = json.loads(on.store.q("SELECT router FROM retrieval_log WHERE id=?", (b.trace_id,))[0][0])
        assert trace["graph"]["fast_weights"]["boosted"][0]["id"] == on.mid
        assert off.mid not in selected(off)[1]                                # same data, no fast learning
        assert len(on.store.events(event_type="fast_weight_update")) == 2
    finally:
        on.close(), off.close()


def test_wrong_feedback_unlearns(tmp_path):
    svc = build(tmp_path)
    try:
        mid = add(svc, RESEARCH)
        svc.learn_from_use(Q, [mid])
        svc.learn_from_use(Q, [mid])
        b, sel = selected(svc)
        assert mid in sel
        svc.apply_feedback(b.trace_id, "wrong", mid, "not that")
        svc.apply_feedback(b.trace_id, "wrong", mid, "not that")
        assert mid not in selected(svc)[1]
        assert any(e["reason"] == "feedback:wrong" for e in svc.store.events(event_type="fast_weight_update"))
    finally:
        svc.close()


def test_router_shifts_budget_toward_the_type_that_helped(tmp_path):
    svc = build(tmp_path)
    try:
        ev = add(svc, "The user ran a long training job overnight.", MemType.EPISODIC)
        for _ in range(3):
            svc.learn_from_use(Q, [ev])
        b = svc.retrieve_context(Q, "s")
        r = json.loads(svc.store.q("SELECT router FROM retrieval_log WHERE id=?", (b.trace_id,))[0][0])
        routing = r["graph"]["fast_weights"]["routing"]
        assert routing["after"]["episodic"] > routing["before"]["episodic"]
        assert routing["after"]["semantic"] < routing["before"]["semantic"]
    finally:
        svc.close()


def test_gate_sees_familiar_information_as_less_novel(tmp_path):
    text = "I am still working on my chatbot memory research"
    rec = {"type": "semantic", "content": RESEARCH, "fact_key": "research_topic", "value": "memory for chatbots",
           "confidence": 0.9}
    svc = build(tmp_path, script={text: [rec]})
    try:
        for _ in range(3):
            svc.fw.update(EMB.embed_query(text), EMB.embed_query(RESEARCH), memory_id="x")
        t = svc.add_turn(Turn(role="user", text=text, session_id="s"))
        item = svc.write_turn(t, mode="sync", context=[]).items[0]
        assert item.gate["factors"]["familiarity"] > 0.5
        assert item.gate["factors"]["novelty"] < 0.6
    finally:
        svc.close()


def test_runtime_learns_from_cited_memories(tmp_path):
    svc = build(tmp_path)
    try:
        mid = add(svc, RESEARCH)
        seq = svc.store.get_memory(mid)["seq_no"]
        svc.llm.chat_handler = lambda m: f"Your research is on memory for chatbots [S:{seq}]."
        RagRuntime(svc).process_message("tell me about my research", "s")
        ev = svc.store.events(mid, "fast_weight_update")
        assert ev and ev[0]["reason"] == "cited"
    finally:
        svc.close()


def test_sleep_fades_the_fast_trace_and_snapshots_state(tmp_path):
    svc = build(tmp_path)
    try:
        mid = add(svc, RESEARCH)
        svc.learn_from_use(Q, [mid])
        n = svc.fw.stats()["w_norm"]
        rep = svc.sleep()
        assert rep.learners["fast_weights"]["w_norm"] == pytest.approx(n * svc.settings.fast_weights.sleep_decay, rel=1e-3)
        assert rep.learners["fast_weights"]["interference_before"] == 1.0
        row = svc.store.q("SELECT reason, n_updates FROM fast_learning_states ORDER BY id DESC LIMIT 1")[0]
        assert row[0] == "sleep" and row[1] == 1
    finally:
        svc.close()
