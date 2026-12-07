"""Retention learning: learns which memories will be needed from replayed history, beats the rule score on later
(held-out) time before it is switched on, never overrides the safeguards, and stays off without signal."""
from __future__ import annotations

import json
import random
from datetime import timedelta

import pytest

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.learning import RetentionLearner
from memory.schemas import MemType, iso, utcnow
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex

NOW = utcnow()
START = NOW - timedelta(days=40)


@pytest.fixture
def svc(tmp_path):
    s = make_settings(tmp_path)
    service = MemoryService(s, llm=ScriptedLLM(), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
    yield service
    service.close()


def add(svc, i, importance):
    content = f"memory number {i}"
    with svc.store.tx() as c:
        mid, _ = svc.store.insert_memory(c, mtype=MemType.SEMANTIC, content=content, confidence=0.8, salience=0.5,
                                         modality="asserted", observed_at=iso(START), session_id="s",
                                         source_turn_ids=[], idem_key=content,
                                         details={"fact_key": f"k{i}", "value": content}, cues=[],
                                         needs_review=False, sensitive=False, explicit=False, prompt_version="t")
        c.execute("UPDATE memories SET created_at=?, importance=? WHERE id=?", (iso(START), importance, mid))
    return mid


def world(svc, structured=True, n=60, seed=0):
    """Half the memories keep being used (cited every 2–4 days); the rest are only retrieved, never used.
    Both get retrieved equally often, so the rule score (access count, strength) cannot tell them apart."""
    rng = random.Random(seed)
    ids = [add(svc, i, rng.uniform(0.2, 0.6)) for i in range(n)]
    with svc.store.tx() as c:
        for k, mid in enumerate(ids):
            useful = (k % 2 == 0) if structured else False
            day = rng.uniform(0, 3)
            while day < 40:
                ts = iso(START + timedelta(days=day))
                c.execute("INSERT INTO memory_events(memory_id,event_type,reason,ts,metadata_json) "
                          "VALUES (?,?,?,?,'{}')", (mid, "retrieved", "selected into context", ts))
                if useful:
                    c.execute("INSERT INTO retrieval_log(id, ts, session_id, query, used_ids) VALUES (?,?,?,?,?)",
                              (f"r{k}_{day:.2f}", ts, "s", "q", json.dumps([mid])))
                day += rng.uniform(2, 4)
            if not structured:      # no signal: memoryless uses (each day p=0.12), independent of the past
                for j in range(40):
                    if rng.random() >= 0.12:
                        continue
                    ts = iso(START + timedelta(days=j + rng.random()))
                    c.execute("INSERT INTO retrieval_log(id, ts, session_id, query, used_ids) VALUES (?,?,?,?,?)",
                              (f"n{k}_{j}", ts, "s", "q", json.dumps([mid])))
    return ids


def test_learns_future_use_and_beats_rules_on_held_out_time(svc):
    world(svc)
    res = svc.retention_model.train(now=NOW)
    assert res["activated"], res
    assert res["heldout_auc_learned"] >= res["heldout_auc_rule"] + 0.02
    assert res["heldout_false_forget_learned"] <= res["heldout_false_forget_rule"]
    assert res["weights"]["log_cited"] > 0               # it learned that past use predicts future use
    again = RetentionLearner(svc.store, svc.settings, svc.retention)
    assert again.active and again.version == svc.retention_model.version


def test_stays_off_without_signal(svc):
    world(svc, structured=False)
    res = svc.retention_model.train(now=NOW)
    assert not res["activated"]
    assert svc.retention.predict_memory_utility({"id": "x"}) is None


def test_too_little_history_is_refused(svc):
    add(svc, 0, 0.5)
    res = svc.retention_model.train(now=NOW)
    assert not res["activated"] and "not enough history" in res["reason"]


def test_dry_run_changes_nothing(svc):
    world(svc)
    res = svc.retention_model.train(now=NOW, dry_run=True)
    assert not res["activated"] and "dry run" in res["reason"] and not svc.retention_model.active


def test_learned_score_in_retention_pass_and_safeguards_hold(svc):
    ids = world(svc)
    assert svc.retention_model.train(now=NOW)["activated"]
    rep = svc.run_retention(dry_run=True)
    useful = [d for d in rep.decisions if d.memory_id in ids[0::2]]
    useless = [d for d in rep.decisions if d.memory_id in ids[1::2]]
    assert all("learned_utility" in d.parts for d in rep.decisions)
    assert min(d.parts["learned_utility"] for d in useful) > max(d.parts["learned_utility"] for d in useless)

    class Zero:                                  # a model that wants to forget everything
        active, version = True, "zero"
        def predict(self, m, now=None): return 0.0
        def combine(self, rule, p): return 0.0
    svc.retention.utility_model = Zero()
    with svc.store.tx() as c:
        c.execute("UPDATE memories SET pinned=1 WHERE id=?", (ids[0],))
        c.execute("UPDATE memories SET importance=0.9 WHERE id=?", (ids[1],))
    m0 = dict(svc.store.q("SELECT * FROM memories WHERE id=?", (ids[0],))[0])
    m1 = dict(svc.store.q("SELECT * FROM memories WHERE id=?", (ids[1],))[0])
    assert svc.retention.evaluate_retention(m0).action == "keep"
    assert svc.retention.evaluate_retention(m1).action == "keep"


def test_broken_model_falls_back_to_rules(svc):
    class Broken:
        active = True
        def predict(self, m, now=None): raise RuntimeError("boom")
    svc.retention.utility_model = Broken()
    mid = add(svc, 0, 0.5)
    m = dict(svc.store.q("SELECT * FROM memories WHERE id=?", (mid,))[0])
    d = svc.retention.evaluate_retention(m)
    assert "learned_utility" not in d.parts


def test_sleep_trains_retention_model(svc):
    assert "retention_model" in svc.consolidation.learners
