"""Learned retrieval ranker: learns from traces (citations + feedback), is switched on only when it beats the rule
baseline on held-out traces, and then adjusts relevance at retrieval time."""
from __future__ import annotations

import json
import random

import pytest

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.learning import FEATURES, LearnedRanker
from memory.schemas import Candidate, MemType, iso, utcnow
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex


@pytest.fixture
def svc(tmp_path):
    s = make_settings(tmp_path)
    s.ranker.path = str(tmp_path / "models" / "ranker.pt")
    service = MemoryService(s, llm=ScriptedLLM(), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
    yield service
    service.close()


def feat(rel, graph=0.0, **kw):
    f = {k: 0.0 for k in FEATURES}
    f.update(relevance=rel, dense=rel, t_semantic=1.0, h_content=1.0, h_graph=graph, salience=0.5, confidence=0.8, **kw)
    return f


def add_traces(svc, n, signal=True, seed=0):
    """Each trace: one graph-found candidate and one plain candidate, both at relevance 0.30 (below τ 0.38).
    With signal: the graph-found one is cited, the plain one is marked irrelevant. Without: random."""
    rng = random.Random(seed)
    with svc.store.tx() as c:
        for i in range(n):
            tid = f"t{i:04d}"
            g, p = f"g{i}", f"p{i}"
            cands = [{"id": g, "type": "semantic", "selected": False, "feat": feat(0.30, 1.0)},
                     {"id": p, "type": "semantic", "selected": False, "feat": feat(0.30, 0.0)}]
            good = g if (not signal and rng.random() < 0.5) or signal else p
            if not signal:
                good = rng.choice([g, p])
            bad = p if good == g else g
            c.execute("INSERT INTO retrieval_log(id, ts, query, router, candidates, used_ids) VALUES (?,?,?,?,?,?)",
                      (tid, f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}", "q",
                       json.dumps({"semantic": {"threshold": 0.38}}), json.dumps(cands), json.dumps([good])))
            c.execute("INSERT INTO feedback(retrieval_id, memory_id, kind, ts) VALUES (?,?,?,?)",
                      (tid, bad, "down", iso(utcnow())))


def test_too_little_data_keeps_the_rules(svc):
    add_traces(svc, 5)
    res = svc.ranker.train()
    assert not res["activated"] and "not enough" in res["reason"] and not svc.ranker.active


def test_learns_a_real_signal_and_switches_on(svc):
    add_traces(svc, 60)
    res = svc.ranker.train()
    assert res["activated"] and res["alpha"] > 0 and res["val_f1_learned"] > res["val_f1_baseline"]
    assert svc.ranker.active and svc.ranker.version.startswith("ranker-")
    row = svc.store.q("SELECT active, metrics FROM attention_models WHERE version=?", (svc.ranker.version,))[0]
    assert row[0] == 1 and json.loads(row[1])["gain"] >= svc.settings.ranker.min_gain
    assert svc.store.events(event_type="ranker_trained")


def test_no_signal_means_no_activation(svc):
    add_traces(svc, 60, signal=False, seed=1)
    res = svc.ranker.train()
    assert not res["activated"] and not svc.ranker.active


def test_active_ranker_adjusts_relevance_and_persists(svc, tmp_path):
    add_traces(svc, 60)
    svc.ranker.train()
    good = Candidate(memory_id="a", type=MemType.SEMANTIC, content="x", relevance=0.30, hit_kinds=["content", "graph"])
    plain = Candidate(memory_id="b", type=MemType.SEMANTIC, content="y", relevance=0.30, hit_kinds=["content"])
    feats = {"a": feat(0.30, 1.0), "b": feat(0.30, 0.0)}
    out = svc.ranker.adjust(feats, [good, plain])
    assert good.relevance > 0.30 and "learned" in good.hit_kinds and plain.relevance < good.relevance and out
    again = LearnedRanker(svc.store, svc.settings)                  # reloads the active version from disk
    assert again.active and again.version == svc.ranker.version and again.alpha == svc.ranker.alpha
    svc.ranker.deactivate()
    assert not LearnedRanker(svc.store, svc.settings).active


def test_retrieval_logs_features_and_sleep_trains(svc):
    with svc.store.tx() as c:
        svc.store.insert_memory(c, mtype=MemType.SEMANTIC, content="The user lives in Pune.", confidence=0.9,
                                salience=0.5, modality="asserted", observed_at=iso(utcnow()), session_id="s",
                                source_turn_ids=[], idem_key="pune", details={"fact_key": "home_city", "value": "Pune"},
                                cues=["where do I live?"], needs_review=False, sensitive=False, explicit=False,
                                prompt_version="t")
    svc.worker.drain()
    b = svc.retrieve_context("where do I live?", "s")
    cands = json.loads(svc.store.q("SELECT candidates FROM retrieval_log WHERE id=?", (b.trace_id,))[0][0])
    assert cands and set(cands[0]["feat"]) == set(FEATURES)
    rep = svc.sleep()
    assert "retrieval_ranker" in rep.learners and rep.learners["retrieval_ranker"]["activated"] is False
