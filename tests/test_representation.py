"""Representation learning: the query adapter learns a question→statement mapping that generalises to held-out
memories, stays off when there is nothing to learn, distils fast-weight associations, and re-scores candidates."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.learning import RepresentationLearner
from memory.schemas import Candidate, MemType, Status, iso, utcnow
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex

D = 32


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.fixture
def svc(tmp_path):
    s = make_settings(tmp_path)
    s.representation.min_memories = 5
    service = MemoryService(s, llm=ScriptedLLM(), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
    yield service
    service.close()


def synthetic(n=80, per=3, structured=True, seed=0):
    """Memories m_i; questions about m_i live in a *different* region (q = T m + noise), like MiniLM questions vs
    statements. structured=False: questions unrelated to their target (nothing to learn)."""
    rng = np.random.default_rng(seed)
    B = unit(rng.normal(size=(n, D))).astype(np.float32)
    T = 0.25 * np.eye(D) + rng.normal(size=(D, D)) / np.sqrt(D)
    ids = [f"m{i:03d}" for i in range(n)]
    pairs = []
    for i, mid in enumerate(ids):
        for _ in range(per):
            q = (T @ B[i] + 0.15 * rng.normal(size=D)) if structured else rng.normal(size=D)
            pairs.append({"q": unit(q).astype(np.float32), "mid": mid, "w": 1.0, "source": "cue"})
    return ids, B, pairs


def test_learns_and_generalises_to_held_out_memories(svc):
    ids, B, pairs = synthetic()
    res = svc.repr.train_on(ids, B, pairs)
    assert res["activated"], res
    assert res["heldout_mrr_learned"] >= res["heldout_mrr_base"] + 0.02
    assert res["heldout_r1_learned"] >= res["heldout_r1_base"]
    assert svc.repr.active and svc.repr.version.startswith("repr-")


def test_stays_off_without_signal(svc):
    ids, B, pairs = synthetic(structured=False)
    res = svc.repr.train_on(ids, B, pairs)
    assert not res["activated"] and "no held-out gain" in res["reason"]
    assert not svc.repr.active


def test_too_little_data_is_refused(svc):
    ids, B, pairs = synthetic(n=8, per=1)
    res = svc.repr.train_on(ids, B, pairs)
    assert not res["activated"] and "not enough pairs" in res["reason"]


def test_activation_survives_reload_and_coexists_with_ranker(svc, tmp_path):
    ids, B, pairs = synthetic()
    assert svc.repr.train_on(ids, B, pairs)["activated"]
    with svc.store.tx() as c:        # a ranker activation must not switch the adapter off
        c.execute("UPDATE attention_models SET active=0 WHERE version LIKE 'ranker-%'")
    again = RepresentationLearner(svc.store, svc.embedder, svc.settings)
    assert again.active and again.version == svc.repr.version and again.beta == svc.repr.beta


def test_adjust_moves_the_right_candidate_up(svc):
    ids, B, pairs = synthetic(seed=1)
    assert svc.repr.train_on(ids, B, pairs)["activated"]
    q = pairs[0]["q"]                                  # a question about m000
    base = B @ unit(q)
    rival = int(np.argsort(-base)[0] if np.argsort(-base)[0] != 0 else np.argsort(-base)[1])
    cands = [Candidate(memory_id=ids[i], type=MemType.SEMANTIC, seq_no=i + 1, content=ids[i], relevance=0.4,
                       status=Status.ACTIVE, vector=B[i].tolist()) for i in (0, rival)]
    out = svc.repr.adjust(q, cands)
    assert out and cands[0].relevance > cands[1].relevance
    assert "representation" in cands[0].hit_kinds
    assert all(abs(o["delta"]) <= svc.settings.representation.max_delta + 1e-6 for o in out)


def test_inactive_adapter_changes_nothing(svc):
    c = Candidate(memory_id="x", type=MemType.SEMANTIC, seq_no=1, content="x", relevance=0.4,
                  status=Status.ACTIVE, vector=[0.1] * 256)
    assert svc.repr.adjust(np.ones(256, dtype=np.float32), [c]) == [] and c.relevance == 0.4


def add(svc, content):
    with svc.store.tx() as c:
        mid, _ = svc.store.insert_memory(c, mtype=MemType.SEMANTIC, content=content, confidence=0.9, salience=0.5,
                                         modality="asserted", observed_at=iso(utcnow()), session_id="s",
                                         source_turn_ids=[], idem_key=content,
                                         details={"fact_key": content.split()[1], "value": content}, cues=[],
                                         needs_review=False, sensitive=False, explicit=False, prompt_version="t")
    return mid


def test_pairs_come_from_cues_citations_and_fast_weights(svc):
    a, b = add(svc, "User lives in Pune"), add(svc, "User works as a data engineer")
    svc.store.add_cues(a, ["where do I live?"])

    class FakeFW:
        probe = [(np.ones(256, dtype=np.float32), b)]
    svc.repr.fw = FakeFW()
    with svc.store.tx() as c:
        c.execute("INSERT INTO retrieval_log(id, ts, session_id, query, used_ids) VALUES ('r1', ?, 's', 'my job?', ?)",
                  (iso(utcnow()), f'["{b}"]'))
    ids, _ = svc.repr.bank()
    src = sorted((p["source"], p["mid"]) for p in svc.repr.pairs(ids))
    assert ("cue", a) in src and ("cited", b) in src and ("fast", b) in src


def test_sleep_runs_representation_before_fast_weight_decay(tmp_path):
    s = make_settings(tmp_path)
    s.fast_weights.enabled = True
    svc = MemoryService(s, llm=ScriptedLLM(), embedder=HashEmbedder(), index=FakeIndex(),
                        store=SQLiteStore(s.paths.db), start_worker=False)
    try:
        order = list(svc.consolidation.learners)
        assert order.index("representation") < order.index("fast_weights")
    finally:
        svc.close()
