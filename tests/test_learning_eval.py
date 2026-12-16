"""Phase 2 learning experiments (improvement plan L3, eval/learning_eval.py): offline, real embedder, no LLM.

The adaptation loop improves the rank of a used memory; the Hebbian / delta comparison runs; the benchmark trains
the gated learners and evaluates every condition; the scripted bank is written through the real write path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import learning_eval as le  # noqa: E402

TOY = {
    "memories": [
        {"type": "semantic", "content": "The user's favourite colour is teal.", "fact_key": "favorite_color",
         "value": "teal", "cues": ["what's my favourite colour?"]},
        {"type": "semantic", "content": "The user lives in Pune.", "fact_key": "home_city", "value": "Pune",
         "cues": ["where do I live?"]},
        {"type": "semantic", "content": "The user prefers tea over coffee.", "fact_key": "preferred_drink",
         "value": "tea", "cues": ["what do I like to drink?"]},
    ],
    "targets": [
        {"id": "penicillin", "memory": {"type": "semantic", "content": "The user is allergic to penicillin.",
                                        "fact_key": "drug_allergy", "value": "penicillin",
                                        "cues": ["what am I allergic to?"]},
         "queries": ["the doctor wants to prescribe amoxicillin, is that okay for me?",
                     "anything I should tell the pharmacist before taking antibiotics?",
                     "which medicines should I avoid?", "what should go on my medical alert bracelet?",
                     "is there a medication that could make me ill?"]},
        {"id": "dog_bruno", "memory": {"type": "semantic", "content": "The user has a golden retriever named Bruno.",
                                       "fact_key": "pet", "value": "golden retriever named Bruno",
                                       "cues": ["what's my dog's name?"]},
         "queries": ["which food brand suits a large breed?", "who needs a walk every evening?",
                     "can I bring my companion to the beach café?", "what should I pack for my furry friend?",
                     "who greets me at the door when I get home?"]},
    ],
}


def test_bank_is_written_through_the_real_write_path(st_embedder, tmp_path):
    svc, ids = le.build(st_embedder, TOY, tmp_path)
    try:
        assert set(ids) == {"d0", "d1", "d2", "penicillin", "dog_bruno"}
        assert svc.store.q("SELECT COUNT(*) FROM memories WHERE status='active'")[0][0] == 5
        assert svc.store.q("SELECT COUNT(*) FROM cues")[0][0] >= 5          # cues stored and indexed
        r = le.rank(svc, "what am I allergic to?", ids["penicillin"])
        assert r["rank"] == 1 and r["selected"]
    finally:
        svc.close()


def test_adaptation_learns_with_fast_weights_and_not_without(st_embedder):
    out = le.adaptation(st_embedder, TOY)
    on, off = out["conditions"]["fast_weights_on"], out["conditions"]["fast_weights_off"]
    assert len(on["curve"]) == 6 and len(on["curve_hard"]) == 6
    assert on["fast_weights"]["n_updates"] == 10 and off["fast_weights"] is None    # 2 targets × 5 uses
    # the first wording asked again at the end: learned with fast weights, unchanged without
    assert on["curve"][5]["recall@1"] == 1.0
    assert on["curve"][5]["mrr"] >= off["curve"][5]["mrr"]
    assert [x["rank"] for x in off["per_target"]["dog_bruno"]][0] == off["per_target"]["dog_bruno"][5]["rank"]


def test_interference_compares_delta_and_hebbian(st_embedder):
    out = le.interference(st_embedder, le.load_bank())
    assert set(out) == {"light", "heavy"} and out["heavy"]["associations"] == 48
    for load in out.values():
        for rule in ("delta", "hebbian"):
            a = load[rule]["after_set2"]
            assert load[rule]["after_set1"]["set1"] == 1.0             # just learned → recalled
            assert 0 <= a["set1"] <= 1 and a["set2"] is not None and a["probe_recall@1"] is not None


def test_benchmark_runs_every_condition_and_reports_learner_gates(st_embedder):
    out = le.benchmark(st_embedder, TOY)
    assert set(out["conditions"]) == set(le.CONFIGS) and out["test_queries"] == 4
    assert {"ranker", "representation"} <= set(out["learner_gates"])
    assert out["active"] == {"ranker": False, "representation": False}            # far too little data to switch on
    # an inactive learner must leave retrieval exactly as the rules have it
    assert out["conditions"]["+ranker"] == out["conditions"]["rules_only"]
    assert out["conditions"]["+representation"] == out["conditions"]["rules_only"]


def test_bank_needs_five_wordings(tmp_path):
    bad = tmp_path / "b.yaml"
    bad.write_text("targets:\n  - {id: x, memory: {type: semantic, content: c}, queries: [a, b]}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        le.load_bank(bad)
