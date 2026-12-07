"""Memory Relationship System (Module 02 §10): typed edges stored once with strength + evidence, entity index,
graph retrieval signals, NetworkX view, subject-predicate-object view."""
from __future__ import annotations

import json

import pytest

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.graph import map_link
from memory.schemas import Turn
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex

LEET = "I completed 200 LeetCode problems this year so now I know Python well"
LEET_RECS = [
    {"type": "episodic", "content": "The user completed 200 LeetCode problems this year.", "title": "LeetCode grind",
     "confidence": 0.9, "importance": 0.7},
    {"type": "semantic", "content": "The user knows Python.", "fact_key": "knows_language", "value": "Python",
     "confidence": 0.9, "importance": 0.8, "derived_from_index": 0},
]
SKILL = {"type": "procedural", "procedural_kind": "skill", "skill_name": "DSA problem solving",
         "trigger": "algorithm problems", "instruction": "writes brute force first, then optimises",
         "evidence_type": "demonstrated", "content": "The user writes brute force first, then optimises.",
         "confidence": 0.9, "importance": 0.8, "derived_from_index": 0}


@pytest.fixture
def make(tmp_path):
    made = []

    def _make(script):
        s = make_settings(tmp_path / f"s{len(made)}")
        svc = MemoryService(s, llm=ScriptedLLM(script), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
        made.append(svc)
        return svc
    yield _make
    for s in made:
        s.close()


def write(svc, text, sid="s"):
    t = svc.add_turn(Turn(role="user", text=text, session_id=sid))
    return svc.write_turn(t, mode="sync", context=[])


def rels(svc, rtype=None):
    sql = "SELECT * FROM memory_relationships" + (" WHERE relationship_type=?" if rtype else "")
    return [dict(r) for r in svc.store.q(sql, (rtype,) if rtype else ())]


def mtype(svc, mid):
    return svc.store.get_memory(mid)["type"]


def test_experience_supports_fact(make):
    svc = make({LEET: LEET_RECS})
    write(svc, LEET)
    r = rels(svc, "EXPERIENCE_SUPPORTS_FACT")
    assert len(r) == 1
    assert mtype(svc, r[0]["source_memory_id"]) == "episodic" and mtype(svc, r[0]["target_memory_id"]) == "semantic"
    assert r[0]["relationship_strength"] == pytest.approx(0.8) and json.loads(r[0]["evidence"])
    assert svc.store.q("SELECT COUNT(*) FROM memory_links WHERE relation='derived_from'")[0][0] == 1   # audit trail kept


def test_skill_demonstrated_then_used_again(make):
    ev1 = {"type": "episodic", "content": "The user solved two-sum brute force first.", "title": "two-sum",
           "confidence": 0.9, "importance": 0.6}
    ev2 = {"type": "episodic", "content": "The user solved knapsack brute force first.", "title": "knapsack",
           "confidence": 0.9, "importance": 0.6}
    svc = make({"Solved two-sum brute force first then optimised": [ev1, SKILL],
                "Solved knapsack brute force first then optimised": [ev2, SKILL]})
    write(svc, "Solved two-sum brute force first then optimised")
    write(svc, "Solved knapsack brute force first then optimised")
    demo, used = rels(svc, "EXPERIENCE_DEMONSTRATES_SKILL"), rels(svc, "SKILL_USED_IN_EXPERIENCE")
    assert len(demo) == 1 and mtype(svc, demo[0]["target_memory_id"]) == "procedural"
    assert len(used) == 1 and mtype(svc, used[0]["source_memory_id"]) == "procedural"
    assert used[0]["source_memory_id"] == demo[0]["target_memory_id"]          # the same skill, two experiences


def test_update_and_contradiction_are_typed(make):
    fact = lambda v, c=0.9: {"type": "semantic", "content": f"Favourite colour is {v}.",  # noqa: E731
                             "fact_key": "favorite_color", "value": v, "confidence": c}
    svc = make({"My favourite colour is teal": [fact("teal")], "My favourite colour is green these days": [fact("green")],
                "hmm maybe it is red": [fact("red", 0.5)]})
    write(svc, "My favourite colour is teal")
    write(svc, "My favourite colour is green these days")
    write(svc, "hmm maybe it is red")
    assert len(rels(svc, "MEMORY_UPDATES_MEMORY")) == 1
    assert len(rels(svc, "CONTRADICTS")) >= 1


def test_facts_stated_together_and_shared_entities(make):
    a = {"type": "semantic", "content": "The user uses PyTorch for research.", "fact_key": "ml_framework",
         "value": "PyTorch", "confidence": 0.9}
    b = {"type": "semantic", "content": "The user's research is on memory models.", "fact_key": "research_topic",
         "value": "memory models", "confidence": 0.9}
    later = {"type": "episodic", "content": "The user trained a PyTorch model overnight.", "title": "training run",
             "confidence": 0.9, "importance": 0.6}
    svc = make({"I use PyTorch and my research is on memory models": [a, b],
                "Trained a PyTorch model overnight": [later]})
    write(svc, "I use PyTorch and my research is on memory models")
    assert len(rels(svc, "FACT_RELATES_TO_FACT")) == 1
    write(svc, "Trained a PyTorch model overnight")
    shared = rels(svc, "SHARES_ENTITY")
    assert shared and "pytorch" in json.loads(shared[0]["evidence"])[0]
    assert svc.store.q("SELECT COUNT(*) FROM memory_entities WHERE entity='pytorch'")[0][0] == 2


def test_relationship_stored_once_and_strengthened_by_evidence(make):
    svc = make({LEET: LEET_RECS})
    write(svc, LEET)
    r = rels(svc, "EXPERIENCE_SUPPORTS_FACT")[0]
    svc.graph.create_relationship(r["source_memory_id"], r["target_memory_id"], "EXPERIENCE_SUPPORTS_FACT", "mentioned again")
    again = rels(svc, "EXPERIENCE_SUPPORTS_FACT")
    assert len(again) == 1 and again[0]["evidence_count"] == 2
    assert again[0]["relationship_strength"] > r["relationship_strength"]


def test_validation_rejects_wrong_direction(make):
    svc = make({LEET: LEET_RECS})
    write(svc, LEET)
    r = rels(svc, "EXPERIENCE_SUPPORTS_FACT")[0]
    ok, why = svc.graph.validate_relationship(r["target_memory_id"], r["source_memory_id"], "EXPERIENCE_SUPPORTS_FACT")
    assert not ok and "episodic source" in why
    assert svc.graph.create_relationship(r["target_memory_id"], r["source_memory_id"], "EXPERIENCE_SUPPORTS_FACT", "x") is None


def test_find_related_memories_walks_the_graph(make):
    svc = make({LEET: LEET_RECS})
    write(svc, LEET)
    fact_id = rels(svc, "EXPERIENCE_SUPPORTS_FACT")[0]["target_memory_id"]
    rel = svc.graph.find_related_memories(fact_id)
    assert len(rel) == 1 and rel[0]["type"] == "episodic" and rel[0]["relationship"] == "EXPERIENCE_SUPPORTS_FACT"
    assert rel[0]["direction"] == "in"


def test_retrieval_pulls_in_the_supporting_experience(make):
    svc = make({LEET: LEET_RECS})
    write(svc, LEET)
    b = svc.retrieve_context("do I know Python?", "s")
    tags = {s["type"] for s in b.selected}
    assert tags == {"semantic", "episodic"}
    trace = json.loads(svc.store.q("SELECT router FROM retrieval_log WHERE id=?", (b.trace_id,))[0][0])["graph"]
    assert trace["expanded"] and "EXPERIENCE_SUPPORTS_FACT" in trace["expanded"][0]["via"]
    assert "LeetCode" in b.text


def test_entity_in_query_boosts_matching_memory(make):
    rec = {"type": "semantic", "content": "The user uses PyTorch for research.", "fact_key": "ml_framework",
           "value": "PyTorch", "confidence": 0.9}
    svc = make({"I use PyTorch for research": [rec]})
    write(svc, "I use PyTorch for research")
    b = svc.retrieve_context("which framework, PyTorch or JAX?", "s")
    trace = json.loads(svc.store.q("SELECT router FROM retrieval_log WHERE id=?", (b.trace_id,))[0][0])["graph"]
    assert trace["entity_boosted"] or trace["entity_added"]


def test_forget_removes_edges_and_entities(make):
    svc = make({LEET: LEET_RECS})
    rec = write(svc, LEET)
    fact = [i for i in rec.items if i.type.value == "semantic"][0].memory_id
    svc.store.forget(fact)
    assert not svc.graph.relationships(fact)
    assert svc.store.q("SELECT COUNT(*) FROM memory_entities WHERE memory_id=?", (fact,))[0][0] == 0


def test_subject_predicate_object_view(make):
    rec = {"type": "semantic", "content": "jsPsych is used for browser experiments.", "subject": "jsPsych",
           "fact_key": "used_for", "value": "browser experiments", "confidence": 0.9}
    svc = make({"jsPsych is used for browser experiments": [rec]})
    write(svc, "jsPsych is used for browser experiments")
    t = dict(svc.store.q("SELECT * FROM semantic_triples")[0])
    assert (t["subject"], t["predicate"], t["object"]) == ("jsPsych", "used_for", "browser experiments")
    assert t["evidence_count"] == 1 and t["validity_end"] is None


def test_networkx_view(make):
    svc = make({LEET: LEET_RECS})
    write(svc, LEET)
    g = svc.graph.to_networkx(include_entities=True)
    mems = [n for n, d in g.nodes(data=True) if d["kind"] == "memory"]
    assert len(mems) == 2
    assert any(d["type"] == "EXPERIENCE_SUPPORTS_FACT" for _, _, d in g.edges(data=True))
    assert any(d["kind"] == "entity" for _, d in g.nodes(data=True))
    assert svc.graph.summary()["relationships"]["EXPERIENCE_SUPPORTS_FACT"] == 1


def test_old_link_names_map_to_typed_relationships():
    assert map_link("derived_from", "semantic", "episodic", "f", "e") == ("e", "f", "EXPERIENCE_SUPPORTS_FACT")
    assert map_link("derived_from", "procedural", "episodic", "s", "e") == ("e", "s", "EXPERIENCE_DEMONSTRATES_SKILL")
    assert map_link("supersedes", "semantic", "semantic", "n", "o") == ("n", "o", "MEMORY_UPDATES_MEMORY")
