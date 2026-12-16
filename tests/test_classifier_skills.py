"""Procedural memory kind 2 (the user's problem-solving style / skills) and the hybrid multi-label classifier."""
from __future__ import annotations

import json

import pytest

from conftest import ScriptedLLM, make_settings
from memory.classify import MemoryClassifier
from memory.embedder import HashEmbedder
from memory.schemas import QueryPlan, Turn
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex

BRUTE = "When I solve DSA problems I usually write a brute force solution first and then optimise it"
SKILL = {"type": "procedural", "procedural_kind": "skill", "skill_name": "DSA problem solving",
         "trigger": "algorithm / DSA problems", "instruction": "writes a brute-force solution first, then optimises",
         "evidence_type": "stated", "content": "The user solves DSA problems brute force first, then optimises.",
         "confidence": 0.9, "importance": 0.8, "cues": ["how do I solve this array problem?"]}


@pytest.fixture
def make(tmp_path):
    made = []

    def _make(script=None, classifier=False, **clf):
        s = make_settings(tmp_path / f"s{len(made)}")
        s.classifier.enabled = classifier
        for k, v in clf.items():
            setattr(s.classifier, k, v)
        svc = MemoryService(s, llm=ScriptedLLM(script or {}), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
        made.append(svc)
        return svc
    yield _make
    for s in made:
        s.close()


def write(svc, text, sid="s"):
    t = svc.add_turn(Turn(role="user", text=text, session_id=sid))
    return svc.write_turn(t, mode="sync", context=[])


def proc_row(svc, mid):
    return dict(svc.store.q("SELECT * FROM procedural_details WHERE memory_id=?", (mid,))[0])


# ------------------------------------------------------------------ skills
def test_stated_skill_is_stored_as_user_style_not_instruction(make):
    svc = make({BRUTE: [SKILL]})
    item = write(svc, BRUTE).items[0]
    assert item.gate["action"] == "store"
    p = proc_row(svc, item.memory_id)
    assert p["kind"] == "skill" and p["skill_name"] == "DSA problem solving"
    assert p["evidence_type"] == "stated" and p["evidence_count"] == 1


def test_style_reaches_the_answer_context_in_its_own_section(make):
    instr = {"type": "procedural", "procedural_kind": "instruction", "trigger": "always",
             "instruction": "reply in bullet points", "content": "Always reply in bullet points.", "confidence": 0.9}
    svc = make({BRUTE: [SKILL], "Always reply in bullet points from now on": [instr]})
    write(svc, BRUTE)
    write(svc, "Always reply in bullet points from now on")
    ctx = svc.retrieve_context("How do I solve this DSA problem about subarrays?", "s").text
    assert "USER'S PROBLEM-SOLVING STYLE" in ctx and "brute-force solution first" in ctx
    assert "said so; seen 1" in ctx
    style_part = ctx.split("USER'S PROBLEM-SOLVING STYLE")[1]
    assert "bullet points" not in style_part                           # instruction stays in its own section
    assert "INSTRUCTIONS TO FOLLOW" in ctx and "bullet points" in ctx.split("USER'S PROBLEM-SOLVING STYLE")[0]


def test_demonstrated_once_needs_more_evidence(make):
    demo = dict(SKILL, evidence_type="demonstrated")
    svc = make({"I solved two-sum with brute force first then a hash map": [demo]})
    item = write(svc, "I solved two-sum with brute force first then a hash map").items[0]
    assert item.gate["action"] == "consolidate" and item.gate["rule"] == "skill-needs-evidence"
    p = proc_row(svc, item.memory_id)
    assert p["evidence_type"] == "demonstrated" and p["last_practiced"]


def test_same_approach_again_adds_evidence(make):
    demo = dict(SKILL, evidence_type="demonstrated")
    svc = make({BRUTE: [SKILL], "Did the knapsack one brute force first and then optimised it": [demo]})
    first = write(svc, BRUTE).items[0]
    again = write(svc, "Did the knapsack one brute force first and then optimised it").items[0]
    assert again.state == "reinforced" and again.memory_id == first.memory_id
    p = proc_row(svc, first.memory_id)
    assert p["evidence_count"] == 2 and p["evidence_type"] == "demonstrated" and p["last_practiced"]


def test_different_approach_is_kept_alongside_not_conflicting(make):
    dp = dict(SKILL, instruction="goes straight to dynamic programming with a memo table",
              content="The user goes straight to dynamic programming for DSA problems.")
    svc = make({BRUTE: [SKILL], "For DSA problems I go straight to dynamic programming": [dp]})
    write(svc, BRUTE)
    item = write(svc, "For DSA problems I go straight to dynamic programming").items[0]
    assert item.state.startswith("stored") and not item.needs_review
    n = svc.store.q("SELECT COUNT(*) FROM procedural_details WHERE kind='skill'")[0][0]
    assert n == 2


def test_skills_never_supersede_or_conflict_with_instructions(make):
    instr = {"type": "procedural", "procedural_kind": "instruction", "trigger": "algorithm / DSA problems",
             "instruction": "explain the optimal solution only", "content": "For DSA, explain only the optimal solution.",
             "confidence": 0.9}
    svc = make({BRUTE: [SKILL], "From now on for DSA problems explain only the optimal solution": [instr]})
    write(svc, BRUTE)
    item = write(svc, "From now on for DSA problems explain only the optimal solution").items[0]
    assert item.state.startswith("stored") and "supersede" not in (item.note or "")
    kinds = sorted(r[0] for r in svc.store.q("SELECT kind FROM procedural_details"))
    assert kinds == ["instruction", "skill"]


# ------------------------------------------------------------------ classifier
@pytest.fixture
def clf(tmp_path):
    s = make_settings(tmp_path)
    s.classifier.enabled = True
    return MemoryClassifier(HashEmbedder(), s, SQLiteStore(s.paths.db))


def test_rules_give_multiple_labels(clf):
    r = clf.classify_with_rules("Yesterday I solved two-sum, I usually write a brute force solution first")
    assert r["episodic"] >= 0.6 and r["procedural"] >= 0.5
    q = clf.classify_with_rules("What is the capital of Australia?")
    assert max(q.values()) < 0.3


def test_model_learns_multi_label_examples(clf):
    meta = clf.train()
    assert meta["train_label_accuracy"] >= 0.9 and meta["examples"]["seed"] > 50
    out = clf.return_memory_labels("I learned Python by solving programming problems every day")
    assert set(out["labels"]) == {"episodic", "semantic", "procedural"}
    assert set(out["confidence"]) == {"episodic", "semantic", "procedural"}
    none = clf.return_memory_labels("What is a hash map?")
    assert none["labels"] == []


def test_strong_rule_is_not_vetoed_by_the_model(clf):
    clf.cfg.strong_rule = 0.6
    out = clf.combine_predictions({"episodic": 0.7, "semantic": 0.5, "procedural": 0.0},
                                  {"episodic": 0.05, "semantic": 0.05, "procedural": 0.9})
    assert out["episodic"] >= clf.cfg.label_threshold          # strong rule kept
    assert out["semantic"] < clf.cfg.label_threshold           # weak rule still blended
    assert out["procedural"] >= clf.cfg.label_threshold        # model can add a label the rules missed


def test_model_is_saved_and_reloaded_without_retraining(clf, tmp_path):
    clf.train()
    s = make_settings(tmp_path)
    s.classifier.enabled = True
    again = MemoryClassifier(HashEmbedder(), s, clf.store)
    before = len(clf.store.events(event_type="classifier_trained"))
    again.classify_with_model("I live in Pune")
    assert len(clf.store.events(event_type="classifier_trained")) == before


def test_write_path_passes_hints_and_learns_from_extraction(make):
    svc = make({BRUTE: [SKILL]}, classifier=True, retrain_every=1)
    write(svc, BRUTE)
    prompt = [m for kind, m in svc.llm.calls if kind == "json"][0][-1]["content"]
    assert "Memory-type hints from a classifier" in prompt
    rows = svc.store.q("SELECT labels, source FROM classifier_examples")
    assert [(json.loads(r[0]), r[1]) for r in rows] == [(["procedural"], "extraction")]
    ev = svc.store.events(event_type="classified")[0]["metadata"]
    assert ev["extracted"] == ["procedural"] and "predicted" in ev
    trained = svc.store.events(event_type="classifier_trained")
    assert len(trained) == 2 and trained[0]["metadata"]["examples"]["extraction"] == 1   # retrained with it


def test_prefilter_skips_extraction_for_plain_questions(make):
    svc = make({}, classifier=True, prefilter=True, prefilter_threshold=0.5)
    rec = write(svc, "What is the capital of Australia?")
    assert rec.items == [] and not [c for c in svc.llm.calls if c[0] == "json"]
    assert svc.store.events(event_type="extraction_skipped")
    explicit = write(svc, "Remember that my locker is 42")      # explicit commands always reach the extractor
    assert [c for c in svc.llm.calls if c[0] == "json"]


def test_prefilter_scope_questions_never_skips_a_statement(make):
    """Decision O1: with scope "questions" a statement always reaches the extractor, even when the classifier finds
    nothing memorable (the trained model missed "My sister's name is Meera."); scope "all" would skip it."""
    svc = make({}, classifier=True, prefilter=True, prefilter_threshold=1.01, prefilter_scope="questions")
    write(svc, "My sister's name is Meera.")
    assert [c for c in svc.llm.calls if c[0] == "json"]                  # extracted
    write(svc, "What is the capital of Australia?")
    assert len(svc.store.events(event_type="extraction_skipped")) == 1  # only the question was skipped
    every = make({}, classifier=True, prefilter=True, prefilter_threshold=1.01, prefilter_scope="all")
    write(every, "My sister's name is Meera.")
    assert not [c for c in every.llm.calls if c[0] == "json"]
