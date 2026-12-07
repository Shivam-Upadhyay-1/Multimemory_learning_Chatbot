"""Sleep / consolidation cycle (TAS §7, Module 02 §9): replay, duplicates, conflicts, strengthening,
episodes → validated facts (originals preserved), skills → proficiency, decay, learned-model hooks, scheduler."""
from __future__ import annotations

import json
from datetime import timedelta

import pytest

from conftest import make_settings
from memory.embedder import HashEmbedder
from memory.lifecycle import ConsolidationProposal
from memory.llm import FakeLLM
from memory.schemas import MemType, Turn, iso, utcnow
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex

OAT = ["The user drank coffee with oat milk at the cafe.",
       "The user ordered an oat milk coffee latte.",
       "The user asked for oat milk in coffee again."]


def oat_fact(**kw):
    return ConsolidationProposal(**{"kind": "fact", "statement": "The user prefers oat milk in coffee.",
                                    "fact_key": "preferred_milk", "value": "oat milk", "confidence": 0.85,
                                    "reason": "three separate coffee orders with oat milk", **kw})


@pytest.fixture
def make(tmp_path):
    made = []

    def _make(proposal=None, **cfg):
        calls = []

        def js(messages, schema):
            calls.append(messages)
            if schema is ConsolidationProposal and proposal is not None:
                return proposal() if callable(proposal) else proposal
            raise RuntimeError("no LLM in this test")
        s = make_settings(tmp_path / f"s{len(made)}")
        s.consolidation.cluster_sim = 0.3
        for k, v in cfg.items():
            setattr(s.consolidation, k, v)
        svc = MemoryService(s, llm=FakeLLM(json_handler=js), embedder=HashEmbedder(), index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
        svc.calls = calls
        made.append(svc)
        return svc
    yield _make
    for s in made:
        s.close()


def add(svc, content, mtype=MemType.EPISODIC, *, session="s1", days_ago=0, importance=0.5, details=None,
        explicit=False, candidate=0, modality=None, reinforcements=0):
    st = svc.store
    when = iso(utcnow() - timedelta(days=days_ago))
    d = details or {"semantic": {"fact_key": "k", "value": content}, "procedural": {"trigger": "always",
                    "instruction": content}}.get(mtype.value, {"title": content[:20]})
    with st.tx() as c:
        mid, _ = st.insert_memory(c, mtype=mtype, content=content, confidence=0.8, salience=0.5, modality=modality,
                                  observed_at=when, session_id=session, source_turn_ids=[abs(hash(content)) % 10**6],
                                  idem_key=content + session, details=d, cues=[], needs_review=False,
                                  sensitive=False, explicit=explicit, prompt_version="t", importance=importance)
        c.execute("UPDATE memories SET created_at=?, last_reinforced_at=?, consolidation_candidate=?, "
                  "reinforcement_count=? WHERE id=?", (when, when, candidate, reinforcements, mid))
    return mid


def oat_episodes(svc, sessions=("d1", "d5", "d12")):
    return [add(svc, t, session=s, days_ago=12 - i * 5) for i, (t, s) in enumerate(zip(OAT, sessions))]


def rel(svc, rtype):
    return svc.store.q("SELECT * FROM memory_relationships WHERE relationship_type=?", (rtype,))


# ------------------------------------------------------------------ episodes → knowledge
def test_repeated_experiences_become_a_fact_with_evidence_kept(make):
    svc = make(oat_fact())
    eps = oat_episodes(svc)
    rep = svc.sleep()
    assert len(rep.consolidated) == 1 and rep.consolidated[0]["action"] == "created"
    fact = svc.store.active_facts_by_key("preferred_milk")
    assert len(fact) == 1 and fact[0]["value"] == "oat milk"
    m = svc.store.get_memory(fact[0]["id"])
    assert not m["explicit"] and "inferred during sleep from 3 experiences" in m["summary"]
    assert len(rel(svc, "EXPERIENCE_SUPPORTS_FACT")) == 3
    for e in eps:                                            # originals preserved, marked consolidated
        em = svc.store.get_memory(e)
        assert em["status"] == "active" and em["consolidation_candidate"] == 2
    ev = svc.store.events(event_type="consolidated")[0]["metadata"]
    assert ev["support"] == 3 and ev["contexts"] == 3
    again = svc.sleep()                                      # nothing new → no duplicate fact
    assert not again.consolidated and len(svc.store.active_facts_by_key("preferred_milk")) == 1


def test_evidence_from_one_context_is_not_enough(make):
    svc = make(oat_fact())
    for t in OAT:
        add(svc, t, session="same", days_ago=0)
    rep = svc.sleep()
    assert not rep.consolidated and "not independent" in rep.rejected[0]["reason"]
    assert not svc.store.active_facts_by_key("preferred_milk")


def test_ungrounded_generalisation_is_rejected(make):
    svc = make(oat_fact(value="almond milk", statement="The user prefers almond milk."))
    oat_episodes(svc)
    rep = svc.sleep()
    assert not rep.consolidated and "not grounded" in rep.rejected[0]["reason"]
    assert svc.store.events(event_type="consolidation_rejected")


def test_llm_can_decline_and_failure_does_not_stop_sleep(make):
    svc = make(ConsolidationProposal(kind="none", reason="coincidence"))
    oat_episodes(svc)
    assert "no safe generalisation" in svc.sleep().rejected[0]["reason"]
    svc2 = make(None)                                        # LLM raises
    oat_episodes(svc2)
    rep = svc2.sleep()
    assert rep.clusters >= 1 and not rep.proposals and svc2.store.events(event_type="sleep_cycle")


def test_known_fact_is_reinforced_not_duplicated(make):
    svc = make(oat_fact())
    stated = add(svc, "The user prefers oat milk.", MemType.SEMANTIC,
                 details={"fact_key": "preferred_milk", "value": "oat milk"}, modality="asserted")
    oat_episodes(svc)
    rep = svc.sleep()
    assert rep.consolidated[0]["action"] == "reinforced" and rep.consolidated[0]["memory_id"] == stated
    assert len(svc.store.active_facts_by_key("preferred_milk")) == 1
    assert svc.store.get_memory(stated)["reinforcement_count"] >= 1


def test_inference_never_overwrites_what_the_user_stated(make):
    svc = make(oat_fact())
    stated = add(svc, "The user prefers soy milk.", MemType.SEMANTIC,
                 details={"fact_key": "preferred_milk", "value": "soy milk"}, modality="asserted", explicit=True)
    oat_episodes(svc)
    rep = svc.sleep()
    assert rep.consolidated[0]["action"] == "created"
    assert svc.store.get_memory(stated)["status"] == "active"           # untouched
    new = svc.store.get_memory(rep.consolidated[0]["memory_id"])
    assert new["needs_review"] == 1 and rel(svc, "CONTRADICTS")
    assert any(c["kind"] in ("contradiction", "multiple-current-values") for c in svc.sleep().conflicts)


def test_skill_pattern_from_experiences(make):
    skill = ConsolidationProposal(kind="skill", statement="The user solves DSA problems brute force first.",
                                  skill_name="DSA problem solving", trigger="DSA problems",
                                  approach="brute force first then optimise", confidence=0.8, reason="3 problems")
    svc = make(skill)
    for i, t in enumerate(["The user solved two-sum brute force first then optimise with a hash map.",
                           "The user solved knapsack brute force first then optimise with DP.",
                           "The user solved LRU cache brute force first then optimise it."]):
        add(svc, t, session=f"d{i}", days_ago=3 - i)
    rep = svc.sleep()
    assert rep.consolidated and rep.consolidated[0]["kind"] == "skill"
    p = svc.store.q("SELECT * FROM procedural_details WHERE kind='skill'")[0]
    assert p["evidence_count"] == 3 and p["evidence_type"] == "demonstrated" and p["proficiency_estimate"] > 0.6
    assert len(rel(svc, "EXPERIENCE_DEMONSTRATES_SKILL")) == 3


# ------------------------------------------------------------------ rule-based housekeeping
def test_duplicate_facts_under_different_keys_are_merged_but_events_never(make):
    svc = make(None)
    a = add(svc, "Favourite colour is teal.", MemType.SEMANTIC, details={"fact_key": "favorite_color", "value": "teal"},
            reinforcements=2)
    b = add(svc, "Favourite colour is teal.", MemType.SEMANTIC, details={"fact_key": "fav_colour", "value": "teal"},
            session="s2")
    e1 = add(svc, "The user ran a memory test.", session="x")
    e2 = add(svc, "The user ran a memory test.", session="y")
    rep = svc.sleep()
    assert len(rep.duplicates) == 1 and rep.duplicates[0]["keep"] == a
    assert svc.store.get_memory(b)["status"] == "archived" and "duplicate of" in svc.store.get_memory(b)["archived_reason"]
    assert svc.store.get_memory(e1)["status"] == svc.store.get_memory(e2)["status"] == "active"


def test_skill_evidence_becomes_proficiency(make):
    svc = make(None)
    mid = add(svc, "Brute force first.", MemType.PROCEDURAL, candidate=1,
              details={"trigger": "DSA", "instruction": "brute force first", "kind": "skill",
                       "evidence_type": "demonstrated"})
    svc.store.q("UPDATE procedural_details SET evidence_count=3 WHERE memory_id=?", (mid,))
    with svc.store.tx() as c:
        c.execute("UPDATE procedural_details SET evidence_count=3 WHERE memory_id=?", (mid,))
    rep = svc.sleep()
    p = svc.store.q("SELECT proficiency_estimate FROM procedural_details WHERE memory_id=?", (mid,))[0][0]
    assert p == pytest.approx(1 - 2.718281828 ** -1, abs=0.01) and rep.skills_updated
    assert svc.store.get_memory(mid)["consolidation_candidate"] == 2     # enough evidence now


def test_replay_prioritises_and_strengthens_important_memories(make):
    svc = make(None)
    imp = add(svc, "The user is building a cognitive AI research project.", importance=0.9, days_ago=2)
    low = add(svc, "The user said hello.", importance=0.1, days_ago=2)
    before = svc.store.get_memory(imp)["stability_days"]
    ranked = [m["id"] for m, _, _ in svc.consolidation.select_replay()]
    assert ranked.index(imp) < ranked.index(low)
    rep = svc.sleep()
    assert imp in rep.strengthened and low not in rep.strengthened
    assert svc.store.get_memory(imp)["stability_days"] > before
    assert svc.store.events(imp, "replayed")


def test_sleep_runs_decay_and_learners_and_logs_everything(make):
    svc = make(None)
    old = add(svc, "The user had a sandwich.", importance=0.1, days_ago=90)
    seen = []
    svc.consolidation.learners["probe"] = lambda: seen.append(1) or {"ok": True}
    rep = svc.sleep()
    assert svc.store.get_memory(old)["status"] == "archived" and rep.retention["archived"] >= 1
    assert seen and rep.learners["probe"] == {"ok": True}
    ev = svc.store.events(event_type="sleep_cycle")[0]["metadata"]
    assert ev["replayed"] >= 1 and "retention" in ev
    assert svc.store.events(event_type="sleep_started")


def test_sleep_is_due_only_when_idle_with_new_memories(make):
    svc = make(None, idle_minutes=10, min_interval_hours=6, min_new_memories=2)
    svc.add_turn(Turn(role="user", text="hi", session_id="s"))
    assert svc.sleep_due() == (False, "user active")
    later = utcnow() + timedelta(minutes=30)
    assert svc.sleep_due(later)[0] is False                  # nothing new
    oat_episodes(svc)
    assert svc.sleep_due(later) == (True, "idle with new memories")
    svc.sleep()
    assert svc.sleep_due(later + timedelta(minutes=1)) == (False, "slept recently")
