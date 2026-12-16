"""Memory Consolidation Engine + sleep cycle (TAS §7, Module 02 §9, overview §13).

    SLEEP:  select replay → cluster similar → remove redundancy → detect conflicts → reinforce important
            → consolidate stable facts (episodes → semantic) and skills (evidence → proficiency)
            → decay irrelevant (retention pass) → retrain learned models on what was replayed

Rule-based part (this file): duplicates, source reliability (independent evidence), originals preserved, conflicts,
relationships, update history. Neural part: the LLM proposes the generalisation from a cluster of experiences; rules
validate it before anything is written — so repetition alone never turns into a confirmed fact, every inferred fact
keeps links to its supporting experiences, and a proposal whose value is not in the evidence is rejected.
Interface follows the concept doc: identify_related_memories / detect_duplicates / identify_patterns /
propose_knowledge_update / validate_update / apply_update.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from ..schemas import FIRM_MODALITIES, MemType, Modality, Status, iso, utcnow
from ..store_sqlite import idempotency_key
from ..write.cues import template_cues
from ..write.normalizer import basic_key

log = logging.getLogger(__name__)


class ConsolidationProposal(BaseModel):
    """What the LLM proposes from a cluster of the user's experiences."""
    kind: Literal["fact", "skill", "none"] = Field(
        description="fact = a stable fact/preference about the user; skill = a recurring way the user solves "
                    "problems; none = no safe generalisation")
    statement: str = Field("", description="one sentence, third person ('The user prefers oat milk in coffee.')")
    subject: str = Field("user")
    fact_key: Optional[str] = Field(None, description="fact: snake_case subject key, e.g. preferred_milk")
    value: Optional[str] = Field(None, description="fact: the value, using words from the experiences")
    skill_name: Optional[str] = None
    trigger: Optional[str] = Field(None, description="skill: kind of task it applies to")
    approach: Optional[str] = Field(None, description="skill: the approach, in the user's terms")
    confidence: float = Field(0.0, ge=0, le=1)
    cues: list[str] = Field(default_factory=list, description="3-5 varied questions the user might ask that this answers")
    reason: str = ""


@dataclass
class SleepReport:
    started_at: str = ""
    finished_at: str = ""
    replayed: int = 0
    strengthened: list[str] = field(default_factory=list)
    duplicates: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    clusters: int = 0
    proposals: list[dict[str, Any]] = field(default_factory=list)
    consolidated: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    skills_updated: list[dict[str, Any]] = field(default_factory=list)
    retention: dict[str, Any] = field(default_factory=dict)
    learners: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {"replayed": self.replayed, "strengthened": len(self.strengthened), "duplicates": len(self.duplicates),
                "conflicts": len(self.conflicts), "clusters": self.clusters, "proposals": len(self.proposals),
                "consolidated": len(self.consolidated), "rejected": len(self.rejected),
                "skills_updated": len(self.skills_updated), "retention": self.retention,
                "learners": list(self.learners)}


def _dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    d = datetime.fromisoformat(str(s))
    return d if d.tzinfo else d.astimezone()


class MemoryConsolidationEngine:
    def __init__(self, store, embedder, llm, settings, retention=None, graph=None):
        self.store, self.embedder, self.llm = store, embedder, llm
        self.settings, self.cfg = settings, settings.consolidation
        self.retention, self.graph = retention, graph
        self.learners: dict[str, Callable[[], Any]] = {}     # name → callable run at the end of sleep

    # ================================================================== helpers
    def _active(self, mtype: Optional[str] = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM memories WHERE status='active'" + (" AND type=?" if mtype else "")
        rows = self.store.q(sql + " ORDER BY seq_no", (mtype,) if mtype else ())
        full = self.store.get_memories([r["id"] for r in rows])
        return [full[r["id"]] for r in rows if r["id"] in full]

    def _vecs(self, mems: list[dict[str, Any]]) -> np.ndarray:
        if not mems:
            return np.zeros((0, 1), dtype=np.float32)
        v = np.asarray(self.embedder.embed_docs([m["content"] for m in mems]), dtype=np.float32)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return v / n

    def _tag(self, m: dict[str, Any]) -> str:
        return f"{m['type'][0].upper()}:{m['seq_no']}"

    # ================================================================== 1. replay selection
    def select_replay(self, now: Optional[datetime] = None) -> list[tuple[dict[str, Any], float, dict[str, float]]]:
        """Importance, novelty (vs semantic knowledge), recency, unresolved contradictions, under-represented
        (few relationships), consolidation candidates (TAS §7.1)."""
        now = now or utcnow()
        mems = self._active()
        if not mems:
            return []
        sem = [m for m in mems if m["type"] == "semantic"]
        sem_v = self._vecs(sem)
        all_v = self._vecs(mems)
        contra = {r[0] for r in self.store.q(
            "SELECT source_memory_id FROM memory_relationships WHERE relationship_type='CONTRADICTS' "
            "UNION SELECT target_memory_id FROM memory_relationships WHERE relationship_type='CONTRADICTS'")}
        degree = {r[0]: r[1] for r in self.store.q(
            "SELECT id, (SELECT COUNT(*) FROM memory_relationships r WHERE r.source_memory_id=m.id "
            "OR r.target_memory_id=m.id) FROM memories m WHERE status='active'")}
        w = self.cfg.replay_weights
        out = []
        for i, m in enumerate(mems):
            novelty = 1.0
            if len(sem) and m["type"] != "semantic":
                novelty = 1.0 - float(max(0.0, (sem_v @ all_v[i]).max()))
            created = _dt(m.get("created_at")) or now
            parts = {
                "importance": float(m.get("importance") or 0.5),
                "novelty": novelty,
                "recency": math.exp(-max(0.0, (now - created).total_seconds() / 86400) / 7),
                "contradiction": 1.0 if m["id"] in contra else 0.0,
                "underrepresented": 1.0 / (1 + degree.get(m["id"], 0)),
                "candidate": 1.0 if m.get("consolidation_candidate") == 1 else 0.0,
            }
            out.append((m, round(sum(w.get(k, 0) * v for k, v in parts.items()), 4),
                        {k: round(v, 3) for k, v in parts.items()}))
        out.sort(key=lambda x: -x[1])
        return out[: self.cfg.replay_budget]

    # ================================================================== 2. relationships / clusters
    def identify_related_memories(self, memory_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if self.graph is None:
            return {}
        return {mid: self.graph.find_related_memories(mid) for mid in memory_ids}

    def cluster_episodes(self, seeds: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Connected components of similar experiences that touch at least one replayed memory."""
        eps = self._active("episodic")
        if len(eps) < 2:
            return []
        v = self._vecs(eps)
        sim = v @ v.T
        parent = list(range(len(eps)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a in range(len(eps)):
            for b in range(a + 1, len(eps)):
                if sim[a, b] >= self.cfg.cluster_sim:
                    parent[find(a)] = find(b)
        groups: dict[int, list[int]] = {}
        for i in range(len(eps)):
            groups.setdefault(find(i), []).append(i)
        seed_ids = {m["id"] for m in seeds}
        return [[eps[i] for i in g] for g in groups.values()
                if len(g) >= 2 and any(eps[i]["id"] in seed_ids for i in g)]

    # ================================================================== 3. redundancy (rule-based)
    def detect_duplicates(self, memories: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
        """Active facts saying the same thing under different keys (e.g. favorite_color vs fav_colour) → the one with
        less evidence is archived (restorable) and linked. Experiences are NEVER merged (originals preserved)."""
        facts = memories if memories is not None else self._active("semantic")
        facts = [m for m in facts if m["type"] == "semantic"]
        if len(facts) < 2:
            return []
        v = self._vecs(facts)
        sim = v @ v.T
        out, gone = [], set()
        for a in range(len(facts)):
            for b in range(a + 1, len(facts)):
                fa, fb = facts[a], facts[b]
                if fa["id"] in gone or fb["id"] in gone or sim[a, b] < self.cfg.semantic_dup_sim:
                    continue
                va = str(fa["details"].get("value", "")).strip().lower()
                vb = str(fb["details"].get("value", "")).strip().lower()
                if va != vb or fa["details"].get("fact_key") == fb["details"].get("fact_key"):
                    continue
                keep, drop = sorted((fa, fb), key=lambda m: (-(m.get("reinforcement_count") or 0),
                                                             -(m.get("access_count") or 0), m["seq_no"]))
                gone.add(drop["id"])
                out.append({"keep": keep["id"], "drop": drop["id"], "keep_tag": self._tag(keep),
                            "drop_tag": self._tag(drop), "sim": round(float(sim[a, b]), 3), "value": va})
        return out

    def _apply_duplicates(self, dups: list[dict[str, Any]]) -> None:
        for d in dups:
            with self.store.tx() as c:
                self.store.reinforce(c, d["keep"], f"duplicate {d['drop_tag']} merged during sleep", None,
                                     self.settings.retention.stability_growth)
                self.store.add_link(c, d["keep"], d["drop"], "supersedes")
            self.store.set_status(d["drop"], Status.ARCHIVED, f"duplicate of {d['keep_tag']}", "archived",
                                  {"by": "sleep", "duplicate_of": d["keep"]})

    # ================================================================== 4. conflicts
    def detect_conflicts(self) -> list[dict[str, Any]]:
        """Unresolved contradictions (kept for the user to resolve) + active facts sharing a key with different
        firm values (should not happen; recorded if it does)."""
        out = []
        for r in self.store.q(
                "SELECT r.source_memory_id, r.target_memory_id FROM memory_relationships r "
                "JOIN memories a ON a.id=r.source_memory_id JOIN memories b ON b.id=r.target_memory_id "
                "WHERE r.relationship_type='CONTRADICTS' AND a.status='active' AND b.status='active'"):
            out.append({"a": r[0], "b": r[1], "kind": "contradiction"})
        for key, n in self.store.q(
                "SELECT s.fact_key, COUNT(DISTINCT lower(s.value)) FROM semantic_details s JOIN memories m "
                "ON m.id=s.memory_id WHERE m.status='active' AND s.valid_to IS NULL "
                "AND (m.modality IS NULL OR m.modality IN ('asserted','decided')) GROUP BY s.fact_key"):
            if n > 1:
                out.append({"fact_key": key, "values": n, "kind": "multiple-current-values"})
        return out

    # ================================================================== 5. reinforce important (replay)
    def _strengthen(self, replay: list[tuple[dict[str, Any], float, dict[str, float]]]) -> list[str]:
        out = []
        now = iso(utcnow())
        with self.store.tx() as c:
            for m, score, parts in replay:
                if (m.get("importance") or 0) >= self.cfg.replay_importance or (m.get("access_count") or 0) >= 2:
                    c.execute("UPDATE memories SET stability_days=stability_days*?, last_reinforced_at=?, strength=1.0 "
                              "WHERE id=?", (self.cfg.replay_stability_growth, now, m["id"]))
                    self.store.log_event(c, m["id"], "replayed", "important or used memory strengthened during sleep",
                                         {"replay_score": score, "parts": parts})
                    out.append(m["id"])
        return out

    # ================================================================== 6. episodes → knowledge
    def identify_patterns(self, cluster: list[dict[str, Any]]) -> dict[str, Any]:
        """Evidence quality / independence of a cluster: distinct messages and distinct contexts (sessions, days)."""
        turns, sessions, days = set(), set(), set()
        for m in cluster:
            turns |= set(json.loads(m.get("source_turn_ids") or "[]")) or {m["id"]}
            sessions.add(m.get("session_id"))
            days.add(str(m.get("observed_at") or "")[:10])
        return {"support": len(cluster), "distinct_turns": len(turns), "contexts": max(len(sessions), len(days)),
                "already_consolidated": all(m.get("consolidation_candidate") == 2 for m in cluster)}

    def propose_knowledge_update(self, cluster: list[dict[str, Any]]) -> Optional[ConsolidationProposal]:
        lines = []
        for m in cluster:
            d = m.get("details", {})
            lines.append(f"- ({str(d.get('occurred_at') or m['observed_at'])[:10]}) {m['content']}")
        msgs = [{"role": "system", "content":
                 "You consolidate a person's repeated experiences into ONE stable piece of knowledge, the way memory "
                 "consolidation turns episodes into general knowledge. Propose kind='fact' for a stable preference or "
                 "attribute of the user, kind='skill' for a recurring way the user solves problems, or kind='none' if "
                 "the experiences do not clearly support one generalisation. Use only what the experiences say; the "
                 "value / approach must use their words. Never generalise from coincidence."},
                {"role": "user", "content": "EXPERIENCES:\n" + "\n".join(lines)}]
        try:
            return self.llm.chat_json(msgs, ConsolidationProposal, temperature=0.0,
                                     model=getattr(self.llm, "aux_model", None))
        except Exception as e:  # noqa: BLE001 — no LLM → no neural generalisation this cycle (rules still run)
            log.info("consolidation proposal failed: %s", e)
            return None

    def validate_update(self, p: ConsolidationProposal, cluster: list[dict[str, Any]],
                        evidence: dict[str, Any]) -> tuple[bool, str, Optional[dict[str, Any]]]:
        """Rules before writing: enough independent support, confident, grounded in the evidence, and compatible with
        what is already known. Returns (ok, reason, existing-memory-to-reinforce-or-conflict)."""
        if p.kind == "none":
            return False, f"no safe generalisation ({p.reason})", None
        if evidence["support"] < self.cfg.min_support:
            return False, f"only {evidence['support']} experiences (< {self.cfg.min_support})", None
        if evidence["contexts"] < self.cfg.min_contexts:
            return False, f"evidence from {evidence['contexts']} context(s) — not independent enough", None
        if p.confidence < self.cfg.min_proposal_confidence:
            return False, f"confidence {p.confidence:.2f} too low", None
        text = " ".join(m["content"].lower() for m in cluster)
        grounded = (p.value or p.approach or "").lower()
        words = [w for w in grounded.replace(",", " ").split() if len(w) > 2]
        need = 1.0 if p.kind == "fact" else 0.6        # a fact's value must be in the evidence; an approach may paraphrase
        if not words or sum(w in text for w in words) / len(words) < need:
            return False, f"'{grounded}' is not grounded in the experiences", None
        if p.kind == "fact":
            if not p.fact_key or not p.value:
                return False, "fact without key/value", None
            active = self.store.active_facts_by_key(basic_key(p.fact_key))
            same = [f for f in active if str(f["value"]).strip().lower() == p.value.strip().lower()]
            if same:
                return True, "already known → reinforce with the new evidence", {"reinforce": same[0]["id"]}
            firm = [f for f in active if Modality(f["modality"] or "asserted") in FIRM_MODALITIES]
            if firm:
                return True, "contradicts what the user stated → flag, do not overwrite", {"conflict": firm[-1]["id"]}
        return True, "validated", None

    def apply_update(self, p: ConsolidationProposal, cluster: list[dict[str, Any]], evidence: dict[str, Any],
                     existing: Optional[dict[str, Any]]) -> dict[str, Any]:
        now = iso(utcnow())
        ids = [m["id"] for m in cluster]
        tags = ", ".join(self._tag(m) for m in cluster)
        with self.store.tx() as c:
            if existing and "reinforce" in existing:
                mid = existing["reinforce"]
                self.store.reinforce(c, mid, f"consolidated from {tags}", None, self.settings.retention.stability_growth)
                result = {"action": "reinforced", "memory_id": mid}
            else:
                conf = round(min(0.9, p.confidence) * min(1.0, evidence["support"] / (self.cfg.min_support + 1)), 3)
                if p.kind == "fact":
                    details = {"fact_key": basic_key(p.fact_key), "value": p.value, "valid_from": now,
                               "subject": p.subject or "user"}
                    mtype = MemType.SEMANTIC
                else:
                    details = {"trigger": p.trigger or "problem solving", "instruction": p.approach or p.statement,
                               "scope": "task", "kind": "skill", "skill_name": p.skill_name or p.trigger,
                               "evidence_type": "demonstrated", "last_practiced": now}
                    mtype = MemType.PROCEDURAL
                mid, seq = self.store.insert_memory(
                    c, mtype=mtype, content=p.statement, confidence=max(conf, 0.5), salience=0.6,
                    modality="asserted" if mtype == MemType.SEMANTIC else None, observed_at=now,
                    session_id="sleep", source_turn_ids=[], idem_key=idempotency_key("sleep", [], mtype.value,
                                                                                     p.statement + tags),
                    details=details, cues=(p.cues or template_cues(mtype.value, p.statement, details))[:5],
                    needs_review=bool(existing and "conflict" in existing),
                    sensitive=False, explicit=False, prompt_version="consolidate-v1",
                    summary=f"inferred during sleep from {evidence['support']} experiences ({tags})",
                    importance=0.7)
                c.execute("INSERT INTO memory_evidence(memory_id,source_type,evidence_content,created_at) "
                          "VALUES (?,?,?,?)", (mid, "validated_inference", f"{p.reason} | from {tags}", now))
                if mtype == MemType.PROCEDURAL:
                    c.execute("UPDATE procedural_details SET evidence_count=? WHERE memory_id=?", (evidence["support"], mid))
                if existing and "conflict" in existing:
                    self.store.add_link(c, mid, existing["conflict"], "contradicts")
                result = {"action": "created", "memory_id": mid, "tag": f"{mtype.value[0].upper()}:{seq}"}
            rtype = "EXPERIENCE_SUPPORTS_FACT" if p.kind == "fact" else "EXPERIENCE_DEMONSTRATES_SKILL"
            for e in ids:
                self.store.add_relationship(c, e, result["memory_id"], rtype, "consolidated during sleep")
            ph = ",".join("?" * len(ids))
            c.execute(f"UPDATE memories SET consolidation_candidate=2 WHERE id IN ({ph})", ids)   # 2 = consolidated
            self.store.log_event(c, result["memory_id"], "consolidated", p.reason or "pattern across experiences",
                                 {"kind": p.kind, "statement": p.statement, "from": ids, "support": evidence["support"],
                                  "contexts": evidence["contexts"], "action": result["action"],
                                  "conflict_with": (existing or {}).get("conflict")})
        return {**result, "kind": p.kind, "statement": p.statement, "from": tags}

    # ================================================================== 7. skills: evidence → proficiency
    def update_skills(self) -> list[dict[str, Any]]:
        out = []
        rows = self.store.q("SELECT p.memory_id, p.evidence_count, p.evidence_type, p.proficiency_estimate, "
                            "m.consolidation_candidate FROM procedural_details p JOIN memories m ON m.id=p.memory_id "
                            "WHERE p.kind='skill' AND m.status='active'")
        with self.store.tx() as c:
            for mid, n, etype, old, cand in rows:
                demo = 1.0 if etype == "demonstrated" else 0.7       # shown in action counts more than said
                prof = round(demo * (1 - math.exp(-n / 3)), 3)
                if old is None or abs(prof - old) >= 0.01:
                    c.execute("UPDATE procedural_details SET proficiency_estimate=? WHERE memory_id=?", (prof, mid))
                    out.append({"memory_id": mid, "proficiency": prof, "evidence": n})
                if cand == 1 and n >= 2:                             # enough evidence now → relied upon
                    c.execute("UPDATE memories SET consolidation_candidate=2 WHERE id=?", (mid,))
                    self.store.log_event(c, mid, "consolidated", "skill now has enough evidence", {"evidence": n})
        return out

    # ================================================================== the cycle
    def run(self, now: Optional[datetime] = None) -> SleepReport:
        rep = SleepReport(started_at=iso(utcnow()))
        replay = self.select_replay(now)
        rep.replayed = len(replay)
        seeds = [m for m, _, _ in replay]
        with self.store.tx() as c:
            self.store.log_event(c, None, "sleep_started", "offline consolidation",
                                 {"replay": [{"id": m["id"], "score": s, "parts": p} for m, s, p in replay[:20]]})
        rep.duplicates = self.detect_duplicates()
        self._apply_duplicates(rep.duplicates)
        rep.conflicts = self.detect_conflicts()
        rep.strengthened = self._strengthen(replay)
        clusters = self.cluster_episodes(seeds) if self.cfg.generalise else []   # ablation: no episodes → facts
        rep.clusters = len(clusters)
        for cluster in sorted(clusters, key=len, reverse=True):
            evidence = self.identify_patterns(cluster)
            if evidence["already_consolidated"] or evidence["support"] < self.cfg.min_support:
                continue
            if len(rep.proposals) >= self.cfg.max_proposals:
                break
            p = self.propose_knowledge_update(cluster)
            if p is None:
                continue
            rep.proposals.append({"proposal": p.model_dump(), "evidence": evidence})
            ok, why, existing = self.validate_update(p, cluster, evidence)
            if not ok:
                rep.rejected.append({"statement": p.statement, "reason": why})
                self.store.event(None, "consolidation_rejected", why,
                                 {"proposal": p.model_dump(), "from": [m["id"] for m in cluster]})
                continue
            rep.consolidated.append({**self.apply_update(p, cluster, evidence, existing), "validation": why})
        rep.skills_updated = self.update_skills() if self.cfg.generalise else []
        if self.retention is not None:
            rep.retention = self.retention.run(now).summary()
        for name, fn in self.learners.items():               # replay fine-tunes the learned components
            try:
                rep.learners[name] = fn()
            except Exception as e:  # noqa: BLE001
                rep.learners[name] = f"failed: {e}"
        rep.finished_at = iso(utcnow())
        self.store.event(None, "sleep_cycle", "offline consolidation finished", rep.summary())
        return rep
