"""Memory Relationship Engine (Module 02 §10) — reads, validation, graph view, and retrieval signals.

Writes happen in the store (`add_relationship`, `add_link` mirrors every write-path link, `add_entities`), inside
the write transaction. This engine:
    create_relationship / update_relationship / validate_relationship   (interface from the concept doc)
    find_related_memories(memory_id, depth, types)                       (breadth-first over typed edges)
    entity_matches(query)                                                (retrieval signal 3: entity matching)
    augment(plan, candidates, ...)                                       (retrieval signal 4: relationships)
    to_networkx()                                                        (graph for analysis / Research Mode)
"""
from __future__ import annotations

import json
from collections import deque
from typing import Any, Optional

from ..schemas import Candidate, MemType, QueryPlan
from ..working.text import entities as find_entities
from ..working.text import keywords
from .types import EXPANDABLE, RELATIONSHIP_TYPES, validate


def memory_entities(content: str, details: dict[str, Any]) -> set[str]:
    """Named things a memory mentions (capitalised words, CamelCase, codes) + its subject / skill name."""
    ents = set(find_entities(content))
    for k in ("title", "subject", "skill_name", "value"):
        v = details.get(k)
        if v and str(v).lower() != "user":
            ents |= set(find_entities(str(v)))
            if k in ("subject", "skill_name"):
                ents.add(str(v).lower())
    return {e for e in ents if len(e) > 1}


class MemoryRelationshipEngine:
    def __init__(self, store, settings):
        self.store, self.cfg = store, settings.graph

    # ------------------------------------------------------------------ concept-doc interface
    def validate_relationship(self, source: str, target: str, rtype: str) -> tuple[bool, str]:
        types = {r[0]: r[1] for r in self.store.q("SELECT id, type FROM memories WHERE id IN (?,?)", (source, target))}
        if source not in types or target not in types:
            return False, "unknown memory"
        return validate(rtype, types[source], types[target])

    def create_relationship(self, source: str, target: str, rtype: str, evidence: str,
                            strength: Optional[float] = None) -> Optional[int]:
        with self.store.tx() as c:
            return self.store.add_relationship(c, source, target, rtype, evidence, strength)

    def update_relationship(self, relationship_id: int, evidence: str) -> None:
        r = self.store.q("SELECT source_memory_id, target_memory_id, relationship_type FROM memory_relationships "
                         "WHERE id=?", (relationship_id,))
        if r:
            self.create_relationship(r[0][0], r[0][1], r[0][2], evidence)

    def relationships(self, memory_id: str) -> list[dict[str, Any]]:
        rows = self.store.q("SELECT * FROM memory_relationships WHERE source_memory_id=? OR target_memory_id=?",
                            (memory_id, memory_id))
        return [{**dict(r), "evidence": json.loads(r["evidence"] or "[]")} for r in rows]

    def find_related_memories(self, memory_id: str, depth: int = 1, types: Optional[tuple[str, ...]] = None,
                              min_strength: float = 0.0, active_only: bool = True) -> list[dict[str, Any]]:
        """Breadth-first over typed edges (both directions). Returns each reachable memory once, nearest first."""
        seen = {memory_id}
        out: list[dict[str, Any]] = []
        q = deque([(memory_id, 0, 1.0)])
        while q:
            cur, hops, path_strength = q.popleft()
            if hops >= depth:
                continue
            for r in self.store.q(
                    "SELECT r.*, m.type AS other_type, m.status AS other_status, m.content AS other_content, "
                    "CASE WHEN r.source_memory_id=? THEN r.target_memory_id ELSE r.source_memory_id END AS other "
                    "FROM memory_relationships r JOIN memories m ON m.id = "
                    "CASE WHEN r.source_memory_id=? THEN r.target_memory_id ELSE r.source_memory_id END "
                    "WHERE (r.source_memory_id=? OR r.target_memory_id=?) AND r.relationship_strength>=?",
                    (cur, cur, cur, cur, min_strength)):
                other = r["other"]
                if other in seen or (types and r["relationship_type"] not in types):
                    continue
                if active_only and r["other_status"] != "active":
                    continue
                seen.add(other)
                s = path_strength * r["relationship_strength"]
                out.append({"memory_id": other, "type": r["other_type"], "content": r["other_content"],
                            "relationship": r["relationship_type"], "strength": round(s, 4), "hops": hops + 1,
                            "direction": "out" if r["source_memory_id"] == cur else "in", "via": cur})
                q.append((other, hops + 1, s))
        return out

    # ------------------------------------------------------------------ entities (retrieval signal 3)
    def query_terms(self, text: str) -> set[str]:
        return set(find_entities(text)) | set(keywords(text))

    def entity_matches(self, text: str, limit: int = 20) -> dict[str, list[str]]:
        terms = self.query_terms(text)
        if not terms:
            return {}
        ph = ",".join("?" * len(terms))
        out: dict[str, list[str]] = {}
        for mid, ent in self.store.q(
                f"SELECT e.memory_id, e.entity FROM memory_entities e JOIN memories m ON m.id=e.memory_id "
                f"WHERE e.entity IN ({ph}) AND m.status='active' LIMIT ?", (*terms, limit * 3)):
            out.setdefault(mid, []).append(ent)
        return dict(sorted(out.items(), key=lambda kv: -len(kv[1]))[:limit])

    # ------------------------------------------------------------------ retrieval augmentation (signal 4)
    def augment(self, plan: QueryPlan, cands: list[Candidate], retrievers: dict[MemType, Any],
                thresholds: dict[MemType, float]) -> tuple[list[Candidate], dict[str, Any]]:
        """(a) entity boost for candidates that mention a queried entity; (b) entity-only hits as new candidates;
        (c) follow evidence edges from strong candidates (fact ← supporting experience, skill ← demonstration)."""
        trace: dict[str, Any] = {"entity_boosted": [], "entity_added": [], "expanded": []}
        if not self.cfg.enabled:
            return cands, trace
        have = {c.memory_id: c for c in cands}
        ents = self.entity_matches(plan.query)
        for mid, hit in ents.items():
            if mid in have:
                c = have[mid]
                c.relevance = round(min(1.0, c.relevance + self.cfg.entity_boost), 4)
                if "entity" not in c.hit_kinds:
                    c.hit_kinds.append("entity")
                trace["entity_boosted"].append({"id": mid, "entities": hit})
        new_by_type: dict[MemType, dict[str, str]] = {}
        for mid, hit in ents.items():
            if mid not in have:
                t = self.store.q("SELECT type FROM memories WHERE id=?", (mid,))[0][0]
                if MemType(t) in retrievers:
                    new_by_type.setdefault(MemType(t), {})[mid] = "entity"
        # graph expansion from strong seeds
        seeds = sorted((c for c in cands if c.relevance >= thresholds.get(c.type, 0.4) + self.cfg.expand_margin),
                       key=lambda c: -c.relevance)[: self.cfg.max_seeds]
        expand_rel: dict[str, tuple[float, str]] = {}
        for c in seeds:
            for r in self.find_related_memories(c.memory_id, depth=1, types=EXPANDABLE):
                rel = c.relevance * r["strength"] * self.cfg.expand_factor
                if rel > expand_rel.get(r["memory_id"], (0.0, ""))[0]:
                    expand_rel[r["memory_id"]] = (rel, f"{r['relationship']} of {c.type.value[0].upper()}:{c.seq_no}")
        for mid, (rel, why) in sorted(expand_rel.items(), key=lambda kv: -kv[1][0])[: self.cfg.max_expansions]:
            if mid in have:                          # already a candidate, but found weakly → the edge lifts it
                c = have[mid]
                if rel > c.relevance:
                    c.relevance = round(rel, 4)
                    if "graph" not in c.hit_kinds:
                        c.hit_kinds.append("graph")
                    trace["expanded"].append({"id": mid, "via": why, "relevance": c.relevance})
                continue
            t = MemType(self.store.q("SELECT type FROM memories WHERE id=?", (mid,))[0][0])
            if t in retrievers:
                new_by_type.setdefault(t, {})[mid] = "graph"
        added: list[Candidate] = []
        for t, kinds in new_by_type.items():
            ids = list(kinds)
            hyd = retrievers[t].hydrate(ids, {}, {}, {m: 0.0 for m in ids}, plan=plan, extra_kinds=kinds)
            for c in hyd:
                if c.status.value != "active" and not plan.wants_history:
                    continue
                if kinds[c.memory_id] == "entity":
                    c.relevance = round(min(1.0, c.relevance + self.cfg.entity_boost), 4)
                    trace["entity_added"].append({"id": c.memory_id, "entities": ents.get(c.memory_id)})
                else:
                    rel, why = expand_rel[c.memory_id]
                    c.relevance = round(max(c.relevance, rel), 4)
                    trace["expanded"].append({"id": c.memory_id, "via": why, "relevance": c.relevance})
                added.append(c)
        return cands + added, trace

    def backfill_entities(self) -> int:
        """Index entities of memories written before the relationship system existed (idempotent)."""
        ids = [r[0] for r in self.store.q(
            "SELECT id FROM memories WHERE status!='tombstoned' AND id NOT IN (SELECT DISTINCT memory_id FROM memory_entities)")]
        if not ids:
            return 0
        mems = self.store.get_memories(ids)
        with self.store.tx() as c:
            for mid, m in mems.items():
                self.store.add_entities(c, mid, memory_entities(m["content"], m.get("details", {})))
        return len(mems)

    # ------------------------------------------------------------------ graph view
    def to_networkx(self, include_entities: bool = False, active_only: bool = True):
        import networkx as nx

        g = nx.MultiDiGraph()
        where = "WHERE status='active'" if active_only else "WHERE status!='tombstoned'"
        for r in self.store.q(f"SELECT id, type, seq_no, content, status FROM memories {where}"):
            g.add_node(r["id"], kind="memory", type=r["type"], tag=f"{r['type'][0].upper()}:{r['seq_no']}",
                       content=r["content"], status=r["status"])
        for r in self.store.q("SELECT * FROM memory_relationships"):
            if r["source_memory_id"] in g and r["target_memory_id"] in g:
                g.add_edge(r["source_memory_id"], r["target_memory_id"], key=r["relationship_type"],
                           type=r["relationship_type"], strength=r["relationship_strength"],
                           evidence=json.loads(r["evidence"] or "[]"))
        if include_entities:
            for mid, ent in self.store.q("SELECT memory_id, entity FROM memory_entities"):
                if mid in g:
                    g.add_node(f"entity:{ent}", kind="entity", label=ent)
                    g.add_edge(mid, f"entity:{ent}", key="MENTIONS", type="MENTIONS", strength=1.0)
        return g

    def summary(self) -> dict[str, Any]:
        return {
            "relationships": {r[0]: r[1] for r in self.store.q(
                "SELECT relationship_type, COUNT(*) FROM memory_relationships GROUP BY relationship_type")},
            "entities": self.store.q("SELECT COUNT(DISTINCT entity) FROM memory_entities")[0][0],
            "types": list(RELATIONSHIP_TYPES),
        }
