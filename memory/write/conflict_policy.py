"""W7–W8 — write gate and conflict resolver: the policy matrix of TRD §IV.7.

Invariants enforced here (and property-tested in tests/test_conflict_policy.py):
  * events are never merged — a near-duplicate event is stored as a NEW row, linked `related`;
  * a semantic fact is superseded only by a firm (asserted/decided) value under the same key;
  * a considering/uncertain statement never supersedes anything;
  * a procedure is superseded only on an explicit user instruction, otherwise flagged as conflict.
No LLM judge participates, so a "DUPLICATE" verdict can never hide a distinct event (H1).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..schemas import FIRM_MODALITIES, GateDecision, MemType, Modality, Relation
from ..store_sqlite import SQLiteStore
from ..vector_index import COLLECTIONS, Filters, VectorIndex


@dataclass
class Draft:
    mtype: MemType
    content: str
    confidence: float
    vector: np.ndarray
    idem_key: str
    explicit: bool = False
    sensitive: bool = False
    needs_review: bool = False
    review_note: str = ""
    cues: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    modality: Optional[str] = None
    derived_from_index: Optional[int] = None
    update: bool = False        # the user said this changes something they told before ("update my workflow…")


# "I want to update my debugging workflow", "from now on …", "instead", "no longer" — a stated change, not a repeat
UPDATE_RE = re.compile(r"\b(updat(e|ed|ing)|chang(e|ed|ing)|from now on|instead|no longer|any ?more|replac(e|ed|ing)|"
                       r"revis(e|ed|ing)|switch(ed)? to|now (i|it is|it's))\b", re.I)


@dataclass
class Neighbour:
    memory_id: str
    score: float
    payload: dict[str, Any]


def neighbours(index: VectorIndex, draft: Draft, limit: int = 5, kind: str = "content") -> list[Neighbour]:
    """W7 — same-type, active neighbours, grouped by memory (best point per memory)."""
    hits = index.search(COLLECTIONS[draft.mtype.value], draft.vector.tolist(), limit * 3,
                        Filters(must={"status": "active", "kind": kind}))
    best: dict[str, Neighbour] = {}
    for h in hits:
        mid = h.payload.get("memory_id")
        if mid and (mid not in best or h.score > best[mid].score):
            best[mid] = Neighbour(mid, h.score, h.payload)
    return sorted(best.values(), key=lambda n: -n.score)[:limit]


def _same_value(a: str, b: str) -> bool:
    norm = lambda s: " ".join(str(s).lower().replace(".", "").split())  # noqa: E731
    return norm(a) == norm(b)


class ConflictPolicy:
    def __init__(self, store: SQLiteStore, index: VectorIndex, embedder, settings):
        self.store, self.index, self.embedder, self.w = store, index, embedder, settings.write

    def decide(self, d: Draft) -> GateDecision:
        # --- gate (store / skip / ask) -------------------------------------------------------
        if self.store.idem_exists(d.idem_key):
            return GateDecision(action="skip", relation=Relation.REPLAY, reason="exact replay (idempotency key)")
        if d.sensitive and not d.explicit:
            return GateDecision(action="skip", relation=Relation.SKIP, reason="secret-like content is not auto-extracted (FR-W8)")
        if d.confidence < self.w.min_store_confidence and not d.explicit:
            return GateDecision(action="skip", relation=Relation.SKIP, reason=f"confidence {d.confidence:.2f} below gate")

        if d.mtype == MemType.EPISODIC:
            return self._episodic(d)
        if d.mtype == MemType.SEMANTIC:
            return self._semantic(d)
        return self._procedural(d)

    # --- episodic: events never merge --------------------------------------------------------
    def _episodic(self, d: Draft) -> GateDecision:
        nb = neighbours(self.index, d)
        if nb and nb[0].score >= self.w.related_band:
            return GateDecision(action="store", relation=Relation.RELATED, target_id=nb[0].memory_id,
                                targets=[n.memory_id for n in nb if n.score >= self.w.related_band],
                                needs_review=True, reason=f"near-duplicate event (sim {nb[0].score:.2f}); stored separately")
        return GateDecision(action="store", relation=Relation.NEW, reason="new event")

    # --- semantic: reinforce / supersede by key ----------------------------------------------
    def _semantic(self, d: Draft) -> GateDecision:
        key, value = d.details["fact_key"], d.details["value"]
        modality = Modality(d.modality or "asserted")
        active = self.store.active_facts_by_key(key)
        if not active:
            return GateDecision(action="store", relation=Relation.NEW, reason=f"new key {key}")
        same = [f for f in active if _same_value(f["value"], value)]
        if same:
            firm_upgrade = modality in FIRM_MODALITIES and all(
                Modality(f["modality"] or "asserted") not in FIRM_MODALITIES for f in same)
            if not firm_upgrade:
                return GateDecision(action="store", relation=Relation.REINFORCE, target_id=same[0]["id"],
                                    targets=[same[0]["id"]], reason=f"same {key}={value}: reinforce")
            # considering → decided on the same value: supersede the tentative record
            return GateDecision(action="store", relation=Relation.SUPERSEDE, target_id=same[0]["id"],
                                targets=[f["id"] for f in same], reason="tentative value now firm")
        if modality not in FIRM_MODALITIES:
            return GateDecision(action="store", relation=Relation.NEW,
                                reason=f"{modality.value} statement stored separately; never supersedes")
        if d.confidence < 0.6 and not d.explicit:
            return GateDecision(action="store", relation=Relation.CONFLICT, target_id=active[0]["id"],
                                targets=[f["id"] for f in active], needs_review=True,
                                reason="low-confidence different value: flag conflict, ask user")
        return GateDecision(action="store", relation=Relation.SUPERSEDE, target_id=active[-1]["id"],
                            targets=[f["id"] for f in active], reason=f"{key} changed → supersede")

    # --- procedural: supersede only on explicit instruction ----------------------------------
    def _procedural(self, d: Draft) -> GateDecision:
        if d.details.get("kind") == "skill":
            return self._skill(d)
        nb = [n for n in neighbours(self.index, d, kind="trigger")
              if (n.payload.get("proc_kind") or "instruction") == "instruction"]
        if not nb or nb[0].score < self.w.same_trigger_band:
            return GateDecision(action="store", relation=Relation.NEW, reason="new instruction")
        top = nb[0]
        old = self.store.get_memory(top.memory_id)
        old_instr = (old or {}).get("details", {}).get("instruction_text", "")
        new_instr = d.details["instruction"]
        sim = float(self.embedder.embed_query(old_instr) @ self.embedder.embed_query(new_instr)) if old_instr else 0.0
        if sim >= self.w.same_instruction_band:
            return GateDecision(action="store", relation=Relation.REINFORCE, target_id=top.memory_id,
                                targets=[top.memory_id], reason="same trigger and instruction")
        if d.explicit or d.update:
            return GateDecision(action="store", relation=Relation.SUPERSEDE, target_id=top.memory_id,
                                targets=[top.memory_id], reason="explicit new instruction for same trigger")
        return GateDecision(action="store", relation=Relation.CONFLICT, target_id=top.memory_id,
                            targets=[top.memory_id], needs_review=True, reason="same trigger, different instruction")

    # --- user skills: more evidence reinforces; a different approach is a new, related skill ------------
    def _skill(self, d: Draft) -> GateDecision:
        nb = [n for n in neighbours(self.index, d, kind="trigger") if n.payload.get("proc_kind") == "skill"]
        if not nb or nb[0].score < self.w.related_band:
            return GateDecision(action="store", relation=Relation.NEW, reason="new problem-solving pattern")
        new_v = self.embedder.embed_query(d.details["instruction"])
        if d.update:   # "update my debugging workflow: …" → the new version replaces the old one (history kept)
            old = (self.store.get_memory(nb[0].memory_id) or {}).get("details", {}).get("instruction_text", "")
            if not old or float(self.embedder.embed_query(old) @ new_v) < self.w.same_instruction_band:
                return GateDecision(action="store", relation=Relation.SUPERSEDE, target_id=nb[0].memory_id,
                                    targets=[nb[0].memory_id], reason="user updated this approach → new version")
        for n in nb:
            if n.score < self.w.related_band:
                break
            old = (self.store.get_memory(n.memory_id) or {}).get("details", {}).get("instruction_text", "")
            if old and float(self.embedder.embed_query(old) @ new_v) >= self.w.related_band:
                return GateDecision(action="store", relation=Relation.REINFORCE, target_id=n.memory_id,
                                    targets=[n.memory_id], reason="same approach seen again → more evidence")
        return GateDecision(action="store", relation=Relation.RELATED, target_id=nb[0].memory_id,
                            targets=[n.memory_id for n in nb if n.score >= self.w.related_band],
                            reason="another approach for a similar kind of task (kept alongside)")
