"""Memory Gate (TAS §5.4, Module 01 §14) — what deserves long-term retention?

Five decisions, each with a confidence and a plain-language explanation:
    store        store in long-term memory (for an event: "store as an episode")
    update       update an existing memory (reinforce a repeated one, supersede a changed fact, flag a conflict)
    consolidate  store, and mark as a candidate for semantic consolidation (the sleep cycle picks it up)
    working      keep temporarily in working memory only (lives with the active conversation thread)
    discard      do not retain

Factors (0..1): importance, relevance (to the active thread), novelty (vs existing memories of the same type),
repetition (said before), confidence, temporal relevance (durable vs temporary), future usefulness.

Order of rules: hard safety rules (replay / secrets) → explicit user instruction → updates to existing memories →
temporary information → weighted score against two thresholds → consolidation candidates.
This is the non-learned baseline. `learned_score` is the slot for the Stage-3 learned gate; every decision is
logged with its factor vector (`gate_decision` events), which is the training data that model will use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ..schemas import FIRM_MODALITIES, GateDecision, MemType, Modality, Relation
from .conflict_policy import Draft, neighbours

ACTIONS = ("store", "update", "consolidate", "working", "discard")


@dataclass
class GateVerdict:
    action: str                       # one of ACTIONS
    confidence: float
    explanation: str
    score: float = 0.0
    factors: dict[str, float] = field(default_factory=dict)
    rule: str = ""                    # which rule decided

    @property
    def writes_long_term(self) -> bool:
        return self.action in ("store", "update", "consolidate")

    def as_dict(self) -> dict[str, Any]:
        return {"action": self.action, "confidence": round(self.confidence, 3), "explanation": self.explanation,
                "score": round(self.score, 4), "factors": self.factors, "rule": self.rule}


class MemoryGate:
    def __init__(self, store, index, settings, relevance_fn: Optional[Callable[[str, np.ndarray], Optional[float]]] = None,
                 learned_model=None):
        self.store, self.index = store, index
        self.cfg = settings.gate
        self.relevance_fn = relevance_fn          # set by MemoryService: similarity to the active thread
        self.familiarity_fn: Optional[Callable[[Optional[int], np.ndarray], float]] = None   # fast weights
        self.familiarity_weight = getattr(getattr(settings, "fast_weights", None), "gate_familiarity", 0.5)
        self.learned_model = learned_model

    # ------------------------------------------------------------------ factors
    def _repetition(self, d: Draft, session_id: str, turn_id: Optional[int]) -> tuple[float, int]:
        rows = self.store.q(
            "SELECT v.vector FROM wm_turn_vectors v JOIN turns t ON t.id=v.turn_id "
            "WHERE t.role='user' AND t.id != ? ORDER BY t.id DESC LIMIT ?", (turn_id or -1, self.cfg.repetition_window))
        vec = np.asarray(d.vector, dtype=np.float32)
        n = np.linalg.norm(vec) or 1.0
        hits = 0
        for (blob,) in rows:
            u = np.frombuffer(blob, dtype=np.float32)
            if u.shape == vec.shape and float(u @ vec) / ((np.linalg.norm(u) or 1.0) * n) >= self.cfg.repetition_sim:
                hits += 1
        return min(1.0, hits / 3), hits

    def factors(self, d: Draft, g: GateDecision, session_id: str, turn_id: Optional[int]) -> tuple[dict[str, float], int]:
        importance = float(d.details.get("importance", 0.5))
        durable = d.details.get("durability", "durable") != "temporary"
        rel = self.relevance_fn(session_id, d.vector) if self.relevance_fn else None
        relevance = 0.5 if rel is None else max(0.0, min(1.0, rel))
        if g.relation in (Relation.REINFORCE, Relation.REPLAY):
            novelty = 0.0
        else:
            try:
                nb = neighbours(self.index, d, limit=1, kind="trigger" if d.mtype == MemType.PROCEDURAL else "content")
                novelty = 1.0 - max(0.0, nb[0].score) if nb else 1.0
            except Exception:  # noqa: BLE001 — index unavailable: assume novel
                novelty = 1.0
        familiarity = None
        if self.familiarity_fn is not None:       # fast weights already predict this → less novel (surprise)
            try:
                familiarity = max(0.0, min(1.0, float(self.familiarity_fn(turn_id, d.vector))))
                novelty *= 1.0 - self.familiarity_weight * familiarity
            except Exception:  # noqa: BLE001
                familiarity = None
        repetition, hits = self._repetition(d, session_id, turn_id)
        temporal = 1.0 if durable else 0.2
        f = {
            "importance": importance, "relevance": relevance, "novelty": novelty, "repetition": repetition,
            "confidence": float(d.confidence), "temporal": temporal,
            "usefulness": 0.5 * importance + 0.3 * temporal + 0.2 * relevance,
        }
        if familiarity is not None:
            f["familiarity"] = familiarity         # logged; acts through novelty (weight 0 in the score)
        return {k: round(v, 4) for k, v in f.items()}, hits

    def score(self, f: dict[str, float]) -> float:
        w = self.cfg.weights
        s = sum(w.get(k, 0.0) * v for k, v in f.items())
        if self.learned_model is not None:                     # Stage 3: learned gate blends in
            s = 0.5 * s + 0.5 * float(self.learned_model.predict(f))
        return round(s, 4)

    # ------------------------------------------------------------------ decision
    def decide(self, d: Draft, g: GateDecision, session_id: str, turn_id: Optional[int] = None) -> GateVerdict:
        # 1. hard safety rules decided by the policy
        if g.action == "skip":
            if g.relation == Relation.REPLAY:
                return GateVerdict("discard", 0.99, "already stored from this exact message", rule="replay")
            if d.sensitive and not d.explicit:
                return GateVerdict("discard", 0.99, "looks like a secret; not saved without an explicit request",
                                   rule="secret")
        f, hits = self.factors(d, g, session_id, turn_id)
        s = self.score(f)
        top = sorted(((k, v) for k, v in f.items() if k not in ("usefulness", "familiarity")), key=lambda kv: -kv[1])[:2]
        why = ", ".join(f"{k} {v:.2f}" for k, v in top)
        mk = lambda a, conf, text, rule: GateVerdict(a, conf, text, s, f, rule)  # noqa: E731

        if g.action == "skip":                                   # policy: confidence below the floor
            return mk("discard", 0.9, f"not confident the user really said this ({g.reason})", "low-confidence")
        # 2. explicit user instruction takes priority over every learned or scored decision
        if d.explicit:
            act = "update" if g.relation in (Relation.REINFORCE, Relation.SUPERSEDE) else "store"
            return mk(act, 0.95, "the user explicitly asked to remember this", "explicit")
        # 3. it changes or repeats something already known
        if g.relation == Relation.REINFORCE:
            return mk("update", 0.9, "repeats something already known → strengthened", "reinforce")
        if g.relation == Relation.SUPERSEDE:
            return mk("update", 0.85, "newer value replaces an older one (history kept)", "supersede")
        if g.relation == Relation.CONFLICT:
            return mk("update", 0.6, "contradicts a stored memory → kept, flagged for review", "conflict")
        # 4. temporary information stays in the conversation, not in long-term memory
        if f["temporal"] < 0.5 and f["importance"] < self.cfg.temporary_protect_importance:
            return mk("working", 0.8, "only matters for now → kept in working memory for this conversation", "temporary")
        # 5. weighted score
        conf = lambda t: round(min(0.95, 0.55 + abs(s - t) * 2), 3)  # noqa: E731 — further from the line → surer
        if s < self.cfg.discard_threshold:
            return mk("discard", conf(self.cfg.discard_threshold),
                      f"low value for later (score {s:.2f}; {why})", "score")
        if s < self.cfg.store_threshold:
            return mk("working", conf(self.cfg.store_threshold),
                      f"useful now but not clearly worth keeping long-term (score {s:.2f}; {why})", "score")
        # 6. stored — and is it material for consolidation?
        if d.mtype == MemType.PROCEDURAL and d.details.get("kind") == "skill"                 and d.details.get("evidence_type") == "demonstrated":
            return mk("consolidate", conf(self.cfg.store_threshold),
                      "problem-solving approach observed once → kept, needs more evidence before it is relied on",
                      "skill-needs-evidence")
        tentative = d.mtype == MemType.SEMANTIC and Modality(d.modality or "asserted") not in FIRM_MODALITIES
        repeated_event = d.mtype == MemType.EPISODIC and hits >= self.cfg.consolidation_repetitions
        if tentative:
            return mk("consolidate", conf(self.cfg.store_threshold),
                      f"stored as tentative ({d.modality}); needs more evidence before it becomes a fact", "tentative")
        if repeated_event:
            return mk("consolidate", conf(self.cfg.store_threshold),
                      f"similar experience mentioned {hits} times before → candidate pattern for semantic memory",
                      "repeated-event")
        label = "stored as an episode" if d.mtype == MemType.EPISODIC else "stored in long-term memory"
        return mk("store", conf(self.cfg.store_threshold), f"{label} (score {s:.2f}; {why})", "score")
