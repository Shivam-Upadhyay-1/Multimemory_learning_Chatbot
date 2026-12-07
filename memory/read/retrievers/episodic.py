"""Episodic retriever: dense on content + cue vectors, FTS5, time filter; enumeration mode (k=20, low τ),
neighbour expansion (event_seq ± 1) for order questions, chronological ordering by the composer."""
from __future__ import annotations

from ...schemas import Candidate, MemType, QueryPlan, TypeBudget
from .base import BaseRetriever


class EpisodicRetriever(BaseRetriever):
    memory_type = MemType.EPISODIC

    def retrieve(self, plan: QueryPlan, budget: TypeBudget) -> list[Candidate]:
        k = budget.k
        dense = self.dense([plan.query, *plan.rewrites, *plan.subqueries], plan, k)
        lex = self.lexical(plan, k * 2)
        extra: dict[str, str] = {}
        if plan.time_range:
            for mid in self.store.episodes_in_range(*plan.time_range, limit=k):
                extra[mid] = "time_range"
        fused = self.fuse(dense, lex, list(extra))
        ids = sorted(fused, key=lambda m: -fused[m])[:k]
        if plan.intent == "temporal_compare" and ids:
            seqs = [s for s in (self._event_seq(m) for m in ids[:3]) if s is not None]
            for mid in self.store.event_neighbours(seqs):
                if mid not in ids:
                    ids.append(mid)
                    extra[mid] = "neighbour"
        cands = self.hydrate(ids, dense, lex, fused, plan=plan, extra_kinds=extra)
        for c in cands:   # time-range hits are relevant by construction
            if "time_range" in c.hit_kinds:
                c.relevance = max(c.relevance, 0.5)
        return cands

    def _event_seq(self, mid: str):
        r = self.store.q("SELECT event_seq FROM episodic_details WHERE memory_id=?", (mid,))
        return r[0][0] if r else None
