"""Procedural retriever: always-on global instructions + triggered instructions.

Instructions fire on situations, not on wording. Small embedding models score a query against a
trigger *description* poorly (MiniLM: 0.07 for "How do I reverse a list in Python code?" vs "the user
asks a programming or code question"), so a trigger matches on any of:
  * dense similarity to its example-message cues (question vs question — what the model is good at);
  * dense similarity to the trigger text itself;
  * keyword overlap between the trigger's content words and the query (floor 0.6).
"""
from __future__ import annotations

import re

from ...schemas import Candidate, MemType, QueryPlan, TypeBudget
from .base import BaseRetriever

_W = re.compile(r"[a-z0-9+#]+")
_GENERIC = set("""a an the user users asks ask asking about any anything question questions when whenever
i me my you your is are to of in on for and or it this that something things thing talk talks
talking say says mention mentions with from want wants need needs help""".split())
KEYWORD_FLOOR = 0.6


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def trigger_keywords(trigger: str) -> set[str]:
    return {_stem(w) for w in _W.findall(trigger.lower()) if w not in _GENERIC and len(w) > 2}


class ProceduralRetriever(BaseRetriever):
    memory_type = MemType.PROCEDURAL

    def retrieve(self, plan: QueryPlan, budget: TypeBudget) -> list[Candidate]:
        glob = self.store.global_procedures()
        dense = self.dense([plan.query, *plan.subqueries], plan, budget.k * 2, kinds=("trigger", "cue"))
        if plan.intent == "procedure":   # "what are your instructions?" → match instruction text too
            for m, v in self.dense([plan.query], plan, budget.k, kinds=("instruction",)).items():
                if v[0] > dense.get(m, (0.0, ""))[0]:
                    dense[m] = v
        q_words = {_stem(w) for w in _W.findall(plan.query.lower())}
        keyword_hits: dict[str, str] = {}
        for r in self.store.q("SELECT p.memory_id, p.trigger_text FROM procedural_details p "
                              "JOIN memories m ON m.id=p.memory_id WHERE m.status='active'"):
            if trigger_keywords(r[1]) & q_words:
                keyword_hits[r[0]] = "trigger_keyword"
        triggered = sorted(dense, key=lambda m: -dense[m][0])[: budget.k]
        ids = list(dict.fromkeys(glob + list(keyword_hits) + triggered))
        fused = {m: dense.get(m, (0.0, ""))[0] for m in ids}
        extra = {**keyword_hits, **{m: "global" for m in glob}}
        cands = self.hydrate(ids, dense, {}, fused, plan=plan, extra_kinds=extra)
        for c in cands:
            if "global" in c.hit_kinds:
                c.relevance = 1.0
            elif "trigger_keyword" in c.hit_kinds:
                c.relevance = max(c.relevance, KEYWORD_FLOOR)
        return cands
