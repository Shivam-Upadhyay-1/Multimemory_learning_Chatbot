"""Semantic retriever: exact fact_key lookup + dense (content, cue) + FTS5, merged with RRF.
Hard filters: status=active and valid_to empty, unless wants_history (then superseded rows join)."""
from __future__ import annotations

from typing import Any

from ...schemas import Candidate, MemType, QueryPlan, TypeBudget
from ...write.normalizer import KeyCanonicalizer
from .base import BaseRetriever

KEY_MISMATCH_FACTOR = 0.6
KEY_CLASH_FACTOR = 0.3
# key heads that name the same kind of thing ("project_type" asked, "project_topic" stored) never clash
SAME_HEADS = [{"type", "topic", "kind", "area", "field", "domain", "subject", "focus", "category"},
              {"job", "role", "occupation", "profession", "position", "work"},
              {"city", "location", "hometown", "residence", "place", "home"},
              {"study", "studies", "education", "degree", "major", "course"},
              {"language", "lang"}, {"goal", "goals", "aim", "objective", "plan"}]


def _same_head(a: str, b: str) -> bool:
    return a == b or any(a in g and b in g for g in SAME_HEADS)


def _head(key: str) -> str:
    """Head noun of a snake_case key ("favorite_color" → "color")."""
    return key.split("_")[-1] if key else ""


def _key_hints_of(text: str) -> list[str]:
    from ..query_understanding import _key_hints
    return _key_hints(text)


class SemanticRetriever(BaseRetriever):
    memory_type = MemType.SEMANTIC

    def __init__(self, store, index, embedder, key_band: float = 0.86, clash_exempt_dense: float = 0.85):
        super().__init__(store, index, embedder)
        self.keys = KeyCanonicalizer(embedder, key_band)
        self.clash_exempt_dense = clash_exempt_dense

    def retrieve(self, plan: QueryPlan, budget: TypeBudget) -> list[Candidate]:
        existing = self.store.fact_keys()
        exact: list[str] = []
        for hint in plan.fact_key_hints:
            key = self.keys.canonical(hint, existing)
            for f in self.store.active_facts_by_key(key, include_history=plan.wants_history):
                exact.append(f["id"])
        k = budget.k
        dense = self.dense([plan.query, *plan.rewrites, *plan.subqueries], plan, k)
        lex = self.lexical(plan, k * 2)
        fused = self.fuse(dense, lex, exact)
        ids = sorted(fused, key=lambda m: -fused[m])[: max(k * 2, len(exact))]
        ids = list(dict.fromkeys(exact + ids))
        cands = self.hydrate(ids, dense, lex, fused, set(exact), plan)
        if not plan.wants_history:   # re-check hard filter (R5)
            cands = [c for c in cands if c.status.value == "active" and not c.details.get("valid_to")]
        # Typed feature: fact-key match (exact / near / none). When the question names a subject
        # ("my favourite movie"), a fact about a different subject must not answer it, however similar
        # its wording or cues ("what is my favourite colour?" scores 0.5 against that question).
        hints = list(plan.fact_key_hints)
        # a multi-part question with a part that names no subject ("…and where I live") may match any key
        if plan.subqueries and any(not _key_hints_of(sq) for sq in plan.subqueries):
            hints = []
        hint_tokens = [set(h.split("_")) for h in hints]
        for c in cands:
            key_tokens = set((c.details.get("fact_key") or "").split("_"))
            if c.exact_key:
                c.details["key_match"] = "exact"
            elif any(h <= key_tokens or (key_tokens and key_tokens <= h) for h in hint_tokens):
                c.details["key_match"] = "near"
            else:
                c.details["key_match"] = "none"
                if hint_tokens:
                    # same modifier, different subject ("favorite_movie" asked, "favorite_color" stored) is a
                    # near-certain wrong answer → effectively excluded; unrelated-looking keys may be paraphrases
                    key = c.details.get("fact_key") or ""
                    clash = any(set(h.split("_")) & key_tokens and not _same_head(_head(h), _head(key))
                                for h in hints) if key else False
                    if c.dense >= self.clash_exempt_dense:
                        # the stored wording almost restates the question: the key names are just different labels
                        c.details["key_match"] = "paraphrase"
                        continue
                    if clash:
                        c.details["key_match"] = "clash"
                    c.relevance = round(c.relevance * (KEY_CLASH_FACTOR if clash else KEY_MISMATCH_FACTOR), 4)
        return cands

    def details(self, m: dict[str, Any]) -> dict[str, Any]:
        d = dict(m["details"])
        d["modality"] = m.get("modality") or "asserted"
        d["history"] = self.store.history_for(m["id"])
        return d
