"""Shared machinery for typed retrievers: dense (content + cue vectors), lexical (FTS5), hydration."""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

import numpy as np

from ...schemas import Candidate, MemType, QueryPlan, Status, TypeBudget
from ...store_sqlite import SQLiteStore
from ...vector_index import COLLECTIONS, Filters, VectorIndex
from ..fusion import rrf, saturate

_CODE = re.compile(r"\b(?=[A-Za-z0-9\-]*\d)(?=[A-Za-z0-9\-]*[A-Za-z])[A-Za-z0-9\-]{4,}\b")


def code_tokens(text: str) -> list[str]:
    """Exact strings dense embeddings handle poorly (reference codes, IDs)."""
    return _CODE.findall(text)


class BaseRetriever:
    memory_type: MemType

    def __init__(self, store: SQLiteStore, index: VectorIndex, embedder):
        self.store, self.index, self.embedder = store, index, embedder

    @property
    def collection(self) -> str:
        return COLLECTIONS[self.memory_type.value]

    def statuses(self, plan: QueryPlan) -> tuple[str, ...]:
        return ("active", "superseded") if plan.wants_history else ("active",)

    def dense(self, queries: Iterable[str], plan: QueryPlan, limit: int,
              kinds: tuple[str, ...] = ("content", "cue")) -> dict[str, tuple[float, str]]:
        """memory_id → (best cosine, kind that produced it) over all query variants."""
        best: dict[str, tuple[float, str]] = {}
        flt = Filters(must={"status": list(self.statuses(plan)), "kind": list(kinds)})
        for q in queries:
            vec = self.embedder.embed_query(q)
            for h in self.index.search(self.collection, vec.tolist(), limit * 3, flt):
                mid = h.payload.get("memory_id")
                if mid and (mid not in best or h.score > best[mid][0]):
                    best[mid] = (h.score, h.payload.get("kind", "content"))
        return best

    def lexical(self, plan: QueryPlan, limit: int) -> dict[str, float]:
        out: dict[str, float] = {}
        for q in [plan.query, *plan.rewrites, *plan.subqueries]:
            for mid, s in self.store.fts_search(q, [self.memory_type], self.statuses(plan), limit):
                out[mid] = max(out.get(mid, 0.0), saturate(s))
        return out

    def fuse(self, dense: dict[str, tuple[float, str]], lex: dict[str, float],
             exact: Optional[list[str]] = None) -> dict[str, float]:
        rankings = [sorted(dense, key=lambda m: -dense[m][0]), sorted(lex, key=lambda m: -lex[m])]
        if exact:
            rankings.append(exact)
        return rrf(rankings)

    def hydrate(self, ids: list[str], dense: dict[str, tuple[float, str]], lex: dict[str, float],
                fused: dict[str, float], exact: set[str] = frozenset(), plan: Optional[QueryPlan] = None,
                extra_kinds: Optional[dict[str, str]] = None) -> list[Candidate]:
        mems = self.store.get_memories(ids)
        missing_dense = [m for m in ids if m in mems and m not in dense]
        if missing_dense and plan is not None:   # lexical/exact-only hits: score them densely too
            qv = self.embedder.embed_query(plan.query)
            vecs = self.embedder.embed_docs([mems[m]["content"] for m in missing_dense])
            for m, v in zip(missing_dense, vecs):
                dense[m] = (float(v @ qv), "content")
        vecs = self.embedder.embed_docs([mems[m]["content"] for m in ids if m in mems])
        vmap = {m: v for m, v in zip([m for m in ids if m in mems], vecs)}
        codes = [c.lower() for c in code_tokens(plan.query)] if plan else []
        out = []
        for rank, mid in enumerate(sorted(ids, key=lambda m: -fused.get(m, 0.0))):
            m = mems.get(mid)
            if not m or m["status"] == Status.TOMBSTONED.value:
                continue
            d, kind = dense.get(mid, (0.0, "content"))
            lx = lex.get(mid, 0.0)
            rel = min(1.0, d + 0.15 * lx)
            if mid in exact:
                rel = max(rel, 0.9)
            text_l = (m["content"] + " " + " ".join(str(v) for v in m["details"].values())).lower()
            if codes and any(c in text_l for c in codes):
                rel = max(rel, 0.85)            # lexical exact-match floor (§III.8)
            if m.get("explicit"):
                rel = min(1.0, rel + 0.05)
            kinds = [kind] + (["lexical"] if lx else []) + (["exact_key"] if mid in exact else [])
            if extra_kinds and mid in extra_kinds:
                kinds.append(extra_kinds[mid])
            out.append(Candidate(
                memory_id=mid, type=self.memory_type, seq_no=m["seq_no"], content=m["content"],
                dense=round(d, 4), lexical=round(lx, 4), exact_key=mid in exact, retriever_rank=rank,
                rrf=round(fused.get(mid, 0.0), 5), relevance=round(rel, 4), status=Status(m["status"]),
                salience=m["salience"], confidence=m["confidence"], observed_at=m["observed_at"],
                details=self.details(m), vector=vmap[mid].tolist() if mid in vmap else None, hit_kinds=kinds))
        return out

    def details(self, m: dict[str, Any]) -> dict[str, Any]:
        return dict(m["details"])

    def retrieve(self, plan: QueryPlan, budget: TypeBudget) -> list[Candidate]:  # pragma: no cover
        raise NotImplementedError


def cosine(a: Optional[list[float]], b: Optional[list[float]]) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.dot(np.asarray(a), np.asarray(b)))
