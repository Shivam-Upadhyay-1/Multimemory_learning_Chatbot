"""Reciprocal Rank Fusion within a type (across types the attention step decides)."""
from __future__ import annotations


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    out: dict[str, float] = {}
    for ranking in rankings:
        for rank, mid in enumerate(ranking):
            out[mid] = out.get(mid, 0.0) + 1.0 / (k + rank + 1)
    return out


def saturate(bm25: float, half: float = 3.0) -> float:
    """Map an unbounded BM25 score to 0..1 (0.5 at `half`) so it can be compared across queries."""
    return bm25 / (bm25 + half) if bm25 > 0 else 0.0
